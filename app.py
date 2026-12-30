
import logging
from pathlib import Path
from html import escape

import numpy as np
import streamlit as st

import predictors as P

from dashboard import (
    render_dashboard,
    render_evaluation
)

from responses import (
    get_response,
    needs_safety_response,
    SAFETY_RESPONSE
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="MindLens",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="auto"
)

css_path = Path(__file__).parent / "style.css"

if css_path.is_file():
    st.html(
        f"<style>{css_path.read_text(encoding='utf-8')}</style>"
    )


# ==========================================
# CONFIGURATION
# ==========================================

MODELS = ["DistilBERT", "Bi-LSTM"]

COLORS = {
    "Normal": "#15803D",
    "Depression": "#6366F1",
    "Anxiety": "#B45309"
}

EXAMPLES = {

    "Normal":
        "I enjoyed spending time with my friends today.",

    "Depression":
        "I feel empty and hopeless every day.",

    "Anxiety":
        "I keep worrying that something bad will happen."
}

if "mindlens_support_chat" not in st.session_state:
    st.session_state.mindlens_support_chat = []


def clear_chat():
    st.session_state.mindlens_support_chat = []


# ==========================================
# MESSAGE ANALYSIS
# ==========================================

def analyze_message(text, model):

    result = {
        "text": text,
        "model": model
    }

    if needs_safety_response(text):

        result["safety"] = True
        result["response"] = SAFETY_RESPONSE

        return result

    try:

        if not P.clean_text(text):

            result["error"] = (
                "Please enter a valid English sentence."
            )

            return result

        probabilities, is_dummy = P.analyze(
            text,
            model
        )

        if is_dummy:

            result["error"] = (
                "The trained model is unavailable."
            )

            return result

        probabilities = np.asarray(
            probabilities,
            dtype=float
        ).reshape(-1)

        if (
            len(probabilities) != len(P.CLASSES)
            or not np.all(np.isfinite(probabilities))
            or np.any(probabilities < 0)
            or np.any(probabilities > 1)
            or not np.isclose(
                probabilities.sum(),
                1.0,
                atol=0.001
            )
        ):
            raise ValueError(
                "Invalid model probabilities."
            )

        response, uncertain = get_response(
            probabilities,
            P.CLASSES
        )

        result["probs"] = probabilities.tolist()
        result["response"] = response
        result["uncertain"] = uncertain

    except Exception:

        logging.exception(
            "MindLens prediction failed"
        )

        result["error"] = (
            "Analysis failed. Please check "
            "the model files and terminal logs."
        )

    return result


# ==========================================
# SHOW ANALYSIS
# ==========================================

def render_analysis(result):

    probabilities = result["probs"]

    index = int(np.argmax(probabilities))

    label = P.CLASSES[index]

    score = probabilities[index] * 100

    color = COLORS.get(label, "#0F766E")

    status = (
        "Uncertain prediction"
        if result.get("uncertain")
        else "Predicted class"
    )

    st.html(f"""
    <div class="analysis-card">

        <div>

            <div class="small-label">
                {status}
            </div>

            <div
                class="prediction"
                style="color:{color};">
                {escape(label)}
            </div>

        </div>

        <div class="score-section">

            <div class="small-label">
                Model score
            </div>

            <div class="confidence">
                {score:.2f}%
            </div>

        </div>

    </div>
    """)

    if result.get("uncertain"):

        st.caption(
            "The model is uncertain. "
            "More context may help."
        )

    with st.expander("View class probabilities"):

        for name, probability in zip(
            P.CLASSES,
            probabilities
        ):

            percentage = probability * 100

            bar_color = COLORS.get(
                name,
                "#0F766E"
            )

            st.html(f"""
            <div class="score-item">

                <div class="score-label">

                    <span>{escape(name)}</span>

                    <span>{percentage:.2f}%</span>

                </div>

                <div class="progress-track">

                    <div
                        class="progress-fill"
                        style="
                            width:{percentage:.4f}%;
                            background:{bar_color};
                        ">
                    </div>

                </div>

            </div>
            """)

        st.caption(
            f"Model: {result['model']} · "
            "Scores are not clinical probabilities."
        )


# ==========================================
# CHAT REPLY
# ==========================================

def render_reply(result):

    with st.chat_message(
        "assistant",
        avatar="🧠"
    ):

        if "error" in result:

            st.error(result["error"])
            return

        st.write(result["response"])

        if result.get("safety"):

            st.caption(
                "Safety guidance is shown instead "
                "of a classification result."
            )

            return

        render_analysis(result)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.html("""
    <div class="sidebar-brand">

        <div class="brand-icon">🧠</div>

        <div>
            <h2>MindLens</h2>
            <p>Text Analysis &amp; Support</p>
        </div>

    </div>
    """)

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Support Chat",
            "Dashboard",
            "Model Evaluation"
        ]
    )

    selected_model = None

    if page == "Support Chat":

        st.divider()

        selected_model = st.selectbox(
            "Chat model",
            MODELS
        )

        st.button(
            "＋ New Chat",
            on_click=clear_chat,
            width="stretch",
            type="primary"
        )

    st.divider()

    st.markdown("**About MindLens**")

    st.caption(
        "An educational machine learning project "
        "using Bi-LSTM and DistilBERT."
    )

    st.caption(
        "Responses use predefined templates. "
        "This is not a medical diagnosis "
        "or emergency support service."
    )


# ==========================================
# DASHBOARD PAGE
# ==========================================

if page == "Dashboard":

    render_dashboard()


# ==========================================
# MODEL EVALUATION PAGE
# ==========================================

elif page == "Model Evaluation":

    render_evaluation()


# ==========================================
# SUPPORT CHAT PAGE
# ==========================================

else:

    st.html(f"""
    <div class="chat-header">

        <div>
            <h1>Support Chat</h1>
            <p>Share what's on your mind in English.</p>
        </div>

        <div class="model-badge">
            {escape(selected_model)}
        </div>

    </div>
    """)

    st.caption(
        "Each message is analyzed independently. "
        "Responses use templates, not generative AI."
    )

    example_prompt = None

    # Welcome screen
    if not st.session_state.mindlens_support_chat:

        st.html("""
        <div class="welcome-card">

            <div class="welcome-icon">🧠</div>

            <h2>How are you feeling today?</h2>

            <p>
                Share a thought or feeling, or try one
                of the examples below.
            </p>

        </div>
        """)

        columns = st.columns(3)

        for column, (label, example) in zip(
            columns,
            EXAMPLES.items()
        ):

            with column:

                if st.button(
                    label,
                    key=f"example_{label}",
                    width="stretch"
                ):

                    example_prompt = example

    # Render chat history
    for result in st.session_state.mindlens_support_chat:

        with st.chat_message("user"):

            st.text(result["text"])

        render_reply(result)

    # Root-level chat input
    user_prompt = st.chat_input(
        "Share what's on your mind...",
        max_chars=3000
    )

    prompt = user_prompt or example_prompt

    if prompt and prompt.strip():

        prompt = prompt.strip()

        with st.chat_message("user"):

            st.text(prompt)

        with st.spinner(
            "Analyzing your message..."
        ):

            result = analyze_message(
                prompt,
                selected_model
            )

        render_reply(result)

        st.session_state.mindlens_support_chat.append(
            result
        )
