
import logging
from pathlib import Path

import numpy as np
import streamlit as st
import predictors as P


# PAGE CONFIG
st.set_page_config(
    page_title="MindLens",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="collapsed"
)


# LOAD CSS
css_path = Path(__file__).parent / "style.css"

if css_path.exists():
    st.markdown(
        f"<style>{css_path.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True
    )


# CONSTANTS
MODELS = ["DistilBERT", "Bi-LSTM"]

COLORS = {
    "Normal": "#16A34A",
    "Depression": "#6366F1",
    "Anxiety": "#D97706"
}

EXAMPLES = {
    "Normal": "I enjoyed spending time with my friends today.",
    "Depression": "I feel empty and hopeless every day.",
    "Anxiety": "I keep worrying that something bad will happen."
}


# SESSION STATE
if "mindlens_chat" not in st.session_state:
    st.session_state.mindlens_chat = []


def clear_chat():
    st.session_state.mindlens_chat = []


# PREDICTION
def analyze_message(text, model):
    result = {
        "text": text,
        "model": model
    }

    try:
        if not P.clean_text(text):
            result["error"] = "Please enter a valid English sentence."
            return result

        probs, is_dummy = P.analyze(text, model)

        if is_dummy:
            result["error"] = (
                "The trained model is unavailable. "
                "Please check your model files."
            )
            return result

        probs = np.asarray(probs, dtype=float).reshape(-1)

        if (
            len(probs) != len(P.CLASSES)
            or not np.all(np.isfinite(probs))
            or np.any(probs < 0)
            or np.any(probs > 1)
        ):
            raise ValueError("Invalid model probabilities.")

        result["probs"] = probs.tolist()

    except Exception:
        logging.exception("MindLens prediction failed")

        result["error"] = (
            "Analysis could not be completed. "
            "Please check the model files and terminal logs."
        )

    return result


# DISPLAY ANALYSIS RESULT
def render_result(result):
    if "error" in result:
        st.error(result["error"])
        return

    probs = result["probs"]
    index = int(np.argmax(probs))
    predicted_class = P.CLASSES[index]
    score = probs[index] * 100
    color = COLORS.get(predicted_class, "#0F766E")

    explanations = {
        "Normal": (
            "The text contains patterns associated with "
            "the model's Normal class."
        ),
        "Depression": (
            "The text contains patterns associated with "
            "the model's Depression class."
        ),
        "Anxiety": (
            "The text contains patterns associated with "
            "the model's Anxiety class."
        )
    }

    bars = ""

    for label, probability in zip(P.CLASSES, probs):
        percentage = probability * 100
        bar_color = COLORS.get(label, "#0F766E")

        bars += f"""
<div class="score-item">
    <div class="score-label">
        <span>{label}</span>
        <span>{percentage:.2f}%</span>
    </div>
    <div class="progress-track">
        <div class="progress-fill"
             style="width:{percentage:.4f}%;
                    background:{bar_color};">
        </div>
    </div>
</div>
"""

    html = f"""
<div class="result-card">
    <div class="result-label">ANALYSIS RESULT</div>

    <div class="result-heading">
        <span class="prediction" style="color:{color};">
            {predicted_class}
        </span>

        <span class="confidence" style="color:{color};">
            {score:.2f}%
        </span>
    </div>

    <p class="result-description">
        {explanations.get(predicted_class, "")}
    </p>

    <div class="result-divider"></div>

    <div class="distribution-title">
        Prediction probabilities
    </div>

    {bars}

    <div class="model-info">
        Analyzed using {result["model"]}
    </div>
</div>
"""

    st.markdown(html, unsafe_allow_html=True)


# HEADER
st.markdown(
    """
<div class="brand-header">
    <div class="brand-icon">🧠</div>
    <div>
        <h1>MindLens</h1>
        <p>Mental Health Text Analysis</p>
    </div>
</div>
""",
    unsafe_allow_html=True
)


# NAVIGATION
chat_tab, evaluation_tab = st.tabs(
    ["Chat Analysis", "Model Evaluation"]
)


# CHAT ANALYSIS
with chat_tab:

    settings_col, clear_col = st.columns(
        [3, 1],
        vertical_alignment="bottom"
    )

    with settings_col:
        model = st.selectbox(
            "Select model",
            MODELS,
            format_func=lambda name: (
                f"{name} — Recommended"
                if name == "DistilBERT"
                else f"{name} — Baseline"
            )
        )

    with clear_col:
        st.button(
            "New Chat",
            on_click=clear_chat,
            width="stretch"
        )

    # Example messages
    st.caption("Try an example")

    example_prompt = None
    example_cols = st.columns(3)

    for col, (label, example) in zip(
        example_cols, EXAMPLES.items()
    ):
        with col:
            if st.button(
                label,
                key=f"example_{label}",
                width="stretch"
            ):
                example_prompt = example

    # Chat history container
    messages = st.container(height=480, border=True)

    with messages:

        with st.chat_message("assistant", avatar="🧠"):
            st.markdown(
                "**Hello! Welcome to MindLens.**"
            )

            st.write(
                "Send me an English sentence, and I will "
                "analyze its emotional patterns using "
                "a machine learning model."
            )

        for result in st.session_state.mindlens_chat:

            with st.chat_message("user"):
                st.text(result["text"])

            with st.chat_message("assistant", avatar="🧠"):
                render_result(result)

    # User message box
    user_prompt = st.chat_input(
        "Write your message in English...",
        max_chars=3000
    )

    prompt = user_prompt or example_prompt

    if prompt and prompt.strip():

        prompt = prompt.strip()

        with messages:

            with st.chat_message("user"):
                st.text(prompt)

            with st.chat_message("assistant", avatar="🧠"):

                with st.spinner("Analyzing your message..."):
                    result = analyze_message(prompt, model)

                render_result(result)

        st.session_state.mindlens_chat.append(result)

    st.markdown(
        """
<div class="disclaimer">
    MindLens is an educational machine learning project.
    Each message is analyzed independently.
    Predictions are not a medical or psychological diagnosis.
</div>
""",
        unsafe_allow_html=True
    )


# MODEL EVALUATION
with evaluation_tab:

    st.subheader("Model Performance")

    st.caption(
        "Evaluation of DistilBERT and Bi-LSTM "
        "on the test dataset."
    )

    metric_names = {
        "accuracy": "Accuracy",
        "precision_macro": "Precision (Macro)",
        "recall_macro": "Recall (Macro)",
        "f1_macro": "F1-Score (Macro)",
        "f1_weighted": "F1-Score (Weighted)"
    }

    try:
        metrics = P.load_metrics() or {}
    except Exception:
        logging.exception("Could not load evaluation metrics")
        metrics = {}

    def format_metric(model_name, metric_name):
        model_metrics = metrics.get(model_name) or {}
        value = model_metrics.get(metric_name)

        if value is None:
            return "N/A"

        try:
            return f"{float(value) * 100:.2f}%"
        except (ValueError, TypeError):
            return "N/A"

    if metrics:

        left, right = st.columns(2)

        with left:
            st.metric(
                "DistilBERT Accuracy",
                format_metric("DistilBERT", "accuracy")
            )

        with right:
            st.metric(
                "Bi-LSTM Accuracy",
                format_metric("Bi-LSTM", "accuracy")
            )

        comparison = []

        for key, label in metric_names.items():
            comparison.append({
                "Metric": label,
                "DistilBERT": format_metric("DistilBERT", key),
                "Bi-LSTM": format_metric("Bi-LSTM", key)
            })

        st.markdown("#### Performance Comparison")
        st.table(comparison)

    else:
        st.info("Evaluation metrics are not available.")

    st.divider()

    # Confusion matrices
    st.subheader("Confusion Matrix")

    cm_model = st.radio(
        "Select model",
        MODELS,
        horizontal=True,
        key="confusion_matrix_model"
    )

    cm_path = (
        P.CM_DISTILBERT
        if cm_model == "DistilBERT"
        else P.CM_BILSTM
    )

    if cm_path and Path(cm_path).is_file():
        st.image(
            str(cm_path),
            caption=f"{cm_model} Confusion Matrix",
            width="stretch"
        )
    else:
        st.info("Confusion matrix image is not available.")

    st.divider()

    st.subheader("About the Models")

    with st.expander("DistilBERT"):
        st.write(
            "DistilBERT is a lightweight Transformer-based "
            "model that analyzes contextual relationships "
            "between words to classify text."
        )

    with st.expander("Bi-LSTM"):
        st.write(
            "Bidirectional LSTM processes text sequences "
            "in forward and backward directions to capture "
            "contextual information."
        )


# FOOTER
st.markdown(
    """
<div class="footer">
    MindLens · Machine Learning Project
</div>
""",
    unsafe_allow_html=True
)
