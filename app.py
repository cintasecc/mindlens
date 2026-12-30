import logging
from pathlib import Path

import numpy as np
import streamlit as st
import predictors as P

st.set_page_config(
    page_title="MindLens | Mental Health Text Classification",
    layout="centered",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent

EXAMPLES = {
    "Normal": "I had a productive day at work and met some friends for dinner.",
    "Depression": "I feel so empty and tired all the time, nothing seems to matter anymore.",
    "Anxiety": "My heart keeps racing and I can't stop worrying about everything.",
}

MODEL_OPTIONS = {
    "DistilBERT": "DistilBERT (Recommended)",
    "Bi-LSTM": "Bi-LSTM (Baseline)",
}

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision_macro": "Precision (macro)",
    "recall_macro": "Recall (macro)",
    "f1_macro": "F1-score (macro)",
    "f1_weighted": "F1-score (weighted)",
}

CLASS_STYLES = {
    "Normal": "normal",
    "Depression": "depression",
    "Anxiety": "anxiety",
}

DISCLAIMER = (
    "MindLens is an academic machine learning project. Predictions describe "
    "patterns in text, not a person's mental health. They are not a medical "
    "or psychological diagnosis. If you are struggling, consider reaching out "
    "to someone you trust or a qualified professional."
)


# ==================== UI HELPERS ====================

def load_css():
    css = (BASE_DIR / "style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def clear_result():
    st.session_state.pop("mind_result", None)


def set_example(value):
    st.session_state["mind_text"] = value
    clear_result()


def render_result(probs, pred, model, is_dummy):
    style = CLASS_STYLES[pred]
    top_score = float(max(probs)) * 100

    label = "Illustrative class" if is_dummy else "Predicted class"
    score_label = "Example score" if is_dummy else "Model score"

    rows = []

    for cls, score in zip(P.CLASSES, probs):
        pct = float(score) * 100
        active = " ml-bar-active" if cls == pred else ""

        rows.append(
            f'<div class="ml-bar-row{active}">'
            f'<div class="ml-bar-label">'
            f'<span>{cls}</span>'
            f'<span>{pct:.1f}%</span>'
            f'</div>'
            f'<div class="ml-bar-track">'
            f'<div class="ml-bar-fill ml-{CLASS_STYLES[cls]}" '
            f'style="width:{pct:.6f}%"></div>'
            f'</div>'
            f'</div>'
        )

    st.markdown(
        f'<div class="ml-result ml-tone-{style}">'
        f'<div class="ml-result-label">{label}</div>'
        f'<div class="ml-prediction">{pred}</div>'
        f'<div class="ml-score">{score_label}: {top_score:.1f}%</div>'
        f'</div>'
        f'<div class="ml-result-meta">Selected model: {model}</div>'
        f'<div class="ml-bars-title">Class scores</div>'
        + "".join(rows),
        unsafe_allow_html=True,
    )

    if is_dummy:
        st.caption(
            "These are simulated scores, not output from a trained model."
        )
    else:
        st.caption(
            "Scores are model estimates, not clinical certainty. "
            "The class with the highest score is selected."
        )


def load_evaluation():
    raw = P.load_metrics()

    if raw is None:
        return None

    metrics = {}

    for model in ("Bi-LSTM", "DistilBERT"):
        metrics[model] = {}

        for key in METRIC_LABELS:
            value = float(raw[model][key])

            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid metric: {model} / {key}")

            metrics[model][key] = value

    return metrics


def render_metrics(metrics):
    baseline = metrics["Bi-LSTM"]
    transformer = metrics["DistilBERT"]

    c1, c2 = st.columns(2)

    for col, name, values, css_class in (
        (c1, "Bi-LSTM", baseline, "baseline"),
        (c2, "DistilBERT", transformer, "transformer"),
    ):
        with col:
            st.markdown(
                f'<div class="ml-model-card ml-model-{css_class}">'
                f'<div class="ml-model-name">{name}</div>'
                f'<div class="ml-metric-value">'
                f'{values["accuracy"]:.2%}</div>'
                f'<div class="ml-muted">Reported test accuracy</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    rows = []

    for key, label in METRIC_LABELS.items():
        b = baseline[key]
        d = transformer[key]

        b_class = ' class="ml-best"' if b > d else ""
        d_class = ' class="ml-best"' if d > b else ""

        rows.append(
            f'<tr>'
            f'<th scope="row">{label}</th>'
            f'<td{b_class}>{b:.2%}</td>'
            f'<td{d_class}>{d:.2%}</td>'
            f'</tr>'
        )

    st.markdown(
        '<div class="ml-table-wrap">'
        '<table class="ml-table">'
        '<thead>'
        '<tr>'
        '<th scope="col">Metric</th>'
        '<th scope="col">Bi-LSTM</th>'
        '<th scope="col">DistilBERT</th>'
        '</tr>'
        '</thead>'
        '<tbody>'
        + "".join(rows)
        + '</tbody></table></div>',
        unsafe_allow_html=True,
    )

    st.caption("Highlighted cells indicate the higher score for each metric.")

    delta = (transformer["accuracy"] - baseline["accuracy"]) * 100

    if delta > 0:
        insight = (
            f"DistilBERT's reported accuracy is "
            f"{delta:.2f} percentage points higher."
        )
    elif delta < 0:
        insight = (
            f"Bi-LSTM's reported accuracy is "
            f"{-delta:.2f} percentage points higher."
        )
    else:
        insight = "Both models have the same reported accuracy."

    st.markdown(f"**Accuracy comparison:** {insight}")

    st.caption(
        "Source: models/metrics.json. These are stored evaluation results, "
        "not live predictions."
    )


# ==================== HEADER ====================

load_css()

st.markdown(
    '<div class="ml-header">'
    '<div class="ml-brand">Mind<span>Lens</span></div>'
    '<p>Mental health text classification</p>'
    '</div>',
    unsafe_allow_html=True,
)

tab_analyze, tab_eval = st.tabs(
    ["Analyze", "Model Evaluation"]
)


# ==================== ANALYZE ====================

with tab_analyze:
    st.markdown("## Analyze text")

    st.caption(
        "Explore patterns in English text using Bi-LSTM or DistilBERT."
    )

    with st.container(border=True):

        st.markdown("**Try an example**")

        for col, (name, example) in zip(
            st.columns(3), EXAMPLES.items()
        ):
            col.button(
                name,
                key=f"ex_{name}",
                width="stretch",
                on_click=set_example,
                args=(example,),
            )

        text = st.text_area(
            "Enter English text",
            key="mind_text",
            height=164,
            placeholder="Type or paste a sentence or paragraph...",
            on_change=clear_result,
        )

        st.caption(
            f"{len(text)} characters • English text only"
        )

        model = st.radio(
            "Select model",
            options=list(MODEL_OPTIONS),
            format_func=MODEL_OPTIONS.get,
            key="mind_model",
            on_change=clear_result,
        )

        submitted = st.button(
            "Analyze Text",
            type="primary",
            width="stretch",
            key="analyze",
        )

        st.button(
            "Clear text",
            key="clear",
            on_click=set_example,
            args=("",),
            width="stretch",
        )

        if submitted:
            clear_result()

            if not text.strip() or not P.clean_text(text):
                st.warning(
                    "Enter a sentence or paragraph containing English letters."
                )

            else:
                try:
                    with st.spinner("Analyzing text..."):

                        probs, is_dummy = P.analyze(
                            text.strip(), model
                        )

                        probs = np.asarray(
                            probs, dtype=float
                        ).ravel()

                        if (
                            probs.size != len(P.CLASSES)
                            or not np.isfinite(probs).all()
                            or (probs < 0).any()
                            or (probs > 1).any()
                            or not np.isclose(
                                probs.sum(), 1, atol=1e-3
                            )
                        ):
                            raise ValueError(
                                "Model returned invalid class probabilities."
                            )

                    st.session_state["mind_result"] = {
                        "text": text.strip(),
                        "model": model,
                        "probs": probs.tolist(),
                        "is_dummy": bool(is_dummy),
                    }

                except Exception:
                    logging.exception("MindLens inference failed")

                    st.error(
                        "Analysis could not be completed. "
                        "Check your model files and installed dependencies, "
                        "then try again. Technical details are available "
                        "in the terminal."
                    )

    st.markdown("## Analysis result")

    with st.container(border=True):
        result = st.session_state.get("mind_result")

        if (
            result is not None
            and result["text"] == text.strip()
            and result["model"] == model
        ):

            if result["is_dummy"]:
                st.warning(
                    "Demo mode — trained model files were not found. "
                    "The scores below are illustrative only."
                )

            pred = P.CLASSES[
                int(np.argmax(result["probs"]))
            ]

            render_result(
                result["probs"],
                pred,
                result["model"],
                result["is_dummy"],
            )

        else:
            st.markdown(
                '<div class="ml-empty">'
                '<strong>No analysis yet</strong>'
                '<p>Enter text and select Analyze Text to view '
                'the classification and class scores.</p>'
                '</div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        f'<div class="ml-notice">{DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )


# ==================== MODEL EVALUATION ====================

with tab_eval:

    st.markdown("## Model evaluation")

    st.caption(
        "Compare the recorded performance of the two trained models."
    )

    try:
        metrics = load_evaluation()

    except (OSError, TypeError, ValueError, KeyError):
        logging.exception(
            "MindLens evaluation data could not be read"
        )

        st.error(
            "Evaluation data could not be read. "
            "Check models/metrics.json."
        )

    else:
        if metrics is None:
            st.info(
                "No evaluation data found. Add models/metrics.json."
            )

        else:
            st.markdown("### Metric comparison")
            render_metrics(metrics)

    st.markdown("### Confusion matrices")

    st.caption(
        "Compare correct predictions and misclassifications "
        "across the three classes."
    )

    c1, c2 = st.columns(2)

    for col, name, path in (
        (c1, "Bi-LSTM", P.CM_BILSTM),
        (c2, "DistilBERT", P.CM_DISTILBERT),
    ):
        with col:
            with st.container(border=True):

                st.markdown(f"**{name}**")

                if Path(path).is_file():
                    try:
                        st.image(
                            path,
                            width="stretch",
                        )

                    except Exception:
                        logging.exception(
                            "MindLens confusion matrix could not be displayed"
                        )

                        st.warning(
                            "Confusion matrix could not be displayed."
                        )

                else:
                    st.caption(
                        f"{Path(path).name} not found."
                    )