
import logging

from pathlib import Path

import pandas as pd
import streamlit as st

import predictors as P


# ==========================================
# V2 RESEARCH DATA
# ==========================================

DATASET_COUNTS = {
    "Normal": 15933,
    "Depression": 15254,
    "Anxiety": 16731
}

CLASS_COLORS = {
    "Normal": "#15803D",
    "Depression": "#6366F1",
    "Anxiety": "#D97706"
}

METRIC_NAMES = {
    "accuracy": "Accuracy",
    "precision_macro": "Precision",
    "recall_macro": "Recall",
    "f1_macro": "F1 Macro",
    "f1_weighted": "F1 Weighted"
}

MODELS = [
    "DistilBERT",
    "Bi-LSTM"
]


# ==========================================
# LOAD METRICS
# ==========================================

def load_metrics():

    try:

        return P.load_metrics() or {}

    except Exception:

        logging.exception(
            "Could not load evaluation metrics"
        )

        return {}


def get_metric(metrics, model, key):

    value = (
        metrics.get(model, {}) or {}
    ).get(key)

    if value is None:
        return None

    return float(value) * 100


def format_metric(metrics, model, key):

    value = get_metric(
        metrics,
        model,
        key
    )

    return (
        f"{value:.2f}%"
        if value is not None
        else "N/A"
    )


def comparison_data(metrics):

    rows = []

    for key, label in METRIC_NAMES.items():

        distilbert = get_metric(
            metrics,
            "DistilBERT",
            key
        )

        bilstm = get_metric(
            metrics,
            "Bi-LSTM",
            key
        )

        if (
            distilbert is not None
            and bilstm is not None
        ):

            rows.append({
                "Metric": label,
                "DistilBERT": round(distilbert, 2),
                "Bi-LSTM": round(bilstm, 2)
            })

    return pd.DataFrame(rows)


# ==========================================
# DASHBOARD PAGE
# ==========================================

def render_dashboard():

    metrics = load_metrics()

    st.title("Research Dashboard")

    st.caption(
        "Dataset characteristics, model performance, "
        "and experimental results from MindLens V2."
    )

    total = sum(DATASET_COUNTS.values())

    # Best model based on test accuracy
    scores = {}

    for model in MODELS:

        score = get_metric(
            metrics,
            model,
            "accuracy"
        )

        if score is not None:

            scores[model] = score

    best_model = (
        max(scores, key=scores.get)
        if scores
        else None
    )

    best_score = (
        f"{scores[best_model]:.2f}%"
        if best_model
        else "N/A"
    )


    # ======================================
    # KPI CARDS
    # ======================================

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        st.metric(
            "Cleaned Dataset",
            f"{total:,}"
        )

        st.caption("Three target classes")

    with c2:

        st.metric(
            "Removed Samples",
            "1,671"
        )

        st.caption("After dataset cleaning")

    with c3:

        st.metric(
            "Test Samples",
            "4,792"
        )

        st.caption("Holdout test dataset")

    with c4:

        st.metric(
            "Best Accuracy",
            best_score
        )

        st.caption(
            best_model or "Not available"
        )


    # ======================================
    # MODEL AND DATASET COMPARISON
    # ======================================

    left, right = st.columns([3, 2])

    with left:

        with st.container(border=True):

            st.subheader("Model Performance")

            comparison = comparison_data(metrics)

            if not comparison.empty:

                st.bar_chart(

                    comparison,

                    x="Metric",

                    y=["DistilBERT", "Bi-LSTM"],

                    color=[
                        "#0F766E",
                        "#6366F1"
                    ],

                    stack=False,

                    sort=False,

                    y_label="Score (%)",

                    height=280
                )

            else:

                st.info(
                    "Evaluation metrics unavailable."
                )

            st.caption(
                "Test-set classification metrics."
            )

    with right:

        with st.container(border=True):

            st.subheader("Class Distribution")

            st.caption(
                "Cleaned dataset: 47,918 samples"
            )

            for label, count in DATASET_COUNTS.items():

                percentage = count / total * 100

                color = CLASS_COLORS[label]

                st.html(f"""
                <div class="dashboard-class">

                    <div class="score-label">

                        <strong>{label}</strong>

                        <span>
                            {count:,} · {percentage:.2f}%
                        </span>

                    </div>

                    <div class="progress-track">

                        <div
                            class="progress-fill"
                            style="
                                width:{percentage:.4f}%;
                                background:{color};
                            ">
                        </div>

                    </div>

                </div>
                """)

            st.caption(
                "The three classes are relatively balanced."
            )


    # ======================================
    # DATASET SPLIT
    # ======================================

    with st.container(border=True):

        st.subheader("Dataset Split")

        st.html("""
        <div class="dataset-split">
            <div class="split-train">80%</div>
            <div class="split-validation">10%</div>
            <div class="split-test">10%</div>
        </div>
        """)

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric("Training", "38,334")

        with c2:
            st.metric("Validation", "4,792")

        with c3:
            st.metric("Testing", "4,792")

        st.caption(
            "Stratified splitting · Random seed 42"
        )


    # ======================================
    # MANUAL TEST COMPARISON
    # ======================================

    with st.container(border=True):

        st.subheader("Manual Prediction Test")

        st.caption(
            "Recorded results on nine selected sentences."
        )

        before_after = pd.DataFrame({

            "Model": [
                "Bi-LSTM",
                "DistilBERT"
            ],

            "Before": [
                66.67,
                55.56
            ],

            "After": [
                88.89,
                66.67
            ]
        })

        st.bar_chart(

            before_after,

            x="Model",

            y=["Before", "After"],

            color=[
                "#94A3B8",
                "#0F766E"
            ],

            stack=False,

            y_label="Sample accuracy (%)",

            height=220
        )

        c1, c2 = st.columns(2)

        with c1:

            st.metric(
                "Bi-LSTM Improvement",
                "88.89%",
                "+22.22 pp"
            )

        with c2:

            st.metric(
                "DistilBERT Improvement",
                "66.67%",
                "+11.11 pp"
            )

        st.caption(
            "Manual sample results are not equivalent "
            "to test-set accuracy."
        )


    # ======================================
    # RESEARCH FINDINGS
    # ======================================

    st.subheader("Research Findings")

    st.html("""
    <div class="insight-card">

        <strong>Dataset Quality</strong>

        <p>
            The original three-class subset contained
            49,589 samples. After removing empty text,
            duplicate text and conflicting labels,
            47,918 samples remained.
        </p>

        <strong>Language Bias</strong>

        <p>
            All 130 samples containing the phrase
            "cannot sleep" in the original three-class
            subset were labeled Depression.
        </p>

        <strong>Model Limitations</strong>

        <p>
            High test-set accuracy does not guarantee
            correct classification of every new sentence,
            particularly short or ambiguous messages.
        </p>

    </div>
    """)

    st.caption(
        "Dataset counts and manual results are recorded "
        "from the V2 experiments. They are not real-time "
        "user statistics."
    )


# ==========================================
# MODEL EVALUATION PAGE
# ==========================================

def render_evaluation():

    metrics = load_metrics()

    st.title("Model Evaluation")

    st.caption(
        "Detailed classification performance."
    )

    c1, c2 = st.columns(2)

    with c1:

        st.metric(
            "DistilBERT Accuracy",
            format_metric(
                metrics,
                "DistilBERT",
                "accuracy"
            )
        )

    with c2:

        st.metric(
            "Bi-LSTM Accuracy",
            format_metric(
                metrics,
                "Bi-LSTM",
                "accuracy"
            )
        )


    # ======================================
    # METRICS TABLE
    # ======================================

    st.subheader("Evaluation Metrics")

    rows = []

    for key, label in METRIC_NAMES.items():

        rows.append({

            "Metric": label,

            "DistilBERT": format_metric(
                metrics,
                "DistilBERT",
                key
            ),

            "Bi-LSTM": format_metric(
                metrics,
                "Bi-LSTM",
                key
            )
        })

    st.table(rows)

    st.divider()


    # ======================================
    # CONFUSION MATRIX
    # ======================================

    st.subheader("Confusion Matrix")

    selected = st.radio(
        "Select model",
        MODELS,
        horizontal=True
    )

    cm_path = (

        P.CM_DISTILBERT

        if selected == "DistilBERT"

        else P.CM_BILSTM
    )

    if cm_path and Path(cm_path).is_file():

        st.image(
            str(cm_path),
            caption=f"{selected} Confusion Matrix",
            width="stretch"
        )

    else:

        st.info(
            "Confusion matrix unavailable."
        )


    # ======================================
    # TRAINING HISTORY
    # ======================================

    st.subheader("Training History")

    models_dir = (
        Path(__file__).parent / "models"
    )

    history_path = models_dir / (

        "distilbert_training_history.png"

        if selected == "DistilBERT"

        else "bilstm_training_history.png"
    )

    if history_path.is_file():

        st.image(
            str(history_path),
            caption=f"{selected} Training History",
            width="stretch"
        )

    else:

        st.caption(
            "Training history image unavailable."
        )

    st.divider()


    # ======================================
    # MODEL ARCHITECTURE
    # ======================================

    st.subheader("Model Architecture")

    with st.expander("Bi-LSTM"):

        st.write(
            "A bidirectional recurrent neural network "
            "that processes text in forward and backward directions."
        )

        st.table([
            {"Parameter": "Sequence length", "Value": "100"},
            {"Parameter": "Vocabulary", "Value": "20,000"},
            {"Parameter": "Embedding dimension", "Value": "64"},
            {"Parameter": "LSTM units per direction", "Value": "64"},
            {"Parameter": "Optimizer", "Value": "Adam"},
            {"Parameter": "Total parameters", "Value": "1,354,499"}
        ])

    with st.expander("DistilBERT"):

        st.write(
            "A lightweight Transformer-based model "
            "that uses attention to represent text context."
        )

        st.table([
            {"Parameter": "Transformer layers", "Value": "6"},
            {"Parameter": "Attention heads", "Value": "12"},
            {"Parameter": "Hidden dimension", "Value": "768"},
            {"Parameter": "Sequence length", "Value": "128"},
            {"Parameter": "Optimizer", "Value": "AdamW"},
            {"Parameter": "Total parameters", "Value": "66,955,779"}
        ])
