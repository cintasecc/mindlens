"""
app.py — MindLens (tampilan & alur). Logika ada di predictors.py, gaya di style.css.
Jalankan: streamlit run app.py
"""
import os
import numpy as np
import streamlit as st

import predictors as P

st.set_page_config(page_title="MindLens", layout="centered")

# ---------------------------------------------------------------------------
# Konten (teks UI)
# ---------------------------------------------------------------------------
EXAMPLES = {
    "Normal": "I had a productive day at work and met some friends for dinner.",
    "Depression": "I feel so empty and tired all the time, nothing seems to matter anymore.",
    "Anxiety": "My heart keeps racing and I can't stop worrying about everything.",
}
GUIDANCE = {
    "Normal": "The text shows no strong signs of distress. Keep looking after your wellbeing.",
    "Depression": "The text shows patterns often linked to depression. Consider talking to "
                  "someone you trust or a mental health professional.",
    "Anxiety": "The text shows patterns often linked to anxiety. Consider talking to "
               "someone you trust or a mental health professional.",
}
DISCLAIMER = ("This is a machine learning demo for academic use only. It is not a medical or "
              "psychological diagnosis. If you or someone you know is struggling, please reach "
              "out to a qualified professional.")
METRIC_LABELS = {
    "accuracy": "Accuracy", "precision_macro": "Precision (macro)",
    "recall_macro": "Recall (macro)", "f1_macro": "F1-score (macro)",
    "f1_weighted": "F1-score (weighted)",
}


# ---------------------------------------------------------------------------
# Helper tampilan
# ---------------------------------------------------------------------------
def load_css():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "style.css")
    with open(path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def render_bars(probs, pred):
    rows = ""
    for cls, p in zip(P.CLASSES, probs):
        pct = float(p) * 100
        active = " active" if cls == pred else ""
        rows += (f'<div class="bar-row{active}"><div class="bar-label">{cls}</div>'
                 f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%"></div></div>'
                 f'<div class="bar-pct">{pct:.1f}%</div></div>')
    return rows


def result_card(pred, probs):
    return (f'<div class="card"><div class="plabel">Prediction</div>'
            f'<div class="pclass">{pred}</div>'
            f'<div class="bars">{render_bars(probs, pred)}</div>'
            f'<div class="guidance">{GUIDANCE[pred]}</div>'
            f'<div class="disclaimer">{DISCLAIMER}</div></div>')


def metrics_table(metrics):
    rows = ""
    for key, name in METRIC_LABELS.items():
        b = metrics["Bi-LSTM"][key]
        d = metrics["DistilBERT"][key]
        rows += (f'<tr><td class="mname">{name}</td>'
                 f'<td>{b:.4f}</td><td class="win">{d:.4f}</td></tr>')
    return (f'<table class="mtable"><thead><tr><th>Metric</th><th>Bi-LSTM</th>'
            f'<th class="winhead">DistilBERT</th></tr></thead><tbody>{rows}</tbody></table>')


# ---------------------------------------------------------------------------
# Halaman
# ---------------------------------------------------------------------------
load_css()
st.markdown('<div class="head"><h1>Mind<span class="accent">Lens</span></h1>'
            '<p>Mental health text classification — Normal, Depression, Anxiety</p>'
            '<div class="rule"></div></div>', unsafe_allow_html=True)

tab_analyze, tab_eval = st.tabs(["Analyze", "Model Evaluation"])

with tab_analyze:
    st.markdown('<div class="hint">Try an example:</div>', unsafe_allow_html=True)
    ex_cols = st.columns(3)
    for col, (name, txt) in zip(ex_cols, EXAMPLES.items()):
        if col.button(name, use_container_width=True, key=f"ex_{name}"):
            st.session_state["mind_text"] = txt

    text = st.text_area("Enter English text", key="mind_text", height=150,
                        placeholder="Type or paste a sentence or paragraph.")
    choice = st.radio("Model", ["DistilBERT (Recommended)", "Bi-LSTM (Baseline)"], horizontal=True)
    model_key = "DistilBERT" if choice.startswith("DistilBERT") else "Bi-LSTM"

    if st.button("Analyze Text", type="primary"):
        if not text or not text.strip():
            st.warning("Please enter some text.")
        else:
            with st.spinner("Analyzing..."):
                probs, is_dummy = P.analyze(text.strip(), model_key)
            pred = P.CLASSES[int(np.argmax(probs))]
            if is_dummy:
                st.info("Demo mode: model files not found in models/. Showing placeholder output.")
            st.markdown(result_card(pred, probs), unsafe_allow_html=True)

    st.markdown('<div class="support">MindLens is a learning project, not a diagnosis. '
                'If something feels heavy, talking to someone you trust — a friend, family, '
                'or a professional — can help.</div>', unsafe_allow_html=True)

with tab_eval:
    metrics = P.load_metrics()
    st.markdown('<div class="section">Metric comparison</div>', unsafe_allow_html=True)
    if metrics is None:
        st.info("metrics.json not found in models/.")
    else:
        st.markdown(metrics_table(metrics), unsafe_allow_html=True)
        st.markdown('<div class="hint" style="margin-top:0.6rem">DistilBERT (transfer learning) '
                    'outperforms the Bi-LSTM baseline across all metrics.</div>',
                    unsafe_allow_html=True)

    st.markdown('<div class="section">Confusion matrix</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Bi-LSTM**")
        if os.path.exists(P.CM_BILSTM):
            st.image(P.CM_BILSTM, use_container_width=True)
        else:
            st.caption("cm_bilstm.png not found.")
    with c2:
        st.markdown("**DistilBERT**")
        if os.path.exists(P.CM_DISTILBERT):
            st.image(P.CM_DISTILBERT, use_container_width=True)
        else:
            st.caption("cm_distilbert.png not found.")
