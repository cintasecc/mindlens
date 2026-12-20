import os
import re
import json

os.environ.setdefault("USE_TF", "0")  # transformers pakai PyTorch, bukan TF

import numpy as np
import pandas as pd
import streamlit as st

MODELS_DIR = "models"
CLASSES = ["Normal", "Depression", "Anxiety"]
MAX_LEN = 100

DISTILBERT_DIR = os.path.join(MODELS_DIR, "distilbert")
BILSTM_MODEL = os.path.join(MODELS_DIR, "bilstm.keras")
BILSTM_TOKENIZER = os.path.join(MODELS_DIR, "bilstm_tokenizer.json")
METRICS_FILE = os.path.join(MODELS_DIR, "metrics.json")
CM_BILSTM = os.path.join(MODELS_DIR, "cm_bilstm.png")
CM_DISTILBERT = os.path.join(MODELS_DIR, "cm_distilbert.png")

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

EXAMPLE_METRICS = {
    "Bi-LSTM": {"accuracy": 0.81, "precision_macro": 0.79, "recall_macro": 0.78,
                "f1_macro": 0.78, "f1_weighted": 0.81},
    "DistilBERT": {"accuracy": 0.90, "precision_macro": 0.89, "recall_macro": 0.89,
                   "f1_macro": 0.89, "f1_weighted": 0.90},
}

CSS = """
<style>
.stApp { background: #fef9f3; }
html, body, [class*="css"] { font-family: -apple-system, 'Segoe UI', Roboto, sans-serif; color: #2d3436; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { max-width: 760px; padding-top: 2rem; }
.head { text-align: center; margin-bottom: 2rem; }
.head h1 { font-weight: 700; letter-spacing: -0.5px; margin-bottom: 0.2rem; color: #2d3436; }
.head p { color: #6b7572; margin: 0; }
.stButton > button { background: #84a181; color: #fff; border: none; border-radius: 12px;
    padding: 0.5rem 1.6rem; font-weight: 600; }
.stButton > button:hover { background: #6f8c6c; color: #fff; }
.stTextArea textarea { border-radius: 12px; border: 1px solid #e7ddd3; background: #fff; color: #2d3436; }
.stTabs [data-baseweb="tab"] { font-weight: 600; }
.card { background: #fff; border: 1px solid #efe6db; border-radius: 12px; padding: 1.5rem 1.75rem;
    margin-top: 1.25rem; }
.plabel { color: #84a181; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 1px; }
.pclass { font-size: 1.8rem; font-weight: 700; margin-bottom: 1.1rem; }
.bar-row { display: flex; align-items: center; gap: 0.75rem; margin: 0.55rem 0; }
.bar-label { width: 95px; font-size: 0.9rem; }
.bar-track { flex: 1; background: #f6e3e9; border-radius: 8px; height: 14px; overflow: hidden; }
.bar-fill { background: #84a181; height: 100%; border-radius: 8px; }
.bar-pct { width: 54px; text-align: right; font-size: 0.85rem; }
.guidance { background: #f3f7f1; border-left: 3px solid #b8cfb3; padding: 0.75rem 1rem;
    border-radius: 8px; margin-top: 1.1rem; }
.disclaimer { color: #8a8f8c; font-size: 0.78rem; margin-top: 0.9rem; line-height: 1.5; }
.section { font-weight: 700; margin: 1.2rem 0 0.6rem; }
</style>
"""


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def softmax(x):
    x = np.asarray(x, dtype="float64")
    if x.min() >= 0 and abs(x.sum() - 1.0) < 1e-3:
        return x
    e = np.exp(x - x.max())
    return e / e.sum()


def distilbert_ready():
    return os.path.isdir(DISTILBERT_DIR) and len(os.listdir(DISTILBERT_DIR)) > 0


def bilstm_ready():
    return os.path.exists(BILSTM_MODEL) and os.path.exists(BILSTM_TOKENIZER)


@st.cache_resource
def load_distilbert():
    from transformers import DistilBertForSequenceClassification, AutoTokenizer
    model = DistilBertForSequenceClassification.from_pretrained(DISTILBERT_DIR)
    model.eval()
    tok = AutoTokenizer.from_pretrained(DISTILBERT_DIR)
    return model, tok


@st.cache_resource
def load_bilstm():
    from tensorflow.keras.models import load_model
    model = load_model(BILSTM_MODEL)
    with open(BILSTM_TOKENIZER) as f:
        tk = json.load(f)
    return model, tk


def predict_distilbert(text):
    import torch
    model, tok = load_distilbert()
    enc = tok(clean_text(text), truncation=True, padding="max_length",
              max_length=128, return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits[0].numpy()
    return softmax(logits)


def predict_bilstm(text):
    from tensorflow.keras.utils import pad_sequences
    model, tk = load_bilstm()
    wi, num_words, max_len = tk["word_index"], tk.get("num_words"), tk.get("max_len", MAX_LEN)
    seq = [wi[w] for w in clean_text(text).split()
           if w in wi and (num_words is None or wi[w] < num_words)]
    pad = pad_sequences([seq], maxlen=max_len)
    return softmax(model.predict(pad, verbose=0)[0])


# dipakai kalau file model belum ada, supaya UI tetap jalan (bukan hasil asli)
def predict_dummy(text):
    t = clean_text(text)
    dep = sum(w in t for w in ["sad", "hopeless", "tired", "empty", "worthless", "alone", "cry"])
    anx = sum(w in t for w in ["worry", "nervous", "panic", "anxious", "scared", "afraid", "restless"])
    score = np.array([1.0, dep, anx]) + 0.1
    return score / score.sum()


def analyze(text, model_key):
    if model_key == "DistilBERT" and distilbert_ready():
        return predict_distilbert(text), False
    if model_key == "Bi-LSTM" and bilstm_ready():
        return predict_bilstm(text), False
    return predict_dummy(text), True


def render_bars(probs):
    rows = ""
    for cls, p in zip(CLASSES, probs):
        pct = float(p) * 100
        rows += (f'<div class="bar-row"><div class="bar-label">{cls}</div>'
                 f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%"></div></div>'
                 f'<div class="bar-pct">{pct:.1f}%</div></div>')
    return rows


def result_card(pred, probs):
    return (f'<div class="card"><div class="plabel">Prediction</div>'
            f'<div class="pclass">{pred}</div>{render_bars(probs)}'
            f'<div class="guidance">{GUIDANCE[pred]}</div>'
            f'<div class="disclaimer">{DISCLAIMER}</div></div>')


st.set_page_config(page_title="MindLens", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown('<div class="head"><h1>MindLens</h1>'
            '<p>Mental health text classification: Normal, Depression, Anxiety</p></div>',
            unsafe_allow_html=True)

tab_analyze, tab_eval = st.tabs(["Analyze", "Model Evaluation"])

with tab_analyze:
    text = st.text_area("Enter English text", height=170,
                        placeholder="Type or paste a sentence or paragraph.")
    choice = st.radio("Model", ["DistilBERT (Recommended)", "Bi-LSTM (Baseline)"], horizontal=True)
    model_key = "DistilBERT" if choice.startswith("DistilBERT") else "Bi-LSTM"

    if st.button("Analyze Text"):
        if not text.strip():
            st.warning("Please enter some text.")
        else:
            probs, is_dummy = analyze(text, model_key)
            pred = CLASSES[int(np.argmax(probs))]
            if is_dummy:
                st.info("Demo mode: model files not found in models/. Showing placeholder output.")
            st.markdown(result_card(pred, probs), unsafe_allow_html=True)

with tab_eval:
    st.markdown('<div class="section">Metric comparison</div>', unsafe_allow_html=True)
    if os.path.exists(METRICS_FILE):
        with open(METRICS_FILE) as f:
            metrics = json.load(f)
    else:
        st.info("metrics.json not found in models/. Showing example values.")
        metrics = EXAMPLE_METRICS
    st.table(pd.DataFrame(metrics).T.round(4))

    st.markdown('<div class="section">Confusion matrix</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Bi-LSTM**")
        if os.path.exists(CM_BILSTM):
            st.image(CM_BILSTM, use_container_width=True)
        else:
            st.caption("cm_bilstm.png not found.")
    with c2:
        st.markdown("**DistilBERT**")
        if os.path.exists(CM_DISTILBERT):
            st.image(CM_DISTILBERT, use_container_width=True)
        else:
            st.caption("cm_distilbert.png not found.")
