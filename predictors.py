"""
predictors.py — logika MindLens (tanpa UI).
Memuat model, praproses teks, dan melakukan inferensi.
"""
import os
import re
import json

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE, "models")
CLASSES = ["Normal", "Depression", "Anxiety"]
MAX_LEN = 100

DISTILBERT_DIR = os.path.join(MODELS_DIR, "distilbert")
BILSTM_MODEL = os.path.join(MODELS_DIR, "bilstm.keras")
BILSTM_TOKENIZER = os.path.join(MODELS_DIR, "bilstm_tokenizer.json")
METRICS_FILE = os.path.join(MODELS_DIR, "metrics.json")
CM_BILSTM = os.path.join(MODELS_DIR, "cm_bilstm.png")
CM_DISTILBERT = os.path.join(MODELS_DIR, "cm_distilbert.png")


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def softmax(x):
    x = np.asarray(x, dtype="float64").ravel()
    if x.min() >= 0 and abs(x.sum() - 1.0) < 1e-3:
        return x
    e = np.exp(x - x.max())
    return e / e.sum()


def distilbert_ready():
    return os.path.isdir(DISTILBERT_DIR) and len(os.listdir(DISTILBERT_DIR)) > 0


def bilstm_ready():
    return os.path.exists(BILSTM_MODEL) and os.path.exists(BILSTM_TOKENIZER)


def load_metrics():
    if os.path.exists(METRICS_FILE):
        with open(METRICS_FILE) as f:
            return json.load(f)
    return None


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


# dipakai bila file model belum ada, supaya UI tetap bisa dicoba
def predict_dummy(text):
    t = clean_text(text)
    dep = sum(w in t for w in ["sad", "hopeless", "tired", "empty", "worthless", "alone", "cry"])
    anx = sum(w in t for w in ["worry", "nervous", "panic", "anxious", "scared", "afraid", "restless"])
    score = np.array([1.0, dep, anx]) + 0.1
    return score / score.sum()


def analyze(text, model_key):
    """Kembalikan (probs, is_dummy)."""
    if model_key == "DistilBERT" and distilbert_ready():
        return predict_distilbert(text), False
    if model_key == "Bi-LSTM" and bilstm_ready():
        return predict_bilstm(text), False
    return predict_dummy(text), True
