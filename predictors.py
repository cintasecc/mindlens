
import re
import json
import numpy as np
import streamlit as st

from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODELS_DIR = BASE_DIR / "models"

CLASSES = [
    "Normal",
    "Depression",
    "Anxiety"
]

MAX_LEN = 100
MAX_LENGTH = 128


# ==========================================
# MODEL PATHS
# ==========================================

BILSTM_MODEL = MODELS_DIR / "bilstm.keras"

BILSTM_TOKENIZER = (
    MODELS_DIR / "bilstm_tokenizer.json"
)

DISTILBERT_DIR = MODELS_DIR / "distilbert"

METRICS_PATH = MODELS_DIR / "metrics.json"

CM_BILSTM = MODELS_DIR / "cm_bilstm.png"

CM_DISTILBERT = MODELS_DIR / "cm_distilbert.png"


# ==========================================
# BILSTM PREPROCESSING
# Same as Bi-LSTM V2 training
# ==========================================

def clean_text(text):

    text = str(text).lower()

    text = text.replace("’", "'")

    # Remove URLs
    text = re.sub(
        r"http\S+|www\.\S+",
        " ",
        text
    )

    # Preserve contractions and negations
    text = re.sub(r"\bcan't\b", "cannot", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"n't\b", " not", text)

    text = re.sub(r"\bi'm\b", "i am", text)
    text = re.sub(r"'re\b", " are", text)
    text = re.sub(r"'ve\b", " have", text)
    text = re.sub(r"'ll\b", " will", text)

    # Remove unnecessary characters
    text = re.sub(r"[^a-z\s]", " ", text)

    return re.sub(r"\s+", " ", text).strip()


# ==========================================
# DISTILBERT PREPROCESSING
# Same as DistilBERT V2 training
# ==========================================

def clean_distilbert(text):

    text = str(text)

    # Remove URLs
    text = re.sub(
        r"http\S+|www\.\S+",
        " ",
        text
    )

    # Preserve punctuation and context
    return re.sub(
        r"\s+",
        " ",
        text
    ).strip()


# ==========================================
# CHECK MODEL FILES
# ==========================================

def bilstm_ready():

    return (
        BILSTM_MODEL.is_file()
        and BILSTM_TOKENIZER.is_file()
    )


def distilbert_ready():

    return all([

        (DISTILBERT_DIR / "config.json").is_file(),

        (DISTILBERT_DIR / "model.safetensors").is_file(),

        (DISTILBERT_DIR / "tokenizer.json").is_file()

    ])


# ==========================================
# LOAD BILSTM MODEL
# ==========================================

@st.cache_resource
def load_bilstm():

    from tensorflow.keras.models import load_model

    if not bilstm_ready():

        raise FileNotFoundError(
            "Bi-LSTM model or tokenizer is missing."
        )

    model = load_model(
        str(BILSTM_MODEL),
        compile=False
    )

    with open(
        BILSTM_TOKENIZER,
        encoding="utf-8"
    ) as file:

        tokenizer = json.load(file)

    # Validate label mapping
    saved_labels = tokenizer.get("id2label", {})

    expected_labels = {
        str(index): label
        for index, label in enumerate(CLASSES)
    }

    if saved_labels != expected_labels:

        raise ValueError(
            "Bi-LSTM label mapping does not match."
        )

    return model, tokenizer


# ==========================================
# LOAD DISTILBERT MODEL
# ==========================================

@st.cache_resource
def load_distilbert():

    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification
    )

    if not distilbert_ready():

        raise FileNotFoundError(
            "DistilBERT model files are missing."
        )

    tokenizer = AutoTokenizer.from_pretrained(
        str(DISTILBERT_DIR),
        local_files_only=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(DISTILBERT_DIR),
        local_files_only=True
    )

    model.to("cpu")

    model.eval()

    # Validate label mapping
    saved_labels = [
        model.config.id2label[index]
        for index in range(len(CLASSES))
    ]

    if saved_labels != CLASSES:

        raise ValueError(
            "DistilBERT label mapping does not match."
        )

    return model, tokenizer


# ==========================================
# BILSTM PREDICTION
# ==========================================

def predict_bilstm(text):

    from tensorflow.keras.utils import pad_sequences

    model, tokenizer = load_bilstm()

    processed = clean_text(text)

    word_index = tokenizer["word_index"]

    num_words = tokenizer.get("num_words")

    max_len = tokenizer.get(
        "max_len",
        MAX_LEN
    )

    # Convert known words into integer sequences
    sequence = [

        word_index[word]

        for word in processed.split()

        if word in word_index

        and (
            num_words is None
            or word_index[word] < num_words
        )

    ]

    # Same padding as training
    padded = pad_sequences(
        [sequence],
        maxlen=max_len,
        padding="pre",
        truncating="pre"
    )

    # Output already uses Softmax
    probabilities = model.predict(
        padded,
        verbose=0
    )[0]

    return np.asarray(
        probabilities,
        dtype=float
    )


# ==========================================
# DISTILBERT PREDICTION
# ==========================================

def predict_distilbert(text):

    import torch

    model, tokenizer = load_distilbert()

    processed = clean_distilbert(text)

    encoded = tokenizer(

        processed,

        truncation=True,

        padding="max_length",

        max_length=MAX_LENGTH,

        return_token_type_ids=False,

        return_tensors="pt"

    )

    with torch.no_grad():

        outputs = model(**encoded)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )[0].cpu().numpy()

    return np.asarray(
        probabilities,
        dtype=float
    )


# ==========================================
# MAIN ANALYSIS FUNCTION
# ==========================================

def analyze(text, model_key):

    text = str(text).strip()

    if not clean_text(text):

        raise ValueError(
            "Please enter a valid English sentence."
        )

    if model_key == "Bi-LSTM":

        probabilities = predict_bilstm(text)

    elif model_key == "DistilBERT":

        probabilities = predict_distilbert(text)

    else:

        raise ValueError(
            f"Unknown model: {model_key}"
        )

    # Validate prediction output
    if (
        len(probabilities) != len(CLASSES)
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

    # Keep compatibility with app.py
    # Return: probabilities, is_dummy
    return probabilities, False


# ==========================================
# LOAD EVALUATION METRICS
# ==========================================

def load_metrics():

    if not METRICS_PATH.is_file():

        return {}

    with open(
        METRICS_PATH,
        encoding="utf-8"
    ) as file:

        return json.load(file)
