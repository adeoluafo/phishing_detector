"""Train a model on labelled emails, test it, and save the model and its results."""
import glob
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import FeatureUnion

from config import (ALL_DATASETS, CONFIG_FILE, CORRECTION_WEIGHT, DATA_DIR, METRICS_FILE,
                    MODEL_FILE, MODELS, VECTORIZER_FILE)
from detector.corrections import load_corrections
from detector.predict import clear_model_cache
from detector.text_utils import build_texts


# ---------------------------- Remembering your choices ----------------------------
def save_pipeline_config(model_type, training_path):
    with open(CONFIG_FILE, "w") as f:
        json.dump({"model_type": model_type, "custom_training_csv": training_path}, f)


def load_pipeline_config():
    try:
        with open(CONFIG_FILE) as f:
            return json.load(f)
    except Exception:
        return {}


# ---------------------------- Building blocks ----------------------------
def load_training_data(training_data_path, report=print):
    """Read the labelled CSV(s) and return (texts, labels). No vectorizing here."""
    if training_data_path == ALL_DATASETS:
        paths = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
        if not paths:
            raise FileNotFoundError(f"No CSV files found in the '{DATA_DIR}' folder.")
    else:
        paths = [training_data_path]
    frames = []
    for p in paths:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Training file '{p}' not found.")
        report(f"Loading {os.path.basename(p)}…")
        frames.append(pd.read_csv(p, encoding='utf-8'))
    df = pd.concat(frames, ignore_index=True)   # stack the files on top of each other
    missing = {'sender', 'subject', 'body', 'label'} - set(df.columns)
    if missing:
        raise ValueError(f"'{os.path.basename(training_data_path)}' is missing column(s): "
                         f"{', '.join(sorted(missing))}.")
    df = df.dropna()
    df['label'] = df['label'].astype(int)
    return build_texts(df), df['label']


def make_vectorizer():
    """Turns text into numbers two ways and joins them side by side."""
    return FeatureUnion([
        ("word", TfidfVectorizer(stop_words='english',
                                 ngram_range=(1, 2),     # single words AND two-word phrases ("verify your")
                                 min_df=3,               # ignore words seen in fewer than 3 emails (typos, IDs)
                                 max_df=0.9,             # ignore words in over 90% of emails (no information)
                                 sublinear_tf=True,      # 10 repeats isn't 10x more important: use log scale
                                 max_features=300000)),  # keep the 300k most common, to limit memory
        ("char", TfidfVectorizer(analyzer='char_wb',     # letter pieces inside word boundaries
                                 ngram_range=(3, 5),     # pieces of 3, 4 and 5 letters
                                 min_df=5,
                                 sublinear_tf=True,
                                 max_features=300000)),
    ])


def choose_model(model_type):
    if model_type == 'RF':
        return RandomForestClassifier(class_weight='balanced')
    if model_type == 'Logistic':
        return LogisticRegression(class_weight='balanced', max_iter=2000, C=4)
    if model_type == 'KNN':
        return KNeighborsClassifier(n_neighbors=5)
    raise ValueError("Invalid model type")


def add_corrections(texts_train, y_train, report=print):
    """Add YOUR labelled emails to the training data, keeping 20% of them aside to test on.

    Returns (texts_train, y_train, weights, my_test). my_test is None if you have
    fewer than 10 labels (too few to split).
    """
    weights = np.ones(len(texts_train))
    corrections = load_corrections()
    my_test = None
    if len(corrections) == 0:
        return texts_train, y_train, weights, my_test
    corrections['label'] = corrections['label'].astype(int)
    if len(corrections) >= 10:
        my_train, my_test = train_test_split(corrections, test_size=0.2, random_state=42)
    else:
        my_train = corrections      # too few to split: use them all for learning
    report(f"Adding {len(my_train)} of your labelled emails (each counts ×{CORRECTION_WEIGHT})…")
    texts_train = pd.concat([texts_train, build_texts(my_train)], ignore_index=True)
    y_train = pd.concat([y_train, my_train['label']], ignore_index=True)
    weights = np.concatenate([weights, np.full(len(my_train), CORRECTION_WEIGHT)])
    return texts_train, y_train, weights, my_test


# ---------------------------- Training ----------------------------
def train_model(model_type, training_path, report=print):
    """Train, test on a 30% hold-out, save the model and its test results."""
    texts, y = load_training_data(training_path, report)
    save_pipeline_config(model_type, training_path)

    # 1. Split the raw text FIRST, then add your own labels to the training part
    texts_train, texts_test, y_train, y_test = train_test_split(
        texts, y, test_size=0.3, stratify=y, random_state=42)
    texts_train, y_train, weights, my_test = add_corrections(texts_train, y_train, report)

    # 2. Learn the vocabulary from the training emails ONLY
    report(f"Learning vocabulary from {len(texts_train):,} training emails…")
    vectorizer = make_vectorizer()
    X_train = vectorizer.fit_transform(texts_train)   # fit = learn vocabulary; transform = convert
    X_test = vectorizer.transform(texts_test)         # test emails only USE the vocabulary
    joblib.dump(vectorizer, VECTORIZER_FILE, compress=3)

    # 3. Train the model
    report(f"Training {MODELS[model_type][0]} on {X_train.shape[0]:,} emails…")
    model = choose_model(model_type)
    if model_type == 'KNN':
        model.fit(X_train, y_train)     # KNN can't use weights: your labels count once each
    else:
        model.fit(X_train, y_train, sample_weight=weights)
    joblib.dump(model, MODEL_FILE, compress=3)

    # 4. Test on emails it never saw: the dataset's 30%, and your held-back labels
    report(f"Testing on {X_test.shape[0]:,} held-out emails…")
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))
    my_result = None
    if my_test is not None:
        my_pred = model.predict(vectorizer.transform(build_texts(my_test)))
        my_result = {"emails": int(len(my_test)),
                     "accuracy": float((my_pred == my_test['label'].values).mean())}
    save_metrics(model_type, training_path, y_test, y_pred,
                 confusion_matrix(y_test, y_pred, labels=[0, 1]), my_result)
    clear_model_cache()   # so the next scan uses the new model


# ---------------------------- Test results ----------------------------
def save_metrics(model_type, training_path, y_test, y_pred, cm, my_result=None):
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    phish = report.get('1', report.get('1.0', {}))
    metrics = {
        "model_type": model_type,
        "training_file": os.path.basename(training_path),
        "test_emails": int(len(y_test)),
        "accuracy": report["accuracy"],
        "precision": phish.get("precision", 0.0),
        "recall": phish.get("recall", 0.0),
        "f1": phish.get("f1-score", 0.0),
        "confusion_matrix": cm.tolist(),
        "your_emails": my_result,     # accuracy on your held-back labels, or None
    }
    with open(METRICS_FILE, "w") as f:
        json.dump(metrics, f, indent=2)


def load_metrics():
    try:
        with open(METRICS_FILE) as f:
            return json.load(f)
    except Exception:
        return None
