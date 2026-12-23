"""Classify downloaded emails with the saved model and explain each verdict."""
import os

import joblib
import pandas as pd

from config import VECTORIZER_FILE, MODEL_FILE, FETCHED_FILE, PREDICTED_FILE
from detector.text_utils import build_texts
from detector.explain import phishing_class_index, explain_email

# Loading the model from disk is slow, so keep it in memory after the first time.
_vectorizer_cache = None
_model_cache = None


def clear_model_cache():
    """Forget the loaded model, so the next prediction loads the newly trained one."""
    global _vectorizer_cache, _model_cache
    _vectorizer_cache = None
    _model_cache = None


def load_vectorizer_and_model():
    """Load the vectorizer and model ONCE and cache."""
    global _vectorizer_cache, _model_cache
    if not (os.path.exists(VECTORIZER_FILE) and os.path.exists(MODEL_FILE)):
        raise FileNotFoundError("No trained model yet. Open the 'Train model' tab and train one first.")
    if _vectorizer_cache is None:
        _vectorizer_cache = joblib.load(VECTORIZER_FILE)
    if _model_cache is None:
        _model_cache = joblib.load(MODEL_FILE)
    return _vectorizer_cache, _model_cache


def predict_emails():
    """Classify the emails in FETCHED_FILE and return a DataFrame with explanations."""
    vectorizer, model = load_vectorizer_and_model()
    df = pd.read_csv(FETCHED_FILE, encoding='utf-8').fillna("")
    for col in ('sender', 'subject', 'body'):
        df[col] = df[col].astype(str)
    X = vectorizer.transform(build_texts(df))
    preds = model.predict(X)
    df['Prediction'] = ['Phishing' if int(p) == 1 else 'Not Phishing' for p in preds]
    if hasattr(model, "predict_proba"):
        df['PhishProb'] = model.predict_proba(X)[:, phishing_class_index(model)]
    else:
        df['PhishProb'] = [1.0 if int(p) == 1 else 0.0 for p in preds]
    df['Confidence'] = [p if pred == 'Phishing' else 1 - p
                        for p, pred in zip(df['PhishProb'], df['Prediction'])]
    names = vectorizer.get_feature_names_out()   # once, not once per email
    explanations = [explain_email(X[i], names, model) for i in range(X.shape[0])]
    df['ExplainMethod'] = [e[0] for e in explanations]
    df['Signals'] = [e[1] for e in explanations]
    df['Directional'] = hasattr(model, "coef_")
    df['KeyWords'] = [', '.join(w for w, _ in sig[:4]) for sig in df['Signals']]
    out = df[['sender', 'subject', 'Prediction']].copy()
    out['phishing_probability'] = df['PhishProb'].round(3)
    out['key_words'] = df['KeyWords']
    out.to_csv(PREDICTED_FILE, index=False)
    return df
