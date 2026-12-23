#---------------- Libraries -----------------
import tkinter as tk
from tkinter import messagebox, filedialog
import glob
import json
import os
import re
import threading
import base64
import joblib
import numpy as np
import pandas as pd
import ttkbootstrap as tb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion
from bs4 import BeautifulSoup
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from google.auth.transport.requests import Request
from google.auth.exceptions import RefreshError

# Set working directory to the folder containing this Python script
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------- Constants ----------------------------
APP_TITLE = "Phishing Detection System"
CONFIG_FILE = "pipeline_config.json"
METRICS_FILE = "model_metrics.json"            # test results from the last training run
DATA_DIR = "Data"
TRAINING_DATA = os.path.join(DATA_DIR, "4_52.1K_TREC_07Y_Cleaned.csv")
ALL_DATASETS = "All datasets (combined)"      # Train-tab choice: every CSV in DATA_DIR together
CREDENTIALS_JSON = "credentials.json"
TOKEN_FILE = "token.pickle"
VECTORIZER_FILE = "Dejene_tfidf_vectorizer.pk"
MODEL_FILE = "Dejene_phishing_model.pk"
FETCHED_FILE = "Dejene_FetchedEmails.csv"
PREDICTED_FILE = "Dejene_PredictedEmails.csv"
CORRECTIONS_FILE = "my_corrections.csv"    # your own labels from the "This is wrong / right" buttons
CORRECTION_WEIGHT = 50                     # each of your labels counts like 50 dataset emails

MODELS = {
    "Logistic": ("Logistic Regression",
                 "Learns a weight for every word and adds them up. Fast (seconds), and it can show "
                 "which words pushed an email towards phishing. Recommended."),
    "RF":       ("Random Forest",
                 "Hundreds of decision trees vote. Often accurate, but slower to train (minutes) and "
                 "it cannot say which direction each word pushed."),
    "KNN":      ("K-Nearest Neighbours",
                 "Copies the majority label of the 5 most similar training emails. Simple, but slow "
                 "on large data and weak on new kinds of email."),
}

# Cache for vectorizer/model (inference)
vectorizer_cache = None
model_cache = None
current_df = None          # results of the last scan, shown in the Inbox tab

# initialize main window (a themed Tk window)
root = tb.Window(title=APP_TITLE, themename="flatly", size=(1400, 860), minsize=(1100, 700))
COLORS = root.style.colors

# ---------------------------- Data helpers ----------------------------
def clean_text(text):
    """Normalise email text so the model learns patterns, not exact values."""
    text = text.str.lower()
    text = text.str.replace(r"https?://\S+|www\.\S+", " urltoken ", regex=True)  # any link
    text = text.str.replace(r"\S+@\S+", " emailtoken ", regex=True)              # any email address
    text = text.str.replace(r"\d+", " numtoken ", regex=True)                    # any number
    return text

def build_texts(df):
    """Combine sender, subject and body into one cleaned string per email."""
    text = (
        df['sender'].astype(str) + " " +
        df['subject'].astype(str) + " " +
        df['body'].astype(str).str[:5000]
    )
    return clean_text(text)
def save_pipeline_config(model_type, training_path):
    with open(CONFIG_FILE, "w") as f:
        json.dump({"model_type": model_type, "custom_training_csv": training_path}, f)

def load_pipeline_config():
    try:
        with open(CONFIG_FILE) as f:
            return json.load(f)
    except Exception:
        return {}

# ---------------------------- Your corrections ----------------------------
CORRECTION_COLUMNS = ['sender', 'subject', 'body', 'label', 'saved_at']

def load_corrections():
    """All labels you've given so far (an empty table if none yet)."""
    if not os.path.exists(CORRECTIONS_FILE):
        return pd.DataFrame(columns=CORRECTION_COLUMNS)
    return pd.read_csv(CORRECTIONS_FILE, encoding='utf-8', dtype=str).fillna("")

def same_email(corrections, row):
    """True/False for each saved correction: is it this exact email?"""
    return ((corrections['sender'] == row['sender']) &
            (corrections['subject'] == row['subject']) &
            (corrections['body'] == row['body']))

def find_correction(row):
    """The label you gave this email before (1 or 0), or None if you haven't."""
    corrections = load_corrections()
    match = corrections[same_email(corrections, row)]
    return None if match.empty else int(match['label'].iloc[-1])

def save_correction(row, label):
    """Store one email with the label YOU say is correct (1 = phishing, 0 = not phishing)."""
    corrections = load_corrections()
    corrections = corrections[~same_email(corrections, row)]   # relabelling replaces the old label
    new = pd.DataFrame([{'sender': row['sender'], 'subject': row['subject'], 'body': row['body'],
                         'label': str(int(label)),
                         'saved_at': pd.Timestamp.now().isoformat(timespec='seconds')}])
    corrections = new if corrections.empty else pd.concat([corrections, new], ignore_index=True)
    corrections.to_csv(CORRECTIONS_FILE, index=False, encoding='utf-8')
    return len(corrections)

# ---------------------------- ML Pipeline Functions ----------------------------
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

def train_model(model_type, training_path, report=print):
    """Train, test on a 30% hold-out, save the model and its test results."""
    global vectorizer_cache, model_cache
    texts, y = load_training_data(training_path, report)
    save_pipeline_config(model_type, training_path)

    # 1. Split the raw text FIRST
    texts_train, texts_test, y_train, y_test = train_test_split(
        texts, y, test_size=0.3, stratify=y, random_state=42)

    # 1b. Add YOUR labelled emails. Keep 20% of them aside to test on.
    corrections = load_corrections()
    my_test = None
    weights = np.ones(len(texts_train))
    if len(corrections) > 0:
        corrections['label'] = corrections['label'].astype(int)
        if len(corrections) >= 10:
            my_train, my_test = train_test_split(corrections, test_size=0.2, random_state=42)
        else:
            my_train = corrections      # too few to split: use them all for learning
        report(f"Adding {len(my_train)} of your labelled emails (each counts ×{CORRECTION_WEIGHT})…")
        texts_train = pd.concat([texts_train, build_texts(my_train)], ignore_index=True)
        y_train = pd.concat([y_train, my_train['label']], ignore_index=True)
        weights = np.concatenate([weights, np.full(len(my_train), CORRECTION_WEIGHT)])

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
    report(f"Testing on {X_test.shape[0]:,} held-out emails…")
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))
    joblib.dump(model, MODEL_FILE, compress=3)
    my_result = None
    if my_test is not None:
        my_pred = model.predict(vectorizer.transform(build_texts(my_test)))
        my_result = {"emails": int(len(my_test)),
                     "accuracy": float((my_pred == my_test['label'].values).mean())}
    save_metrics(model_type, training_path, y_test, y_pred,
                 confusion_matrix(y_test, y_pred, labels=[0, 1]), my_result)
    # Clear cached inference model/vectorizer so the new version is loaded
    vectorizer_cache = None
    model_cache = None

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

# ---------------------------- Explanation ----------------------------
def phishing_class_index(model):
    classes = [int(c) for c in model.classes_]
    return classes.index(1) if 1 in classes else len(classes) - 1

def word_features(x_row, names):
    """List (column, value, word) for this email's whole-word features, skipping letter pieces."""
    x = x_row.tocoo()          # sparse row -> lists of (column numbers, values) that aren't zero
    out = []
    for j, v in zip(x.col, x.data):
        kind, sep, word = names[j].partition("__")   # "word__click" -> ("word", "__", "click")
        if not sep:            # older model without prefixes: the name IS the word
            word = kind
        elif kind != "word":   # skip "char__…" letter pieces
            continue
        out.append((j, v, word))
    return out



def explain_email(x_row, names, model, top_n=6):
    """Return (method_description, [(word, score), ...]) for one email."""
    feats = word_features(x_row, names)
    if not feats:
        return "This email has no words the model knows.", []
    if hasattr(model, "coef_"):
        coef = model.coef_[0] if phishing_class_index(model) == 1 else -model.coef_[0]
        scores = [(w, v * coef[j]) for j, v, w in feats]
        scores.sort(key=lambda s: abs(s[1]), reverse=True)
        return "Each word's push towards or away from phishing.", scores[:top_n]
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
        scores = sorted(((w, v * imp[j]) for j, v, w in feats), key=lambda s: s[1], reverse=True)
        return "Words the forest relied on most (Random Forest cannot show direction).", scores[:top_n]
    scores = sorted(((w, v) for _, v, w in feats), key=lambda s: s[1], reverse=True)
    return "Strongest words in this email. KNN decides by comparing to the 5 most similar training emails.", scores[:top_n]

# ---------------------------- Email Fetching ----------------------------
def _decode_part(part):
    data = part.get('body', {}).get('data')
    if not data:
        return ''
    try:
        return base64.urlsafe_b64decode(data).decode('utf-8', errors='ignore')
    except Exception:
        return ''

def extract_body(payload):
    """Walk the whole MIME tree (single-part and nested multipart emails).
    Prefer text/plain; fall back to text/html converted to text."""
    plain, html = [], []
    stack = [payload]
    while stack:
        part = stack.pop()
        if part.get('parts'):
            stack.extend(reversed(part['parts']))
            continue
        mime = part.get('mimeType', '')
        if mime == 'text/plain':
            plain.append(_decode_part(part))
        elif mime == 'text/html':
            html.append(_decode_part(part))
    if any(t.strip() for t in plain):
        return ' '.join(plain)
    return ' '.join(BeautifulSoup(h, 'html.parser').get_text(' ') for h in html)

def get_gmail_credentials():
    SCOPES = ['https://www.googleapis.com/auth/gmail.readonly']
    creds = None
    if os.path.exists(TOKEN_FILE):
        with open(TOKEN_FILE, 'rb') as token:
            creds = joblib.load(token)
    if creds and not creds.valid and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except RefreshError:
            # Saved login was expired or revoked by Google (e.g. 7-day limit for
            # apps in "Testing" mode). Throw it away and sign in again below.
            creds = None
            if os.path.exists(TOKEN_FILE):
                os.remove(TOKEN_FILE)
    if not creds or not creds.valid:
        if not os.path.exists(CREDENTIALS_JSON):
            raise FileNotFoundError(f"'{CREDENTIALS_JSON}' not found. Put your Google OAuth "
                                    "Desktop-app credentials file in the project folder.")
        flow = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_JSON, SCOPES)
        creds = flow.run_local_server(port=0)
    with open(TOKEN_FILE, 'wb') as token:
        joblib.dump(creds, token, compress=3)
    return creds

def fetch_emails(max_results=20, report=print, folder='INBOX'):
    """Download the newest emails from one Gmail folder (label), e.g. 'INBOX' or 'SPAM'."""
    report("Connecting to Gmail (a browser window opens if you need to sign in)…")
    service = build('gmail', 'v1', credentials=get_gmail_credentials())
    msgs = service.users().messages().list(
        userId='me', maxResults=max_results,
        labelIds=[folder],          # only this folder
        includeSpamTrash=True,      # without this Gmail hides Spam
    ).execute().get('messages', [])
    if not msgs:
        # Stop here so your last scan's results are kept.
        raise RuntimeError(f"No emails found in your {folder.title()} folder.")
    rows = []
    for n, m in enumerate(msgs, 1):
        report(f"Downloading email {n} of {len(msgs)}…")
        msg = service.users().messages().get(userId='me', id=m['id'], format='full').execute()
        hdrs = msg['payload'].get('headers', [])
        subj = next((h['value'] for h in hdrs if h['name'] == 'Subject'), '')
        snd = next((h['value'] for h in hdrs if h['name'] == 'From'), '')
        body = extract_body(msg['payload'])
        body = re.sub(r'\s+', ' ', body).replace('"', "'").strip()
        rows.append([snd, subj, body])
    pd.DataFrame(rows, columns=['sender', 'subject', 'body']).to_csv(FETCHED_FILE, index=False)

# ---------------------------- Prediction ----------------------------
def load_vectorizer_and_model():
    """Load the vectorizer and model ONCE and cache."""
    global vectorizer_cache, model_cache
    if not (os.path.exists(VECTORIZER_FILE) and os.path.exists(MODEL_FILE)):
        raise FileNotFoundError("No trained model yet. Open the 'Train model' tab and train one first.")
    if vectorizer_cache is None:
        vectorizer_cache = joblib.load(VECTORIZER_FILE)
    if model_cache is None:
        model_cache = joblib.load(MODEL_FILE)
    return vectorizer_cache, model_cache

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

# =============================================================================
#                                   GUI
# =============================================================================
busy_widgets = []

def report(text):
    """Thread-safe status bar update."""
    root.after(0, status_var.set, text)

def set_busy(busy, text=None):
    for w in busy_widgets:
        w.configure(state='disabled' if busy else 'normal')
    if busy:
        progress.pack(side='right')
        progress.start(12)
    else:
        progress.stop()
        progress.pack_forget()   # hide the bar when nothing is running
    if text:
        status_var.set(text)

def run_in_background(task, on_done, busy_text):
    """Run task() in a worker thread (so the window stays responsive), then on_done(result)."""
    set_busy(True, busy_text)
    def worker():
        try:
            result = task()
            root.after(0, on_done, result)
        except Exception as e:
            # Capture the message now: Python deletes 'e' when the except block ends.
            msg = f"{type(e).__name__}: {e}"
            root.after(0, lambda: (status_var.set("Something went wrong. See the error message."),
                                   messagebox.showerror("Error", msg)))
        finally:
            root.after(0, set_busy, False)
    threading.Thread(target=worker, daemon=True).start()

# ---------------------------- Header ----------------------------
def update_header():
    m = load_metrics()
    if m:
        name = MODELS.get(m['model_type'], (m['model_type'],))[0]
        header_status.set(f"Model: {name}   ·   {m['accuracy']:.1%} test accuracy   ·   "
                          f"trained on {m['training_file']}")
    else:
        header_status.set("No model trained yet: open the 'Train model' tab")

# ---------------------------- Inbox tab ----------------------------
sort_state = {"col": "verdict", "reverse": True}   # most suspicious first
COLUMNS = {   # id: (heading, width, anchor, DataFrame column used for sorting)
    "verdict":  ("Verdict", 150, "w", "PhishProb"),
    "conf":     ("Confidence", 125, "center", "Confidence"),
    "sender":   ("From", 190, "w", "sender"),
    "subject":  ("Subject", 260, "w", "subject"),
    "keywords": ("Key words", 190, "w", "KeyWords"),
}

def start_scan():
    try:
        n = int(count_var.get())
        if not 1 <= n <= 500:
            raise ValueError
    except (ValueError, tk.TclError):
        messagebox.showwarning("Emails to scan", "Enter a number of emails between 1 and 500.")
        return
    def task():
        fetch_emails(n, report, folder=folder_var.get().upper())
        report("Analysing emails…")
        return predict_emails()
    run_in_background(task, lambda df: show_results(df, f"Scan of {folder_var.get()} complete"), "Starting scan…")

def show_results(df, status_text=None):
    global current_df
    current_df = df
    flagged = int((df['Prediction'] == 'Phishing').sum())
    summary_var.set(f"{len(df)} emails scanned   ·   {flagged} flagged as phishing   ·   "
                    f"{len(df) - flagged} look safe")
    summary_label.configure(bootstyle="danger" if flagged else "success")
    refresh_table()
    show_details(None)
    if status_text:
        status_var.set(status_text)

def refresh_table(*_):
    tree.delete(*tree.get_children())
    if current_df is None:
        return
    df = current_df
    view = filter_var.get()
    if view == "Phishing only":
        df = df[df['Prediction'] == 'Phishing']
    elif view == "Not phishing only":
        df = df[df['Prediction'] != 'Phishing']
    q = search_var.get().strip().lower()
    if q:
        df = df[df['sender'].str.lower().str.contains(q, regex=False) |
                df['subject'].str.lower().str.contains(q, regex=False)]
    sort_col = COLUMNS[sort_state["col"]][3]
    df = df.sort_values(sort_col, ascending=not sort_state["reverse"],
                        key=lambda s: s.str.lower() if s.dtype == object else s)
    for idx, row in df.iterrows():
        phishing = row['Prediction'] == 'Phishing'
        tree.insert('', 'end', iid=str(idx), tags=('phish',) if phishing else ('safe',),
                    values=("●  Phishing" if phishing else "●  Not phishing",
                            f"{row['Confidence']:.0%}", row['sender'], row['subject'], row['KeyWords']))
    for col, (heading, *_rest) in COLUMNS.items():
        arrow = (" ▼" if sort_state["reverse"] else " ▲") if col == sort_state["col"] else ""
        tree.heading(col, text=heading + arrow)

def sort_by(col):
    if sort_state["col"] == col:
        sort_state["reverse"] = not sort_state["reverse"]
    else:
        sort_state.update(col=col, reverse=col in ("verdict", "conf"))
    refresh_table()

def on_select(_event=None):
    sel = tree.selection()
    show_details(int(sel[0]) if sel else None)

def show_details(idx):
    details_state["idx"] = idx
    if idx is None or current_df is None:
        d_subject.configure(text="Select an email")
        d_from.configure(text="Click any row on the left to see why the model classified it that way.")
        d_verdict.configure(text="", bootstyle="secondary")
        d_prob.configure(value=0)
        d_prob_text.configure(text="")
        d_method.configure(text="")
        d_legend.configure(text="")
        set_body("")
        draw_word_bars()
        d_wrong_btn.configure(state='disabled')
        d_right_btn.configure(state='disabled')
        d_feedback.configure(text="")
        return
    row = current_df.loc[idx]
    phishing = row['Prediction'] == 'Phishing'
    d_subject.configure(text=row['subject'] or "(no subject)")
    d_from.configure(text=f"From: {row['sender']}")
    d_verdict.configure(text="PHISHING" if phishing else "NOT PHISHING",
                        bootstyle="danger" if phishing else "success")
    d_prob.configure(value=round(row['PhishProb'] * 100), bootstyle="danger" if phishing else "success")
    d_prob_text.configure(text=f"Phishing probability: {row['PhishProb']:.0%}")
    d_method.configure(text=row['ExplainMethod'])
    d_legend.configure(text="Red = pushes towards phishing,  green = pushes towards not phishing.  "
                            "Longer bar = stronger." if row['Directional'] else "Longer bar = more influence.")
    set_body(row['body'] or "(empty body)")
    draw_word_bars()
    d_wrong_btn.configure(state='normal')
    d_right_btn.configure(state='normal')
    show_feedback(find_correction(row))

def mark_email(correct):
    """Save your verdict on the selected email."""
    idx = details_state["idx"]
    if idx is None or current_df is None:
        return
    row = current_df.loc[idx]
    predicted_phishing = row['Prediction'] == 'Phishing'
    # "This is right" keeps the model's answer; "This is wrong" flips it
    is_phishing = predicted_phishing if correct else not predicted_phishing
    label = 1 if is_phishing else 0
    total = save_correction(row, label)
    show_feedback(label)
    status_var.set(f"Saved. You've labelled {total} email(s); they're used the next time you train.")

def show_feedback(label):
    """Show what you said about this email before (if anything)."""
    if label is None:
        d_feedback.configure(text="Not labelled yet", foreground=COLORS.secondary)
    elif label == 1:
        d_feedback.configure(text="You said: PHISHING", foreground=COLORS.danger)
    else:
        d_feedback.configure(text="You said: NOT phishing", foreground=COLORS.success)

def set_body(text):
    d_body.configure(state='normal')
    d_body.delete('1.0', 'end')
    d_body.insert('end', text)
    d_body.configure(state='disabled')

def draw_word_bars(_event=None):
    c = words_canvas
    c.delete('all')
    idx = details_state["idx"]
    if idx is None or current_df is None:
        c.configure(height=10)
        return
    row = current_df.loc[idx]
    signals = row['Signals']
    if not signals:
        c.create_text(0, 10, text="No known words found.", anchor='w', fill=COLORS.secondary)
        c.configure(height=24)
        return
    width = max(c.winfo_width(), 320)
    label_w, tag_w = 130, 120
    bar_max = max(width - label_w - tag_w, 60)
    top = max(abs(s) for _, s in signals) or 1
    y = 4
    for word, score in signals:
        length = max(4, bar_max * abs(score) / top)
        if row['Directional']:
            color = COLORS.danger if score > 0 else COLORS.success
            tag = "→ phishing" if score > 0 else "→ not phishing"
        else:
            color, tag = COLORS.info, f"{abs(score) / top:.0%}"
        c.create_text(0, y + 11, text=word, anchor='w', font=("Segoe UI", 10), fill=COLORS.fg)
        c.create_rectangle(label_w, y + 3, label_w + length, y + 19, fill=color, outline='')
        c.create_text(label_w + length + 8, y + 11, text=tag, anchor='w',
                      font=("Segoe UI", 9), fill=COLORS.secondary)
        y += 26
    c.configure(height=y + 4)

def build_inbox_tab(parent):
    global count_var, folder_var, filter_var, search_var, summary_var, summary_label, tree, scan_btn
    toolbar = tb.Frame(parent)
    toolbar.pack(fill='x', pady=(0, 10))
    scan_btn = tb.Button(toolbar, text="Scan emails", bootstyle="primary", width=16, command=start_scan)
    scan_btn.pack(side='left')
    busy_widgets.append(scan_btn)
    tb.Label(toolbar, text="Emails to scan:").pack(side='left', padx=(16, 4))
    count_var = tk.StringVar(value="20")
    tb.Spinbox(toolbar, from_=5, to=500, increment=5, textvariable=count_var, width=5).pack(side='left')
    tb.Label(toolbar, text="Folder:").pack(side='left', padx=(16, 4))
    folder_var = tk.StringVar(value="Inbox")
    tb.Combobox(toolbar, textvariable=folder_var, values=["Inbox", "Spam"],
                state='readonly', width=8).pack(side='left')

    search_var = tk.StringVar()
    search_var.trace_add('write', refresh_table)
    tb.Entry(toolbar, textvariable=search_var, width=28).pack(side='right')
    tb.Label(toolbar, text="Search sender / subject:").pack(side='right', padx=(16, 4))
    filter_var = tk.StringVar(value="All emails")
    show_box = tb.Combobox(toolbar, textvariable=filter_var, state='readonly', width=16,
                           values=["All emails", "Phishing only", "Not phishing only"])
    show_box.pack(side='right')
    show_box.bind('<<ComboboxSelected>>', refresh_table)
    tb.Label(toolbar, text="Show:").pack(side='right', padx=(16, 4))

    summary_var = tk.StringVar(value="No scan yet. Pick a folder and click 'Scan emails' to check your latest emails.")
    summary_label = tb.Label(parent, textvariable=summary_var, font=("Segoe UI", 11, "bold"), bootstyle="secondary")
    summary_label.pack(anchor='w', pady=(0, 8))

    panes = tb.Panedwindow(parent, orient='horizontal')
    panes.pack(fill='both', expand=True)

    # ---- left: email table
    left = tb.Frame(panes)
    tree = tb.Treeview(left, columns=list(COLUMNS), show='headings', selectmode='browse')
    for col, (heading, width, anchor, _) in COLUMNS.items():
        tree.heading(col, text=heading, command=lambda c=col: sort_by(c))
        tree.column(col, width=width, anchor=anchor, stretch=col in ("subject", "sender"))
    tree.tag_configure('phish', background="#fde8e6", foreground="#a52a1f")
    tree.tag_configure('safe', foreground=COLORS.fg)
    vsb = tb.Scrollbar(left, orient='vertical', command=tree.yview)
    tree.configure(yscrollcommand=vsb.set)
    vsb.pack(side='right', fill='y')
    tree.pack(fill='both', expand=True)
    tree.bind('<<TreeviewSelect>>', on_select)
    panes.add(left, weight=3)

    # ---- right: details of the selected email
    panes.add(build_details_panel(panes), weight=2)

details_state = {"idx": None}

def build_details_panel(parent):
    global d_subject, d_from, d_verdict, d_prob, d_prob_text, d_method, d_legend, words_canvas, d_body
    global d_wrong_btn, d_right_btn, d_feedback
    panel = tb.Frame(parent, padding=(18, 0, 0, 0))
    d_subject = tb.Label(panel, font=("Segoe UI", 12, "bold"), wraplength=430, justify='left')
    d_subject.pack(anchor='w')
    d_from = tb.Label(panel, bootstyle="secondary", wraplength=430, justify='left')
    d_from.pack(anchor='w', pady=(2, 12))

    verdict_row = tb.Frame(panel)
    verdict_row.pack(fill='x')
    d_verdict = tb.Label(verdict_row, font=("Segoe UI", 12, "bold"))
    d_verdict.pack(side='left')
    d_prob_text = tb.Label(verdict_row, bootstyle="secondary")
    d_prob_text.pack(side='right')
    d_prob = tb.Progressbar(panel, maximum=100, value=0, bootstyle="secondary")
    d_prob.pack(fill='x', pady=(4, 10))

    # ---- feedback: tell the model when it's wrong (or right)
    feedback_row = tb.Frame(panel)
    feedback_row.pack(fill='x', pady=(0, 16))
    tb.Label(feedback_row, text="Is this right?").pack(side='left', padx=(0, 8))
    d_wrong_btn = tb.Button(feedback_row, text="✗  This is wrong", bootstyle="outline-danger",
                            command=lambda: mark_email(correct=False))
    d_wrong_btn.pack(side='left')
    d_right_btn = tb.Button(feedback_row, text="✓  This is right", bootstyle="outline-success",
                            command=lambda: mark_email(correct=True))
    d_right_btn.pack(side='left', padx=6)
    d_feedback = tb.Label(feedback_row)
    d_feedback.pack(side='left', padx=(8, 0))

    tb.Label(panel, text="Why the model decided this", font=("Segoe UI", 11, "bold")).pack(anchor='w')
    d_method = tb.Label(panel, bootstyle="secondary", wraplength=430, justify='left')
    d_method.pack(anchor='w', pady=(2, 6))
    words_canvas = tk.Canvas(panel, height=10, highlightthickness=0, bg=COLORS.bg)
    words_canvas.pack(fill='x')
    words_canvas.bind('<Configure>', draw_word_bars)
    d_legend = tb.Label(panel, font=("Segoe UI", 8), bootstyle="secondary", wraplength=430, justify='left')
    d_legend.pack(anchor='w', pady=(4, 14))

    tb.Label(panel, text="Email preview", font=("Segoe UI", 11, "bold")).pack(anchor='w', pady=(0, 4))
    body_frame = tb.Frame(panel)
    body_frame.pack(fill='both', expand=True)
    d_body = tk.Text(body_frame, wrap='word', font=("Segoe UI", 9), relief='flat', height=8,
                     bg=COLORS.light, fg=COLORS.fg, padx=8, pady=6, state='disabled')
    sb = tb.Scrollbar(body_frame, orient='vertical', command=d_body.yview)
    d_body.configure(yscrollcommand=sb.set)
    sb.pack(side='right', fill='y')
    d_body.pack(fill='both', expand=True)
    return panel

# ---------------------------- Model performance tab ----------------------------
def draw_performance():
    for w in perf_tab.winfo_children():
        w.destroy()
    m = load_metrics()
    if m is None:
        box = tb.Frame(perf_tab)
        box.pack(expand=True)
        tb.Label(box, text="No test results yet", font=("Segoe UI", 14, "bold")).pack()
        tb.Label(box, text="Train a model in the 'Train model' tab. Its test results will appear here.",
                 bootstyle="secondary").pack(pady=(6, 12))
        tb.Button(box, text="Go to Train model", bootstyle="primary",
                  command=lambda: notebook.select(train_tab)).pack()
        return

    left = tb.Frame(perf_tab)
    left.pack(side='left', fill='both', expand=True)
    tb.Label(left, text="Confusion matrix", font=("Segoe UI", 12, "bold")).pack(anchor='w')
    tb.Label(left, text=f"How the model did on {m['test_emails']:,} test emails it never saw during training. "
                        "Top-left and bottom-right are correct answers.",
             bootstyle="secondary", wraplength=560, justify='left').pack(anchor='w', pady=(2, 6))
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    fig.patch.set_facecolor(COLORS.bg)
    ConfusionMatrixDisplay(confusion_matrix=np.array(m["confusion_matrix"]),
                           display_labels=["Not phishing", "Phishing"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format=',d')
    ax.set_xlabel("What the model predicted", fontsize=10)
    ax.set_ylabel("What the email really was", fontsize=10)
    fig.tight_layout()
    canvas = FigureCanvasTkAgg(fig, master=left)
    canvas.draw()
    canvas.get_tk_widget().pack(anchor='w')
    plt.close(fig)  # the Tk canvas keeps it; stop matplotlib holding a copy

    right = tb.Frame(perf_tab, padding=(30, 0, 0, 0))
    right.pack(side='left', fill='both', expand=True)
    tb.Label(right, text="Scores", font=("Segoe UI", 12, "bold")).pack(anchor='w', pady=(0, 8))
    cards = tb.Frame(right)
    cards.pack(fill='x')
    card_info = [
        ("Accuracy", m['accuracy'], "Share of all test emails labelled correctly."),
        ("Precision", m['precision'], "Of the emails flagged as phishing, how many really were. Low = false alarms."),
        ("Recall", m['recall'], "Of the real phishing emails, how many were caught. Low = missed phishing."),
        ("F1 score", m['f1'], "A single number balancing precision and recall."),
    ]
    for i, (name, value, desc) in enumerate(card_info):
        card = tb.Labelframe(cards, text=f" {name} ", padding=12)
        card.grid(row=i // 2, column=i % 2, sticky='nsew', padx=(0, 12), pady=(0, 12))
        tb.Label(card, text=f"{value:.1%}", font=("Segoe UI", 24, "bold"), bootstyle="primary").pack(anchor='w')
        tb.Label(card, text=desc, bootstyle="secondary", wraplength=200, justify='left').pack(anchor='w')
    cards.columnconfigure((0, 1), weight=1, uniform='card')

    info = tb.Labelframe(right, text=" About this model ", padding=12)
    info.pack(fill='x', pady=(4, 0))
    name = MODELS.get(m['model_type'], (m['model_type'],))[0]
    tb.Label(info, justify='left', wraplength=420, text=(
        f"Model: {name}\nTraining data: {m['training_file']}\n"
        f"Split: 70% of emails used to train, 30% ({m['test_emails']:,}) held back to test.")).pack(anchor='w')
    tb.Label(info, justify='left', wraplength=420, bootstyle="warning", text=(
        "\nNote: these scores come from emails in the same dataset the model learned from. "
        "On new, real-world email (like your inbox) accuracy is usually lower.")).pack(anchor='w')
    mine = m.get("your_emails")
    tb.Label(info, justify='left', wraplength=420, bootstyle="primary", text=(
        f"\nOn your own labelled emails (held back, never trained on): {mine['accuracy']:.0%} correct "
        f"out of {mine['emails']}." if mine else
        "\nLabel at least 10 emails with 'This is wrong / right' to see accuracy on YOUR inbox."
    )).pack(anchor='w')

# ---------------------------- Train tab ----------------------------
def data_choices():
    choices = {ALL_DATASETS: ALL_DATASETS}   # first in the dropdown
    choices.update({os.path.basename(p): p for p in sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))})
    return choices

def browse_training_file():
    path = filedialog.askopenfilename(title="Choose a labelled training CSV",
                                      filetypes=[("CSV files", "*.csv")])
    if path:
        name = os.path.basename(path)
        training_files[name] = path
        data_box.configure(values=list(training_files))
        data_var.set(name)

def start_training():
    model_type = model_var.get()
    path = training_files.get(data_var.get())
    if not path:
        messagebox.showwarning("Training data", "Choose a training file first.")
        return
    def task():
        train_model(model_type, path, report)
        if os.path.exists(FETCHED_FILE):
            report("Re-checking your last scanned emails with the new model…")
            return predict_emails()
        return None
    def done(df):
        draw_performance()
        update_header()
        if df is not None:
            show_results(df)
        notebook.select(perf_tab)
        status_var.set(f"Training complete: {MODELS[model_type][0]} on {os.path.basename(path)}")
    run_in_background(task, done, "Starting training…")

def build_train_tab(parent):
    global model_var, data_var, data_box, training_files
    config = load_pipeline_config()
    tb.Label(parent, text="Train a new model", font=("Segoe UI", 14, "bold")).pack(anchor='w')
    tb.Label(parent, text="Training teaches the model from labelled example emails, then tests it on emails "
                          "it hasn't seen. The trained model is saved and used for every inbox scan.",
             bootstyle="secondary", wraplength=900, justify='left').pack(anchor='w', pady=(2, 14))

    steps = tb.Frame(parent)
    steps.pack(fill='x', pady=(0, 12))
    steps.columnconfigure((0, 1), weight=1, uniform='step')

    step1 = tb.Labelframe(steps, text=" 1.  Choose a model ", padding=14)
    step1.grid(row=0, column=0, sticky='nsew', padx=(0, 12))
    model_var = tk.StringVar(value=config.get("model_type") if config.get("model_type") in MODELS else "Logistic")
    for key, (name, desc) in MODELS.items():
        tb.Radiobutton(step1, text=name, value=key, variable=model_var).pack(anchor='w', pady=(4, 0))
        tb.Label(step1, text=desc, bootstyle="secondary", wraplength=480,
                 justify='left').pack(anchor='w', padx=(26, 0), pady=(0, 4))

    step2 = tb.Labelframe(steps, text=" 2.  Choose training data ", padding=14)
    step2.grid(row=0, column=1, sticky='nsew')
    training_files = data_choices()
    saved = config.get("custom_training_csv")
    if saved and os.path.exists(saved) and os.path.basename(saved) not in training_files:
        training_files[os.path.basename(saved)] = saved
    default = os.path.basename(saved) if saved and os.path.basename(saved) in training_files \
        else ALL_DATASETS
    row = tb.Frame(step2)
    row.pack(fill='x')
    data_var = tk.StringVar(value=default)
    data_box = tb.Combobox(row, textvariable=data_var, values=list(training_files), state='readonly', width=34)
    data_box.pack(side='left')
    browse = tb.Button(row, text="Browse…", bootstyle="secondary", command=browse_training_file)
    browse.pack(side='left', padx=8)
    busy_widgets.append(browse)
    tb.Label(step2, text="The file needs sender, subject, body and label columns (label 1 = phishing/spam, "
                         "0 = normal).", bootstyle="secondary", wraplength=480,
             justify='left').pack(anchor='w', pady=(8, 0))

    step3 = tb.Labelframe(parent, text=" 3.  Train ", padding=14)
    step3.pack(fill='x')
    train_btn = tb.Button(step3, text="Train model", bootstyle="success", width=16, command=start_training)
    train_btn.pack(side='left')
    busy_widgets.append(train_btn)
    tb.Label(step3, text="Logistic Regression takes a few seconds; Random Forest and KNN can take several "
                         "minutes on the large files.", bootstyle="secondary").pack(side='left', padx=12)

# ---------------------------- Main window ----------------------------
def setup_gui():
    global header_status, status_var, progress, notebook, perf_tab, train_tab
    try:
        root.state('zoomed')   # start maximized (Windows)
    except tk.TclError:
        pass
    root.style.configure("Treeview", rowheight=30, font=("Segoe UI", 10))
    root.style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"))
    root.style.configure("TNotebook.Tab", padding=(18, 8), font=("Segoe UI", 10))

    header = tb.Frame(root, bootstyle="primary", padding=(22, 14))
    header.pack(fill='x')
    tb.Label(header, text=APP_TITLE, font=("Segoe UI", 18, "bold"), bootstyle="inverse-primary").pack(side='left')
    header_status = tk.StringVar()
    tb.Label(header, textvariable=header_status, font=("Segoe UI", 10), bootstyle="inverse-primary").pack(side='right')

    statusbar = tb.Frame(root, padding=(14, 6))
    statusbar.pack(side='bottom', fill='x')
    status_var = tk.StringVar(value="Ready")
    tb.Label(statusbar, textvariable=status_var, bootstyle="secondary").pack(side='left')
    progress = tb.Progressbar(statusbar, mode='indeterminate', bootstyle="primary", length=220)
    # (packed only while busy: see set_busy)
    tb.Separator(root).pack(side='bottom', fill='x')

    notebook = tb.Notebook(root)
    notebook.pack(fill='both', expand=True, padx=14, pady=(12, 8))
    inbox_tab = tb.Frame(notebook, padding=16)
    perf_tab = tb.Frame(notebook, padding=16)
    train_tab = tb.Frame(notebook, padding=16)
    notebook.add(inbox_tab, text="Inbox scan")
    notebook.add(perf_tab, text="Model performance")
    notebook.add(train_tab, text="Train model")

    build_inbox_tab(inbox_tab)
    build_train_tab(train_tab)
    draw_performance()
    update_header()
    show_details(None)

    # Show the last scan straight away (from the saved emails, no Gmail connection needed)
    if os.path.exists(FETCHED_FILE):
        try:
            show_results(predict_emails(), "Showing your last scan. Click 'Scan emails' to check for new emails.")
        except Exception:
            pass
    root.mainloop()

if __name__ == "__main__":
    setup_gui()
