"""Settings for the phishing detector: file names, model choices and training options.

Every other file imports what it needs from here, so a file name or setting is
changed in one place only.
"""
import os

APP_TITLE = "Phishing Detection System"

# ---- files the app reads and writes (relative to the project folder)
CONFIG_FILE = "pipeline_config.json"           # last model + training data you picked
METRICS_FILE = "model_metrics.json"            # test results from the last training run
DATA_DIR = "Data"
TRAINING_DATA = os.path.join(DATA_DIR, "4_52.1K_TREC_07Y_Cleaned.csv")
ALL_DATASETS = "All datasets (combined)"       # Train-tab choice: every CSV in DATA_DIR together
CREDENTIALS_JSON = "credentials.json"          # your Google OAuth app (never commit)
TOKEN_FILE = "token.pickle"                    # your saved Gmail sign-in (never commit)
VECTORIZER_FILE = "Dejene_tfidf_vectorizer.pk"
MODEL_FILE = "Dejene_phishing_model.pk"
FETCHED_FILE = "scanned_emails.csv"            # emails downloaded by the last scan
PREDICTED_FILE = "Dejene_PredictedEmails.csv"  # the model's verdicts on them

# ---- your own labels ("Mark as phishing / Mark as safe" buttons)
CORRECTIONS_FILE = "my_corrections.csv"
CORRECTION_COLUMNS = ['sender', 'subject', 'body', 'label', 'saved_at']
CORRECTION_WEIGHT = 50                         # each of your labels counts like 50 dataset emails

# ---- models you can train: key -> (display name, description)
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
