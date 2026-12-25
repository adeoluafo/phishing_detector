"""Your own labels from the "Mark as phishing / Mark as safe" buttons, stored in a CSV."""
import os

import pandas as pd

from config import CORRECTIONS_FILE, CORRECTION_COLUMNS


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
