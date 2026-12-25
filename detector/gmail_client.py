"""Sign in to Gmail and download emails (read-only)."""
import base64
import os
import re
from datetime import datetime

import joblib
import pandas as pd
from bs4 import BeautifulSoup
from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from config import CREDENTIALS_JSON, FETCHED_FILE, TOKEN_FILE

SCOPES = ['https://www.googleapis.com/auth/gmail.readonly']
SCAN_COLUMNS = ['date', 'folder', 'sender', 'subject', 'body']

# Characters you can't see. Marketing emails use them to pad the preview line;
# they clutter the file and mean nothing to the model.
INVISIBLE = re.compile("[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180e"
                       "\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")


def tidy_text(text):
    """Remove invisible characters and squeeze all whitespace to single spaces."""
    text = INVISIBLE.sub("", str(text)).replace("\u00a0", " ")   # non-breaking space -> space
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------- Reading one email ----------------------------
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


# ---------------------------- Signing in ----------------------------
def get_gmail_credentials():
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


# ---------------------------- Downloading ----------------------------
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
        body = tidy_text(extract_body(msg['payload'])).replace('"', "'")
        received = datetime.fromtimestamp(int(msg['internalDate']) / 1000).strftime('%Y-%m-%d %H:%M')
        rows.append([received, folder.title(), tidy_text(snd), tidy_text(subj), body])
    pd.DataFrame(rows, columns=SCAN_COLUMNS).to_csv(FETCHED_FILE, index=False, encoding='utf-8')
