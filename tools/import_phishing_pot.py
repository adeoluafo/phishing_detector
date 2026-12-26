"""Import phishing_pot .eml files into a training CSV (sender, subject, body, label).

phishing_pot: https://github.com/rf-peixoto/phishing_pot  (by rf-peixoto, licence CC BY-NC 4.0:
non-commercial use, credit required). It mixes real phishing with ordinary spam, so this script
sorts each email with simple, readable rules:

    label 1  phishing: a STRONG attack phrase (account suspended/on hold, unusual sign-in,
             verify your account, payment failed, storage full, seed phrase, customs fee,
             next of kin...), or a WEAK one (password, verification code, inheritance...)
             when no spam topic is present
    label 0  spam: casino, diet, pills, dating, loans, products... (junk, but not phishing)
    dropped  not English, unclear, empty, or a duplicate of an email already kept

The first run reads all the .eml files and saves their text to Data/extra/phishing_pot_parsed.csv,
so later runs (for example after changing a rule) take seconds. Add --fresh to read them again.

Emails are only READ as text: no link is opened and nothing is fetched.

Usage (from the project folder):
    python -P tools/import_phishing_pot.py "C:/path/to/phishing_pot-main/email" [--fresh]
"""
import email
import email.policy
import glob
import os
import random
import re
import sys
import unicodedata

import pandas as pd
from bs4 import BeautifulSoup

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)
from detector.gmail_client import tidy_text   # noqa: E402  (same tidying as a Gmail scan)

OUT_FILE = os.path.join(PROJECT, "Data", "extra", "5_phishing_pot.csv")
REVIEW_FILE = os.path.join(PROJECT, "Data", "extra", "phishing_pot_review.txt")
CACHE_FILE = os.path.join(PROJECT, "Data", "extra", "phishing_pot_parsed.csv")
MAX_BODY = 20000          # the model reads the first 5,000 characters; keep a little more

# ---------------------------- shortcuts to remove ----------------------------
# The collectors replace their own address with "phishing@pot"; template names like "Fname"
# also appear. They are in phishing_pot only, so the model would learn them as shortcuts.
PLACEHOLDERS = re.compile(r"phishing\s*@\s*pot|\bphishing_pot\b|\b[fl] ?name\b|<?\S*@pot\b>?", re.I)

# ---------------------------- language ----------------------------
EN = re.compile(r"\b(the|you|your|and|to|of|is|for|this|please|account|click|we|have|has|with)\b", re.I)
OTHER = re.compile(r"\b(der|die|das|und|sie|ihr|ist|mit|auf|ein|eine|nicht|nach|wir|dich|dein|jetzt|"
                   r"het|een|uw|je|voor|você|seu|sua|para|não|conta|"
                   r"vous|votre|vos|nous|est|pour|avec|une|les|des|gratuit|"
                   r"el|los|las|usted|tu|su|por|gratis)\b", re.I)
ACCENTS = re.compile(r"[äöüßéèêàâçñãõìòùáíóú]", re.I)   # rare in English email text


def is_english(subject, body):
    """English if English words clearly outnumber other-language words, in the body AND the
    subject (an English footer under a German email must not count) and accents are rare."""
    sample = f"{subject} {body[:1500]}"
    en, other = len(EN.findall(sample)), len(OTHER.findall(sample))
    if en < 5 or en <= 2 * other:
        return False
    if len(OTHER.findall(subject)) > len(EN.findall(subject)):
        return False
    return len(ACCENTS.findall(sample)) <= max(3, len(sample) // 300)

# ---------------------------- sorting rules ----------------------------
# Phishing needs an ATTACK phrase. Broad words (wallet, claim, reward...) are not enough:
# legitimate marketing and ordinary spam use them too.
# STRONG phrases decide on their own. "[il1]og" also matches "Iog in" (capital I for l).
STRONG = re.compile(
    r"\bverify (your|account|identity|now)|\bverification (required|needed)|"
    r"\b(tried|attempt(ed)?) to ([il1]og|sign) ?in|\b([il1]og|sign).?in (attempt|activity|detected|blocked)|"
    r"\b(user|login|account) [il1]d\b|\bconfirmation (needed|required)|\bunclaimed (fund|money|payment|package|parcel)|\bunusual (sign|log|activity)|\bsuspicious (sign|log|activity|transaction)|"
    r"\baccount (has been |is |was |will be )?(suspended|locked|on hold|disabled|restricted|limited|deactivated|compromised|closed)|"
    r"\btemporarily (on hold|locked|suspended|disabled)|\bconfirm your (identity|account|details|information)|"
    r"\bupdate your (payment|billing|account|bank) (information|details|method|info)|"
    r"\bpayment (failed|declined|unsuccessful|was not processed)|\brenewal (failed|unsuccessful)|"
    r"\b(mailbox|storage|quota) (is |has )?(full|exceeded|expired|almost full|limit)|\bstorage (has )?expired|"
    r"\b(recovery|seed|secret) phrase|\bvalidate your wallet|\bwallet (suspended|locked|deactivated|has been)|"
    r"\b(package|parcel|shipment) (is )?(on hold|held|could not be delivered|returned|awaiting|pending)|"
    r"\bdelivery (failed|attempt|unsuccessful)|\bcustoms (fee|duty|charge)|\bpay (the )?(customs|shipping|delivery) fee|"
    r"\btax refund|\brefund (is )?(pending|available|approved)|\bnext of kin|\bbeneficiary|"
    r"\bcompensation (fund|payment)|\binvoice (attached|is attached|due|overdue)|"
    r"\bdocument (shared|received|waiting)|\bdocusign|\bkindly (click|verify|confirm|update)",
    re.I)
# WEAK phrases also appear in spam ("enter the verification code to see the girls"), so a spam
# topic in the same email beats them.
WEAK = re.compile(r"\bpassword|\bpasscode|\bverification code|\binheritance|\bvoicemail|\baction required", re.I)
SPAM = re.compile(
    r"\bcasino|\bfree ?spins?\b|\bjackpot|\bslots?\b|\bbetting\b|\bwager|"
    r"\bweight ?loss|\bdiet\b|\bketo\b|\bfat ?burn|\bbelly fat|"
    r"\bviagra|\bcialis|\bpharmacy|\bpills?\b|\berectile|\bsupplement|\btinnitus|\bprostate|"
    r"\bdating\b|\bsingles\b|\blonely\b|\bhookup|\bmarried wom|\bsexy\b|"
    r"\bloans?\b|\bmortgage|\brefinanc|\bcredit score|\binsurance (quote|plan)|\bdebt relief|"
    r"\bseo\b|\bbacklinks?\b|\bweb(site)? design|\bmarketing services|"
    r"\broof(ing)?\b|\bsolar\b|\bgutters?\b|\bwindow replacement|\bhvac\b|"
    r"\d+% off\b|\bsale ends|\bshop now\b|"
    r"\bgirls?\b|\bhot (women|ladies)|\bmeet (women|singles|ladies)|\bbitcoin app|\btrading (app|bot|platform)",
    re.I)
# "unsubscribe" is NOT a spam signal: phishing adds unsubscribe links to look legitimate.

# Disguises used to dodge filters: look-alike Cyrillic letters, invisible "tag" characters and
# "fancy fonts" (𝐈𝐦𝐩𝐨𝐫𝐭𝐚𝐧𝐭 → Important, undone by NFKC normalisation).
# Undone ONLY for the sorting rules; the saved text keeps them (they are a phishing clue too).
HOMOGLYPHS = str.maketrans("аеорсухіјѕԁԛԝАВЕКМНОРСТХІЈЅ", "aeopcyxijsdqwABEKMHOPCTXIJS")
HIDDEN = re.compile("[\U000E0000-\U000E01EF\uFE00-\uFE0F]")


BROKEN = re.compile("[\ud800-\udfff]")   # halves of characters left by badly encoded emails


def clean_field(text):
    """Remove placeholders and broken characters, then tidy like a Gmail scan."""
    return tidy_text(BROKEN.sub("", PLACEHOLDERS.sub(" ", str(text))))


def for_rules(text):
    return unicodedata.normalize("NFKC", HIDDEN.sub("", text)).translate(HOMOGLYPHS)


def body_text(msg):
    """Plain text of the email: text/plain if present, else text/html converted to text."""
    plain, html = [], []
    for part in msg.walk():
        if part.is_multipart() or part.get_content_type() not in ("text/plain", "text/html"):
            continue
        try:
            text = str(part.get_content())
        except Exception:
            text = (part.get_payload(decode=True) or b"").decode("utf-8", errors="ignore")
        (plain if part.get_content_type() == "text/plain" else html).append(text)
    if any(t.strip() for t in plain):
        return " ".join(plain)
    soup = BeautifulSoup(" ".join(html), "html.parser")
    for tag in soup(["style", "script", "head"]):
        tag.decompose()                    # CSS and scripts are not readable text
    return soup.get_text(" ")


def sort_email(text):
    """'phishing', 'spam' or 'unclear', with the phrase that decided it."""
    text = for_rules(text)
    strong, weak, spam = STRONG.search(text), WEAK.search(text), SPAM.search(text)
    if strong:
        return "phishing", strong.group(0)      # a clear attack phrase wins
    if spam:
        return "spam", spam.group(0)
    if weak:
        return "phishing", weak.group(0)
    return "unclear", "-"


def read_emails(folder, fresh=False):
    """Text of every .eml file (file, sender, subject, body), saved to CACHE_FILE for next time.
    An unreadable email gets body None."""
    files = sorted(glob.glob(os.path.join(folder, "*.eml")))
    if not files:
        sys.exit(f"No .eml files found in {folder}")
    if not fresh and os.path.exists(CACHE_FILE):
        cached = pd.read_csv(CACHE_FILE, keep_default_na=False, na_values={"body": [""]})
        if len(cached) == len(files):
            print(f"Using the saved text of {len(files):,} emails (add --fresh to read them again)")
            return cached
    print(f"Reading {len(files):,} emails (about 10 minutes, only the first time)…", flush=True)
    rows = []
    for i, path in enumerate(files, 1):
        if i % 2000 == 0:
            print(f"  {i:,} / {len(files):,}", flush=True)
        try:
            with open(path, "rb") as fh:
                msg = email.message_from_binary_file(fh, policy=email.policy.default)
            rows.append((os.path.basename(path), clean_field(msg.get("From", "")),
                         clean_field(msg.get("Subject", "")), clean_field(body_text(msg))[:MAX_BODY]))
        except Exception:
            rows.append((os.path.basename(path), "", "", None))
    parsed = pd.DataFrame(rows, columns=["file", "sender", "subject", "body"])
    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    parsed.to_csv(CACHE_FILE, index=False, encoding="utf-8")
    return parsed


def main(folder, fresh=False):
    parsed = read_emails(folder, fresh)
    rows, seen = [], set()
    dropped = {"unreadable": 0, "empty": 0, "not English": 0, "unclear": 0, "duplicate": 0}
    for r in parsed.itertuples(index=False):
        if pd.isna(r.body):
            dropped["unreadable"] += 1
            continue
        sender, subject, body, path = str(r.sender), str(r.subject), str(r.body), r.file
        if len(body) < 20 and len(subject) < 5:
            dropped["empty"] += 1
            continue
        if not is_english(subject, body):
            dropped["not English"] += 1
            continue
        kind, rule = sort_email(f"{subject} {body[:1500]}")
        if kind == "unclear":
            dropped["unclear"] += 1
            rows.append((sender, subject, body, None, kind, rule, path))
            continue
        # same campaign sent many times: compare subject + start of body, ignoring numbers/case
        fingerprint = re.sub(r"[\d\W]+", "", (subject + body[:400]).lower())
        if fingerprint in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(fingerprint)
        rows.append((sender, subject, body, 1 if kind == "phishing" else 0, kind, rule, path))

    df = pd.DataFrame(rows, columns=["sender", "subject", "body", "label", "kind", "rule", "file"])
    kept = df[df["label"].notna()].copy()
    kept["label"] = kept["label"].astype(int)
    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    # Only the four standard columns: an extra column would break training on combined data.
    kept[["sender", "subject", "body", "label"]].to_csv(OUT_FILE, index=False, encoding="utf-8")

    # A file for YOU to spot-check the sorting
    random.seed(0)
    with open(REVIEW_FILE, "w", encoding="utf-8") as f:
        for kind in ("phishing", "spam", "unclear"):
            part = df[df["kind"] == kind]
            f.write(f"\n===== {kind.upper()}: {len(part):,} emails (20 random, with the word that decided) =====\n")
            for _, r in part.sample(min(20, len(part)), random_state=0).iterrows():
                f.write(f"[{r['rule']}]  {r['subject'][:90]}\n")

    print(f"\nKept {len(kept):,}: {int((kept.label == 1).sum()):,} phishing (label 1), "
          f"{int((kept.label == 0).sum()):,} spam (label 0)")
    print("Dropped:", ", ".join(f"{k} {v:,}" for k, v in dropped.items()))
    print(f"Saved  {OUT_FILE}\nReview {REVIEW_FILE}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--fresh"]
    if len(args) != 1:
        sys.exit(__doc__)
    main(args[0], fresh="--fresh" in sys.argv[1:])
