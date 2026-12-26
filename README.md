# Phishing Detection System

A desktop app that reads your Gmail (read-only), checks each email with a machine-learning
model, and shows **why** it thinks an email is phishing or not. You can correct it with
**Mark as phishing / Mark as safe**, and it learns from your labels the next time you train.

Everything runs on your own computer: your emails are never uploaded anywhere.

> **Status: experimental.** The app works, but the model is still being improved. It flags
> some legitimate emails (especially newsletters and payment notices) and can miss phishing.
> Don't rely on it to decide whether an email is safe. See [Limitations](#limitations).

---

## What it does

- **Scan** your newest emails from **Inbox** or **Spam**.
- **See the verdict** for each email: phishing probability, and the words that pushed the
  model towards or away from phishing.
- **Label emails yourself** (Mark as phishing / Mark as safe). Your labels count 50× in the
  next training run, and 20% of them are held back to measure accuracy on *your* email.
- **Check the model**: confusion matrix, accuracy, precision, recall and F1 on test emails.
- **Train** a new model (Logistic Regression, Random Forest or K-Nearest Neighbours) on the
  datasets of your choice.

## Requirements

- **Python 3.11** (tested on Windows 11)
- A **Gmail** account
- A **Google Cloud OAuth client** (free; see [Google sign-in](#google-sign-in))
- **Training data** CSVs, or a trained model (neither is in this repository; see
  [Data and model](#data-and-model))

## Install

```
git clone https://github.com/adeoluafo/phishing_detector_2.git
cd phishing_detector_2
pip install -r requirements.txt
```

If you have several Python versions installed, make sure `pip` and `python` are the same one
(for example `py -3.11 -m pip install -r requirements.txt`, then `py -3.11 main.py`).

## Google sign-in

The app needs your permission to **read** Gmail (it cannot send, delete or change anything).

1. Go to [Google Cloud Console](https://console.cloud.google.com/), create a project, and
   **enable the Gmail API**.
2. Under **OAuth consent screen**, choose *External*, fill in the app name, and add your
   Gmail address under **Test users**.
3. Under **Credentials → Create credentials → OAuth client ID**, choose **Desktop app**.
4. Download the JSON file, rename it to **`credentials.json`**, and put it in the project
   folder (next to `main.py`).

The first scan opens a browser window to sign in. Your sign-in is saved in `token.pickle`.
While the Google app is in *Testing* mode, Google expires the sign-in every 7 days; the app
then simply asks you to sign in again.

> `credentials.json` and `token.pickle` are private. They are listed in `.gitignore`:
> never commit or share them publicly.

## Data and model

The datasets and trained model are **not included** (size and licences). The app expects:

| What | Where | Columns |
|---|---|---|
| Training datasets | `Data/*.csv` | `sender, subject, body, label` (1 = phishing/spam, 0 = normal) |
| Trained model | `phishing_model.pk`, `tfidf_vectorizer.pk` (project folder) | created by the Train tab |

The datasets used during development:

| File | Source |
|---|---|
| `1_Nazario_5X_Cleaned.csv` | Jose Nazario's phishing corpus (real phishing) + normal email |
| `2_15.8K_TREC_06Y_Cleaned.csv` | TREC 2006 Public Spam Corpus |
| `3_37.9K_CEAS_08Y_Cleaned.csv` | CEAS 2008 Challenge corpus |
| `4_52.1K_TREC_07Y_Cleaned.csv` | TREC 2007 Public Spam Corpus |

**Optional, modern phishing:** [phishing_pot](https://github.com/rf-peixoto/phishing_pot)
(by rf-peixoto, CC BY-NC 4.0: non-commercial use, credit required). Download it, then:

```
python -P tools/import_phishing_pot.py "C:/path/to/phishing_pot-main/email"
```

This writes `Data/extra/5_phishing_pot.csv` (English only, duplicates removed, phishing and
spam sorted by rule) plus a review file to spot-check the sorting. It is kept out of `Data/`
on purpose, so "All datasets" doesn't include it until you choose it with **Browse…**.

> These are real phishing emails with live links. The importer only reads them as text; don't
> open the `.eml` files in an email program or browser.

## Use

```
python main.py
```

1. **Train model** tab: pick a model and the training data, then click **Train model**.
   Logistic Regression takes seconds; the others can take minutes.
2. **Inbox scan** tab: choose **Inbox** or **Spam** and how many emails, then **Scan emails**.
   Click any row to see the verdict, the probability and the words behind it.
3. When the model is wrong (or right), click **Mark as phishing** or **Mark as safe**.
   Phishing = tries to get your password, card details or money by pretending to be someone.
   Junk ads are **safe** (annoying, but not phishing).
4. Train again to use your labels. The **Model performance** tab shows the test results,
   including accuracy on your own held-back labels.

## Project structure

```
main.py              start the app
config.py            settings and file names
detector/            the logic (no window code)
    text_utils.py      cleans email text for the model
    training.py        loads data, trains, tests, saves results
    predict.py         classifies scanned emails
    explain.py         which words pushed each verdict
    gmail_client.py    Gmail sign-in and download
    corrections.py     your Mark as phishing / safe labels
gui/                 the window
    app.py             main window
    shared.py          status bar, background tasks, header
    inbox_tab.py       scan results and labelling
    performance_tab.py confusion matrix and scores
    train_tab.py       training
tools/
    import_phishing_pot.py  turns phishing_pot .eml files into a training CSV
```

## How it works

Each email's sender, subject and body are cleaned (links, email addresses and numbers become
placeholder words) and turned into numbers with **TF-IDF**: one column per word, two-word
phrase and 3–5 letter piece. A **Logistic Regression** learns a weight for each column; the
email's score is the sum, turned into a probability. The word bars in the app show the
biggest contributors for each email.

The datasets are split 70/30: the model learns from 70% and is tested on the 30% it has
never seen, which is what the confusion matrix shows.

## Limitations

- **It judges words, not senders.** A real bank alert and a fake one can use the same words.
  The model does not yet check who really sent an email (SPF/DKIM/DMARC results or
  mismatched domains).
- **Most training "phishing" is really spam.** Three of the four datasets label marketing
  spam as positive, so the model tends to flag newsletters and promotions. Work in progress:
  training on real phishing only (Nazario + phishing_pot).
- **The test score overstates real-world accuracy.** Test emails come from the same 2006–2008
  collections as the training emails. Accuracy on your own labelled emails is the better
  guide.
- **English only**, and tested on Windows only.

## Files the app creates

All are local and listed in `.gitignore`:

| File | Contents |
|---|---|
| `scanned_emails.csv` | your last scan (date, folder, sender, subject, body) |
| `predicted_emails.csv` | the verdicts for that scan |
| `my_corrections.csv` | your labels |
| `model_metrics.json`, `pipeline_config.json` | last training results and choices |
| `token.pickle` | your Gmail sign-in |

## Troubleshooting

| Problem | Fix |
|---|---|
| `RefreshError: invalid_grant` | Your saved sign-in expired. The app deletes it and asks you to sign in again. |
| `'credentials.json' not found` | Follow [Google sign-in](#google-sign-in) and put the file next to `main.py`. |
| `No trained model yet` | Train one in the **Train model** tab (needs CSVs in `Data/`). |
| VS Code says `"joblib" could not be resolved` | VS Code is using a different Python. Ctrl+Shift+P → **Python: Select Interpreter** → the one you installed the requirements into. |
| `ModuleNotFoundError` when running the importer with `-I` | Use `-P` instead: same protection, but it still finds your installed libraries. |

## Credits

- Datasets: Jose Nazario's phishing corpus, TREC 2006/2007 Public Spam Corpora, CEAS 2008.
- Modern phishing samples: [phishing_pot](https://github.com/rf-peixoto/phishing_pot) by
  rf-peixoto (CC BY-NC 4.0).
