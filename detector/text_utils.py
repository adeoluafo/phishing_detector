"""Turn raw emails into the cleaned text the model reads."""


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
