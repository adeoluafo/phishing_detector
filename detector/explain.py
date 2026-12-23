"""Explain a prediction: which words pushed one email towards (or away from) phishing."""


def phishing_class_index(model):
    """Which column of predict_proba is "phishing" (label 1)."""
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
