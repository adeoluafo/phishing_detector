"""The "Inbox scan" tab: scan a Gmail folder, the results table, and the details panel
with the "This is wrong / right" buttons."""
import tkinter as tk
from tkinter import messagebox

import ttkbootstrap as tb

from detector.corrections import find_correction, save_correction
from detector.gmail_client import fetch_emails
from detector.predict import predict_emails
from gui import shared

current_df = None          # results of the last scan, shown in this tab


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
        fetch_emails(n, shared.report, folder=folder_var.get().upper())
        shared.report("Analysing emails…")
        return predict_emails()
    shared.run_in_background(task, lambda df: show_results(df, f"Scan of {folder_var.get()} complete"), "Starting scan…")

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
        shared.status_var.set(status_text)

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
    shared.status_var.set(f"Saved. You've labelled {total} email(s); they're used the next time you train.")

def show_feedback(label):
    """Show what you said about this email before (if anything)."""
    if label is None:
        d_feedback.configure(text="Not labelled yet", foreground=shared.COLORS.secondary)
    elif label == 1:
        d_feedback.configure(text="You said: PHISHING", foreground=shared.COLORS.danger)
    else:
        d_feedback.configure(text="You said: NOT phishing", foreground=shared.COLORS.success)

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
        c.create_text(0, 10, text="No known words found.", anchor='w', fill=shared.COLORS.secondary)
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
            color = shared.COLORS.danger if score > 0 else shared.COLORS.success
            tag = "→ phishing" if score > 0 else "→ not phishing"
        else:
            color, tag = shared.COLORS.info, f"{abs(score) / top:.0%}"
        c.create_text(0, y + 11, text=word, anchor='w', font=("Segoe UI", 10), fill=shared.COLORS.fg)
        c.create_rectangle(label_w, y + 3, label_w + length, y + 19, fill=color, outline='')
        c.create_text(label_w + length + 8, y + 11, text=tag, anchor='w',
                      font=("Segoe UI", 9), fill=shared.COLORS.secondary)
        y += 26
    c.configure(height=y + 4)

def build_inbox_tab(parent):
    global count_var, folder_var, filter_var, search_var, summary_var, summary_label, tree, scan_btn
    toolbar = tb.Frame(parent)
    toolbar.pack(fill='x', pady=(0, 10))
    scan_btn = tb.Button(toolbar, text="Scan emails", bootstyle="primary", width=16, command=start_scan)
    scan_btn.pack(side='left')
    shared.busy_widgets.append(scan_btn)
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
    tree.tag_configure('safe', foreground=shared.COLORS.fg)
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
    words_canvas = tk.Canvas(panel, height=10, highlightthickness=0, bg=shared.COLORS.bg)
    words_canvas.pack(fill='x')
    words_canvas.bind('<Configure>', draw_word_bars)
    d_legend = tb.Label(panel, font=("Segoe UI", 8), bootstyle="secondary", wraplength=430, justify='left')
    d_legend.pack(anchor='w', pady=(4, 14))

    tb.Label(panel, text="Email preview", font=("Segoe UI", 11, "bold")).pack(anchor='w', pady=(0, 4))
    body_frame = tb.Frame(panel)
    body_frame.pack(fill='both', expand=True)
    d_body = tk.Text(body_frame, wrap='word', font=("Segoe UI", 9), relief='flat', height=8,
                     bg=shared.COLORS.light, fg=shared.COLORS.fg, padx=8, pady=6, state='disabled')
    sb = tb.Scrollbar(body_frame, orient='vertical', command=d_body.yview)
    d_body.configure(yscrollcommand=sb.set)
    sb.pack(side='right', fill='y')
    d_body.pack(fill='both', expand=True)
    return panel
