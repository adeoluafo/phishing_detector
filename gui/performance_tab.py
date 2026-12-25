"""The "Model performance" tab: confusion matrix and scores from the last training run."""
import matplotlib.pyplot as plt
import numpy as np
import ttkbootstrap as tb
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.metrics import ConfusionMatrixDisplay

from config import MODELS
from detector.training import load_metrics
from gui import shared


def draw_performance():
    for w in shared.perf_tab.winfo_children():
        w.destroy()
    m = load_metrics()
    if m is None:
        box = tb.Frame(shared.perf_tab)
        box.pack(expand=True)
        tb.Label(box, text="No test results yet", font=("Segoe UI", 14, "bold")).pack()
        tb.Label(box, text="Train a model in the 'Train model' tab. Its test results will appear here.",
                 bootstyle="secondary").pack(pady=(6, 12))
        tb.Button(box, text="Go to Train model", bootstyle="primary",
                  command=lambda: shared.notebook.select(shared.train_tab)).pack()
        return

    left = tb.Frame(shared.perf_tab)
    left.pack(side='left', fill='both', expand=True)
    tb.Label(left, text="Confusion matrix", font=("Segoe UI", 12, "bold")).pack(anchor='w')
    tb.Label(left, text=f"How the model did on {m['test_emails']:,} test emails it never saw during training. "
                        "Top-left and bottom-right are correct answers.",
             bootstyle="secondary", wraplength=560, justify='left').pack(anchor='w', pady=(2, 6))
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    fig.patch.set_facecolor(shared.COLORS.bg)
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

    right = tb.Frame(shared.perf_tab, padding=(30, 0, 0, 0))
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
        "\nLabel at least 10 emails with 'Mark as phishing / Mark as safe' to see accuracy on YOUR inbox."
    )).pack(anchor='w')
