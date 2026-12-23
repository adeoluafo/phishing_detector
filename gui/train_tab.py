"""The "Train model" tab: pick a model and training data, then train."""
import glob
import os
import tkinter as tk
from tkinter import messagebox, filedialog

import ttkbootstrap as tb

from config import ALL_DATASETS, DATA_DIR, FETCHED_FILE, MODELS
from detector.predict import predict_emails
from detector.training import load_pipeline_config, train_model
from gui import shared
from gui.inbox_tab import show_results
from gui.performance_tab import draw_performance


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
        train_model(model_type, path, shared.report)
        if os.path.exists(FETCHED_FILE):
            shared.report("Re-checking your last scanned emails with the new model…")
            return predict_emails()
        return None
    def done(df):
        draw_performance()
        shared.update_header()
        if df is not None:
            show_results(df)
        shared.notebook.select(shared.perf_tab)
        shared.status_var.set(f"Training complete: {MODELS[model_type][0]} on {os.path.basename(path)}")
    shared.run_in_background(task, done, "Starting training…")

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
    shared.busy_widgets.append(browse)
    tb.Label(step2, text="The file needs sender, subject, body and label columns (label 1 = phishing/spam, "
                         "0 = normal).", bootstyle="secondary", wraplength=480,
             justify='left').pack(anchor='w', pady=(8, 0))

    step3 = tb.Labelframe(parent, text=" 3.  Train ", padding=14)
    step3.pack(fill='x')
    train_btn = tb.Button(step3, text="Train model", bootstyle="success", width=16, command=start_training)
    train_btn.pack(side='left')
    shared.busy_widgets.append(train_btn)
    tb.Label(step3, text="Logistic Regression takes a few seconds; Random Forest and KNN can take several "
                         "minutes on the large files.", bootstyle="secondary").pack(side='left', padx=12)
