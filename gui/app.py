"""Builds the main window: header, status bar and the three tabs, then starts the app."""
import os
import tkinter as tk

import ttkbootstrap as tb

from config import APP_TITLE, FETCHED_FILE
from detector.predict import predict_emails
from gui import shared
from gui.inbox_tab import build_inbox_tab, show_details, show_results
from gui.performance_tab import draw_performance
from gui.train_tab import build_train_tab


def setup_gui():
    shared.create_window()
    try:
        shared.root.state('zoomed')   # start maximized (Windows)
    except tk.TclError:
        pass
    shared.root.style.configure("Treeview", rowheight=30, font=("Segoe UI", 10))
    shared.root.style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"))
    shared.root.style.configure("TNotebook.Tab", padding=(18, 8), font=("Segoe UI", 10))

    header = tb.Frame(shared.root, bootstyle="primary", padding=(22, 14))
    header.pack(fill='x')
    tb.Label(header, text=APP_TITLE, font=("Segoe UI", 18, "bold"), bootstyle="inverse-primary").pack(side='left')
    shared.header_status = tk.StringVar()
    tb.Label(header, textvariable=shared.header_status, font=("Segoe UI", 10), bootstyle="inverse-primary").pack(side='right')

    statusbar = tb.Frame(shared.root, padding=(14, 6))
    statusbar.pack(side='bottom', fill='x')
    shared.status_var = tk.StringVar(value="Ready")
    tb.Label(statusbar, textvariable=shared.status_var, bootstyle="secondary").pack(side='left')
    shared.progress = tb.Progressbar(statusbar, mode='indeterminate', bootstyle="primary", length=220)
    # (packed only while busy: see set_busy)
    tb.Separator(shared.root).pack(side='bottom', fill='x')

    shared.notebook = tb.Notebook(shared.root)
    shared.notebook.pack(fill='both', expand=True, padx=14, pady=(12, 8))
    inbox_tab = tb.Frame(shared.notebook, padding=16)
    shared.perf_tab = tb.Frame(shared.notebook, padding=16)
    shared.train_tab = tb.Frame(shared.notebook, padding=16)
    shared.notebook.add(inbox_tab, text="Inbox scan")
    shared.notebook.add(shared.perf_tab, text="Model performance")
    shared.notebook.add(shared.train_tab, text="Train model")

    build_inbox_tab(inbox_tab)
    build_train_tab(shared.train_tab)
    draw_performance()
    shared.update_header()
    show_details(None)

    # Show the last scan straight away (from the saved emails, no Gmail connection needed)
    if os.path.exists(FETCHED_FILE):
        try:
            show_results(predict_emails(), "Showing your last scan. Click 'Scan emails' to check for new emails.")
        except Exception:
            pass
    shared.root.mainloop()
