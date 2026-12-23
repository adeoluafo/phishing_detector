"""What every tab uses: the main window, the header, the status bar, and running slow work.

The values below start as None and are filled in by gui/app.py when the window is built.
Use them as `shared.status_var` (not `from gui.shared import status_var`), so you
always get the current value rather than the None it started as.
"""
import threading
from tkinter import messagebox

import ttkbootstrap as tb

from config import APP_TITLE, MODELS
from detector.training import load_metrics

root = None            # the main window
COLORS = None          # the theme's colours (COLORS.danger, COLORS.success, ...)
header_status = None   # text on the right of the blue header
status_var = None      # text in the status bar at the bottom
progress = None        # the moving bar shown while busy
notebook = None        # the tabs
perf_tab = None        # the "Model performance" tab's frame
train_tab = None       # the "Train model" tab's frame
busy_widgets = []      # buttons to disable while something runs


def create_window():
    """Create the main (themed) window. Called once, by gui/app.py."""
    global root, COLORS
    root = tb.Window(title=APP_TITLE, themename="flatly", size=(1400, 860), minsize=(1100, 700))
    COLORS = root.style.colors
    return root


def report(text):
    """Thread-safe status bar update."""
    root.after(0, status_var.set, text)


def set_busy(busy, text=None):
    for w in busy_widgets:
        w.configure(state='disabled' if busy else 'normal')
    if busy:
        progress.pack(side='right')
        progress.start(12)
    else:
        progress.stop()
        progress.pack_forget()   # hide the bar when nothing is running
    if text:
        status_var.set(text)


def run_in_background(task, on_done, busy_text):
    """Run task() in a worker thread (so the window stays responsive), then on_done(result)."""
    set_busy(True, busy_text)

    def worker():
        try:
            result = task()
            root.after(0, on_done, result)
        except Exception as e:
            # Capture the message now: Python deletes 'e' when the except block ends.
            msg = f"{type(e).__name__}: {e}"
            root.after(0, lambda: (status_var.set("Something went wrong. See the error message."),
                                   messagebox.showerror("Error", msg)))
        finally:
            root.after(0, set_busy, False)
    threading.Thread(target=worker, daemon=True).start()


def update_header():
    m = load_metrics()
    if m:
        name = MODELS.get(m['model_type'], (m['model_type'],))[0]
        header_status.set(f"Model: {name}   ·   {m['accuracy']:.1%} test accuracy   ·   "
                          f"trained on {m['training_file']}")
    else:
        header_status.set("No model trained yet: open the 'Train model' tab")
