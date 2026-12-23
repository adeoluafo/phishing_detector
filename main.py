"""Phishing Detection System: run this file to start the app.

    python main.py

Where things live:
    config.py      settings and file names
    detector/      the logic (text cleaning, training, Gmail, prediction); no window code
    gui/           the window and its three tabs
"""
import os


def main():
    # Work from the project folder, so the data and model files are found
    # wherever the app is started from.
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    from gui.app import setup_gui
    setup_gui()


if __name__ == "__main__":
    main()
