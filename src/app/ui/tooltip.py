import tkinter as tk
from tkinter import Toplevel, Label


class Tooltip:
    """
    Creates a tooltip for a given widget...
    """

    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tooltip_window = None
        self.widget.bind("<Enter>", self.show_tooltip)
        self.widget.bind("<Leave>", self.hide_tooltip)

    def show_tooltip(self, event=None):
        "Displays the tooltip window."
        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 5

        self.tooltip_window = Toplevel(self.widget)
        self.tooltip_window.wm_overrideredirect(True)
        self.tooltip_window.wm_geometry(f"+{x}+{y}")

        label = Label(self.tooltip_window, text=self.text, background="#ffffe0", relief="solid", borderwidth=1,
                      font=("tahoma", "8", "normal"))
        label.pack(padx=1, pady=1)

    def hide_tooltip(self, event=None):
        "Hides the tooltip window."
        if self.tooltip_window:
            self.tooltip_window.destroy()
        self.tooltip_window = None