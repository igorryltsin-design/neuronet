"""
TooltipManager — всплывающие подсказки (перенесено из оригинала).
"""
import tkinter as tk
import customtkinter as ctk
from theme import BG_CARD, TEXT_BODY, BORDER_SUBTLE


class TooltipManager:
    def __init__(self, root):
        self.root = root
        self.tip_window = None
        self._after_id = None
        self._widget = None
        self._text = ''
        self._delay_ms = 350

    def attach(self, widget, text, delay_ms=350):
        if widget is None:
            return
        widget.bind('<Enter>', lambda e, w=widget, t=text, d=delay_ms: self._on_enter(w, t, d), add='+')
        widget.bind('<Leave>', lambda e: self.hide(), add='+')
        widget.bind('<ButtonPress>', lambda e: self.hide(), add='+')
        widget.bind('<FocusOut>', lambda e: self.hide(), add='+')

    def _on_enter(self, widget, text, delay_ms):
        self._widget = widget
        self._text = text
        self._delay_ms = max(0, int(delay_ms))
        self._schedule_show()

    def _schedule_show(self):
        self._cancel_pending()
        self._after_id = self.root.after(self._delay_ms, self._show)

    def _cancel_pending(self):
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None

    def _show(self):
        self._after_id = None
        if self._widget is None or not self._widget.winfo_exists():
            return
        self.hide()
        self.tip_window = tw = tk.Toplevel(self.root)
        tw.wm_overrideredirect(True)
        tw.attributes('-topmost', True)
        label = ctk.CTkLabel(
            tw,
            text=self._text,
            justify='left',
            fg_color=BG_CARD,
            text_color=TEXT_BODY,
            corner_radius=6,
            padx=10,
            pady=6,
            wraplength=320,
        )
        label.pack()
        self._position_tip()

    def _position_tip(self):
        if self.tip_window is None or self._widget is None:
            return
        tw = self.tip_window
        self.root.update_idletasks()
        tw.update_idletasks()
        x = self._widget.winfo_rootx() + 18
        y = self._widget.winfo_rooty() + self._widget.winfo_height() + 10
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        tw_w = tw.winfo_width()
        tw_h = tw.winfo_height()
        if x + tw_w > sw - 8:
            x = max(8, sw - tw_w - 8)
        if y + tw_h > sh - 8:
            y = max(8, self._widget.winfo_rooty() - tw_h - 8)
        tw.wm_geometry(f'+{x}+{y}')

    def hide(self):
        self._cancel_pending()
        if self.tip_window is not None:
            try:
                self.tip_window.destroy()
            except Exception:
                pass
            self.tip_window = None
