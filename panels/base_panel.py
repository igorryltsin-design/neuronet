"""
BasePanel — базовый класс для всех панелей контента.
"""
import customtkinter as ctk
from state import AppState
from theme import BG_SURFACE


class BasePanel(ctk.CTkFrame):
    def __init__(self, master, state: AppState, **kwargs):
        kwargs.setdefault('fg_color', BG_SURFACE)
        kwargs.setdefault('corner_radius', 0)
        super().__init__(master, **kwargs)
        self._state = state
        self._build_ui()
        self._register_observers()

    def _build_ui(self):
        raise NotImplementedError

    def _register_observers(self):
        pass  # переопределить для подписки на события AppState

    def on_panel_shown(self):
        """Вызывается при показе панели (можно переопределить)."""
        pass
