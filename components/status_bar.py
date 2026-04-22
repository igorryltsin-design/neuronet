"""
StatusBar — нижняя строка состояния приложения.
"""
import customtkinter as ctk
from theme import BG_SIDEBAR, TEXT_MUTED, TEXT_BODY, ACCENT_PRIMARY, font_small, BORDER_SUBTLE


class StatusBar(ctk.CTkFrame):
    def __init__(self, master, **kwargs):
        kwargs.setdefault('fg_color', BG_SIDEBAR)
        kwargs.setdefault('height', 28)
        kwargs.setdefault('corner_radius', 0)
        super().__init__(master, **kwargs)
        self.pack_propagate(False)

        # Левый блок — статус модели
        self._model_label = ctk.CTkLabel(
            self, text='Модель: не создана',
            font=font_small(), text_color=TEXT_MUTED,
        )
        self._model_label.pack(side='left', padx=16, pady=0)

        # Разделитель
        ctk.CTkFrame(self, width=1, fg_color=BORDER_SUBTLE).pack(side='left', fill='y', pady=4)

        # Центр — прогресс / сообщение
        self._msg_label = ctk.CTkLabel(
            self, text='',
            font=font_small(), text_color=TEXT_BODY,
        )
        self._msg_label.pack(side='left', padx=16, pady=0)

        # Правый блок — эпоха
        self._epoch_label = ctk.CTkLabel(
            self, text='',
            font=font_small(), text_color=TEXT_MUTED, anchor='e',
        )
        self._epoch_label.pack(side='right', padx=16, pady=0)

    def set_model(self, text: str, ok: bool = True):
        color = ACCENT_PRIMARY if ok else TEXT_MUTED
        self._model_label.configure(text=text, text_color=color)

    def set_message(self, text: str):
        self._msg_label.configure(text=text)

    def set_epoch(self, text: str):
        self._epoch_label.configure(text=text)
