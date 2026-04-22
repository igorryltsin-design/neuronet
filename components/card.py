"""
Card — приподнятая карточка-контейнер с заголовком (опционально).
"""
import customtkinter as ctk
from theme import (
    BG_CARD, BORDER_SUBTLE, TEXT_H1, TEXT_MUTED,
    font_section, font_small
)


class Card(ctk.CTkFrame):
    """Карточка с необязательным заголовком и разделителем."""

    def __init__(self, master, title: str = '', subtitle: str = '', **kwargs):
        kwargs.setdefault('fg_color', BG_CARD)
        kwargs.setdefault('corner_radius', 12)
        kwargs.setdefault('border_width', 1)
        kwargs.setdefault('border_color', BORDER_SUBTLE)
        super().__init__(master, **kwargs)

        self._content_frame = None

        if title:
            header = ctk.CTkFrame(self, fg_color='transparent')
            header.pack(fill='x', padx=16, pady=(12, 0))

            ctk.CTkLabel(
                header, text=title, font=font_section(),
                text_color=TEXT_H1, anchor='w',
            ).pack(side='left', anchor='w')

            if subtitle:
                ctk.CTkLabel(
                    header, text=subtitle, font=font_small(),
                    text_color=TEXT_MUTED, anchor='e',
                ).pack(side='right', anchor='e')

            # разделитель
            ctk.CTkFrame(
                self, height=1, fg_color=BORDER_SUBTLE,
                corner_radius=0,
            ).pack(fill='x', padx=0, pady=(8, 0))

        self._content_frame = ctk.CTkFrame(self, fg_color='transparent')
        self._content_frame.pack(fill='both', expand=True, padx=14, pady=(10, 14))

    @property
    def body(self) -> ctk.CTkFrame:
        """Внутренний фрейм для размещения виджетов."""
        return self._content_frame
