"""
MetricBadge — цветная плитка с заголовком и большим числом.
"""
import customtkinter as ctk
from theme import BG_CARD, TEXT_H1, TEXT_MUTED, BORDER_SUBTLE, font_large, font_small


class MetricBadge(ctk.CTkFrame):
    """Небольшая карточка метрики: метка + большое значение."""

    def __init__(self, master, label: str, value: str = '—',
                 color: str = '#6366f1', **kwargs):
        kwargs.setdefault('fg_color', BG_CARD)
        kwargs.setdefault('corner_radius', 10)
        kwargs.setdefault('border_width', 1)
        kwargs.setdefault('border_color', BORDER_SUBTLE)
        super().__init__(master, **kwargs)

        self._color = color

        # цветная полоска сверху
        ctk.CTkFrame(
            self, height=3, fg_color=color, corner_radius=0,
        ).pack(fill='x')

        ctk.CTkLabel(
            self, text=label, font=font_small(), text_color=TEXT_MUTED,
        ).pack(pady=(8, 0))

        self._value_label = ctk.CTkLabel(
            self, text=value, font=font_large(), text_color=color,
        )
        self._value_label.pack(pady=(2, 10))

    def update_value(self, value: str):
        self._value_label.configure(text=value)
