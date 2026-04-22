"""
InferencePanel — одиночный инференс с историей последних результатов.
"""
import tkinter as tk
from tkinter import messagebox
import customtkinter as ctk
import numpy as np

from state import AppState
from panels.base_panel import BasePanel
from components.card import Card
from services.data_service import DataService
from theme import (
    TEXT_H1, TEXT_MUTED, TEXT_BODY,
    ACCENT_PRIMARY, SUCCESS, ERROR,
    BG_CARD, BORDER_SUBTLE,
    font_title, font_body, font_small, font_large, font_mono,
)


class InferencePanel(BasePanel):
    def __init__(self, master, state: AppState, **kwargs):
        self._history: list = []
        super().__init__(master, state, **kwargs)

    def _build_ui(self):
        scroll = ctk.CTkScrollableFrame(self, fg_color='transparent')
        scroll.pack(fill='both', expand=True, padx=0, pady=0)

        ctk.CTkLabel(scroll, text='Инференс', font=font_title(), text_color=TEXT_H1).pack(
            anchor='w', padx=24, pady=(20, 12),
        )

        # ── Ввод ──────────────────────────────────────────────────────────
        input_card = Card(scroll, title='Входные данные', subtitle='Введите значения через запятую')
        input_card.pack(fill='x', padx=24, pady=(0, 12))
        ib = input_card.body

        self._input_entry = ctk.CTkEntry(
            ib, placeholder_text='Например: 0, 1, 0, 1',
            height=42, font=ctk.CTkFont(size=14),
        )
        self._input_entry.pack(fill='x', pady=(0, 8))
        self._input_entry.bind('<Return>', lambda _: self._run())

        ctk.CTkButton(
            ib, text='Получить предсказание', height=40,
            font=ctk.CTkFont(size=14, weight='bold'),
            fg_color=ACCENT_PRIMARY, hover_color='#4f46e5',
            command=self._run,
        ).pack(fill='x')

        # ── Результат ─────────────────────────────────────────────────────
        result_card = Card(scroll, title='Результат')
        result_card.pack(fill='x', padx=24, pady=(0, 12))
        rb = result_card.body

        self._result_lbl = ctk.CTkLabel(
            rb, text='—', font=font_large(), text_color=SUCCESS,
            justify='left',
        )
        self._result_lbl.pack(anchor='w')

        # ── История последних 5 ───────────────────────────────────────────
        hist_card = Card(scroll, title='Последние 5 запросов')
        hist_card.pack(fill='x', padx=24, pady=(0, 24))
        self._hist_body = hist_card.body

        self._hist_items: list[ctk.CTkLabel] = []
        for _ in range(5):
            lbl = ctk.CTkLabel(
                self._hist_body, text='',
                font=font_mono(), text_color=TEXT_MUTED,
                anchor='w', justify='left',
            )
            lbl.pack(fill='x', pady=1)
            self._hist_items.append(lbl)

    def _run(self):
        s = self._state
        if s.perceptron is None:
            messagebox.showwarning('Нет модели', 'Сначала создайте и обучите модель.')
            return

        raw = self._input_entry.get().strip()
        try:
            vals = [float(x.strip()) for x in raw.split(',') if x.strip()]
        except ValueError:
            messagebox.showerror('Ошибка', 'Введите числа через запятую.')
            return
        if len(vals) != s.perceptron.num_inputs:
            messagebox.showerror(
                'Размер входа', f'Ожидалось {s.perceptron.num_inputs}, получено {len(vals)}',
            )
            return

        data = [vals]
        if s.normalize and s.norm_stats:
            data = DataService.apply_norm(data, *s.norm_stats)

        result = np.array(s.perceptron.feed_forward(np.array(data[0], dtype=float))).reshape(-1)
        lines = []
        for i, v in enumerate(result):
            lines.append(f'Выход {i + 1}: {float(v):.6f}  →  {round(float(v))}')
        result_text = '\n'.join(lines)
        self._result_lbl.configure(text=result_text, text_color=SUCCESS)

        # Добавить в историю
        entry = f'{raw}  →  {", ".join(f"{v:.4f}" for v in result)}'
        self._history.insert(0, entry)
        self._history = self._history[:5]
        for i, lbl in enumerate(self._hist_items):
            lbl.configure(text=self._history[i] if i < len(self._history) else '')
