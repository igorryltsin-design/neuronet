"""
DreamingPanel — Neural Dreaming (обратная генерация).
"""
import threading
import time
import tkinter as tk
from tkinter import messagebox
import customtkinter as ctk
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from state import AppState
from panels.base_panel import BasePanel
from components.card import Card
from theme import (
    TEXT_H1, TEXT_MUTED, WARNING,
    BG_CARD, font_title, font_body, font_small,
    apply_plot_theme,
)


class DreamingPanel(BasePanel):
    def _build_ui(self):
        ctk.CTkLabel(self, text='Neural Dreaming', font=font_title(), text_color=TEXT_H1).pack(
            anchor='w', padx=24, pady=(20, 4),
        )
        ctk.CTkLabel(
            self,
            text='Генерация входного вектора, максимально активирующего выбранный класс.',
            font=font_small(), text_color=TEXT_MUTED,
        ).pack(anchor='w', padx=24, pady=(0, 12))

        # ── Управление ────────────────────────────────────────────────────
        ctrl_card = Card(self, title='Параметры')
        ctrl_card.pack(fill='x', padx=24, pady=(0, 12))
        cb = ctrl_card.body

        row = ctk.CTkFrame(cb, fg_color='transparent')
        row.pack(fill='x')

        def _lbl_entry(parent, label, default, width=70):
            ctk.CTkLabel(parent, text=label, font=font_small(), text_color=TEXT_MUTED).pack(side='left', padx=(0, 4))
            e = ctk.CTkEntry(parent, width=width, height=30)
            e.insert(0, default)
            e.pack(side='left', padx=(0, 16))
            return e

        self._class_entry = _lbl_entry(row, 'Класс:', '0', 60)
        self._steps_entry = _lbl_entry(row, 'Шаги:', '200')
        self._lr_entry    = _lbl_entry(row, 'LR:', '0.1', 60)

        ctk.CTkButton(
            row, text='Сгенерировать', height=34,
            fg_color=WARNING, hover_color='#d97706',
            command=self._run_dreaming,
        ).pack(side='right')

        # ── Канвас ────────────────────────────────────────────────────────
        chart_card = Card(self, title='Визуализация')
        chart_card.pack(fill='both', expand=True, padx=24, pady=(0, 20))

        self._dream_fig = Figure(figsize=(6, 4), dpi=100)
        self._dream_ax  = self._dream_fig.add_subplot(111)
        apply_plot_theme(self._dream_fig, [self._dream_ax])

        self._dream_canvas = FigureCanvasTkAgg(self._dream_fig, chart_card.body)
        self._dream_canvas.get_tk_widget().pack(fill='both', expand=True)

    # ── Запуск ────────────────────────────────────────────────────────────

    def _run_dreaming(self):
        s = self._state
        if s.perceptron is None:
            messagebox.showerror('Ошибка', 'Сначала создайте и обучите сеть!')
            return
        try:
            target_class = int(self._class_entry.get().strip())
            steps = int(self._steps_entry.get().strip())
            lr = float(self._lr_entry.get().strip())
        except ValueError:
            messagebox.showerror('Ошибка', 'Проверьте параметры: класс/шаги/lr.')
            return
        if not 0 <= target_class < s.perceptron.num_outputs:
            messagebox.showerror('Ошибка', f'Класс должен быть 0..{s.perceptron.num_outputs - 1}')
            return
        if steps < 1 or lr <= 0:
            messagebox.showerror('Ошибка', 'Шаги >= 1, lr > 0')
            return
        threading.Thread(
            target=self._dream_thread, args=(target_class, steps, lr), daemon=True,
        ).start()

    def _dream_thread(self, target_class, steps, lr):
        s = self._state
        inp_size = s.perceptron.layers[0]
        curr = np.random.uniform(0, 1, inp_size)
        for step in range(steps):
            grad = s.perceptron.compute_input_gradient(curr, target_class)
            curr += lr * grad
            curr = np.clip(curr, 0, 1)
            if step % 5 == 0:
                self.after(0, lambda img=curr.copy(), st=step: self._update_viz(img, st))
                time.sleep(0.01)
        self.after(0, lambda img=curr.copy(), st=steps: self._update_viz(img, st, done=True))

    def _update_viz(self, img_data, step, done=False):
        self._dream_ax.clear()
        apply_plot_theme(self._dream_fig, [self._dream_ax])
        size = len(img_data)
        side = int(np.sqrt(size))
        if side * side == size:
            self._dream_ax.imshow(img_data.reshape(side, side), cmap='viridis', vmin=0, vmax=1)
        else:
            self._dream_ax.bar(range(size), img_data, color=WARNING)
            self._dream_ax.set_ylim(0, 1)
        self._dream_ax.set_title(f'Step {step}', color='#f1f5f9')
        self._dream_canvas.draw()
        if done:
            messagebox.showinfo('Готово', f'Класс {self._class_entry.get()} сгенерирован!')
