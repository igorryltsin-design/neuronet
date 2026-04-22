"""
QuickstartPanel — домашняя панель / быстрый старт.
"""
import os
import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk
import numpy as np

from state import AppState
from panels.base_panel import BasePanel
from components.card import Card
from components.metric_badge import MetricBadge
from theme import (
    BG_SURFACE, BG_CARD, TEXT_H1, TEXT_MUTED, TEXT_BODY,
    ACCENT_PRIMARY, SUCCESS, SUCCESS_DARK, WARNING, ERROR,
    BORDER_SUBTLE, font_hero, font_title, font_body, font_small, font_section,
)


_EXAMPLES = [
    ('XOR',   'xor',  '2 входа → 1 выход. Нелинейная классификация.', ACCENT_PRIMARY),
    ('AND',   'and',  '2 входа → 1 выход. Логическое И.',              SUCCESS),
    ('OR',    'or',   '2 входа → 1 выход. Логическое ИЛИ.',            SUCCESS),
    ('XNOR',  'xnor', '2 входа → 1 выход. Исключающее ИЛИ-НЕ.',       WARNING),
    ('NAND',  'nand', '2 входа → 1 выход. И-НЕ.',                     WARNING),
    ('MAJ3',  'maj3', '3 входа → 1 выход. Мажоритарная функция.',      ACCENT_PRIMARY),
]


class QuickstartPanel(BasePanel):
    def __init__(self, master, state: AppState, nav_to_training_fn, arch_builder_ref,
                 train_panel_ref_getter=None, **kwargs):
        self._nav_to_training = nav_to_training_fn
        self._arch_builder_ref = arch_builder_ref
        self._train_panel_getter = train_panel_ref_getter
        super().__init__(master, state, **kwargs)

    def _build_ui(self):
        # скроллируемая область
        scroll = ctk.CTkScrollableFrame(self, fg_color='transparent')
        scroll.pack(fill='both', expand=True, padx=0, pady=0)

        # ── Hero ──────────────────────────────────────────────────────────
        hero = ctk.CTkFrame(scroll, fg_color='transparent')
        hero.pack(fill='x', padx=24, pady=(24, 16))

        ctk.CTkLabel(
            hero, text='NeuroNet Studio',
            font=font_hero(), text_color=TEXT_H1,
        ).pack(anchor='w')
        ctk.CTkLabel(
            hero,
            text='Интерактивное обучение нейронных сетей. Начните с примера или загрузите свои данные.',
            font=font_body(), text_color=TEXT_MUTED,
        ).pack(anchor='w', pady=(4, 0))

        # ── Метрики состояния ─────────────────────────────────────────────
        badges_row = ctk.CTkFrame(scroll, fg_color='transparent')
        badges_row.pack(fill='x', padx=24, pady=(0, 16))

        self._badge_model = MetricBadge(badges_row, 'Модель', '—', color=ACCENT_PRIMARY)
        self._badge_model.pack(side='left', padx=(0, 10), fill='x', expand=True)

        self._badge_acc = MetricBadge(badges_row, 'Лучшая точность', '—', color=SUCCESS)
        self._badge_acc.pack(side='left', padx=(0, 10), fill='x', expand=True)

        self._badge_hist = MetricBadge(badges_row, 'Запусков обучения', '0', color=WARNING)
        self._badge_hist.pack(side='left', fill='x', expand=True)

        # ── Логические примеры ────────────────────────────────────────────
        ex_card = Card(scroll, title='Логические примеры', subtitle='Нажмите → автозаполнение')
        ex_card.pack(fill='x', padx=24, pady=(0, 12))

        grid = ctk.CTkFrame(ex_card.body, fg_color='transparent')
        grid.pack(fill='x')

        for col, (name, key, desc, color) in enumerate(_EXAMPLES):
            cell = ctk.CTkFrame(
                grid, fg_color=BG_CARD, corner_radius=10,
                border_width=1, border_color=BORDER_SUBTLE,
            )
            cell.grid(row=0, column=col, padx=6, pady=4, sticky='nsew')
            grid.columnconfigure(col, weight=1)

            ctk.CTkLabel(cell, text=name, font=ctk.CTkFont(size=15, weight='bold'),
                         text_color=color).pack(pady=(12, 2))
            ctk.CTkLabel(cell, text=desc, font=font_small(), text_color=TEXT_MUTED,
                         wraplength=130).pack(padx=8, pady=(0, 8))
            ctk.CTkButton(
                cell, text='Загрузить',
                fg_color=color, hover_color=color,
                height=30, corner_radius=6,
                command=lambda k=key: self._load_example(k),
            ).pack(pady=(0, 12), padx=12, fill='x')

        # ── Spiral ────────────────────────────────────────────────────────
        spiral_card = Card(scroll, title='Нелинейный пример: Spiral')
        spiral_card.pack(fill='x', padx=24, pady=(0, 12))
        b = spiral_card.body

        ctk.CTkLabel(b, text='2 входа → 2 скрытых слоя → 1 выход. Двухклассовая спираль.',
                     font=font_body(), text_color=TEXT_MUTED).pack(anchor='w')
        ctk.CTkButton(
            b, text='Загрузить Spiral', height=36,
            fg_color=SUCCESS, hover_color=SUCCESS_DARK, width=200,
            command=lambda: self._load_example('spiral'),
        ).pack(pady=(8, 0))

        # ── Сохранение/загрузка модели ────────────────────────────────────
        model_card = Card(scroll, title='Управление моделью')
        model_card.pack(fill='x', padx=24, pady=(0, 24))
        mb = model_card.body

        btn_row = ctk.CTkFrame(mb, fg_color='transparent')
        btn_row.pack(fill='x')

        self._save_btn = ctk.CTkButton(
            btn_row, text='Сохранить модель', height=38, width=180,
            fg_color='#374151', hover_color='#4b5563',
            command=self._save_model,
        )
        self._save_btn.pack(side='left', padx=(0, 10))

        self._load_btn = ctk.CTkButton(
            btn_row, text='Загрузить модель', height=38, width=180,
            fg_color=ACCENT_PRIMARY, hover_color='#4f46e5',
            command=self._load_model,
        )
        self._load_btn.pack(side='left')

    def _register_observers(self):
        self._state.subscribe('model_changed', self._refresh_badges)
        self._state.subscribe('training_finished', self._refresh_badges)
        self._state.subscribe('history_updated', self._refresh_badges)

    def _refresh_badges(self, **_):
        s = self._state
        if s.perceptron is not None:
            layers = s.perceptron.layers
            arch = ' → '.join(str(n) for n in layers)
            self._badge_model.update_value(arch)
        else:
            self._badge_model.update_value('—')

        best = s.best_accuracy_so_far
        self._badge_acc.update_value(f'{best:.1f}%' if best > 0 else '—')
        self._badge_hist.update_value(str(len(s.training_history)))

    def on_panel_shown(self):
        self._refresh_badges()

    # ── Примеры ───────────────────────────────────────────────────────────

    def _load_example(self, example_type: str):
        datasets = {
            'xor':  ['0,0,0,0,0','0,0,0,1,1','0,0,1,0,1','0,0,1,1,0',
                     '0,1,0,0,1','0,1,0,1,0','0,1,1,0,0','0,1,1,1,1'],
            'and':  ['0,0,0','0,1,0','1,0,0','1,1,1'],
            'or':   ['0,0,0','0,1,1','1,0,1','1,1,1'],
            'xnor': ['0,0,1','0,1,0','1,0,0','1,1,1'],
            'nand': ['0,0,1','0,1,1','1,0,1','1,1,0'],
            'maj3': ['0,0,0,0','0,0,1,0','0,1,0,0','0,1,1,1',
                     '1,0,0,0','1,0,1,1','1,1,0,1','1,1,1,1'],
        }
        s = self._state
        Perceptron = s.perceptron.__class__ if s.perceptron else None
        if Perceptron is None:
            try:
                import sys
                Perceptron = sys.modules.get('perceptron_core', None)
                if Perceptron is None:
                    from perceptron_core import Perceptron
            except ImportError:
                messagebox.showerror('Ошибка', 'perceptron_core не найден')
                return

        base_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'working_code')

        if example_type == 'spiral':
            lines = self._generate_spiral()
            path = self._save_dataset('spiral', lines, base_dir)
            inputs, outputs, hidden = 2, 1, [8, 8]
            activation = 'tanh'
            epochs_d, lr_d = '1500', '0.05'
        else:
            lines = datasets[example_type]
            path = self._save_dataset(example_type, lines, base_dir)
            inputs = len(lines[0].split(',')) - 1
            outputs = 1
            hidden = [4] if inputs <= 3 else [6]
            activation = 'tanh' if example_type in ('xor', 'xnor', 'maj3') else 'sigmoid'
            epochs_d = '1200' if example_type in ('xor', 'xnor', 'maj3') else '700'
            lr_d = '0.08' if example_type in ('xor', 'xnor', 'maj3') else '0.1'

        # Обновить архитектуру
        ab = self._arch_builder_ref
        ab.layers = [inputs] + hidden + [outputs]
        ab.activation_var.set(activation.capitalize() if activation else 'Sigmoid')
        ab.draw_network()

        # Создать модель
        s.perceptron = Perceptron(inputs, len(hidden), hidden, outputs, activation=activation)
        s.last_train_file = path
        s.notify('model_changed')

        # Заполнить поля обучения через панель обучения
        tp = self._train_panel_getter() if self._train_panel_getter else None
        if tp:
            tp.set_training_params(path=path, lr=lr_d, epochs=epochs_d,
                                   val_ratio='0.25', patience='80')

        messagebox.showinfo(
            'Пример загружен',
            f'Пример {example_type.upper()} готов.\nФайл: {path}',
        )
        self._nav_to_training()

    @staticmethod
    def _save_dataset(name: str, lines: list, base_dir: str) -> str:
        os.makedirs(base_dir, exist_ok=True)
        path = os.path.join(base_dir, f'generated_{name}.txt')
        with open(path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        return path

    @staticmethod
    def _generate_spiral(points_per_class=120, noise=0.08) -> list:
        lines = []
        rng = np.random.default_rng(42)
        for cls in range(2):
            for i in range(points_per_class):
                r = i / points_per_class
                t = cls * np.pi + 4 * np.pi * r + rng.normal(0, noise)
                x = r * np.sin(t)
                y = r * np.cos(t)
                lines.append(f'{x:.6f},{y:.6f},{cls}')
        rng.shuffle(lines)
        return lines

    # ── Модель ────────────────────────────────────────────────────────────

    def _save_model(self):
        s = self._state
        if s.perceptron is None:
            messagebox.showwarning('Нет модели', 'Сначала создайте и обучите сеть.')
            return
        fn = filedialog.asksaveasfilename(
            defaultextension='.pkl',
            filetypes=[('Pickle', '*.pkl'), ('Все файлы', '*.*')],
            initialfile='perceptron_model.pkl',
        )
        if not fn:
            return
        try:
            s.perceptron.save(fn)
            s.last_model_path = fn
            messagebox.showinfo('Сохранено', f'Модель сохранена:\n{fn}')
        except Exception as e:
            messagebox.showerror('Ошибка', str(e))

    def _load_model(self):
        s = self._state
        fn = filedialog.askopenfilename(
            filetypes=[('Pickle', '*.pkl'), ('Все файлы', '*.*')],
        )
        if not fn:
            return
        try:
            from perceptron_core import Perceptron
            s.perceptron = Perceptron.load(fn)
            s.last_model_path = fn
            ab = self._arch_builder_ref
            ab.layers = list(s.perceptron.layers)
            ab.draw_network()
            s.notify('model_changed')
            messagebox.showinfo('Загружено', f'Модель загружена:\n{fn}')
        except Exception as e:
            messagebox.showerror('Ошибка', str(e))
