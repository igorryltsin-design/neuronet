"""
TestingPanel — тестирование модели + пакетный инференс.
"""
import csv
import os
import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk
import numpy as np

from state import AppState
from panels.base_panel import BasePanel
from components.card import Card
from components.metric_badge import MetricBadge
from services.data_service import DataService
from theme import (
    TEXT_H1, TEXT_MUTED, TEXT_BODY,
    ACCENT_PRIMARY, SUCCESS, SUCCESS_DARK, WARNING, ERROR,
    font_title, font_body, font_small, font_mono,
)


class TestingPanel(BasePanel):
    def _build_ui(self):
        scroll = ctk.CTkScrollableFrame(self, fg_color='transparent')
        scroll.pack(fill='both', expand=True, padx=0, pady=0)

        ctk.CTkLabel(scroll, text='Тестирование', font=font_title(), text_color=TEXT_H1).pack(
            anchor='w', padx=24, pady=(20, 12),
        )

        # ── Пакетный инференс ─────────────────────────────────────────────
        batch_card = Card(scroll, title='Пакетный инференс (без меток)')
        batch_card.pack(fill='x', padx=24, pady=(0, 12))
        bb = batch_card.body

        row = ctk.CTkFrame(bb, fg_color='transparent')
        row.pack(fill='x')
        ctk.CTkLabel(row, text='Файл входов:', font=font_small(), text_color=TEXT_MUTED, width=110).pack(side='left')
        self._inf_file_entry = ctk.CTkEntry(row, placeholder_text='inputs.txt', height=30)
        self._inf_file_entry.pack(side='left', fill='x', expand=True, padx=4)
        ctk.CTkButton(row, text='...', width=32, height=30,
                      fg_color='#374151', hover_color='#4b5563',
                      command=self._browse_inf).pack(side='left')

        ctk.CTkButton(
            bb, text='Предсказать → CSV', height=36,
            fg_color=WARNING, hover_color='#d97706',
            command=self._run_batch_inference,
        ).pack(anchor='w', pady=(8, 0))

        # ── Тестирование с метками ────────────────────────────────────────
        test_card = Card(scroll, title='Оценка качества (с метками)')
        test_card.pack(fill='x', padx=24, pady=(0, 12))
        tb = test_card.body

        row2 = ctk.CTkFrame(tb, fg_color='transparent')
        row2.pack(fill='x')
        ctk.CTkLabel(row2, text='Файл теста:', font=font_small(), text_color=TEXT_MUTED, width=110).pack(side='left')
        self._test_file_entry = ctk.CTkEntry(row2, placeholder_text='test.txt', height=30)
        self._test_file_entry.pack(side='left', fill='x', expand=True, padx=4)
        ctk.CTkButton(row2, text='...', width=32, height=30,
                      fg_color='#374151', hover_color='#4b5563',
                      command=self._browse_test).pack(side='left')

        btn_row = ctk.CTkFrame(tb, fg_color='transparent')
        btn_row.pack(fill='x', pady=(8, 0))
        ctk.CTkButton(btn_row, text='Запустить тест', height=36,
                      fg_color=ACCENT_PRIMARY, hover_color='#4f46e5',
                      command=self._run_test).pack(side='left', padx=(0, 10))
        ctk.CTkButton(btn_row, text='Экспорт предсказаний', height=36,
                      fg_color='#374151', hover_color='#4b5563',
                      command=self._export_predictions).pack(side='left')

        # Метрики
        badges = ctk.CTkFrame(tb, fg_color='transparent')
        badges.pack(fill='x', pady=(12, 0))
        self._b_acc  = MetricBadge(badges, 'Accuracy', '—', color=SUCCESS)
        self._b_acc.pack(side='left', padx=(0, 10), fill='x', expand=True)
        self._b_loss = MetricBadge(badges, 'Loss', '—', color=WARNING)
        self._b_loss.pack(side='left', padx=(0, 10), fill='x', expand=True)
        self._b_cnt  = MetricBadge(badges, 'Записей', '—', color=ACCENT_PRIMARY)
        self._b_cnt.pack(side='left', fill='x', expand=True)

        # Лог
        result_card = Card(scroll, title='Отчёт')
        result_card.pack(fill='x', padx=24, pady=(0, 24))
        self._result_text = ctk.CTkTextbox(
            result_card.body, height=240,
            font=font_mono(), text_color=TEXT_BODY,
        )
        self._result_text.pack(fill='both', expand=True)
        self._result_text.insert('1.0', 'Здесь появится отчёт после тестирования.')

    # ── Браузеры ──────────────────────────────────────────────────────────

    def _browse_test(self):
        fn = filedialog.askopenfilename(filetypes=[('Текстовые', '*.txt'), ('Все', '*.*')])
        if fn:
            self._test_file_entry.delete(0, tk.END)
            self._test_file_entry.insert(0, fn)

    def _browse_inf(self):
        fn = filedialog.askopenfilename(filetypes=[('Текстовые', '*.txt'), ('Все', '*.*')])
        if fn:
            self._inf_file_entry.delete(0, tk.END)
            self._inf_file_entry.insert(0, fn)

    # ── Тест ──────────────────────────────────────────────────────────────

    def _run_test(self):
        s = self._state
        if s.perceptron is None:
            messagebox.showwarning('Нет модели', 'Сначала создайте и обучите модель.')
            return

        from perceptron_core import Perceptron
        ok, msg, payload = DataService.validate_dataset(
            self._test_file_entry.get().strip(),
            s.perceptron.num_inputs, s.perceptron.num_outputs,
            Perceptron, s.data_format_inputs_first,
        )
        if not ok or payload is None:
            messagebox.showerror('Ошибка', msg)
            return

        test_data, test_labels = payload
        if s.normalize and s.norm_stats:
            mean, std = s.norm_stats
            test_data = DataService.apply_norm(test_data, mean, std)

        error, accuracy, predictions = s.perceptron.test(test_data, test_labels)
        norm_preds = []
        for p in predictions:
            if hasattr(p, 'tolist'):
                p = p.tolist()
            if isinstance(p, (list, tuple, np.ndarray)):
                norm_preds.append(list(np.array(p).reshape(-1)))
            else:
                norm_preds.append([p])
        s.last_test_predictions = norm_preds
        s.last_test_data = list(zip(test_data, test_labels))

        self._b_acc.update_value(f'{accuracy:.2f}%')
        self._b_loss.update_value(f'{error:.6f}')
        self._b_cnt.update_value(str(len(test_data)))

        report = (
            f'=== ОТЧЁТ ТЕСТА ===\n'
            f'Записей: {len(test_data)}\n'
            f'Loss: {error:.6f}\n'
            f'Accuracy: {accuracy:.2f}%\n\n'
            f'Совет: если низкое качество — измените LR и эпохи.\n'
        )
        self._result_text.delete('1.0', tk.END)
        self._result_text.insert('1.0', report)

    def _export_predictions(self):
        s = self._state
        if not s.last_test_predictions:
            messagebox.showinfo('Нет данных', 'Сначала запустите тест.')
            return
        fn = filedialog.asksaveasfilename(
            defaultextension='.csv',
            filetypes=[('CSV', '*.csv')],
            initialfile='test_predictions.csv',
        )
        if not fn:
            return
        with open(fn, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['inputs', 'expected', 'predicted'])
            for (inputs, labels), pred in zip(s.last_test_data, s.last_test_predictions):
                w.writerow([
                    ';'.join(f'{x:.6f}' for x in inputs),
                    ';'.join(f'{x:.6f}' for x in labels),
                    ';'.join(f'{x:.6f}' for x in pred),
                ])
        messagebox.showinfo('Готово', f'Сохранено: {fn}')

    # ── Пакетный инференс ─────────────────────────────────────────────────

    def _run_batch_inference(self):
        s = self._state
        if s.perceptron is None:
            messagebox.showwarning('Нет модели', 'Сначала создайте и обучите модель.')
            return
        path = self._inf_file_entry.get().strip()
        if not path or not os.path.exists(path):
            messagebox.showerror('Файл не найден', path or '(пусто)')
            return

        inputs = []
        try:
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    vals = [float(x.strip()) for x in line.split(',') if x.strip()]
                    if len(vals) != s.perceptron.num_inputs:
                        raise ValueError(f'Ожидалось {s.perceptron.num_inputs} входов, получено {len(vals)}')
                    inputs.append(vals)
        except Exception as e:
            messagebox.showerror('Ошибка чтения', str(e))
            return

        data = inputs
        if s.normalize and s.norm_stats:
            data = DataService.apply_norm(data, *s.norm_stats)

        outputs = [
            np.array(s.perceptron.feed_forward(np.array(row, dtype=float))).reshape(-1).tolist()
            for row in data
        ]

        fn = filedialog.asksaveasfilename(
            defaultextension='.csv', filetypes=[('CSV', '*.csv')], initialfile='inference.csv',
        )
        if not fn:
            return
        with open(fn, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['inputs', 'prediction'])
            for inp, out in zip(inputs, outputs):
                w.writerow([';'.join(str(x) for x in inp), ';'.join(f'{x:.6f}' for x in out)])
        messagebox.showinfo('Готово', f'Сохранено: {fn}')
