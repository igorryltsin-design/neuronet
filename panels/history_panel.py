"""
HistoryPanel — история обучений с таблицей и экспортом.
"""
import csv
from tkinter import filedialog, messagebox, ttk
import tkinter as tk
import customtkinter as ctk

from state import AppState
from panels.base_panel import BasePanel
from components.card import Card
from theme import (
    TEXT_H1, TEXT_MUTED, ERROR, ERROR_DARK, WARNING, WARNING_DARK,
    font_title, font_small,
    apply_treeview_style,
)

_COLUMNS = ('Дата', 'Архитектура', 'Epochs', 'LR', 'Batch', 'Seed', 'Acc', 'Loss', 'ValAcc', 'ValLoss')
_WIDTHS  = (130,    220,           70,        70,   60,     60,     80,    80,     80,       80)


class HistoryPanel(BasePanel):
    def _build_ui(self):
        ctk.CTkLabel(self, text='История обучений', font=font_title(), text_color=TEXT_H1).pack(
            anchor='w', padx=24, pady=(20, 12),
        )

        # ── Таблица ───────────────────────────────────────────────────────
        table_card = Card(self, title='Записи')
        table_card.pack(fill='both', expand=True, padx=24, pady=(0, 12))
        tb = table_card.body

        style = ttk.Style()
        apply_treeview_style(style)

        frame = tk.Frame(tb, bg='#1e1e22')
        frame.pack(fill='both', expand=True)

        self._tree = ttk.Treeview(
            frame, columns=_COLUMNS, show='headings',
            style='Obsidian.Treeview', height=16,
        )
        for col, w in zip(_COLUMNS, _WIDTHS):
            self._tree.heading(col, text=col)
            self._tree.column(col, width=w, minwidth=50)

        vsb = ttk.Scrollbar(frame, orient='vertical', command=self._tree.yview)
        hsb = ttk.Scrollbar(frame, orient='horizontal', command=self._tree.xview)
        self._tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        self._tree.grid(row=0, column=0, sticky='nsew')
        vsb.grid(row=0, column=1, sticky='ns')
        hsb.grid(row=1, column=0, sticky='ew')
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)

        self._tree.bind('<<TreeviewSelect>>', self._on_select)

        # ── Кнопки ───────────────────────────────────────────────────────
        btn_row = ctk.CTkFrame(self, fg_color='transparent')
        btn_row.pack(fill='x', padx=24, pady=(0, 16))

        ctk.CTkButton(
            btn_row, text='Очистить историю', height=36, width=180,
            fg_color=ERROR, hover_color=ERROR_DARK,
            command=self._clear_history,
        ).pack(side='left', padx=(0, 10))

        ctk.CTkButton(
            btn_row, text='Экспорт в CSV', height=36, width=160,
            fg_color=WARNING, hover_color=WARNING_DARK,
            command=self._export_history,
        ).pack(side='left')

        # ── Деталь записи ─────────────────────────────────────────────────
        self._detail_lbl = ctk.CTkLabel(
            self, text='', font=font_small(), text_color=TEXT_MUTED,
            justify='left', anchor='w',
        )
        self._detail_lbl.pack(fill='x', padx=24, pady=(0, 8))

    def _register_observers(self):
        self._state.subscribe('history_updated', self._on_history_updated)

    def _on_history_updated(self, entry=None, **_):
        if entry is None:
            return
        s = self._state

        def _fmt_opt(v, fmt='{:.2f}%'):
            return fmt.format(v) if v is not None else '—'

        self._tree.insert(
            '', 0,
            values=(
                entry['date'],
                entry['architecture'],
                entry['epochs'],
                entry['learning_rate'],
                entry['batch_size'] if entry['batch_size'] is not None else '—',
                entry['seed'] if entry['seed'] is not None else '—',
                _fmt_opt(entry['accuracy']),
                f"{entry['error']:.4f}",
                _fmt_opt(entry.get('val_accuracy')),
                f"{entry['val_error']:.4f}" if entry.get('val_error') is not None else '—',
            ),
        )

    def _on_select(self, _=None):
        sel = self._tree.selection()
        if not sel:
            return
        vals = self._tree.item(sel[0], 'values')
        if vals:
            detail = '  |  '.join(f'{c}: {v}' for c, v in zip(_COLUMNS, vals))
            self._detail_lbl.configure(text=detail)

    def on_panel_shown(self):
        """Перестроить таблицу при открытии панели."""
        # На случай если записи были добавлены до создания панели
        for row in self._tree.get_children():
            self._tree.delete(row)
        s = self._state
        for entry in reversed(s.training_history):
            def _fmt_opt(v, fmt='{:.2f}%'):
                return fmt.format(v) if v is not None else '—'
            self._tree.insert(
                '', 0,
                values=(
                    entry['date'], entry['architecture'],
                    entry['epochs'], entry['learning_rate'],
                    entry.get('batch_size', '—'), entry.get('seed', '—'),
                    _fmt_opt(entry['accuracy']),
                    f"{entry['error']:.4f}",
                    _fmt_opt(entry.get('val_accuracy')),
                    f"{entry['val_error']:.4f}" if entry.get('val_error') is not None else '—',
                ),
            )

    def _clear_history(self):
        s = self._state
        if messagebox.askyesno('Подтверждение', 'Очистить всю историю?'):
            s.training_history.clear()
            for row in self._tree.get_children():
                self._tree.delete(row)

    def _export_history(self):
        s = self._state
        if not s.training_history:
            messagebox.showinfo('', 'История пуста.')
            return
        fn = filedialog.asksaveasfilename(
            defaultextension='.csv', filetypes=[('CSV', '*.csv')],
        )
        if not fn:
            return
        try:
            with open(fn, 'w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=s.training_history[0].keys())
                w.writeheader()
                w.writerows(s.training_history)
            messagebox.showinfo('Готово', f'Экспортировано: {fn}')
        except Exception as e:
            messagebox.showerror('Ошибка', str(e))
