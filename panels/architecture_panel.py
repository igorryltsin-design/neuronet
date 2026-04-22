"""
ArchitecturePanel — панель конструктора архитектуры сети.
"""
from tkinter import messagebox
import customtkinter as ctk

from state import AppState
from panels.base_panel import BasePanel
from components.arch_builder import NetworkArchitectureBuilder
from components.card import Card
from theme import (
    TEXT_H1, TEXT_MUTED, ACCENT_PRIMARY, SUCCESS, SUCCESS_DARK,
    font_title, font_body, font_small,
)


class ArchitecturePanel(BasePanel):
    def __init__(self, master, state: AppState, **kwargs):
        self.arch_builder: NetworkArchitectureBuilder = None  # type: ignore
        super().__init__(master, state, **kwargs)

    def _build_ui(self):
        # ── Заголовок ─────────────────────────────────────────────────────
        hdr = ctk.CTkFrame(self, fg_color='transparent')
        hdr.pack(fill='x', padx=24, pady=(20, 8))
        ctk.CTkLabel(hdr, text='Конструктор архитектуры',
                     font=font_title(), text_color=TEXT_H1).pack(side='left', anchor='w')

        # ── Конструктор ───────────────────────────────────────────────────
        builder_card = Card(self, title='Схема сети', subtitle='Кликните по слою для выбора')
        builder_card.pack(fill='both', expand=True, padx=24, pady=(0, 12))

        self.arch_builder = NetworkArchitectureBuilder(builder_card.body)
        self.arch_builder.pack(fill='both', expand=True)

        # ── Кнопка создания ───────────────────────────────────────────────
        bottom = ctk.CTkFrame(self, fg_color='transparent')
        bottom.pack(fill='x', padx=24, pady=(0, 20))

        self._create_btn = ctk.CTkButton(
            bottom, text='Создать нейронную сеть',
            height=44, font=ctk.CTkFont(size=15, weight='bold'),
            fg_color=SUCCESS, hover_color=SUCCESS_DARK,
            command=self._create_network,
        )
        self._create_btn.pack(fill='x')

        self._status_lbl = ctk.CTkLabel(
            bottom, text='', font=font_small(), text_color=TEXT_MUTED,
        )
        self._status_lbl.pack(pady=(6, 0))

    def _create_network(self):
        from perceptron_core import Perceptron
        s = self._state
        arch = self.arch_builder.get_architecture()
        s.perceptron = Perceptron(
            num_inputs=arch['num_inputs'],
            hidden_layers=arch['hidden_layers'],
            num_neurons=arch['num_neurons'],
            num_outputs=arch['num_outputs'],
            activation=arch['activation'],
        )
        hidden = ' → '.join(str(n) for n in arch['num_neurons']) if arch['num_neurons'] else '—'
        txt = f"Сеть создана: {arch['num_inputs']} → {hidden} → {arch['num_outputs']}"
        self._status_lbl.configure(text=txt, text_color=SUCCESS)
        s.notify('model_changed')
