"""
VisualizationPanel — граф сети, тепловые карты весов, гистограммы.
Все графики встроены в панель (без plt.show()).
"""
from tkinter import messagebox
import customtkinter as ctk
import numpy as np
import networkx as nx
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.collections import LineCollection

from state import AppState
from panels.base_panel import BasePanel
from components.card import Card
from theme import (
    TEXT_H1, TEXT_MUTED, TEXT_BODY,
    ACCENT_PRIMARY, SUCCESS, ERROR, WARNING,
    BG_CARD, BG_SURFACE, BORDER_SUBTLE,
    font_title, font_body, font_small,
    apply_plot_theme,
)


class VisualizationPanel(BasePanel):
    def _build_ui(self):
        ctk.CTkLabel(self, text='Визуализация', font=font_title(), text_color=TEXT_H1).pack(
            anchor='w', padx=24, pady=(20, 12),
        )

        # ── Кнопки режимов ────────────────────────────────────────────────
        btn_row = ctk.CTkFrame(self, fg_color='transparent')
        btn_row.pack(fill='x', padx=24, pady=(0, 12))

        self._mode_btns = {}
        modes = [
            ('graph',    'Граф сети',          ACCENT_PRIMARY),
            ('heatmap',  'Тепловая карта весов', WARNING),
            ('histogram','Распределение весов', SUCCESS),
        ]
        for key, label, color in modes:
            b = ctk.CTkButton(
                btn_row, text=label, height=36, width=180,
                fg_color=color, hover_color=color,
                command=lambda k=key: self._show_viz(k),
            )
            b.pack(side='left', padx=(0, 8))
            self._mode_btns[key] = b

        # ── Холст ─────────────────────────────────────────────────────────
        self._viz_card = Card(self, title='')
        self._viz_card.pack(fill='both', expand=True, padx=24, pady=(0, 20))
        self._viz_frame = self._viz_card.body
        self._current_canvas = None

        # Подсказка
        self._placeholder = ctk.CTkLabel(
            self._viz_frame,
            text='Выберите режим визуализации выше\n(нужна созданная и обученная сеть)',
            font=font_body(), text_color=TEXT_MUTED,
        )
        self._placeholder.pack(expand=True)

    def _show_viz(self, mode: str):
        s = self._state
        if s.perceptron is None:
            messagebox.showwarning('Нет сети', 'Сначала создайте и обучите сеть.')
            return

        # Очистить старый контент
        for w in self._viz_frame.winfo_children():
            w.destroy()
        self._current_canvas = None

        if mode == 'graph':
            self._draw_network_graph()
        elif mode == 'heatmap':
            self._draw_heatmap()
        elif mode == 'histogram':
            self._draw_histogram()

    # ── Граф сети ─────────────────────────────────────────────────────────

    def _draw_network_graph(self):
        s = self._state
        layers = s.perceptron.layers
        num_layers = len(layers)
        MAX_VIZ = 20

        G = nx.Graph()
        pos = {}
        layer_indices = []
        for i, sz in enumerate(layers):
            idx = list(range(sz)) if sz <= MAX_VIZ else list(range(10)) + list(range(sz - 10, sz))
            layer_indices.append(idx)

        for i, indices in enumerate(layer_indices):
            for j_idx, j in enumerate(indices):
                name = f'L{i}N{j}'
                G.add_node(name)
                pos[name] = (i * 2, -(len(indices) - 1) / 2 + j_idx)

        fig = Figure(figsize=(10, 5.5), dpi=100)
        ax = fig.add_subplot(111)
        apply_plot_theme(fig, [ax])

        node_colors = []
        for i, indices in enumerate(layer_indices):
            color = SUCCESS if i == 0 else (ERROR if i == num_layers - 1 else ACCENT_PRIMARY)
            node_colors.extend([color] * len(indices))

        weights = s.perceptron.weights
        lines, colors, widths = [], [], []
        for i in range(num_layers - 1):
            lw = weights[i]
            for j in layer_indices[i]:
                for k in layer_indices[i + 1]:
                    w = lw[k][j]
                    lines.append([pos[f'L{i}N{j}'], pos[f'L{i+1}N{k}']])
                    colors.append(ACCENT_PRIMARY if w > 0 else ERROR)
                    widths.append(0.4 + min(abs(w), 4))

        if lines:
            lc = LineCollection(lines, colors=colors, linewidths=widths, alpha=0.4, zorder=1)
            ax.add_collection(lc)
            ax.autoscale()

        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                               node_size=600, edgecolors='#ffffff33', linewidths=1)
        ax.set_title('Архитектура нейронной сети', color='#f1f5f9', fontsize=14, fontweight='bold')
        ax.axis('off')

        self._embed_fig(fig)

    # ── Тепловые карты ────────────────────────────────────────────────────

    def _draw_heatmap(self):
        s = self._state
        weights = s.perceptron.weights
        n = len(weights)
        fig = Figure(figsize=(max(4 * n, 8), 4.5), dpi=100)
        for idx, w in enumerate(weights):
            ax = fig.add_subplot(1, n, idx + 1)
            apply_plot_theme(fig, [ax])
            im = ax.imshow(w, cmap='coolwarm', aspect='auto')
            ax.set_title(f'Слой {idx} весов', color='#f1f5f9', fontsize=11)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout(pad=1.2)
        self._embed_fig(fig)

    # ── Гистограммы ───────────────────────────────────────────────────────

    def _draw_histogram(self):
        s = self._state
        weights = s.perceptron.weights
        n = len(weights)
        fig = Figure(figsize=(max(4 * n, 8), 3.5), dpi=100)
        for idx, w in enumerate(weights):
            ax = fig.add_subplot(1, n, idx + 1)
            apply_plot_theme(fig, [ax])
            ax.hist(w.flatten(), bins=30, color=ACCENT_PRIMARY, alpha=0.8)
            ax.set_title(f'Слой {idx} (распр.)', color='#f1f5f9', fontsize=11)
        fig.tight_layout(pad=1.2)
        self._embed_fig(fig)

    # ── Встраивание figure ────────────────────────────────────────────────

    def _embed_fig(self, fig):
        canvas = FigureCanvasTkAgg(fig, self._viz_frame)
        canvas.get_tk_widget().pack(fill='both', expand=True)
        canvas.draw()
        self._current_canvas = canvas
