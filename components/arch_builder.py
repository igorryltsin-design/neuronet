"""
NetworkArchitectureBuilder — интерактивный конструктор архитектуры.
Перенесён из оригинала с обновлёнными цветами темы Obsidian Pro.
"""
import tkinter as tk
from tkinter import messagebox
import customtkinter as ctk
from theme import (
    BG_CARD, BG_SURFACE, BG_HOVER, BORDER_SUBTLE,
    ACCENT_PRIMARY, SUCCESS, ERROR, TEXT_H1, TEXT_MUTED, TEXT_BODY,
    font_section, font_body, font_small,
)

_CANVAS_BG     = '#16161a'
_NODE_INPUT    = SUCCESS           # '#10b981'
_NODE_HIDDEN   = ACCENT_PRIMARY    # '#6366f1'
_NODE_OUTPUT   = ERROR             # '#ef4444'
_NODE_SELECTED = '#f59e0b'         # amber


class NetworkArchitectureBuilder(ctk.CTkFrame):
    """Интерактивный конструктор архитектуры нейронной сети."""

    def __init__(self, master=None, **kwargs):
        kwargs.setdefault('fg_color', BG_CARD)
        kwargs.setdefault('corner_radius', 12)
        super().__init__(master, **kwargs)

        self.layers = [4, 3, 1]
        self.selected_layer = None
        self.canvas_width = 680
        self.canvas_height = 360
        self._setup_ui()

    def _setup_ui(self):
        # ── канвас ────────────────────────────────────────────────────────
        self.canvas = tk.Canvas(
            self,
            width=self.canvas_width, height=self.canvas_height,
            bg=_CANVAS_BG, highlightthickness=0,
        )
        self.canvas.pack(pady=12, padx=16, fill='both', expand=True)
        self.canvas.bind('<Button-1>', self._on_canvas_click)

        # ── панель управления ─────────────────────────────────────────────
        ctrl = ctk.CTkFrame(self, fg_color=BG_SURFACE, corner_radius=8)
        ctrl.pack(fill='x', padx=16, pady=(0, 8))

        btn_row = ctk.CTkFrame(ctrl, fg_color='transparent')
        btn_row.pack(side='left', padx=12, pady=8)

        self._add_btn = ctk.CTkButton(
            btn_row, text='+ Слой', command=self.add_layer,
            width=100, height=32,
            fg_color=ACCENT_PRIMARY, hover_color='#4f46e5',
            font=font_body(),
        )
        self._add_btn.pack(side='left', padx=4)

        self._del_btn = ctk.CTkButton(
            btn_row, text='− Слой', command=self.remove_layer,
            width=100, height=32,
            fg_color='#374151', hover_color='#4b5563',
            font=font_body(),
        )
        self._del_btn.pack(side='left', padx=4)

        # слайдер нейронов
        slider_row = ctk.CTkFrame(ctrl, fg_color='transparent')
        slider_row.pack(side='left', padx=12, pady=8, fill='x', expand=True)

        ctk.CTkLabel(slider_row, text='Нейронов:', font=font_small(), text_color=TEXT_MUTED).pack(side='left', padx=4)

        self.neuron_slider = ctk.CTkSlider(
            slider_row, from_=1, to=20,
            command=self._update_neurons_slider,
            width=160, button_color=ACCENT_PRIMARY, progress_color=ACCENT_PRIMARY,
        )
        self.neuron_slider.pack(side='left', padx=8)
        self.neuron_slider.set(3)

        self.neuron_entry = ctk.CTkEntry(
            slider_row, width=58, font=ctk.CTkFont(size=14, weight='bold'),
        )
        self.neuron_entry.pack(side='left')
        self.neuron_entry.insert(0, '3')
        self.neuron_entry.bind('<Return>', self._update_neurons_entry)
        self.neuron_entry.bind('<FocusOut>', self._update_neurons_entry)

        # функция активации
        act_row = ctk.CTkFrame(ctrl, fg_color='transparent')
        act_row.pack(side='right', padx=12, pady=8)

        ctk.CTkLabel(act_row, text='Активация:', font=font_small(), text_color=TEXT_MUTED).pack(side='left', padx=4)
        self.activation_var = ctk.StringVar(value='Sigmoid')
        self.activation_menu = ctk.CTkOptionMenu(
            act_row,
            values=['Sigmoid', 'ReLU', 'Tanh', 'LeakyReLU', 'Linear'],
            variable=self.activation_var,
            width=130, height=32,
            fg_color='#374151', button_color='#4b5563',
            dropdown_fg_color=BG_SURFACE,
        )
        self.activation_menu.pack(side='left', padx=4)

        # ── строка инфо ────────────────────────────────────────────────────
        self._info_label = ctk.CTkLabel(
            self, text='', font=font_small(), text_color=TEXT_MUTED, justify='left',
        )
        self._info_label.pack(pady=(0, 8), padx=16, anchor='w')

        self.draw_network()

    # ── отрисовка ─────────────────────────────────────────────────────────
    def draw_network(self):
        self.canvas.delete('all')
        num_layers = len(self.layers)
        cw = self.canvas_width
        ch = self.canvas_height
        layer_spacing = cw / (num_layers + 1)
        self.layer_coords = []

        for li, n_neurons in enumerate(self.layers):
            x = layer_spacing * (li + 1)
            if li == 0:
                color, label = _NODE_INPUT, 'Вход'
            elif li == num_layers - 1:
                color, label = _NODE_OUTPUT, 'Выход'
            else:
                color, label = _NODE_HIDDEN, f'Скрытый {li}'
            if li == self.selected_layer:
                color = _NODE_SELECTED

            MAX_DRAW = 18
            if n_neurons <= MAX_DRAW:
                draw_indices = list(range(n_neurons))
                ns = min(46, ch / (n_neurons + 1))
                start_y = (ch - ns * n_neurons) / 2
                draw_positions = [start_y + ns * (i + 0.5) for i in range(n_neurons)]
            else:
                draw_indices = list(range(9)) + [-1] + list(range(n_neurons - 9, n_neurons))
                ss = min(38, ch / (MAX_DRAW + 2))
                sy = (ch - ss * (MAX_DRAW + 1)) / 2
                draw_positions = [sy + ss * (i + 1) for i in range(9)]
                draw_positions.append(sy + ss * 10)
                draw_positions += [sy + ss * (11 + i) for i in range(9)]

            layer_neurons = []
            for i, idx in enumerate(draw_indices):
                y = draw_positions[i]
                if idx == -1:
                    self.canvas.create_text(x, y, text='···', fill='#64748b', font=('Arial', 12, 'bold'))
                    continue
                r = 14
                self.canvas.create_oval(
                    x - r, y - r, x + r, y + r,
                    fill=color, outline='#cbd5e1', width=1.5,
                    tags=f'layer_{li}',
                )
                layer_neurons.append((x, y))

            # метка слоя
            self.canvas.create_text(
                x, 18, text=f'{label}\n{n_neurons}',
                fill='#94a3b8', font=('Arial', 9, 'bold'), anchor='n',
            )
            self.layer_coords.append({
                'x': x, 'neurons': layer_neurons,
                'count': n_neurons, 'label': label,
            })

        # рёбра
        for i in range(len(self.layer_coords) - 1):
            l1, l2 = self.layer_coords[i], self.layer_coords[i + 1]
            for x1, y1 in l1['neurons']:
                for x2, y2 in l2['neurons']:
                    self.canvas.create_line(x1, y1, x2, y2, fill='#334155', width=1, tags='conn')
        # поднять узлы
        for i in range(num_layers):
            self.canvas.tag_raise(f'layer_{i}')

        self._update_info()

    def _on_canvas_click(self, event):
        for li, ldata in enumerate(self.layer_coords):
            if abs(event.x - ldata['x']) < 38:
                self.selected_layer = li
                n = self.layers[li]
                self.neuron_slider.set(min(n, 20))
                self.neuron_entry.delete(0, tk.END)
                self.neuron_entry.insert(0, str(n))
                self.draw_network()
                return

    def _update_neurons_slider(self, value):
        if self.selected_layer is not None:
            n = int(value)
            self.layers[self.selected_layer] = n
            self.neuron_entry.delete(0, tk.END)
            self.neuron_entry.insert(0, str(n))
            self.draw_network()

    def _update_neurons_entry(self, _=None):
        if self.selected_layer is not None:
            try:
                n = max(1, min(1000, int(self.neuron_entry.get())))
            except ValueError:
                return
            self.layers[self.selected_layer] = n
            self.neuron_slider.set(min(n, 20))
            self.draw_network()
            self.focus_set()

    def add_layer(self):
        if len(self.layers) >= 8:
            messagebox.showwarning('Ограничение', 'Максимум 6 скрытых слоёв!')
            return
        self.layers.insert(-1, 3)
        self.selected_layer = len(self.layers) - 2
        self.neuron_slider.set(3)
        self.neuron_entry.delete(0, tk.END)
        self.neuron_entry.insert(0, '3')
        self.draw_network()

    def remove_layer(self):
        if self.selected_layer is None:
            messagebox.showinfo('Информация', 'Выберите слой для удаления')
            return
        if self.selected_layer in (0, len(self.layers) - 1):
            messagebox.showwarning('Ошибка', 'Нельзя удалить входной или выходной слой!')
            return
        if len(self.layers) <= 3:
            messagebox.showwarning('Ошибка', 'Должен быть хотя бы один скрытый слой!')
            return
        self.layers.pop(self.selected_layer)
        self.selected_layer = None
        self.draw_network()

    def _update_info(self):
        arch = ' → '.join(str(n) for n in self.layers)
        params = sum(self.layers[i] * self.layers[i + 1] for i in range(len(self.layers) - 1))
        self._info_label.configure(
            text=f'Архитектура: {arch}    Параметров: {params:,}'
        )

    def get_architecture(self) -> dict:
        return {
            'num_inputs': self.layers[0],
            'hidden_layers': len(self.layers) - 2,
            'num_neurons': self.layers[1:-1],
            'num_outputs': self.layers[-1],
            'activation': self.activation_var.get(),
        }

    def count_parameters(self) -> int:
        return sum(self.layers[i] * self.layers[i + 1] for i in range(len(self.layers) - 1))
