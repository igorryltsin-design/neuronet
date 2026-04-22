"""
TrainingPanel — обучение сети с живыми графиками.
Двухколоночный макет: параметры слева, графики справа.
"""
import time
import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from state import AppState
from panels.base_panel import BasePanel
from components.card import Card
from components.metric_badge import MetricBadge
from services.data_service import DataService
from services.training_service import TrainingService
from theme import (
    BG_SURFACE, BG_CARD, BORDER_SUBTLE,
    TEXT_H1, TEXT_MUTED, TEXT_BODY,
    ACCENT_PRIMARY, SUCCESS, SUCCESS_DARK, ERROR, ERROR_DARK, WARNING,
    CHART_TRAIN, CHART_VAL, CHART_ACC, CHART_BEST,
    font_title, font_body, font_small, font_section,
    apply_plot_theme,
)


class TrainingPanel(BasePanel):
    def __init__(self, master, state: AppState, training_svc: TrainingService,
                 arch_builder_ref, **kwargs):
        self._training_svc = training_svc
        self._arch_builder_ref = arch_builder_ref
        super().__init__(master, state, **kwargs)

    def _build_ui(self):
        main = ctk.CTkFrame(self, fg_color='transparent')
        main.pack(fill='both', expand=True, padx=0, pady=0)

        # ── Левая колонка (параметры) ─────────────────────────────────────
        left = ctk.CTkScrollableFrame(main, fg_color='transparent', width=380)
        left.pack(side='left', fill='y', padx=(20, 8), pady=16)

        ctk.CTkLabel(left, text='Обучение', font=font_title(), text_color=TEXT_H1).pack(
            anchor='w', pady=(0, 12),
        )

        # -- данные
        data_card = Card(left, title='Данные')
        data_card.pack(fill='x', pady=(0, 10))
        db = data_card.body

        self._train_file_entry = self._file_row(db, 'Train файл:', 'data.txt', self._browse_train)
        self._val_file_entry   = self._file_row(db, 'Val файл (опц.):', 'val.txt', self._browse_val)

        fmt_row = ctk.CTkFrame(db, fg_color='transparent')
        fmt_row.pack(fill='x', pady=(4, 0))
        ctk.CTkLabel(fmt_row, text='Формат:', font=font_small(), text_color=TEXT_MUTED).pack(side='left', padx=(0,6))
        self._data_format_var = ctk.StringVar(value='Входы -> Выходы')
        ctk.CTkOptionMenu(
            fmt_row, values=['Входы -> Выходы', 'Выходы -> Входы'],
            variable=self._data_format_var, width=180, height=30,
            fg_color='#374151', button_color='#4b5563',
            dropdown_fg_color=BG_SURFACE,
        ).pack(side='left')

        self._normalize_var = tk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            db, text='Нормализация (z-score)',
            variable=self._normalize_var, text_color=TEXT_MUTED, font=font_small(),
        ).pack(anchor='w', pady=(6, 0))

        # -- гиперпараметры
        hp_card = Card(left, title='Гиперпараметры')
        hp_card.pack(fill='x', pady=(0, 10))
        hb = hp_card.body

        grid = ctk.CTkFrame(hb, fg_color='transparent')
        grid.pack(fill='x')
        self._lr_entry     = self._param_block(grid, 0, 0, 'LR',       '0.1')
        self._epochs_entry = self._param_block(grid, 0, 1, 'Эпохи',    '1000')
        self._batch_entry  = self._param_block(grid, 1, 0, 'Батч',     '2')
        self._seed_entry   = self._param_block(grid, 1, 1, 'Seed',     '')
        self._delay_entry  = self._param_block(grid, 2, 0, 'Задержка мс', '0')

        # -- валидация
        val_card = Card(left, title='Валидация')
        val_card.pack(fill='x', pady=(0, 10))
        vb = val_card.body

        vrow = ctk.CTkFrame(vb, fg_color='transparent')
        vrow.pack(fill='x')
        ctk.CTkLabel(vrow, text='Доля val:', font=font_small(), text_color=TEXT_MUTED).pack(side='left', padx=(0,4))
        self._val_ratio_entry = ctk.CTkEntry(vrow, width=60, height=30)
        self._val_ratio_entry.insert(0, '0.2')
        self._val_ratio_entry.pack(side='left', padx=(0, 16))
        ctk.CTkLabel(vrow, text='Patience:', font=font_small(), text_color=TEXT_MUTED).pack(side='left', padx=(0,4))
        self._patience_entry = ctk.CTkEntry(vrow, width=60, height=30)
        self._patience_entry.insert(0, '20')
        self._patience_entry.pack(side='left')

        # -- производительность (свёрнуто по умолчанию)
        perf_card = Card(left, title='График и производительность')
        perf_card.pack(fill='x', pady=(0, 10))
        pb = perf_card.body

        prow = ctk.CTkFrame(pb, fg_color='transparent')
        prow.pack(fill='x')
        ctk.CTkLabel(prow, text='Сглаживание:', font=font_small(), text_color=TEXT_MUTED).pack(side='left', padx=(0,4))
        self._smooth_entry = ctk.CTkEntry(prow, width=50, height=28)
        self._smooth_entry.insert(0, '1')
        self._smooth_entry.pack(side='left', padx=(0, 10))

        self._log_scale_var = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(
            pb, text='Log шкала ошибки', variable=self._log_scale_var,
            text_color=TEXT_MUTED, font=font_small(),
            command=self._toggle_log_scale,
        ).pack(anchor='w', pady=(6, 2))

        frow = ctk.CTkFrame(pb, fg_color='transparent')
        frow.pack(fill='x', pady=(2, 0))
        self._fast_ui_var = tk.BooleanVar(value=True)
        ctk.CTkCheckBox(frow, text='Fast UI', variable=self._fast_ui_var,
                        text_color=TEXT_MUTED, font=font_small()).pack(side='left', padx=(0, 12))
        ctk.CTkLabel(frow, text='FPS:', font=font_small(), text_color=TEXT_MUTED).pack(side='left', padx=(0,4))
        self._fps_entry = ctk.CTkEntry(frow, width=45, height=28)
        self._fps_entry.insert(0, '5')
        self._fps_entry.pack(side='left')

        # -- автоподбор
        auto_card = Card(left, title='Автоподбор')
        auto_card.pack(fill='x', pady=(0, 10))
        ab = auto_card.body
        arow = ctk.CTkFrame(ab, fg_color='transparent')
        arow.pack(fill='x')
        ctk.CTkLabel(arow, text='Макс. конфиг.:', font=font_small(), text_color=TEXT_MUTED).pack(side='left', padx=(0,4))
        self._autotune_limit_entry = ctk.CTkEntry(arow, width=60, height=28)
        self._autotune_limit_entry.pack(side='left', padx=(0, 12))
        ctk.CTkLabel(arow, text='Лимит (с):', font=font_small(), text_color=TEXT_MUTED).pack(side='left', padx=(0,4))
        self._autotune_time_entry = ctk.CTkEntry(arow, width=60, height=28)
        self._autotune_time_entry.pack(side='left')

        # -- Кнопки
        self._start_btn = ctk.CTkButton(
            left, text='Начать обучение', height=44,
            font=ctk.CTkFont(size=14, weight='bold'),
            fg_color=ACCENT_PRIMARY, hover_color='#4f46e5',
            command=self._start_training,
        )
        self._start_btn.pack(fill='x', pady=(4, 6))

        self._autotune_btn = ctk.CTkButton(
            left, text='Автоподбор гиперпараметров', height=38,
            fg_color=SUCCESS, hover_color=SUCCESS_DARK,
            command=self._start_autotune,
        )
        self._autotune_btn.pack(fill='x', pady=(0, 6))

        self._stop_btn = ctk.CTkButton(
            left, text='Остановить', height=38,
            fg_color=ERROR, hover_color=ERROR_DARK,
            command=self._stop_training,
        )
        self._stop_btn.pack(fill='x', pady=(0, 8))

        # -- прогресс
        prog_card = Card(left, title='Прогресс')
        prog_card.pack(fill='x', pady=(0, 16))
        pgb = prog_card.body

        self._progress_bar = ctk.CTkProgressBar(
            pgb, height=8, fg_color='#2a2a2e', progress_color=ACCENT_PRIMARY,
        )
        self._progress_bar.pack(fill='x', pady=(0, 8))
        self._progress_bar.set(0)

        self._progress_lbl = ctk.CTkLabel(
            pgb, text='Готов к обучению',
            font=font_small(), text_color=TEXT_MUTED,
            justify='left', wraplength=330,
        )
        self._progress_lbl.pack(anchor='w')

        # ── Правая колонка (графики) ──────────────────────────────────────
        right = ctk.CTkFrame(main, fg_color='transparent')
        right.pack(side='right', fill='both', expand=True, padx=(8, 20), pady=16)

        chart_card = Card(right, title='Графики обучения')
        chart_card.pack(fill='both', expand=True)

        # Метрики
        badges_row = ctk.CTkFrame(chart_card.body, fg_color='transparent')
        badges_row.pack(fill='x', pady=(0, 8))
        self._b_loss = MetricBadge(badges_row, 'Loss', '—', color=CHART_TRAIN)
        self._b_loss.pack(side='left', padx=(0, 8), fill='x', expand=True)
        self._b_acc  = MetricBadge(badges_row, 'Accuracy', '—', color=CHART_ACC)
        self._b_acc.pack(side='left', padx=(0, 8), fill='x', expand=True)
        self._b_val  = MetricBadge(badges_row, 'Val Accuracy', '—', color=CHART_VAL)
        self._b_val.pack(side='left', fill='x', expand=True)

        # Matplotlib
        self._train_fig = Figure(figsize=(8, 5), dpi=100)
        self._ax_err = self._train_fig.add_subplot(211)
        self._ax_acc = self._train_fig.add_subplot(212, sharex=self._ax_err)
        apply_plot_theme(self._train_fig, [self._ax_err, self._ax_acc])
        self._ax_err.set_title('Ошибка обучения')
        self._ax_err.set_ylabel('MSE')
        self._ax_acc.set_title('Точность')
        self._ax_acc.set_xlabel('Эпоха')
        self._ax_acc.set_ylabel('Accuracy (%)')

        (self._err_line,)     = self._ax_err.plot([], [], color=CHART_TRAIN, linewidth=2, label='Train')
        (self._err_val_line,) = self._ax_err.plot([], [], color=CHART_VAL,   linewidth=1.5, linestyle='--', label='Val')
        (self._acc_line,)     = self._ax_acc.plot([], [], color=CHART_ACC,   linewidth=2, label='Train')
        (self._acc_val_line,) = self._ax_acc.plot([], [], color=CHART_VAL,   linewidth=1.5, linestyle='--', label='Val')
        self._best_line = self._ax_acc.axhline(0, color=CHART_BEST, linestyle=':', linewidth=1.5, label='Лучшая')

        self._ax_err.legend(facecolor=BG_CARD, edgecolor=BORDER_SUBTLE, labelcolor=TEXT_BODY, fontsize=9)
        self._ax_acc.legend(facecolor=BG_CARD, edgecolor=BORDER_SUBTLE, labelcolor=TEXT_BODY, fontsize=9)
        self._train_fig.tight_layout(pad=1.5)

        self._train_canvas = FigureCanvasTkAgg(self._train_fig, chart_card.body)
        self._train_canvas.get_tk_widget().pack(fill='both', expand=True)

        # Подсказка частоты обновления
        self._update_hint = ctk.CTkLabel(
            chart_card.body, text='',
            font=font_small(), text_color=TEXT_MUTED,
        )
        self._update_hint.pack(pady=(4, 0))

    # ── Вспомогательные строители ─────────────────────────────────────────

    def _file_row(self, parent, label, placeholder, browse_cmd):
        row = ctk.CTkFrame(parent, fg_color='transparent')
        row.pack(fill='x', pady=3)
        ctk.CTkLabel(row, text=label, font=font_small(), text_color=TEXT_MUTED, width=130).pack(side='left')
        entry = ctk.CTkEntry(row, placeholder_text=placeholder, height=30)
        entry.pack(side='left', fill='x', expand=True, padx=(4, 4))
        ctk.CTkButton(row, text='...', width=32, height=30,
                      fg_color='#374151', hover_color='#4b5563',
                      command=browse_cmd).pack(side='left')
        return entry

    def _param_block(self, parent, row, col, label, default):
        frame = ctk.CTkFrame(parent, fg_color='transparent')
        frame.grid(row=row, column=col, padx=6, pady=4, sticky='ew')
        parent.columnconfigure(col, weight=1)
        ctk.CTkLabel(frame, text=label, font=font_small(), text_color=TEXT_MUTED).pack(anchor='w')
        entry = ctk.CTkEntry(frame, height=30)
        if default:
            entry.insert(0, default)
        entry.pack(fill='x', pady=(2, 0))
        return entry

    # ── Браузеры файлов ───────────────────────────────────────────────────

    def _browse_train(self):
        fn = filedialog.askopenfilename(filetypes=[('Текстовые', '*.txt'), ('Все', '*.*')])
        if fn:
            self._train_file_entry.delete(0, tk.END)
            self._train_file_entry.insert(0, fn)

    def _browse_val(self):
        fn = filedialog.askopenfilename(filetypes=[('Текстовые', '*.txt'), ('Все', '*.*')])
        if fn:
            self._val_file_entry.delete(0, tk.END)
            self._val_file_entry.insert(0, fn)

    # ── Публичный метод для заполнения полей ─────────────────────────────

    def set_training_params(self, path='', lr='', epochs='', val_ratio='', patience=''):
        if path:
            self._train_file_entry.delete(0, tk.END)
            self._train_file_entry.insert(0, path)
        if lr:
            self._lr_entry.delete(0, tk.END)
            self._lr_entry.insert(0, lr)
        if epochs:
            self._epochs_entry.delete(0, tk.END)
            self._epochs_entry.insert(0, epochs)
        if val_ratio:
            self._val_ratio_entry.delete(0, tk.END)
            self._val_ratio_entry.insert(0, val_ratio)
        if patience:
            self._patience_entry.delete(0, tk.END)
            self._patience_entry.insert(0, patience)

    # ── Переключение масштаба ─────────────────────────────────────────────

    def _toggle_log_scale(self):
        self._ax_err.set_yscale('log' if self._log_scale_var.get() else 'linear')
        self._train_canvas.draw_idle()

    # ── Обучение ──────────────────────────────────────────────────────────

    def _start_training(self):
        s = self._state
        if s.perceptron is None:
            messagebox.showwarning('Нет модели', 'Сначала создайте нейронную сеть.')
            return
        if s.is_training:
            messagebox.showwarning('Уже идёт', 'Обучение уже запущено.')
            return

        try:
            file_path = self._train_file_entry.get().strip()
            lr = float(self._lr_entry.get().strip())
            epochs = int(self._epochs_entry.get().strip())
            batch_text = self._batch_entry.get().strip()
            batch_size = int(batch_text) if batch_text else s.batch_size_default
            if batch_size < 1:
                raise ValueError('Размер батча >= 1')
            seed_text = self._seed_entry.get().strip()
            seed_value = int(seed_text) if seed_text else None
            val_ratio = float(self._val_ratio_entry.get().strip() or '0.2')
            if not 0 < val_ratio < 1:
                raise ValueError('Доля валидации должна быть в (0, 1)')
            patience_text = self._patience_entry.get().strip()
            patience = int(patience_text) if patience_text else None
            smooth_text = self._smooth_entry.get().strip()
            s.smooth_window = max(1, int(float(smooth_text))) if smooth_text else 1
            s.use_log_error = bool(self._log_scale_var.get())
            s.fast_ui_mode = bool(self._fast_ui_var.get())
            try:
                fps = int(float(self._fps_entry.get().strip()))
                s.ui_target_fps = max(1, min(30, fps))
            except Exception:
                pass
            s.max_plot_points = 1000 if s.fast_ui_mode else 2000
            delay_text = self._delay_entry.get().strip()
            delay_val = float(delay_text) / 1000 if delay_text else 0.0
        except ValueError as e:
            messagebox.showerror('Ошибка', f'Проверьте параметры: {e}')
            return

        inputs_first = self._data_format_var.get() == 'Входы -> Выходы'
        s.data_format_inputs_first = inputs_first
        normalize = self._normalize_var.get()
        s.normalize = normalize
        s.validation_ratio = val_ratio
        s.patience_value = patience

        from perceptron_core import Perceptron
        exp_in = s.perceptron.num_inputs
        exp_out = s.perceptron.num_outputs

        ok, msg, payload = DataService.validate_dataset(
            file_path, exp_in, exp_out, Perceptron, inputs_first,
        )
        if not ok or payload is None:
            messagebox.showerror('Ошибка данных', msg)
            return
        train_data, train_labels = payload
        s.last_train_file = file_path

        val_data = val_labels = None
        val_path = self._val_file_entry.get().strip()
        if val_path:
            ok2, msg2, payload2 = DataService.validate_dataset(
                val_path, exp_in, exp_out, Perceptron, inputs_first,
            )
            if not ok2 or payload2 is None:
                messagebox.showerror('Ошибка валидации', msg2)
                return
            val_data, val_labels = payload2
            s.last_test_file = val_path
        else:
            train_data, train_labels, val_data, val_labels = DataService.split_train_val(
                train_data, train_labels, val_ratio,
            )

        effective_patience = patience
        if val_data is not None and patience is not None:
            min_val = max(8, s.perceptron.num_outputs * 4)
            if len(val_data) < min_val:
                effective_patience = None

        train_data, val_data, _, s.norm_stats = DataService.preprocess_datasets(
            train_data, val_data, None, normalize,
        )

        # Сброс графиков
        self._err_line.set_data([], [])
        self._acc_line.set_data([], [])
        self._err_val_line.set_data([], [])
        self._acc_val_line.set_data([], [])
        self._best_line.set_ydata([0, 0])
        self._ax_err.relim(); self._ax_err.autoscale_view()
        self._ax_acc.relim(); self._ax_acc.autoscale_view()
        self._train_canvas.draw_idle()

        s.total_epochs = epochs
        target_upd = 30 if s.fast_ui_mode else 80
        s.gui_update_every = max(1, epochs // max(1, target_upd)) if hasattr(s, 'gui_update_every') else 1
        s.__dict__['gui_update_every'] = max(1, epochs // max(1, target_upd))
        s.__dict__['train_start_time'] = time.time()

        self._progress_bar.set(0)
        self._progress_lbl.configure(text='Подготовка данных...')
        self._update_hint.configure(text=f'Обновление ~{s.__dict__.get("gui_update_every", 1)} эпох')

        self._training_svc.start(
            train_data, train_labels, val_data, val_labels,
            learning_rate=lr, epochs=epochs,
            patience=effective_patience, batch_size=batch_size,
            seed_value=seed_value, delay=delay_val,
            on_finished=self._on_training_finished,
            schedule_after=self.after,
            ui_tick_fn=self._update_gui,
        )

    def _stop_training(self):
        if not self._state.is_training:
            messagebox.showinfo('', 'Обучение не запущено.')
            return
        self._training_svc.stop()
        self._progress_lbl.configure(text='Запрошена остановка...')

    def _start_autotune(self):
        """Автоподбор гиперпараметров (перенесён из оригинала)."""
        s = self._state
        if s.perceptron is None:
            messagebox.showwarning('Нет модели', 'Сначала создайте нейронную сеть.')
            return
        if s.is_training:
            messagebox.showwarning('', 'Сначала остановите текущее обучение.')
            return

        try:
            base_lr = float(self._lr_entry.get().strip())
            base_epochs = int(self._epochs_entry.get().strip())
            val_ratio = float(self._val_ratio_entry.get().strip() or '0.2')
            if not 0 < val_ratio < 1:
                raise ValueError('Доля валидации должна быть в (0, 1)')
            patience = int(self._patience_entry.get().strip()) if self._patience_entry.get().strip() else None
            batch_size = int(self._batch_entry.get().strip()) if self._batch_entry.get().strip() else s.batch_size_default
            seed_value = int(self._seed_entry.get().strip()) if self._seed_entry.get().strip() else None
            max_configs_txt = self._autotune_limit_entry.get().strip()
            max_configs = int(max_configs_txt) if max_configs_txt else None
            time_limit_txt = self._autotune_time_entry.get().strip()
            time_limit = float(time_limit_txt) if time_limit_txt else None
        except ValueError as e:
            messagebox.showerror('Ошибка', str(e))
            return

        from perceptron_core import Perceptron
        arch = self._arch_builder_ref.get_architecture()
        inputs_first = self._data_format_var.get() == 'Входы -> Выходы'
        ok, msg, payload = DataService.validate_dataset(
            self._train_file_entry.get().strip(),
            arch['num_inputs'], arch['num_outputs'], Perceptron, inputs_first,
        )
        if not ok or payload is None:
            messagebox.showerror('Ошибка данных', msg)
            return
        train_data, train_labels = payload

        val_data = val_labels = None
        val_path = self._val_file_entry.get().strip()
        if val_path:
            ok2, msg2, payload2 = DataService.validate_dataset(val_path, arch['num_inputs'], arch['num_outputs'], Perceptron, inputs_first)
            if not ok2: messagebox.showerror('Ошибка', msg2); return
            val_data, val_labels = payload2
        else:
            train_data, train_labels, val_data, val_labels = DataService.split_train_val(train_data, train_labels, val_ratio)
        train_data, val_data, _, _ = DataService.preprocess_datasets(train_data, val_data, None, self._normalize_var.get())

        neurons = arch.get('num_neurons', [])
        if not neurons:
            neurons = [max(1, int(arch['num_inputs'] * 0.75))]
        neuron_variants = [
            neurons,
            [max(1, int(n * 0.7)) for n in neurons],
            [max(1, int(n * 1.3)) for n in neurons],
            neurons + [neurons[-1]],
        ]
        if len(neurons) > 1:
            neuron_variants.append(neurons[:-1])

        lr_grid = list(dict.fromkeys([base_lr, max(base_lr / 2, 0.0001), min(base_lr * 2, 1.0)]))
        ep_grid = list(dict.fromkeys([max(50, int(base_epochs * 0.5)), base_epochs]))
        configs = []
        for nv in neuron_variants:
            cfg = dict(arch); cfg['num_neurons'] = nv; cfg['hidden_layers'] = len(nv)
            for lr in lr_grid:
                for ep in ep_grid:
                    configs.append((cfg, lr, ep))

        s.is_training = True
        self._progress_bar.set(0)
        self._progress_lbl.configure(text='Запуск автоподбора...')

        import threading
        def worker():
            results = []
            activations = ['sigmoid', 'relu', 'tanh']
            total = len(configs) * len(activations)
            idx = 0
            start_t = time.time()
            for activation in activations:
                for cfg, lr, ep in configs:
                    if not s.is_training: break
                    idx += 1
                    if max_configs and idx > max_configs: break
                    if time_limit and time.time() - start_t > time_limit: break
                    self.after(0, lambda t=f'Автоподбор {idx}/{total}: LR={lr}, эпохи={ep}': self._progress_lbl.configure(text=t))
                    self.after(0, lambda p=idx/total: self._progress_bar.set(p))
                    try:
                        m = Perceptron(cfg['num_inputs'], cfg['hidden_layers'], cfg['num_neurons'], cfg['num_outputs'], activation=activation)
                        _, tr_accs, _, val_accs = m.train(train_data, train_labels, learning_rate=lr, epochs=ep, callback=None, val_data=val_data, val_labels=val_labels, batch_size=batch_size, seed=seed_value, shuffle=True, patience=patience)
                    except Exception: continue
                    tr_f = float(tr_accs[-1]) if tr_accs else 0.0
                    val_f = float(val_accs[-1]) if val_accs else None
                    metric = val_f if val_f is not None else tr_f
                    results.append((metric, cfg, lr, ep, tr_f, val_f, m, activation))

            results.sort(key=lambda x: x[0], reverse=True)

            def finish():
                s.is_training = False
                s.autotune_thread = None
                if not results:
                    self._progress_lbl.configure(text='Автоподбор без результата')
                    messagebox.showinfo('Автоподбор', 'Не найдено подходящих конфигураций')
                    return
                best_metric, best_cfg, best_lr, best_ep, best_tr, best_val, best_model, best_act = results[0]
                s.perceptron = best_model
                s.notify('model_changed')
                hidden_d = ' → '.join(str(n) for n in best_cfg['num_neurons'])
                arch_d = f"{best_cfg['num_inputs']} → {hidden_d} → {best_cfg['num_outputs']}"
                val_d = f'{best_val:.2f}%' if best_val is not None else 'n/a'
                summary = f'Лучший: {arch_d}\nАктивация: {best_act}\nLR={best_lr}, Эпохи={best_ep}\nTrain: {best_tr:.2f}% Val: {val_d}'
                self._progress_bar.set(1)
                self._progress_lbl.configure(text=summary)
                self._lr_entry.delete(0, tk.END); self._lr_entry.insert(0, str(best_lr))
                self._epochs_entry.delete(0, tk.END); self._epochs_entry.insert(0, str(best_ep))
                self._arch_builder_ref.layers = [best_cfg['num_inputs']] + list(best_cfg['num_neurons']) + [best_cfg['num_outputs']]
                self._arch_builder_ref.draw_network()
                TrainingService.add_to_history(s, arch_d, best_ep, best_lr, best_tr, 0, best_val, None, seed=seed_value, batch_size=batch_size)
                try: best_model.save('best_model_auto.pkl')
                except Exception: pass
                messagebox.showinfo('Автоподбор', summary)
            self.after(0, finish)

        s.autotune_thread = threading.Thread(target=worker, daemon=True)
        s.autotune_thread.start()

    # ── GUI update из тикера ──────────────────────────────────────────────

    def _update_gui(
        self, epoch, total_epochs, error, accuracy,
        val_error, val_accuracy, stopped=False,
    ):
        s = self._state
        if total_epochs <= 0:
            total_epochs = max(1, epoch)
        if not s.is_training and not stopped and epoch < total_epochs:
            return

        progress = max(0.0, min(1.0, epoch / total_epochs))
        s.best_accuracy_so_far = max(s.best_accuracy_so_far, float(accuracy))
        self._best_line.set_ydata([s.best_accuracy_so_far, s.best_accuracy_so_far])

        elapsed = time.time() - s.__dict__.get('train_start_time', time.time())
        eta = (elapsed / epoch) * (total_epochs - epoch) if epoch > 0 else 0

        def _fmt(sec):
            m, sc = divmod(int(max(0, sec)), 60)
            return f'{m:02d}:{sc:02d}'

        self._progress_bar.set(progress)
        txt = (
            f'Эпоха {epoch}/{total_epochs}\n'
            f'Ошибка: {error:.4f}  Точность: {accuracy:.2f}%\n'
            f'Лучшая: {s.best_accuracy_so_far:.2f}%\n'
            f'Время: {_fmt(elapsed)}  ETA: {_fmt(eta)}'
        )
        if val_error is not None and val_accuracy is not None:
            txt += f'\nVal: {val_accuracy:.2f}% (Лучший: {s.best_val_acc:.2f}%)'
        self._progress_lbl.configure(text=txt)

        # Обновить метрики-бейджи
        self._b_loss.update_value(f'{error:.4f}')
        self._b_acc.update_value(f'{accuracy:.1f}%')
        if val_accuracy is not None:
            self._b_val.update_value(f'{val_accuracy:.1f}%')

        # Перерисовка графиков
        gui_every = s.__dict__.get('gui_update_every', 1)
        force = stopped or epoch == total_epochs
        should_draw = force or epoch % max(1, gui_every) == 0
        min_interval = 1.0 / max(1, s.ui_target_fps)
        now = time.time()
        can_draw = force or (now - s._last_plot_draw_ts) >= min_interval

        if should_draw and can_draw and not s._plot_redraw_in_progress:
            s._plot_redraw_in_progress = True
            try:
                with s._lock:
                    te = list(s.train_errors)
                    ta = list(s.train_accuracies)
                    ve = list(s.val_errors)
                    va = list(s.val_accuracies)
                epochs_r = list(range(1, len(te) + 1))
                smoothed = DataService.moving_average(te, s.smooth_window)
                xs, ys = DataService.decimate_xy(epochs_r, smoothed, s.max_plot_points)
                self._err_line.set_data(xs, ys)
                axs, ays = DataService.decimate_xy(epochs_r, ta, s.max_plot_points)
                self._acc_line.set_data(axs, ays)
                self._ax_err.relim(); self._ax_err.autoscale_view()
                self._ax_acc.relim(); self._ax_acc.autoscale_view()
                if ve:
                    vs_e = DataService.moving_average(ve, s.smooth_window)
                    vxs, vys = DataService.decimate_xy(epochs_r[:len(vs_e)], vs_e, s.max_plot_points)
                    self._err_val_line.set_data(vxs, vys)
                if va:
                    vaxs, vays = DataService.decimate_xy(epochs_r[:len(va)], va, s.max_plot_points)
                    self._acc_val_line.set_data(vaxs, vays)
                self._ax_err.set_yscale('log' if s.use_log_error else 'linear')
                self._train_canvas.draw_idle()
                s._last_plot_draw_ts = now
            finally:
                s._plot_redraw_in_progress = False

        if epoch == total_epochs or stopped:
            s.is_training = False
            suffix = '\nОстановлено досрочно' if stopped and epoch < total_epochs else '\nОбучение завершено'
            self._progress_lbl.configure(text=txt + suffix)
            if epoch >= total_epochs:
                self._progress_bar.set(1)

    def _on_training_finished(self, success: bool, error_msg: str = None):
        s = self._state
        s.is_training = False
        s.training_thread = None

        if success:
            reason = s.training_stop_reason
            if reason == 'user_stop':
                self._progress_lbl.configure(text='Остановлено пользователем')
                return
            if reason == 'early_stop':
                self._progress_lbl.configure(text='Завершено по ранней остановке')
                return
            self._progress_lbl.configure(text='Обучение завершено!')
            if s.train_errors and s.train_accuracies and s.perceptron is not None:
                layers = s.perceptron.layers
                arch_d = f"{layers[0]} → {' → '.join(str(n) for n in layers[1:-1])} → {layers[-1]}"
                try:
                    lr_v = float(self._lr_entry.get())
                except Exception:
                    lr_v = 0.1
                try:
                    ep_v = int(self._epochs_entry.get())
                except Exception:
                    ep_v = s.total_epochs
                try:
                    bs_v = int(self._batch_entry.get())
                except Exception:
                    bs_v = s.batch_size_default
                TrainingService.add_to_history(
                    s, arch_d, ep_v, lr_v,
                    s.train_accuracies[-1], s.train_errors[-1],
                    s.val_accuracies[-1] if s.val_accuracies else None,
                    s.val_errors[-1] if s.val_errors else None,
                    seed=None, batch_size=bs_v,
                )
            s.notify('training_finished')
            messagebox.showinfo('Готово', 'Обучение завершено успешно!')
        else:
            messagebox.showerror('Ошибка', f'Ошибка при обучении: {error_msg}')
