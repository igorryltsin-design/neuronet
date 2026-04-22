"""
TrainingService — логика потока обучения.
Потокобезопасный lock-паттерн сохранён точно из оригинала.
"""
import threading
import time
import numpy as np
from datetime import datetime
from typing import Optional, Callable, Any

from state import AppState
from services.data_service import DataService


class TrainingService:
    """Управляет потоком обучения и обратными вызовами UI."""

    def __init__(self, state: AppState):
        self._state = state
        self._on_finished_cb: Optional[Callable] = None  # вызывается из главного потока
        self._ui_tick_job = None
        self._ui_tick_fn: Optional[Callable] = None  # функция обновления UI

    # ── Публичный API ──────────────────────────────────────────────────────

    def start(
        self,
        train_data, train_labels,
        val_data, val_labels,
        learning_rate: float,
        epochs: int,
        patience: Optional[int],
        batch_size: int,
        seed_value: Optional[int],
        delay: float,
        on_finished: Callable,
        schedule_after: Callable,    # window.after
        ui_tick_fn: Callable,        # вызывается каждый тик
    ) -> None:
        """Запустить обучение в фоновом потоке."""
        s = self._state
        s.reset_training_metrics()
        s.is_training = True
        s.total_epochs = epochs
        s.training_stop_reason = None
        s.best_val_acc = 0.0
        s.best_accuracy_so_far = 0.0
        s._last_plot_draw_ts = 0.0
        s._plot_redraw_in_progress = False

        self._on_finished_cb = on_finished
        self._ui_tick_fn = ui_tick_fn
        self._schedule_after = schedule_after
        self._train_start_time = time.time()

        s.training_thread = threading.Thread(
            target=self._train_thread,
            args=(train_data, train_labels, val_data, val_labels,
                  learning_rate, epochs, patience, batch_size, seed_value, delay),
            daemon=True,
        )
        s.training_thread.start()
        self._start_ui_updater()

    def stop(self) -> None:
        s = self._state
        if not s.is_training:
            return
        s.is_training = False
        s.training_stop_reason = 'user_stop'
        if s.perceptron is not None:
            s.perceptron.stop_training()

    # ── Callback из потока обучения ───────────────────────────────────────

    def training_callback(
        self, epoch, error, accuracy, val_error, val_accuracy, stopped=False,
    ):
        """Лёгкий callback — сохраняет последний срез состояния (из потока)."""
        s = self._state
        with s._lock:
            s.train_errors.append(float(error))
            s.train_accuracies.append(float(accuracy))
            if val_error is not None and val_accuracy is not None:
                s.val_errors.append(float(val_error))
                s.val_accuracies.append(float(val_accuracy))
                s.best_val_acc = max(s.best_val_acc, float(val_accuracy))
            s._latest_training_state = {
                'epoch': int(epoch),
                'total_epochs': int(s.total_epochs),
                'error': float(error),
                'accuracy': float(accuracy),
                'val_error': float(val_error) if val_error is not None else None,
                'val_accuracy': float(val_accuracy) if val_accuracy is not None else None,
                'stopped': bool(stopped),
            }
        if stopped and s.training_stop_reason is None:
            s.training_stop_reason = 'early_stop'

    # ── UI-тикер (150 мс) ─────────────────────────────────────────────────

    def _start_ui_updater(self):
        self._stop_ui_updater()
        self._ui_tick_job = self._schedule_after(
            self._state.ui_tick_ms, self._tick,
        )

    def _stop_ui_updater(self):
        if self._ui_tick_job is not None:
            try:
                self._schedule_after(0, lambda: None)  # noop — just need cancel
            except Exception:
                pass
            self._ui_tick_job = None

    def _tick(self):
        s = self._state
        state_snapshot = None
        with s._lock:
            if s._latest_training_state is not None:
                state_snapshot = dict(s._latest_training_state)
                s._latest_training_state = None

        if state_snapshot is not None and self._ui_tick_fn:
            try:
                self._ui_tick_fn(**state_snapshot)
            except Exception:
                pass

        training_alive = s.training_thread is not None and s.training_thread.is_alive()
        autotune_alive = s.autotune_thread is not None and s.autotune_thread.is_alive()

        if s.is_training or training_alive or autotune_alive:
            self._ui_tick_job = self._schedule_after(s.ui_tick_ms, self._tick)
        else:
            self._ui_tick_job = None

    # ── Поток обучения ─────────────────────────────────────────────────────

    def _train_thread(
        self, train_data, train_labels, val_data, val_labels,
        learning_rate, epochs, patience, batch_size, seed_value, delay,
    ):
        s = self._state
        try:
            s.perceptron.train(
                train_data, train_labels,
                learning_rate=learning_rate,
                epochs=epochs,
                callback=self.training_callback,
                val_data=val_data,
                val_labels=val_labels,
                batch_size=batch_size,
                seed=seed_value,
                shuffle=True,
                patience=patience,
                delay=delay,
                grad_clip_norm=s.grad_clip_norm,
                fail_on_non_finite=s.fail_on_non_finite,
            )
            self._schedule_after(0, lambda: self._on_finished_cb(True, None))
        except Exception as e:
            self._schedule_after(0, lambda err=e: self._on_finished_cb(False, str(err)))

    # ── Вспомогательные методы для autotune ──────────────────────────────

    def get_elapsed(self) -> float:
        return time.time() - self._train_start_time

    def get_train_start_time(self) -> float:
        return self._train_start_time

    # ── Добавить в историю ────────────────────────────────────────────────

    @staticmethod
    def add_to_history(
        state: AppState,
        arch_desc: str, epochs: int, lr: float,
        accuracy: float, error: float,
        val_accuracy, val_error,
        seed=None, batch_size=None,
    ) -> None:
        now = datetime.now().strftime('%Y-%m-%d %H:%M')
        entry = {
            'date': now,
            'architecture': arch_desc,
            'epochs': epochs,
            'learning_rate': lr,
            'accuracy': accuracy,
            'batch_size': batch_size,
            'seed': seed,
            'error': error,
            'val_accuracy': val_accuracy,
            'val_error': val_error,
        }
        state.training_history.append(entry)
        state.notify('history_updated', entry=entry)
