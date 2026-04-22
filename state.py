"""
Общее состояние приложения — единый источник правды для всех панелей.
"""
from dataclasses import dataclass, field
from typing import Optional, List, Any
import threading


@dataclass
class AppState:
    # ── Модель ──────────────────────────────────────────────────────────────
    perceptron: Optional[Any] = None
    last_model_path: str = ''

    # ── Файлы ───────────────────────────────────────────────────────────────
    last_train_file: str = ''
    last_test_file: str = ''
    recent_train_files: List[str] = field(default_factory=list)
    recent_test_files: List[str] = field(default_factory=list)

    # ── Обучение ────────────────────────────────────────────────────────────
    is_training: bool = False
    training_history: List[dict] = field(default_factory=list)
    norm_stats: Optional[tuple] = None
    train_errors: List[float] = field(default_factory=list)
    train_accuracies: List[float] = field(default_factory=list)
    val_errors: List[float] = field(default_factory=list)
    val_accuracies: List[float] = field(default_factory=list)
    best_val_acc: float = 0.0
    best_accuracy_so_far: float = 0.0
    total_epochs: int = 0
    training_stop_reason: Optional[str] = None
    overfit_warned: bool = False
    _overfit_hint_shown: bool = False
    _effective_patience: Optional[int] = None

    # ── Тестирование / инференс ─────────────────────────────────────────────
    last_test_predictions: List[Any] = field(default_factory=list)
    last_test_data: List[Any] = field(default_factory=list)

    # ── Настройки UI ────────────────────────────────────────────────────────
    smooth_window: int = 1
    use_log_error: bool = False
    validation_ratio: float = 0.2
    patience_value: Optional[int] = 20
    fast_ui_mode: bool = True
    ui_target_fps: int = 5
    max_plot_points: int = 1500
    ui_tick_ms: int = 150
    grad_clip_norm: float = 5.0
    fail_on_non_finite: bool = True
    normalize: bool = False
    data_format_inputs_first: bool = True  # True = «Входы -> Выходы»
    batch_size_default: int = 2
    current_seed: str = ''
    autotune_max_configs: str = ''
    autotune_time_limit: str = ''

    # ── Потоки ──────────────────────────────────────────────────────────────
    training_thread: Optional[Any] = None
    autotune_thread: Optional[Any] = None

    # ── Внутреннее (потокобезопасность) ─────────────────────────────────────
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _latest_training_state: Optional[dict] = None
    _plot_redraw_in_progress: bool = False
    _last_plot_draw_ts: float = 0.0

    # ── Наблюдатели ─────────────────────────────────────────────────────────
    _observers: dict = field(default_factory=dict)

    def subscribe(self, event: str, callback):
        """Подписаться на событие."""
        self._observers.setdefault(event, []).append(callback)

    def notify(self, event: str, **kwargs):
        """Уведомить всех подписчиков о событии."""
        for cb in self._observers.get(event, []):
            try:
                cb(**kwargs)
            except Exception:
                pass

    def reset_training_metrics(self):
        """Сброс метрик перед новым обучением."""
        self.train_errors = []
        self.train_accuracies = []
        self.val_errors = []
        self.val_accuracies = []
        self.overfit_warned = False
        self._overfit_hint_shown = False
        self._latest_training_state = None
        self._last_plot_draw_ts = 0.0
        self.training_stop_reason = None
        self._effective_patience = None
        self.best_val_acc = 0.0
        self.best_accuracy_so_far = 0.0
