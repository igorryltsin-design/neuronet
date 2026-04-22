"""
NeuroNetApp — главное окно приложения.
Сайдбар + область контента с переключением панелей.
"""
import sys
import os
import tkinter as tk
from tkinter import messagebox
import customtkinter as ctk
import matplotlib
matplotlib.use('TkAgg')

# Путь к perceptron_core
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'working_code'))

from state import AppState
from theme import (
    BG_BASE, BG_SURFACE, BG_SIDEBAR, BORDER_SUBTLE,
    ACCENT_PRIMARY, SUCCESS, TEXT_H1, TEXT_MUTED,
    font_body, font_small,
)
from components.sidebar import SidebarNav
from components.status_bar import StatusBar
from components.tooltip import TooltipManager
from services.training_service import TrainingService
from services.settings_service import SettingsService

# Панели
from panels.quickstart_panel    import QuickstartPanel
from panels.architecture_panel  import ArchitecturePanel
from panels.training_panel      import TrainingPanel
from panels.testing_panel       import TestingPanel
from panels.inference_panel     import InferencePanel
from panels.dreaming_panel      import DreamingPanel
from panels.visualization_panel import VisualizationPanel
from panels.history_panel       import HistoryPanel


class NeuroNetApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title('NeuroNet Studio')
        self.geometry('1400x900')
        self.minsize(1100, 700)
        ctk.set_appearance_mode('dark')
        ctk.set_default_color_theme('blue')
        self.configure(fg_color=BG_BASE)

        # ── Состояние и сервисы ───────────────────────────────────────────
        self.app_state = AppState()
        self.training_svc = TrainingService(self.app_state)
        self.tooltip_mgr = TooltipManager(self)

        # ── Загрузить настройки ───────────────────────────────────────────
        settings = SettingsService.load()
        SettingsService.apply(self.app_state, settings)

        # ── Построить UI ──────────────────────────────────────────────────
        self._build_layout()
        self._build_panels()
        self._wire_observers()

        # ── Начальная навигация ───────────────────────────────────────────
        self.show_panel('quickstart')

        # ── Горячие клавиши ───────────────────────────────────────────────
        self.bind('<Control-s>', lambda _: self._panels['quickstart']._save_model()
                  if hasattr(self._panels['quickstart'], '_save_model') else None)
        self.bind('<Control-o>', lambda _: self._panels['quickstart']._load_model()
                  if hasattr(self._panels['quickstart'], '_load_model') else None)
        self.bind('<Control-t>', lambda _: self._panels['training']._start_training()
                  if hasattr(self._panels['training'], '_start_training') else None)
        self.bind('<Control-q>', lambda _: self._on_close())

        self.protocol('WM_DELETE_WINDOW', self._on_close)

    # ── Построение макета ─────────────────────────────────────────────────

    def _build_layout(self):
        # Главный горизонтальный контейнер
        self._main = ctk.CTkFrame(self, fg_color='transparent')
        self._main.pack(fill='both', expand=True)

        # Сайдбар
        self._sidebar = SidebarNav(self._main, on_navigate=self.show_panel)
        self._sidebar.pack(side='left', fill='y')

        # Вертикальная линия разделитель
        ctk.CTkFrame(
            self._main, width=1, fg_color=BORDER_SUBTLE, corner_radius=0,
        ).pack(side='left', fill='y')

        # Правая часть: контент + статус-бар
        right = ctk.CTkFrame(self._main, fg_color='transparent')
        right.pack(side='right', fill='both', expand=True)

        # Статус-бар снизу
        self._status_bar = StatusBar(right)
        self._status_bar.pack(side='bottom', fill='x')

        # Горизонтальная линия
        ctk.CTkFrame(
            right, height=1, fg_color=BORDER_SUBTLE, corner_radius=0,
        ).pack(side='bottom', fill='x')

        # Область контента
        self._content = ctk.CTkFrame(right, fg_color=BG_SURFACE, corner_radius=0)
        self._content.pack(fill='both', expand=True)

    # ── Создание панелей ──────────────────────────────────────────────────

    def _build_panels(self):
        self._panels: dict = {}

        # Панель архитектуры создаётся первой, т.к. остальные панели ссылаются на arch_builder
        arch_panel = ArchitecturePanel(self._content, self.app_state)
        self._panels['architecture'] = arch_panel

        # Ссылка на конструктор архитектуры (shared)
        arch_builder = arch_panel.arch_builder

        # Панель обучения
        train_panel = TrainingPanel(
            self._content, self.app_state, self.training_svc, arch_builder,
        )
        self._panels['training'] = train_panel

        # Быстрый старт
        qs_panel = QuickstartPanel(
            self._content, self.app_state,
            nav_to_training_fn=lambda: self.show_panel('training'),
            arch_builder_ref=arch_builder,
            train_panel_ref_getter=lambda: train_panel,
        )
        self._panels['quickstart'] = qs_panel

        # Остальные
        self._panels['testing']       = TestingPanel(self._content, self.app_state)
        self._panels['inference']     = InferencePanel(self._content, self.app_state)
        self._panels['dreaming']      = DreamingPanel(self._content, self.app_state)
        self._panels['visualization'] = VisualizationPanel(self._content, self.app_state)
        self._panels['history']       = HistoryPanel(self._content, self.app_state)

        # Скрыть все
        for panel in self._panels.values():
            panel.pack_forget()

    # ── Навигация ─────────────────────────────────────────────────────────

    def show_panel(self, key: str):
        for panel in self._panels.values():
            panel.pack_forget()
        panel = self._panels.get(key)
        if panel:
            panel.pack(fill='both', expand=True)
            panel.on_panel_shown()
        self._sidebar.set_active(key)

    # ── Наблюдатели ──────────────────────────────────────────────────────

    def _wire_observers(self):
        s = self.app_state
        s.subscribe('model_changed', self._on_model_changed)
        s.subscribe('training_finished', self._on_training_finished)
        s.subscribe('history_updated', self._on_history_updated)

    def _on_model_changed(self, **_):
        s = self.app_state
        if s.perceptron is not None:
            layers = s.perceptron.layers
            arch = ' → '.join(str(n) for n in layers)
            self._sidebar.set_model_info(f'Модель: {arch}')
            self._status_bar.set_model(f'Модель: {arch}', ok=True)
        else:
            self._sidebar.set_model_info('Модель: —')
            self._status_bar.set_model('Модель: не создана', ok=False)
        SettingsService.save(s)

    def _on_training_finished(self, **_):
        SettingsService.save(self.app_state)
        self._status_bar.set_message('Обучение завершено')

    def _on_history_updated(self, **_):
        cnt = len(self.app_state.training_history)
        self._status_bar.set_message(f'История: {cnt} запусков')

    # ── Закрытие ──────────────────────────────────────────────────────────

    def _on_close(self):
        if messagebox.askokcancel('Выход', 'Вы уверены, что хотите выйти?'):
            self.app_state.is_training = False
            SettingsService.save(self.app_state)
            os._exit(0)
