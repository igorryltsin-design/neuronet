"""
SettingsService — сохранение и загрузка настроек приложения.
Файл хранится в папке /redesign/, независимо от оригинала.
"""
import os
import json
from typing import Any


_SETTINGS_FILE = os.path.join(os.path.dirname(__file__), '..', 'settings.json')


class SettingsService:

    @staticmethod
    def save(state) -> None:
        """Сохранить текущее состояние в settings.json."""
        data = {
            'last_train_file': state.last_train_file,
            'last_test_file': state.last_test_file,
            'last_model_path': state.last_model_path,
            'recent_train_files': state.recent_train_files,
            'recent_test_files': state.recent_test_files,
        }
        try:
            with open(_SETTINGS_FILE, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    @staticmethod
    def load() -> dict:
        """Загрузить настройки; вернуть пустой dict если файл не найден."""
        try:
            with open(_SETTINGS_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return {}

    @staticmethod
    def apply(state, settings: dict) -> None:
        """Применить загруженные настройки к AppState."""
        state.last_train_file = settings.get('last_train_file', '')
        state.last_test_file = settings.get('last_test_file', '')
        state.last_model_path = settings.get('last_model_path', '')
        state.recent_train_files = settings.get('recent_train_files', [])
        state.recent_test_files = settings.get('recent_test_files', [])
