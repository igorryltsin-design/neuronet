"""
DataService — загрузка данных, валидация, нормализация, разбивка train/val.
Портировано из perceptron_gui.py. Без зависимостей от UI.
"""
import math
import os
import numpy as np
from typing import Optional, Tuple, List, Any


class DataService:

    # ── Валидация датасета ────────────────────────────────────────────────
    @staticmethod
    def validate_dataset(
        path: str,
        expected_inputs: int,
        expected_outputs: int,
        Perceptron_cls=None,
        inputs_first: bool = True,
    ) -> Tuple[bool, str, Optional[Tuple[list, list]]]:
        """Проверка формата файла данных.

        Returns (ok, message, (data, labels) | None).
        """
        if not path or not os.path.exists(path):
            return False, 'Файл не найден', None

        try:
            data, labels = Perceptron_cls.load_training_data(
                path, expected_outputs, inputs_first=inputs_first,
            )
        except Exception as e:
            return False, f'Ошибка чтения файла: {e}', None

        if not data or not labels:
            return False, 'Пустой файл или нет данных', None

        input_len = len(data[0])
        output_len = len(labels[0]) if labels else 0

        for row in data:
            if len(row) != input_len:
                return False, 'Неконсистентная длина входов', None

        if expected_inputs is not None and input_len != expected_inputs:
            return False, f'Ожидается {expected_inputs} входов, в файле {input_len}', None
        if expected_outputs is not None and output_len != expected_outputs:
            return False, f'Ожидается {expected_outputs} выходов, в файле {output_len}', None

        return True, f'OK ({len(data)} примеров, входы: {input_len}, выходы: {output_len})', (data, labels)

    # ── Разбивка train/val ────────────────────────────────────────────────
    @staticmethod
    def split_train_val(
        data: list, labels: list, ratio: float,
    ) -> Tuple[list, list, Optional[list], Optional[list]]:
        if ratio <= 0 or ratio >= 1 or len(data) < 2:
            return data, labels, None, None

        n = len(data)
        target_val = max(1, min(n - 1, int(n * ratio)))

        buckets: dict = {}
        for i, lbl in enumerate(labels):
            arr = np.array(lbl, dtype=float).reshape(-1)
            key = tuple(np.round(arr, 6).tolist())
            buckets.setdefault(key, []).append(i)

        val_idx, train_idx = [], []
        for indices in buckets.values():
            np.random.shuffle(indices)
            if len(indices) == 1:
                train_idx.extend(indices)
                continue
            cls_val = int(round(len(indices) * ratio))
            cls_val = max(1, min(len(indices) - 1, cls_val))
            val_idx.extend(indices[:cls_val])
            train_idx.extend(indices[cls_val:])

        if not val_idx or not train_idx:
            idx = np.arange(n)
            np.random.shuffle(idx)
            split_idx = max(1, min(n - 1, target_val))
            val_idx = idx[:split_idx].tolist()
            train_idx = idx[split_idx:].tolist()

        while len(val_idx) > target_val and len(val_idx) > 1:
            train_idx.append(val_idx.pop())
        while len(val_idx) < target_val and len(train_idx) > 1:
            val_idx.append(train_idx.pop())

        return (
            [data[i] for i in train_idx],
            [labels[i] for i in train_idx],
            [data[i] for i in val_idx],
            [labels[i] for i in val_idx],
        )

    # ── Нормализация ──────────────────────────────────────────────────────
    @staticmethod
    def compute_norm_stats(data: list) -> Tuple[np.ndarray, np.ndarray]:
        arr = np.array(data, dtype=float)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        std = np.where(std < 1e-8, 1, std)
        return mean, std

    @staticmethod
    def apply_norm(data: list, mean: np.ndarray, std: np.ndarray) -> list:
        arr = np.array(data, dtype=float)
        return ((arr - mean) / std).tolist()

    @staticmethod
    def preprocess_datasets(
        train_data: list,
        val_data: Optional[list],
        test_data: Optional[list],
        normalize: bool,
    ) -> Tuple[list, Optional[list], Optional[list], Optional[tuple]]:
        """Нормализовать все три сплита (статы из train)."""
        if not normalize:
            return train_data, val_data, test_data, None

        mean, std = DataService.compute_norm_stats(train_data)
        norm_stats = (mean, std)
        train_n = DataService.apply_norm(train_data, mean, std)
        val_n = DataService.apply_norm(val_data, mean, std) if val_data is not None else None
        test_n = DataService.apply_norm(test_data, mean, std) if test_data is not None else None
        return train_n, val_n, test_n, norm_stats

    # ── Вспомогательные утилиты ────────────────────────────────────────────
    @staticmethod
    def moving_average(seq: list, window: int) -> list:
        if window <= 1:
            return list(seq)
        out = []
        prefix = [0.0]
        for v in seq:
            prefix.append(prefix[-1] + float(v))
        for i in range(len(seq)):
            start = max(0, i - window + 1)
            total = prefix[i + 1] - prefix[start]
            out.append(total / (i - start + 1))
        return out

    @staticmethod
    def decimate_xy(xs: list, ys: list, max_points: int = 1000):
        if len(xs) <= max_points:
            return xs, ys
        step = max(1, math.ceil(len(xs) / max_points))
        return xs[::step], ys[::step]

    @staticmethod
    def compute_stats_preview(
        path: str, num_outputs: int, Perceptron_cls=None, inputs_first: bool = True,
    ) -> Optional[dict]:
        try:
            data, _ = Perceptron_cls.load_training_data(path, num_outputs, inputs_first=inputs_first)
            if not data:
                return None
            arr = np.array(data, dtype=float)
            return {
                'min': np.round(arr.min(axis=0), 6).tolist(),
                'max': np.round(arr.max(axis=0), 6).tolist(),
                'mean': np.round(arr.mean(axis=0), 6).tolist(),
            }
        except Exception:
            return None
