"""
NeuroNet Studio — точка входа редизайна.

Запуск:  python redesign/main.py
"""
import sys
import os

# Добавить working_code в sys.path для импорта perceptron_core
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'working_code'))
# Добавить папку redesign в sys.path (чтобы внутренние импорты работали)
sys.path.insert(0, os.path.dirname(__file__))

import matplotlib
matplotlib.use('TkAgg')

from app import NeuroNetApp


def main():
    app = NeuroNetApp()
    app.mainloop()


if __name__ == '__main__':
    main()
