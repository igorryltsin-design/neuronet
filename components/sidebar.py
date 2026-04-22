"""
SidebarNav — боковая панель навигации с иконками и подписями.
Поддерживает сворачивание (220px ↔ 56px) с анимацией.
"""
import customtkinter as ctk
from theme import (
    BG_SIDEBAR, BG_HOVER, ACCENT_PRIMARY, ACCENT_GLOW,
    TEXT_BODY, TEXT_MUTED, BORDER_SUBTLE,
    font_body, font_small, font_section,
)

NAV_ITEMS = [
    ('quickstart',    'Старт',        '⚡'),
    ('architecture',  'Архитектура',  '🎨'),
    ('training',      'Обучение',     '🎓'),
    ('testing',       'Тестирование', '🧪'),
    ('inference',     'Инференс',     '🔮'),
    ('dreaming',      'Dreaming',     '🌌'),
    ('visualization', 'Визуализация', '📊'),
    ('history',       'История',      '📋'),
]

EXPANDED_W  = 220
COLLAPSED_W = 56
ANIM_STEPS  = 8
ANIM_MS     = 12


class _NavItem(ctk.CTkFrame):
    """Одна кнопка навигации."""

    def __init__(self, master, key, icon, label, on_click, **kwargs):
        kwargs.setdefault('fg_color', 'transparent')
        kwargs.setdefault('corner_radius', 8)
        super().__init__(master, height=42, **kwargs)
        self.pack_propagate(False)

        self.key = key
        self._active = False
        self._on_click = on_click

        # левая полоска активного состояния
        self._indicator = ctk.CTkFrame(
            self, width=3, fg_color='transparent', corner_radius=2,
        )
        self._indicator.pack(side='left', fill='y', padx=(4, 0), pady=6)

        # иконка
        self._icon_lbl = ctk.CTkLabel(
            self, text=icon, font=ctk.CTkFont(size=17),
            text_color=TEXT_MUTED, width=30, anchor='center',
        )
        self._icon_lbl.pack(side='left', padx=(4, 0))

        # текст
        self._text_lbl = ctk.CTkLabel(
            self, text=label, font=font_body(),
            text_color=TEXT_MUTED, anchor='w',
        )
        self._text_lbl.pack(side='left', padx=(8, 4), fill='x', expand=True)

        self.bind('<Button-1>', self._click)
        self._icon_lbl.bind('<Button-1>', self._click)
        self._text_lbl.bind('<Button-1>', self._click)
        self.bind('<Enter>', self._hover_on)
        self.bind('<Leave>', self._hover_off)

    def _click(self, _=None):
        self._on_click(self.key)

    def _hover_on(self, _=None):
        if not self._active:
            self.configure(fg_color=BG_HOVER)

    def _hover_off(self, _=None):
        if not self._active:
            self.configure(fg_color='transparent')

    def set_active(self, active: bool):
        self._active = active
        if active:
            # Tk не поддерживает 8-символьные HEX-цвета с alpha.
            self.configure(fg_color=BG_HOVER)
            self._indicator.configure(fg_color=ACCENT_PRIMARY)
            self._icon_lbl.configure(text_color=ACCENT_GLOW)
            self._text_lbl.configure(text_color=ACCENT_GLOW, font=ctk.CTkFont(size=13, weight='bold'))
        else:
            self.configure(fg_color='transparent')
            self._indicator.configure(fg_color='transparent')
            self._icon_lbl.configure(text_color=TEXT_MUTED)
            self._text_lbl.configure(text_color=TEXT_MUTED, font=font_body())

    def show_text(self, show: bool):
        if show:
            self._text_lbl.pack(side='left', padx=(8, 4), fill='x', expand=True)
        else:
            self._text_lbl.pack_forget()


class SidebarNav(ctk.CTkFrame):
    def __init__(self, master, on_navigate, **kwargs):
        kwargs.setdefault('fg_color', BG_SIDEBAR)
        kwargs.setdefault('corner_radius', 0)
        super().__init__(master, width=EXPANDED_W, **kwargs)
        self.pack_propagate(False)

        self._on_navigate = on_navigate
        self._expanded = True
        self._animating = False
        self._items: dict[str, _NavItem] = {}
        self._active_key: str = ''

        self._build()

    def _build(self):
        # ── заголовок + кнопка сворачивания ──────────────────────────────
        top = ctk.CTkFrame(self, fg_color='transparent', height=60)
        top.pack(fill='x')
        top.pack_propagate(False)

        self._logo = ctk.CTkLabel(
            top, text='NeuroNet', font=ctk.CTkFont(size=15, weight='bold'),
            text_color=ACCENT_GLOW, anchor='w',
        )
        self._logo.pack(side='left', padx=16, pady=16)

        self._toggle_btn = ctk.CTkButton(
            top, text='‹', width=28, height=28,
            fg_color='transparent', hover_color=BG_HOVER,
            text_color=TEXT_MUTED, font=ctk.CTkFont(size=16, weight='bold'),
            corner_radius=6, command=self._toggle,
        )
        self._toggle_btn.pack(side='right', padx=8)

        # разделитель
        ctk.CTkFrame(self, height=1, fg_color=BORDER_SUBTLE, corner_radius=0).pack(fill='x')

        # ── пункты меню ───────────────────────────────────────────────────
        nav_frame = ctk.CTkFrame(self, fg_color='transparent')
        nav_frame.pack(fill='x', pady=8, padx=6)

        for key, label, icon in NAV_ITEMS:
            item = _NavItem(nav_frame, key, icon, label, self._on_item_click)
            item.pack(fill='x', pady=2)
            self._items[key] = item

        # ── нижний блок — статус модели ───────────────────────────────────
        ctk.CTkFrame(self, height=1, fg_color=BORDER_SUBTLE, corner_radius=0).pack(
            fill='x', side='bottom', pady=(0, 0),
        )
        self._model_badge = ctk.CTkLabel(
            self, text='Модель: —', font=font_small(),
            text_color=TEXT_MUTED, wraplength=200, anchor='w',
        )
        self._model_badge.pack(side='bottom', padx=14, pady=10, anchor='w')

    def _on_item_click(self, key: str):
        self.set_active(key)
        self._on_navigate(key)

    def set_active(self, key: str):
        if self._active_key:
            self._items[self._active_key].set_active(False)
        self._active_key = key
        if key in self._items:
            self._items[key].set_active(True)

    def set_model_info(self, text: str):
        self._model_badge.configure(text=text)

    # ── анимация сворачивания ─────────────────────────────────────────────
    def _toggle(self):
        if self._animating:
            return
        self._animating = True
        if self._expanded:
            self._animate(EXPANDED_W, COLLAPSED_W)
        else:
            self._animate(COLLAPSED_W, EXPANDED_W)
        self._expanded = not self._expanded
        self._toggle_btn.configure(text='›' if not self._expanded else '‹')

    def _animate(self, start: int, end: int, step: int = 0):
        total = ANIM_STEPS
        t = step / total
        # ease-in-out
        t_eased = t * t * (3 - 2 * t)
        w = int(start + (end - start) * t_eased)
        self.configure(width=w)
        if step < total:
            self.after(ANIM_MS, lambda: self._animate(start, end, step + 1))
        else:
            self.configure(width=end)
            self._animating = False
            show = (end == EXPANDED_W)
            self._logo.pack(side='left', padx=16, pady=16) if show else self._logo.pack_forget()
            for item in self._items.values():
                item.show_text(show)
            self._model_badge.pack(
                side='bottom', padx=14, pady=10, anchor='w',
            ) if show else self._model_badge.pack_forget()
