"""
NeuroNet Studio — тема "Obsidian Pro"
Все цвета, шрифты и вспомогательные функции оформления.
"""
import customtkinter as ctk
import matplotlib

# ──────────────────────────────────────────────────────────────────────────────
# Фоны (уровни глубины)
# ──────────────────────────────────────────────────────────────────────────────
BG_BASE    = '#0d0d0f'   # фон окна
BG_SURFACE = '#161618'   # фон панели
BG_CARD    = '#1e1e22'   # карточка / поверхность
BG_HOVER   = '#252529'   # hover
BG_SIDEBAR = '#111113'   # сайдбар

# Границы
BORDER_SUBTLE = '#2a2a2e'
BORDER_ACTIVE = '#3d3d45'

# Акцент — Indigo
ACCENT_PRIMARY    = '#6366f1'
ACCENT_PRIMARY_HV = '#4f46e5'
ACCENT_GLOW       = '#818cf8'

# Семантика
SUCCESS      = '#10b981'
SUCCESS_DARK = '#059669'
WARNING      = '#f59e0b'
WARNING_DARK = '#d97706'
ERROR        = '#ef4444'
ERROR_DARK   = '#dc2626'

# Текст
TEXT_H1    = '#f1f5f9'
TEXT_BODY  = '#cbd5e1'
TEXT_MUTED = '#64748b'
TEXT_HINT  = '#475569'

# Графики
CHART_TRAIN = '#6366f1'
CHART_VAL   = '#06b6d4'
CHART_ACC   = '#10b981'
CHART_BEST  = '#059669'


# ──────────────────────────────────────────────────────────────────────────────
# Шрифты
# ──────────────────────────────────────────────────────────────────────────────
def font_hero():    return ctk.CTkFont(size=22, weight='bold')
def font_title():   return ctk.CTkFont(size=16, weight='bold')
def font_section(): return ctk.CTkFont(size=13, weight='bold')
def font_body():    return ctk.CTkFont(size=13)
def font_small():   return ctk.CTkFont(size=11)
def font_mono():    return ctk.CTkFont(family='Courier New', size=12)
def font_large():   return ctk.CTkFont(size=18, weight='bold')


# ──────────────────────────────────────────────────────────────────────────────
# Оформление matplotlib
# ──────────────────────────────────────────────────────────────────────────────
def apply_plot_theme(fig, axes):
    """Применить тёмную тему Obsidian к matplotlib figure."""
    fig.patch.set_facecolor(BG_CARD)
    for ax in axes:
        ax.set_facecolor(BG_SURFACE)
        ax.tick_params(colors=TEXT_BODY, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color(BORDER_SUBTLE)
        ax.xaxis.label.set_color(TEXT_MUTED)
        ax.yaxis.label.set_color(TEXT_MUTED)
        ax.title.set_color(TEXT_H1)
        ax.grid(True, alpha=0.12, linestyle='--', color=BORDER_ACTIVE)


# ──────────────────────────────────────────────────────────────────────────────
# Стили для ttk.Treeview (история)
# ──────────────────────────────────────────────────────────────────────────────
def apply_treeview_style(style_obj):
    style_obj.theme_use('default')
    style_obj.configure(
        'Obsidian.Treeview',
        background=BG_CARD,
        foreground=TEXT_BODY,
        fieldbackground=BG_CARD,
        rowheight=26,
        borderwidth=0,
        font=('Courier New', 11),
    )
    style_obj.configure(
        'Obsidian.Treeview.Heading',
        background=BG_SURFACE,
        foreground=TEXT_H1,
        relief='flat',
        font=('TkDefaultFont', 11, 'bold'),
    )
    style_obj.map(
        'Obsidian.Treeview',
        background=[('selected', ACCENT_PRIMARY)],
        foreground=[('selected', '#ffffff')],
    )
    style_obj.map(
        'Obsidian.Treeview.Heading',
        background=[('active', BG_HOVER)],
    )
