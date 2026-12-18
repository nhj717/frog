"""Cyberpunk Neon theme: QSS stylesheet, KPI cards, and PyQtGraph neon styling.

Matches the HARF-drawing workstation palette:
* background ``#0f131d`` with layered dark surfaces ``#0a0e18`` .. ``#353944``,
* cyan ``#00f5ff`` primary, pink ``#ff4b89`` phase/secondary, purple ``#703eda``
  tertiary accents, green ``#00e676`` status/TL, amber ``#ffab00`` warning,
  red ``#ff5252`` error,
* resolved installed font families (zero missing-font CoreText scan warnings).
"""

from __future__ import annotations

import contextlib
import sys

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

__all__ = [
    "AMBER",
    "BG_DARK",
    "BORDER",
    "BORDER_SUBTLE",
    "CYAN",
    "CYAN_BRIGHT",
    "CYAN_DARK",
    "CYAN_LIGHT",
    "GREEN",
    "PINK",
    "PINK_DARK",
    "PINK_LIGHT",
    "PURPLE",
    "PURPLE_DARK",
    "PURPLE_LIGHT",
    "RED",
    "SURFACE",
    "SURFACE_BRIGHT",
    "SURFACE_HIGH",
    "SURFACE_HIGHEST",
    "SURFACE_LOW",
    "SURFACE_LOWEST",
    "TEXT_MUTED",
    "TEXT_PRIMARY",
    "KpiCard",
    "build_cyberpunk_qss",
    "configure_pyqtgraph_neon",
    "font_stack",
    "make_kpi_card",
    "make_neon_colormap",
    "mono_font_family",
    "set_application_font",
    "ui_font_family",
]

BG_DARK = "#0f131d"
SURFACE_LOWEST = "#0a0e18"
SURFACE_LOW = "#171b26"
SURFACE = "#1c1f2a"
SURFACE_HIGH = "#262a35"
SURFACE_HIGHEST = "#313540"
SURFACE_BRIGHT = "#353944"

CYAN = "#00f5ff"
CYAN_BRIGHT = "#63f7ff"
CYAN_LIGHT = "#e9feff"
CYAN_DARK = "#003739"

PINK = "#ff4b89"
PINK_LIGHT = "#ffb1c3"
PINK_DARK = "#3f0019"

PURPLE = "#703eda"
PURPLE_LIGHT = "#e5d7ff"
PURPLE_DARK = "#23005c"

TEXT_PRIMARY = "#dfe2f1"
TEXT_MUTED = "#b9caca"

BORDER = "#3a494a"
BORDER_SUBTLE = "#262a35"

GREEN = "#00e676"
AMBER = "#ffab00"
RED = "#ff5252"

_MONO_CANDIDATES = (
    "JetBrains Mono",
    "Menlo",
    "Consolas",
    "DejaVu Sans Mono",
    "Courier New",
    "Monaco",
)
_UI_CANDIDATES = (
    "JetBrains Mono",
    "Space Grotesk",
    "Segoe UI",
    "Helvetica Neue",
    "DejaVu Sans",
    "Arial",
)
_PLATFORM_MONO = {"darwin": "Menlo", "win32": "Consolas"}
_PLATFORM_UI = {
    "darwin": "Helvetica Neue",
    "win32": "Segoe UI",
    "linux": "DejaVu Sans",
}


def _installed_families() -> set[str] | None:
    if QApplication.instance() is None:
        return None
    try:
        from PySide6.QtGui import QFontDatabase

        families = set(QFontDatabase.families())
        return families or None
    except Exception:  # noqa: BLE001
        return None


def _resolve_family(candidates: tuple[str, ...], fallback: str) -> str:
    families = _installed_families()
    if families is not None:
        for name in candidates:
            if name in families:
                return name
    return fallback


def mono_font_family() -> str:
    """Return an installed monospace font family."""
    families = _installed_families()
    if families is None:
        return _PLATFORM_MONO.get(sys.platform, "DejaVu Sans Mono")
    try:
        from PySide6.QtGui import QFontDatabase

        fixed = QFontDatabase.systemFont(
            QFontDatabase.SystemFont.FixedFont
        ).family()
    except Exception:  # noqa: BLE001
        fixed = ""
    if fixed and fixed in families:
        return fixed
    return _resolve_family(
        _MONO_CANDIDATES, _PLATFORM_MONO.get(sys.platform, "DejaVu Sans Mono")
    )


def ui_font_family() -> str:
    """Return an installed proportional UI font family."""
    return _resolve_family(
        _UI_CANDIDATES, _PLATFORM_UI.get(sys.platform, "DejaVu Sans")
    )


def font_stack() -> str:
    """QSS font stack of resolved installed font families."""
    return f"'{ui_font_family()}', '{mono_font_family()}'"


def set_application_font(app: QApplication | None = None) -> None:
    """Pin application default font to an installed family."""
    app = app or QApplication.instance()
    if app is None:
        return
    with contextlib.suppress(RuntimeError, TypeError):
        font = app.font()
        font.setFamily(ui_font_family())
        app.setFont(font)


def configure_pyqtgraph_neon() -> None:
    """Configure PyQtGraph global render options for dark neon scientific plots."""
    pg.setConfigOptions(
        background=SURFACE_LOWEST,
        foreground=TEXT_MUTED,
        antialias=True,
        imageAxisOrder="row-major",
    )


def make_neon_colormap(kind: str = "spectrogram") -> pg.ColorMap:
    """Create a Cyberpunk Neon PyQtGraph ColorMap (spectrogram or residual)."""
    if kind == "residual":
        pos = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
        colors = np.array(
            [
                [255, 75, 137, 255],   # -max: neon pink
                [110, 25, 65, 255],
                [10, 14, 24, 255],     # 0.0: dark canvas
                [0, 95, 115, 255],
                [0, 245, 255, 255],    # +max: neon cyan
            ],
            dtype=np.ubyte,
        )
        return pg.ColorMap(pos, colors)

    pos = np.array([0.0, 0.14, 0.38, 0.65, 0.86, 1.0], dtype=np.float64)
    colors = np.array(
        [
            [10, 14, 24, 255],     # 0.00: SURFACE_LOWEST
            [38, 12, 88, 255],     # 0.14: deep purple
            [168, 34, 130, 255],   # 0.38: neon magenta
            [255, 75, 137, 255],   # 0.65: pink-coral
            [0, 245, 255, 255],    # 0.86: electric cyan
            [233, 254, 255, 255],  # 1.00: white-cyan peak
        ],
        dtype=np.ubyte,
    )
    return pg.ColorMap(pos, colors)


def build_cyberpunk_qss(colors: dict[str, str] | None = None) -> str:
    """Generate the Cyberpunk Neon QSS stylesheet matching HARF-drawing."""
    c = colors or {}
    bg_dark = c.get("bg_dark", BG_DARK)
    surface_lowest = c.get("surface_lowest", SURFACE_LOWEST)
    surface_low = c.get("surface_low", SURFACE_LOW)
    surface = c.get("surface", SURFACE)
    surface_high = c.get("surface_high", SURFACE_HIGH)
    cyan_accent = c.get("cyan", CYAN)
    cyan_bright = c.get("cyan_bright", CYAN_BRIGHT)
    cyan_light = c.get("cyan_light", CYAN_LIGHT)
    cyan_dark = c.get("cyan_dark", CYAN_DARK)
    pink_accent = c.get("pink", PINK)
    pink_light = c.get("pink_light", PINK_LIGHT)
    pink_dark = c.get("pink_dark", PINK_DARK)
    purple_accent = c.get("purple", PURPLE)
    text_primary = c.get("text_primary", TEXT_PRIMARY)
    text_muted = c.get("text_muted", TEXT_MUTED)
    border_color = c.get("border", BORDER)
    border_subtle = c.get("border_subtle", BORDER_SUBTLE)

    grad = (
        f"qlineargradient(x1:0, y1:0, x2:1, y2:0,"
        f" stop:0 {purple_accent}, stop:0.55 {cyan_accent},"
        f" stop:1 {cyan_bright})"
    )
    return f"""
QWidget {{
    background-color: {bg_dark};
    color: {text_primary};
    font-family: {font_stack()};
    font-size: 11px;
    selection-background-color: {purple_accent};
    selection-color: #ffffff;
}}
QMainWindow {{
    background-color: {bg_dark};
}}
QToolTip {{
    background-color: {surface_low};
    color: {text_primary};
    border: 1px solid {cyan_accent};
    padding: 3px;
}}
QScrollArea {{
    border: none;
    background-color: {bg_dark};
}}
QScrollBar:vertical {{
    background: {surface_lowest};
    width: 10px;
    margin: 0px;
    border-radius: 5px;
}}
QScrollBar::handle:vertical {{
    background: {surface_high};
    min-height: 20px;
    border-radius: 5px;
}}
QScrollBar::handle:vertical:hover {{
    background: {cyan_accent};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}
QScrollBar:horizontal {{
    background: {surface_lowest};
    height: 10px;
    margin: 0px;
    border-radius: 5px;
}}
QScrollBar::handle:horizontal {{
    background: {surface_high};
    min-width: 20px;
    border-radius: 5px;
}}
QScrollBar::handle:horizontal:hover {{
    background: {cyan_accent};
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0px;
}}
QTabWidget::pane {{
    border: 1px solid {border_subtle};
    background-color: {bg_dark};
    border-radius: 6px;
    top: -1px;
}}
QTabBar::tab {{
    background-color: {surface_lowest};
    color: {text_muted};
    border: 1px solid {border_subtle};
    border-bottom: none;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    padding: 7px 16px;
    margin-right: 2px;
    font-weight: 600;
    font-size: 11px;
}}
QTabBar::tab:selected {{
    background-color: {surface};
    color: {cyan_accent};
    border-top: 2px solid {cyan_accent};
    border-bottom: 1px solid {surface};
    font-weight: 700;
}}
QTabBar::tab:hover:!selected {{
    background-color: {surface_low};
    color: {text_primary};
}}
QPushButton {{
    background-color: {surface};
    color: {text_primary};
    border: 1px solid {border_subtle};
    border-radius: 4px;
    padding: 5px 11px;
    font-weight: 600;
}}
QPushButton:hover {{
    background-color: {surface_high};
    border-color: {border_color};
    color: {cyan_light};
}}
QPushButton:pressed {{
    background-color: {surface_lowest};
    border-color: {cyan_accent};
}}
QPushButton:disabled {{
    background-color: {surface_lowest};
    color: {text_muted};
    border-color: {border_subtle};
}}
QPushButton#btn_primary {{
    background-color: {cyan_accent};
    color: {cyan_dark};
    font-weight: 700;
    border: none;
}}
QPushButton#btn_primary:hover {{
    background-color: {cyan_bright};
}}
QPushButton#btn_primary:disabled {{
    background-color: {surface_lowest};
    color: {text_muted};
}}
QPushButton#btn_danger {{
    background-color: {pink_accent};
    color: {pink_dark};
    border: 1px solid {pink_accent};
    font-weight: 700;
}}
QPushButton#btn_danger:hover {{
    background-color: {pink_light};
}}
QPushButton#btn_danger:disabled {{
    background-color: {surface_lowest};
    color: {text_muted};
    border-color: {border_subtle};
}}
QPushButton#btn_accent {{
    background-color: {purple_accent};
    color: #ffffff;
    border: none;
    font-weight: 700;
}}
QPushButton#btn_accent:hover {{
    background-color: {cyan_bright};
    color: {cyan_dark};
}}
QLineEdit, QSpinBox, QDoubleSpinBox {{
    background-color: {surface_lowest};
    color: {text_primary};
    border: 1px solid {border_subtle};
    border-radius: 4px;
    padding: 4px 7px;
    selection-background-color: {purple_accent};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border: 1.5px solid {cyan_accent};
    background-color: {surface_low};
}}
QSpinBox::up-button, QDoubleSpinBox::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    background-color: {surface_high};
    border: none;
    width: 15px;
}}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
    background-color: {cyan_accent};
}}
QComboBox {{
    background-color: {surface_lowest};
    color: {text_primary};
    border: 1px solid {border_subtle};
    border-radius: 4px;
    padding: 4px 8px;
    min-width: 72px;
}}
QComboBox:focus, QComboBox:on {{
    border: 1.5px solid {cyan_accent};
}}
QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 18px;
    border-left: 1px solid {border_subtle};
}}
QComboBox QAbstractItemView {{
    background-color: {surface_low};
    color: {text_primary};
    selection-background-color: {purple_accent};
    selection-color: #ffffff;
    border: 1px solid {border_color};
    outline: none;
}}
QCheckBox {{
    color: {text_primary};
    spacing: 6px;
    background: transparent;
}}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border-radius: 3px;
    border: 1px solid {border_color};
    background-color: {surface_lowest};
}}
QCheckBox::indicator:hover {{
    border-color: {cyan_accent};
}}
QCheckBox::indicator:checked {{
    background-color: {cyan_accent};
    border-color: {cyan_accent};
}}
QGroupBox {{
    font-weight: bold;
    border: 1px solid {border_subtle};
    border-radius: 6px;
    margin-top: 14px;
    padding-top: 10px;
    background-color: {surface_low};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    top: 0px;
    padding: 1px 7px;
    color: {cyan_accent};
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.5px;
    background-color: {surface_low};
    border-radius: 3px;
}}
QGroupBox QLabel {{
    background-color: transparent;
}}
QSlider::groove:horizontal {{
    height: 4px;
    background: {surface_high};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {cyan_accent};
    width: 12px;
    height: 12px;
    margin: -4px 0px;
    border-radius: 6px;
}}
QSlider::sub-page:horizontal {{
    background: {cyan_accent};
    border-radius: 2px;
}}
QProgressBar {{
    border: 1px solid {border_color};
    border-radius: 4px;
    background-color: {surface_lowest};
    text-align: center;
    color: {text_primary};
    font-weight: 600;
}}
QProgressBar::chunk {{
    background: {grad};
    border-radius: 3px;
}}
QProgressBar#adc_ok::chunk {{
    background-color: {GREEN};
    border-radius: 3px;
}}
QProgressBar#adc_warn::chunk {{
    background-color: {AMBER};
    border-radius: 3px;
}}
QProgressBar#adc_crit::chunk {{
    background-color: {RED};
    border-radius: 3px;
}}
QSplitter::handle {{
    background: {surface_high};
    width: 3px;
    height: 3px;
}}
QSplitter::handle:hover {{
    background: {cyan_accent};
}}
QMenuBar {{
    background-color: {surface_low};
    color: {text_primary};
    border-bottom: 1px solid {border_subtle};
}}
QMenuBar::item {{
    background-color: transparent;
    padding: 4px 10px;
    border-radius: 3px;
}}
QMenuBar::item:selected {{
    background-color: {surface_high};
    color: {cyan_accent};
}}
QMenu {{
    background-color: {surface_low};
    color: {text_primary};
    border: 1px solid {border_color};
}}
QMenu::item:selected {{
    background-color: {purple_accent};
    color: #ffffff;
}}
QStatusBar {{
    background-color: {surface_low};
    color: {text_muted};
    border-top: 1px solid {border_subtle};
}}
"""


class KpiCard(QFrame):
    """Cyberpunk telemetry KPI metric card matching HARF-drawing."""

    def __init__(
        self,
        title: str,
        initial_value: str = "--",
        unit: str = "",
        accent_color: str = CYAN,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.accent_color = accent_color
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet(f"""
            KpiCard {{
                background-color: {SURFACE_LOW};
                border: 1px solid {BORDER_SUBTLE};
                border-top: 2px solid {accent_color};
                border-radius: 6px;
                padding: 4px 8px;
            }}
            KpiCard:hover {{
                border-color: {accent_color};
                background-color: {SURFACE};
            }}
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(1)

        self.lbl_title = QLabel(title.upper())
        self.lbl_title.setStyleSheet(
            f"color: {TEXT_MUTED}; font-size: 9px; font-weight: 700;"
            " letter-spacing: 0.5px; background: transparent;"
        )
        layout.addWidget(self.lbl_title)

        val_row = QHBoxLayout()
        val_row.setContentsMargins(0, 0, 0, 0)
        val_row.setSpacing(4)

        self.lbl_value = QLabel(initial_value)
        self.lbl_value.setStyleSheet(
            f"color: {TEXT_PRIMARY}; font-size: 14px; font-weight: 800;"
            f" font-family: '{mono_font_family()}'; background: transparent;"
        )
        self.lbl_unit = QLabel(unit)
        self.lbl_unit.setStyleSheet(
            f"color: {accent_color}; font-size: 10px; font-weight: 600;"
            " background: transparent;"
        )
        val_row.addWidget(self.lbl_value)
        val_row.addWidget(self.lbl_unit)
        val_row.addStretch()
        layout.addLayout(val_row)

        self.lbl_detail = QLabel("")
        self.lbl_detail.setStyleSheet(
            f"color: {TEXT_MUTED}; font-size: 9px; background: transparent;"
        )
        layout.addWidget(self.lbl_detail)

    def set_data(
        self,
        value: str,
        unit: str | None = None,
        detail: str | None = None,
    ) -> None:
        self.lbl_value.setText(value)
        if unit is not None:
            self.lbl_unit.setText(unit)
        if detail is not None:
            self.lbl_detail.setText(detail)

    def value_text(self) -> str:
        return self.lbl_value.text()


def make_kpi_card(
    title: str,
    initial_value: str = "--",
    unit: str = "",
    accent_color: str = CYAN,
    parent: QWidget | None = None,
) -> KpiCard:
    """Create a neon-bordered KPI readout card."""
    return KpiCard(
        title=title,
        initial_value=initial_value,
        unit=unit,
        accent_color=accent_color,
        parent=parent,
    )
