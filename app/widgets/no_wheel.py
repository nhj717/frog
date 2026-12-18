"""Application-wide wheel-event guard for compact input widgets.

Prevents accidental trackpad/mouse-wheel value mutations on spinboxes,
comboboxes, and sliders while forwarding wheel scrolling cleanly to the
enclosing ``QAbstractScrollArea``.
"""

from __future__ import annotations

from PySide6.QtCore import QCoreApplication, QEvent, QObject, QPointF
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import (
    QAbstractScrollArea,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QSlider,
    QWidget,
)

__all__ = [
    "NoWheelEventFilter",
    "forward_wheel_to_scroll_area",
    "install_no_wheel_filter",
]

_FILTER_ATTR = "_frog_no_wheel_filter"
_forwarding = False


def forward_wheel_to_scroll_area(
    watched: QWidget, wheel: QWheelEvent
) -> bool:
    """Re-post ``wheel`` to the nearest enclosing ``QAbstractScrollArea``."""
    global _forwarding
    if _forwarding:
        return False
    area: QAbstractScrollArea | None = None
    parent = watched.parentWidget()
    while parent is not None:
        if isinstance(parent, QAbstractScrollArea):
            area = parent
            break
        parent = parent.parentWidget()
    if area is None:
        return False
    viewport = area.viewport()
    local = wheel.position()
    global_pos = watched.mapToGlobal(local.toPoint())
    view_pos = viewport.mapFromGlobal(global_pos)
    forwarded = QWheelEvent(
        QPointF(view_pos),
        QPointF(global_pos),
        wheel.pixelDelta(),
        wheel.angleDelta(),
        wheel.buttons(),
        wheel.modifiers(),
        wheel.phase(),
        wheel.inverted(),
    )
    _forwarding = True
    try:
        QCoreApplication.sendEvent(viewport, forwarded)
    finally:
        _forwarding = False
    return True


class NoWheelEventFilter(QObject):
    """Swallow wheel events aimed at spinboxes, comboboxes, and sliders."""

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Wheel and isinstance(
            watched, (QAbstractSpinBox, QComboBox, QSlider)
        ):
            if isinstance(event, QWheelEvent):
                forward_wheel_to_scroll_area(watched, event)
            event.ignore()
            return True
        return super().eventFilter(watched, event)


def install_no_wheel_filter(
    app: QApplication | None = None,
) -> NoWheelEventFilter | None:
    """Idempotently install ``NoWheelEventFilter`` on ``QApplication``."""
    target_app = app or QApplication.instance()
    if target_app is None:
        return None
    existing = getattr(target_app, _FILTER_ATTR, None)
    if isinstance(existing, NoWheelEventFilter):
        return existing
    flt = NoWheelEventFilter(target_app)
    target_app.installEventFilter(flt)
    setattr(target_app, _FILTER_ATTR, flt)
    return flt
