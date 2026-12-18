"""High-FPS PyQtGraph scientific plot widgets styled in Cyberpunk Neon.

Provides:
* ``NeonCurvePlot``: 1D scientific curve canvas with optional draggable ROI
  wavelength selector, vertical reference cursor, and live coordinate readout.
* ``NeonDualAxisPulsePlot``: Synchronized dual-Y-axis plot rendering normalized
  Intensity (left axis, cyan + optional green TL/reference overlay) alongside
  NaN-masked Phase in rad (right axis, pink dashed).
* ``NeonSpectrogramPlot``: 2D SHG-FROG spectrogram / residual heatmap resampled
  cleanly onto uniform wavelength coordinates with physical colorbar and cursor.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from app.theme import (
    AMBER,
    BORDER,
    BORDER_SUBTLE,
    CYAN,
    GREEN,
    PINK,
    SURFACE_LOW,
    SURFACE_LOWEST,
    TEXT_MUTED,
    TEXT_PRIMARY,
    configure_pyqtgraph_neon,
    make_neon_colormap,
    mono_font_family,
    ui_font_family,
)


def _style_axis_items(plot_item: pg.PlotItem) -> None:
    """Apply Cyberpunk Neon border, tick font, and grid styling to a PlotItem."""
    tick_font = QFont(mono_font_family(), 8)
    axis_pen = pg.mkPen(color=BORDER, width=1.0)
    text_pen = pg.mkPen(color=TEXT_MUTED)
    for side in ("bottom", "left", "top", "right"):
        ax = plot_item.getAxis(side)
        ax.enableAutoSIPrefix(False)
        ax.setPen(axis_pen)
        ax.setTextPen(text_pen)
        ax.setStyle(tickFont=tick_font)
    plot_item.showGrid(x=True, y=True, alpha=0.22)


def _make_card_frame(parent: QWidget | None = None) -> QFrame:
    frame = QFrame(parent)
    frame.setStyleSheet(
        f"QFrame {{ background-color: {SURFACE_LOW};"
        f" border: 1px solid {BORDER_SUBTLE}; border-radius: 6px; }}"
    )
    return frame


class NeonCurvePlot(QFrame):
    """1D live scientific curve canvas with optional ROI and marker line."""

    roi_changed = Signal(float, float)

    def __init__(
        self,
        title: str,
        x_label: str,
        y_label: str,
        curve_color: str = CYAN,
        enable_roi: bool = False,
        roi_bounds: tuple[float, float] = (480.0, 585.0),
        parent: QWidget | None = None,
    ) -> None:
        configure_pyqtgraph_neon()
        super().__init__(parent)
        self.setStyleSheet(
            f"NeonCurvePlot {{ background-color: {SURFACE_LOW};"
            f" border: 1px solid {BORDER_SUBTLE}; border-radius: 6px; }}"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 5, 6, 5)
        layout.setSpacing(2)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(2, 0, 2, 0)
        self.lbl_title = QLabel(title)
        self.lbl_title.setStyleSheet(
            f"color: {TEXT_PRIMARY}; font-family: '{ui_font_family()}';"
            " font-size: 11px; font-weight: 700; border: none;"
            " background: transparent;"
        )
        self.lbl_cursor = QLabel("x = --, y = --")
        self.lbl_cursor.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.lbl_cursor.setStyleSheet(
            f"color: {TEXT_MUTED}; font-family: '{mono_font_family()}';"
            " font-size: 9px; border: none; background: transparent;"
        )
        hdr.addWidget(self.lbl_title)
        hdr.addStretch()
        hdr.addWidget(self.lbl_cursor)
        layout.addLayout(hdr)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setBackground(SURFACE_LOWEST)
        self.plot_widget.setMenuEnabled(False)
        self.plot_item = self.plot_widget.getPlotItem()
        _style_axis_items(self.plot_item)
        label_style = {"color": TEXT_PRIMARY, "font-size": "10px"}
        self.plot_item.setLabel("bottom", x_label, **label_style)
        self.plot_item.setLabel("left", y_label, **label_style)
        layout.addWidget(self.plot_widget, 1)

        self.primary_curve = self.plot_item.plot(
            pen=pg.mkPen(color=curve_color, width=1.9)
        )
        self.secondary_curve = self.plot_item.plot(
            pen=pg.mkPen(color=GREEN, width=1.6, style=Qt.PenStyle.DashLine)
        )
        self.tertiary_curve = self.plot_item.plot(
            pen=pg.mkPen(color=AMBER, width=1.5, style=Qt.PenStyle.DotLine)
        )

        self.marker_line = pg.InfiniteLine(
            pos=0.0,
            angle=90,
            movable=False,
            pen=pg.mkPen(color=GREEN, width=1.4, style=Qt.PenStyle.DashLine),
        )
        self.marker_line.setVisible(False)
        self.plot_item.addItem(self.marker_line)

        self.roi_item: pg.LinearRegionItem | None = None
        self._suppress_roi_signal = False
        if enable_roi:
            self.roi_item = pg.LinearRegionItem(
                values=list(roi_bounds),
                brush=pg.mkBrush(0, 245, 255, 26),
                pen=pg.mkPen(color=CYAN, width=1.2, style=Qt.PenStyle.DashLine),
            )
            self.roi_item.sigRegionChanged.connect(self._on_roi_dragged)
            self.plot_item.addItem(self.roi_item)

        self.plot_widget.scene().sigMouseMoved.connect(self._on_mouse_moved)

    def _on_roi_dragged(self) -> None:
        if self._suppress_roi_signal or self.roi_item is None:
            return
        lo, hi = self.roi_item.getRegion()
        self.roi_changed.emit(float(lo), float(hi))

    def set_roi_region(self, lo: float, hi: float) -> None:
        if self.roi_item is None:
            return
        self._suppress_roi_signal = True
        try:
            self.roi_item.setRegion((min(lo, hi), max(lo, hi)))
        finally:
            self._suppress_roi_signal = False

    def set_curve_data(
        self,
        x: np.ndarray,
        y: np.ndarray,
        secondary_y: np.ndarray | None = None,
        tertiary_y: np.ndarray | None = None,
    ) -> None:
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if x_arr.size == 0 or y_arr.size != x_arr.size:
            self.primary_curve.clear()
            return
        self.primary_curve.setData(x_arr, y_arr, connect="finite")
        if secondary_y is not None and secondary_y.size == x_arr.size:
            self.secondary_curve.setData(
                x_arr, np.asarray(secondary_y, dtype=np.float64), connect="finite"
            )
        else:
            self.secondary_curve.clear()
        if tertiary_y is not None and tertiary_y.size == x_arr.size:
            self.tertiary_curve.setData(
                x_arr, np.asarray(tertiary_y, dtype=np.float64), connect="finite"
            )
        else:
            self.tertiary_curve.clear()

    def set_marker_x(self, x_pos: float | None) -> None:
        if x_pos is None or not np.isfinite(x_pos):
            self.marker_line.setVisible(False)
        else:
            self.marker_line.setPos(float(x_pos))
            self.marker_line.setVisible(True)

    def _on_mouse_moved(self, scene_pos) -> None:
        vb = self.plot_item.vb
        if self.plot_item.sceneBoundingRect().contains(scene_pos):
            pt = vb.mapSceneToView(scene_pos)
            self.lbl_cursor.setText(f"x = {pt.x():.4g}, y = {pt.y():.4g}")


class NeonDualAxisPulsePlot(QFrame):
    """Dual-Y-axis plot for Intensity (left, cyan/green) + Phase (right, pink)."""

    def __init__(
        self,
        title: str,
        x_label: str,
        intensity_label: str = "Norm. Intensity",
        phase_label: str = "Phase (rad)",
        parent: QWidget | None = None,
    ) -> None:
        configure_pyqtgraph_neon()
        super().__init__(parent)
        self.setStyleSheet(
            f"NeonDualAxisPulsePlot {{ background-color: {SURFACE_LOW};"
            f" border: 1px solid {BORDER_SUBTLE}; border-radius: 6px; }}"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 5, 6, 5)
        layout.setSpacing(2)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(2, 0, 2, 0)
        self.lbl_title = QLabel(title)
        self.lbl_title.setStyleSheet(
            f"color: {TEXT_PRIMARY}; font-family: '{ui_font_family()}';"
            " font-size: 11px; font-weight: 700; border: none;"
            " background: transparent;"
        )
        self.lbl_legend = QLabel("━ I   ┈┈ TL   ╌╌ φ")
        self.lbl_legend.setStyleSheet(
            f"color: {TEXT_MUTED}; font-family: '{mono_font_family()}';"
            " font-size: 9px; border: none; background: transparent;"
        )
        hdr.addWidget(self.lbl_title)
        hdr.addStretch()
        hdr.addWidget(self.lbl_legend)
        layout.addLayout(hdr)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setBackground(SURFACE_LOWEST)
        self.plot_widget.setMenuEnabled(False)
        self.plot_item = self.plot_widget.getPlotItem()
        _style_axis_items(self.plot_item)

        self.plot_item.setLabel(
            "bottom", x_label, **{"color": TEXT_PRIMARY, "font-size": "10px"}
        )
        self.plot_item.setLabel(
            "left", intensity_label, **{"color": CYAN, "font-size": "10px"}
        )
        self.plot_item.showAxis("right")
        right_ax = self.plot_item.getAxis("right")
        right_ax.setPen(pg.mkPen(color=PINK, width=1.0))
        right_ax.setTextPen(pg.mkPen(color=PINK))
        self.plot_item.setLabel(
            "right", phase_label, **{"color": PINK, "font-size": "10px"}
        )
        self.plot_item.setYRange(-0.04, 1.08, padding=0.0)

        self.phase_vb = pg.ViewBox()
        self.plot_item.scene().addItem(self.phase_vb)
        right_ax.linkToView(self.phase_vb)
        self.phase_vb.setXLink(self.plot_item)

        self.intensity_curve = self.plot_item.plot(
            pen=pg.mkPen(color=CYAN, width=2.2)
        )
        self.reference_curve = self.plot_item.plot(
            pen=pg.mkPen(color=GREEN, width=1.5, style=Qt.PenStyle.DotLine)
        )
        self.phase_curve = pg.PlotDataItem(
            pen=pg.mkPen(color=PINK, width=1.8, style=Qt.PenStyle.DashLine)
        )
        self.phase_vb.addItem(self.phase_curve)

        self.plot_item.vb.sigResized.connect(self._sync_phase_viewbox)
        layout.addWidget(self.plot_widget, 1)
        self._sync_phase_viewbox()

    def _sync_phase_viewbox(self) -> None:
        self.phase_vb.setGeometry(self.plot_item.vb.sceneBoundingRect())
        self.phase_vb.linkedViewChanged(self.plot_item.vb, self.phase_vb.XAxis)

    def set_pulse_data(
        self,
        x: np.ndarray,
        intensity: np.ndarray,
        phase_rad: np.ndarray,
        reference_intensity: np.ndarray | None = None,
        auto_zoom_core: bool = True,
    ) -> None:
        """Render monotonic sorted intensity, optional reference, and masked phase."""
        x_arr = np.asarray(x, dtype=np.float64)
        i_arr = np.asarray(intensity, dtype=np.float64)
        p_arr = np.asarray(phase_rad, dtype=np.float64)
        if x_arr.size < 2 or i_arr.size != x_arr.size:
            self.intensity_curve.clear()
            self.reference_curve.clear()
            self.phase_curve.clear()
            return

        order = np.argsort(x_arr)
        xs = x_arr[order]
        ys = i_arr[order]
        ps = p_arr[order] if p_arr.size == x_arr.size else np.full_like(xs, np.nan)

        self.intensity_curve.setData(xs, ys)
        if (
            reference_intensity is not None
            and reference_intensity.size == x_arr.size
        ):
            rs = np.asarray(reference_intensity, dtype=np.float64)[order]
            self.reference_curve.setData(xs, rs)
        else:
            self.reference_curve.clear()

        self.phase_curve.setData(xs, ps, connect="finite")

        finite_p = ps[np.isfinite(ps)]
        if finite_p.size >= 2:
            p_min, p_max = float(np.min(finite_p)), float(np.max(finite_p))
            pad = max(0.5, 0.2 * (p_max - p_min))
            self.phase_vb.setYRange(p_min - pad, p_max + pad, padding=0.0)
        else:
            self.phase_vb.setYRange(-np.pi, np.pi, padding=0.0)

        self.plot_item.setYRange(-0.04, 1.08, padding=0.0)
        if auto_zoom_core:
            active = ys >= 0.004 * max(float(np.max(ys)), 1.0e-12)
            if reference_intensity is not None and reference_intensity.size == xs.size:
                rs = np.asarray(reference_intensity, dtype=np.float64)[order]
                active = active | (rs >= 0.004 * max(float(np.max(rs)), 1.0e-12))
            idx = np.flatnonzero(active)
            if idx.size >= 2:
                span = max(float(xs[idx[-1]] - xs[idx[0]]), 1.0e-6)
                x_lo = max(float(xs[0]), float(xs[idx[0]]) - 0.35 * span)
                x_hi = min(float(xs[-1]), float(xs[idx[-1]]) + 0.35 * span)
                if x_hi > x_lo:
                    self.plot_item.setXRange(x_lo, x_hi, padding=0.02)


class NeonSpectrogramPlot(QFrame):
    """2D SHG-FROG spectrogram / residual heatmap with uniform wavelength grid."""

    def __init__(
        self,
        title: str,
        x_label: str = "Delay τ (fs)",
        y_label: str = "SHG Wavelength (nm)",
        colormap_kind: str = "spectrogram",
        parent: QWidget | None = None,
    ) -> None:
        configure_pyqtgraph_neon()
        super().__init__(parent)
        self.setStyleSheet(
            f"NeonSpectrogramPlot {{ background-color: {SURFACE_LOW};"
            f" border: 1px solid {BORDER_SUBTLE}; border-radius: 6px; }}"
        )
        self._colormap_kind = colormap_kind

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 5, 6, 5)
        layout.setSpacing(2)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(2, 0, 2, 0)
        self.lbl_title = QLabel(title)
        self.lbl_title.setStyleSheet(
            f"color: {TEXT_PRIMARY}; font-family: '{ui_font_family()}';"
            " font-size: 11px; font-weight: 700; border: none;"
            " background: transparent;"
        )
        self.lbl_cursor = QLabel("τ = -- fs, λ = -- nm")
        self.lbl_cursor.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.lbl_cursor.setStyleSheet(
            f"color: {TEXT_MUTED}; font-family: '{mono_font_family()}';"
            " font-size: 9px; border: none; background: transparent;"
        )
        hdr.addWidget(self.lbl_title)
        hdr.addStretch()
        hdr.addWidget(self.lbl_cursor)
        layout.addLayout(hdr)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setBackground(SURFACE_LOWEST)
        self.plot_widget.setMenuEnabled(False)
        self.plot_item = self.plot_widget.getPlotItem()
        _style_axis_items(self.plot_item)
        label_style = {"color": TEXT_PRIMARY, "font-size": "10px"}
        self.plot_item.setLabel("bottom", x_label, **label_style)
        self.plot_item.setLabel("left", y_label, **label_style)

        self.image_item = pg.ImageItem()
        self.plot_item.addItem(self.image_item)

        cmap = make_neon_colormap(colormap_kind)
        self.image_item.setColorMap(cmap)
        self.colorbar = pg.ColorBarItem(
            values=(0.0, 1.0),
            colorMap=cmap,
            interactive=False,
            width=10,
        )
        self.colorbar.setImageItem(self.image_item, insert_in=self.plot_item)
        self.colorbar.axis.setPen(pg.mkPen(color=BORDER))
        self.colorbar.axis.setTextPen(pg.mkPen(color=TEXT_MUTED))
        self.colorbar.axis.setStyle(tickFont=QFont(mono_font_family(), 8))

        layout.addWidget(self.plot_widget, 1)
        self.plot_widget.scene().sigMouseMoved.connect(self._on_mouse_moved)

    def set_colormap_kind(self, kind: str, title: str | None = None) -> None:
        if title is not None:
            self.lbl_title.setText(title)
        if kind == self._colormap_kind:
            return
        self._colormap_kind = kind
        cmap = make_neon_colormap(kind)
        self.image_item.setColorMap(cmap)
        self.colorbar.setColorMap(cmap)

    def set_spectrogram(
        self,
        delay_fs: np.ndarray,
        wavelength_nm: np.ndarray,
        matrix_wl_by_delay: np.ndarray,
        wl_bounds_nm: tuple[float, float] | None = None,
        symmetric_levels: bool = False,
    ) -> None:
        """Resample onto uniform wavelength grid and display physical ImageItem."""
        tau = np.asarray(delay_fs, dtype=np.float64)
        wl = np.asarray(wavelength_nm, dtype=np.float64)
        mat = np.asarray(matrix_wl_by_delay, dtype=np.float64)
        if tau.size < 2 or wl.size < 2 or mat.shape != (wl.size, tau.size):
            self.image_item.clear()
            return

        wl_order = np.argsort(wl)
        wl_asc = wl[wl_order]
        mat_asc = mat[wl_order, :]

        tau_order = np.argsort(tau)
        tau_asc = tau[tau_order]
        mat_asc = mat_asc[:, tau_order]

        if wl_bounds_nm is not None:
            w_lo = max(float(wl_asc[0]), min(wl_bounds_nm))
            w_hi = min(float(wl_asc[-1]), max(wl_bounds_nm))
            if w_hi <= w_lo:
                w_lo, w_hi = float(wl_asc[0]), float(wl_asc[-1])
        else:
            w_lo, w_hi = float(wl_asc[0]), float(wl_asc[-1])

        n_disp = min(max(wl_asc.size, 96), 220)
        wl_uniform = np.linspace(w_lo, w_hi, n_disp)

        # Fast vectorized linear interpolation onto uniform wavelength pixels
        idx_hi = np.searchsorted(wl_asc, wl_uniform, side="right")
        idx_hi = np.clip(idx_hi, 1, wl_asc.size - 1)
        idx_lo = idx_hi - 1
        denom = np.maximum(wl_asc[idx_hi] - wl_asc[idx_lo], 1.0e-12)
        alpha = ((wl_uniform - wl_asc[idx_lo]) / denom)[:, None]
        img_uniform = (1.0 - alpha) * mat_asc[idx_lo, :] + alpha * mat_asc[idx_hi, :]

        if symmetric_levels:
            vmax = max(float(np.max(np.abs(img_uniform))), 1.0e-6)
            levels = (-vmax, vmax)
        else:
            vmax = max(float(np.max(img_uniform)), 1.0e-6)
            levels = (0.0, vmax)

        self.image_item.setImage(img_uniform, autoLevels=False, levels=levels)
        self.colorbar.setLevels(levels)

        dt = float(tau_asc[-1] - tau_asc[0]) / max(tau_asc.size - 1, 1)
        dw = float(w_hi - w_lo) / max(n_disp - 1, 1)
        rect = QRectF(
            float(tau_asc[0]) - 0.5 * dt,
            float(w_lo) - 0.5 * dw,
            float(tau_asc[-1] - tau_asc[0]) + dt,
            float(w_hi - w_lo) + dw,
        )
        self.image_item.setRect(rect)

    def _on_mouse_moved(self, scene_pos) -> None:
        if self.plot_item.sceneBoundingRect().contains(scene_pos):
            pt = self.plot_item.vb.mapSceneToView(scene_pos)
            self.lbl_cursor.setText(
                f"τ = {pt.x():.1f} fs, λ = {pt.y():.2f} nm"
            )
