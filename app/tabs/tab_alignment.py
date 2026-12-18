"""Tab 1: Live 532 nm SHG Alignment, Coarse M-SDS65 Overlap & Zero-Delay Scout."""

from __future__ import annotations

from collections import deque

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app.theme import AMBER, CYAN, GREEN, PINK, make_kpi_card
from app.widgets.neon_plots import NeonCurvePlot
from src.models import SimulatorSpec
from src.physics import compute_fwhm


class AlignmentTab(QWidget):
    """Pre-scan alignment, coarse M-SDS65 overlap strip-chart, and piezo scout."""

    live_preview_toggled = Signal(bool)
    dither_search_toggled = Signal(bool)
    roi_bounds_changed = Signal(float, float)
    park_mid_requested = Signal()
    set_current_as_zero_requested = Signal()
    run_scout_requested = Signal(int)
    apply_auto_window_requested = Signal(float, float)  # (x0_um, est_fwhm_fs)
    simulator_spec_changed = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._strip_history: deque[float] = deque(maxlen=240)
        self._last_detected_x0_um: float = 40.0
        self._last_est_pulse_fwhm_fs: float = 50.0
        self._syncing_roi = False

        root = QHBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)

        # -- Left Scrollable Control Column ----------------------------------
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(295)
        scroll.setMaximumWidth(355)
        ctrl = QWidget()
        ctrl_layout = QVBoxLayout(ctrl)
        ctrl_layout.setContentsMargins(6, 4, 8, 8)
        ctrl_layout.setSpacing(8)

        # Group 1: Live SHG Spectrum & ROI
        grp_live = QGroupBox("1. Live SHG Spectrum && ROI")
        form_live = QFormLayout(grp_live)
        form_live.setSpacing(6)

        self.btn_live = QPushButton("▶ Start Live Spectrum")
        self.btn_live.setObjectName("btn_primary")
        self.btn_live.setCheckable(True)
        self.btn_live.toggled.connect(self._on_live_toggled)
        form_live.addRow(self.btn_live)

        self.spin_roi_min = QDoubleSpinBox()
        self.spin_roi_min.setRange(200.0, 1100.0)
        self.spin_roi_min.setDecimals(1)
        self.spin_roi_min.setValue(480.0)
        self.spin_roi_min.valueChanged.connect(self._on_spin_roi_changed)
        form_live.addRow("SHG ROI Min (nm):", self.spin_roi_min)

        self.spin_roi_max = QDoubleSpinBox()
        self.spin_roi_max.setRange(200.0, 1100.0)
        self.spin_roi_max.setDecimals(1)
        self.spin_roi_max.setValue(585.0)
        self.spin_roi_max.valueChanged.connect(self._on_spin_roi_changed)
        form_live.addRow("SHG ROI Max (nm):", self.spin_roi_max)
        ctrl_layout.addWidget(grp_live)

        # Group 2: Coarse Manual M-SDS65 Stage Overlap Helper
        grp_coarse = QGroupBox("2. Coarse M-SDS65 Overlap Helper")
        v_coarse = QVBoxLayout(grp_coarse)
        v_coarse.setSpacing(6)

        self.btn_park_40 = QPushButton("Park Piezo at Mid-Range (40.0 µm)")
        self.btn_park_40.clicked.connect(self.park_mid_requested.emit)
        v_coarse.addWidget(self.btn_park_40)

        self.chk_dither = QCheckBox("Piezo Full-Stroke Dither Search")
        self.chk_dither.setToolTip(
            "Sweeps piezo across 10..90% stroke while dialing manual M-SDS65 "
            "so 532 nm SHG flashes as soon as overlap enters the 80 µm window"
        )
        self.chk_dither.toggled.connect(self.dither_search_toggled.emit)
        v_coarse.addWidget(self.chk_dither)

        self.btn_clear_strip = QPushButton("Clear Overlap Strip-Chart")
        self.btn_clear_strip.clicked.connect(self.clear_strip_chart)
        v_coarse.addWidget(self.btn_clear_strip)
        ctrl_layout.addWidget(grp_coarse)

        # Group 3: Zero-Delay Piezo Scout
        grp_scout = QGroupBox("3. Fine Piezo Zero-Delay Scout")
        form_scout = QFormLayout(grp_scout)
        form_scout.setSpacing(6)

        self.spin_scout_pts = QSpinBox()
        self.spin_scout_pts.setRange(12, 128)
        self.spin_scout_pts.setValue(36)
        form_scout.addRow("Scout Steps:", self.spin_scout_pts)

        self.btn_run_scout = QPushButton("⚡ Run Zero-Delay Scout")
        self.btn_run_scout.setObjectName("btn_primary")
        self.btn_run_scout.clicked.connect(
            lambda: self.run_scout_requested.emit(int(self.spin_scout_pts.value()))
        )
        form_scout.addRow(self.btn_run_scout)

        self.btn_pin_zero = QPushButton("Set Current Pos as τ = 0")
        self.btn_pin_zero.clicked.connect(self.set_current_as_zero_requested.emit)
        form_scout.addRow(self.btn_pin_zero)

        self.btn_apply_window = QPushButton("Apply x₀ && Window → Scan Tab")
        self.btn_apply_window.setObjectName("btn_accent")
        self.btn_apply_window.clicked.connect(self._emit_apply_window)
        form_scout.addRow(self.btn_apply_window)
        ctrl_layout.addWidget(grp_scout)

        # Group 4: Virtual Simulator Pulse Sandbox (live tunable!)
        self.grp_sim = QGroupBox("4. Virtual Beam Sandbox (1064 nm)")
        form_sim = QFormLayout(self.grp_sim)
        form_sim.setSpacing(6)

        self.spin_sim_fwhm = QDoubleSpinBox()
        self.spin_sim_fwhm.setRange(15.0, 200.0)
        self.spin_sim_fwhm.setValue(50.0)
        self.spin_sim_fwhm.valueChanged.connect(self._emit_sim_spec)
        form_sim.addRow("TL Pulse FWHM (fs):", self.spin_sim_fwhm)

        self.spin_sim_gdd = QDoubleSpinBox()
        self.spin_sim_gdd.setRange(-4000.0, 4000.0)
        self.spin_sim_gdd.setSingleStep(100.0)
        self.spin_sim_gdd.setValue(750.0)
        self.spin_sim_gdd.valueChanged.connect(self._emit_sim_spec)
        form_sim.addRow("Chirp GDD (fs²):", self.spin_sim_gdd)

        self.spin_sim_tod = QDoubleSpinBox()
        self.spin_sim_tod.setRange(-100000.0, 100000.0)
        self.spin_sim_tod.setSingleStep(2000.0)
        self.spin_sim_tod.setValue(12000.0)
        self.spin_sim_tod.valueChanged.connect(self._emit_sim_spec)
        form_sim.addRow("Cubic TOD (fs³):", self.spin_sim_tod)

        self.spin_sim_x0 = QDoubleSpinBox()
        self.spin_sim_x0.setRange(5.0, 75.0)
        self.spin_sim_x0.setDecimals(2)
        self.spin_sim_x0.setValue(40.0)
        self.spin_sim_x0.valueChanged.connect(self._emit_sim_spec)
        form_sim.addRow("True Overlap x₀ (µm):", self.spin_sim_x0)
        ctrl_layout.addWidget(self.grp_sim)

        ctrl_layout.addStretch()
        scroll.setWidget(ctrl)
        splitter.addWidget(scroll)

        # -- Right Plots & KPI Telemetry Area --------------------------------
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(4, 0, 0, 0)
        right_layout.setSpacing(6)

        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(6)
        self.kpi_peak_wl = make_kpi_card("SHG PEAK λ", "532.0", "nm", CYAN)
        self.kpi_shg_fwhm = make_kpi_card("SHG Δλ FWHM", "--", "nm", CYAN)
        self.kpi_roi_sig = make_kpi_card("ROI INTEGRAL", "--", "cts·nm", GREEN)
        self.kpi_x0 = make_kpi_card("DETECTED x₀", "40.00", "µm", PINK)
        self.kpi_est_pulse = make_kpi_card("EST. PULSE", "--", "fs", AMBER)
        for card in (
            self.kpi_peak_wl,
            self.kpi_shg_fwhm,
            self.kpi_roi_sig,
            self.kpi_x0,
            self.kpi_est_pulse,
        ):
            kpi_row.addWidget(card)
        right_layout.addLayout(kpi_row)

        v_split = QSplitter(Qt.Orientation.Vertical)
        self.plot_spectrum = NeonCurvePlot(
            title="Live Ocean Optics USB2000+ Spectrum (532 nm SHG Band)",
            x_label="Wavelength (nm)",
            y_label="Intensity (ADC counts)",
            curve_color=CYAN,
            enable_roi=True,
            roi_bounds=(480.0, 585.0),
        )
        self.plot_spectrum.roi_changed.connect(self._on_plot_roi_dragged)
        v_split.addWidget(self.plot_spectrum)

        bot_split = QSplitter(Qt.Orientation.Horizontal)
        self.plot_strip = NeonCurvePlot(
            title="Coarse M-SDS65 Overlap Monitor (Rolling SHG ROI Integral)",
            x_label="Frame Sample",
            y_label="Integrated SHG (cts·nm)",
            curve_color=GREEN,
        )
        self.plot_scout = NeonCurvePlot(
            title="Zero-Delay Piezo Scout (SHG Intensity Autocorrelation)",
            x_label="Piezo Position x (µm)",
            y_label="Integrated SHG (cts·nm)",
            curve_color=PINK,
        )
        bot_split.addWidget(self.plot_strip)
        bot_split.addWidget(self.plot_scout)
        v_split.addWidget(bot_split)
        v_split.setSizes([360, 270])

        right_layout.addWidget(v_split, 1)
        splitter.addWidget(right)
        splitter.setSizes([320, 940])

    def _on_live_toggled(self, checked: bool) -> None:
        if checked:
            self.btn_live.setText("⏸ Pause Live Spectrum")
        else:
            self.btn_live.setText("▶ Start Live Spectrum")
        self.live_preview_toggled.emit(checked)

    def set_live_button_state(self, active: bool) -> None:
        self.btn_live.blockSignals(True)
        self.btn_live.setChecked(active)
        self.btn_live.setText(
            "⏸ Pause Live Spectrum" if active else "▶ Start Live Spectrum"
        )
        self.btn_live.blockSignals(False)

    def _on_spin_roi_changed(self) -> None:
        if self._syncing_roi:
            return
        self._syncing_roi = True
        try:
            lo = float(self.spin_roi_min.value())
            hi = float(self.spin_roi_max.value())
            self.plot_spectrum.set_roi_region(lo, hi)
            self.roi_bounds_changed.emit(min(lo, hi), max(lo, hi))
        finally:
            self._syncing_roi = False

    def _on_plot_roi_dragged(self, lo: float, hi: float) -> None:
        if self._syncing_roi:
            return
        self._syncing_roi = True
        try:
            self.spin_roi_min.setValue(round(min(lo, hi), 1))
            self.spin_roi_max.setValue(round(max(lo, hi), 1))
            self.roi_bounds_changed.emit(min(lo, hi), max(lo, hi))
        finally:
            self._syncing_roi = False

    def set_roi_bounds(self, lo: float, hi: float) -> None:
        self._syncing_roi = True
        try:
            self.spin_roi_min.setValue(min(lo, hi))
            self.spin_roi_max.setValue(max(lo, hi))
            self.plot_spectrum.set_roi_region(min(lo, hi), max(lo, hi))
        finally:
            self._syncing_roi = False

    def clear_strip_chart(self) -> None:
        self._strip_history.clear()
        self.plot_strip.set_curve_data(np.empty(0), np.empty(0))

    def update_live_frame(
        self,
        wl_nm: np.ndarray,
        counts: np.ndarray,
        roi_signal: float,
    ) -> None:
        self.plot_spectrum.set_curve_data(wl_nm, counts)
        lo = min(self.spin_roi_min.value(), self.spin_roi_max.value())
        hi = max(self.spin_roi_min.value(), self.spin_roi_max.value())
        mask = (wl_nm >= lo) & (wl_nm <= hi)
        if np.any(mask):
            wl_sub = wl_nm[mask]
            c_sub = counts[mask]
            peak_wl = float(wl_sub[int(np.argmax(c_sub))])
            base = float(np.percentile(c_sub, 10.0))
            shg_fwhm = compute_fwhm(wl_sub, np.maximum(c_sub - base, 0.0))
            self.kpi_peak_wl.set_data(f"{peak_wl:.2f}", "nm")
            self.kpi_shg_fwhm.set_data(f"{shg_fwhm:.2f}", "nm")

        self.kpi_roi_sig.set_data(f"{roi_signal:,.0f}", "cts·nm")
        self._strip_history.append(roi_signal)
        y_hist = np.asarray(self._strip_history, dtype=np.float64)
        x_hist = np.arange(y_hist.size, dtype=np.float64)
        self.plot_strip.set_curve_data(x_hist, y_hist)

    def update_scout_progress(
        self, positions_um: np.ndarray, signals: np.ndarray
    ) -> None:
        self.plot_scout.set_curve_data(positions_um, signals)

    def apply_scout_result(
        self,
        x0_um: float,
        ac_fwhm_fs: float,
        positions_um: np.ndarray,
        signals: np.ndarray,
    ) -> None:
        self._last_detected_x0_um = x0_um
        est_pulse_fs = ac_fwhm_fs / np.sqrt(2.0) if ac_fwhm_fs > 0.0 else 50.0
        self._last_est_pulse_fwhm_fs = est_pulse_fs
        self.plot_scout.set_curve_data(positions_um, signals)
        self.plot_scout.set_marker_x(x0_um)
        self.kpi_x0.set_data(f"{x0_um:.3f}", "µm", detail="Locked at peak")
        self.kpi_est_pulse.set_data(
            f"{est_pulse_fs:.1f}",
            "fs",
            detail=f"AC: {ac_fwhm_fs:.1f} fs",
        )

    def _emit_apply_window(self) -> None:
        self.apply_auto_window_requested.emit(
            self._last_detected_x0_um, self._last_est_pulse_fwhm_fs
        )

    def current_simulator_spec(self) -> SimulatorSpec:
        return SimulatorSpec(
            fundamental_wavelength_nm=1064.0,
            pulse_fwhm_fs=float(self.spin_sim_fwhm.value()),
            gdd_fs2=float(self.spin_sim_gdd.value()),
            tod_fs3=float(self.spin_sim_tod.value()),
            true_zero_pos_um=float(self.spin_sim_x0.value()),
        )

    def _emit_sim_spec(self) -> None:
        self.simulator_spec_changed.emit(self.current_simulator_spec())

    def set_simulator_visible(self, visible: bool) -> None:
        self.grp_sim.setVisible(visible)
