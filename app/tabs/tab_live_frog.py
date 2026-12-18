"""Tab 2: Progressive & Continuous Oscilloscope SHG-FROG Scan + Live Retrieval."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app.theme import AMBER, CYAN, GREEN, PINK, PURPLE, make_kpi_card
from app.widgets.neon_plots import NeonDualAxisPulsePlot, NeonSpectrogramPlot
from src.models import (
    SCAN_PRESETS,
    PreprocessedTrace,
    RawFrogScan,
    RetrievalAlgorithm,
    RetrievalResult,
    ScanConfig,
    ScanStrategy,
)


class LiveFrogTab(QWidget):
    """Main SHG-FROG acquisition and live pulse retrieval dashboard."""

    start_scan_requested = Signal()
    stop_scan_requested = Signal()
    flip_ambiguity_requested = Signal()
    send_to_analysis_requested = Signal()
    save_hdf5_requested = Signal()
    config_edited = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._show_residual = False
        self._last_retrieval: RetrievalResult | None = None
        self._loading_ui = False

        root = QHBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)

        # -- Left Scrollable Control Column ----------------------------------
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(315)
        scroll.setMaximumWidth(380)
        ctrl = QWidget()
        ctrl_layout = QVBoxLayout(ctrl)
        ctrl_layout.setContentsMargins(6, 4, 8, 8)
        ctrl_layout.setSpacing(8)

        # Group 1: Conjugate FFT Grid Preset & Delay Parameters
        grp_grid = QGroupBox("1. Conjugate Scan Grid (1064→532 nm)")
        form_grid = QFormLayout(grp_grid)
        form_grid.setSpacing(6)

        self.combo_preset = QComboBox()
        for p in SCAN_PRESETS:
            self.combo_preset.addItem(p.name)
        self.combo_preset.addItem("Custom")
        self.combo_preset.setCurrentIndex(1)  # Balanced Standard (128x128)
        self.combo_preset.currentIndexChanged.connect(self._on_preset_selected)
        form_grid.addRow("Preset:", self.combo_preset)

        self.spin_x0 = QDoubleSpinBox()
        self.spin_x0.setRange(0.0, 400.0)
        self.spin_x0.setDecimals(3)
        self.spin_x0.setSingleStep(0.25)
        self.spin_x0.setValue(40.0)
        self.spin_x0.valueChanged.connect(self._on_param_edited)
        form_grid.addRow("Zero-Delay x₀ (µm):", self.spin_x0)

        self.combo_grid_n = QComboBox()
        for n_val in (64, 128, 256):
            self.combo_grid_n.addItem(str(n_val), n_val)
        self.combo_grid_n.setCurrentIndex(1)
        self.combo_grid_n.currentIndexChanged.connect(self._on_custom_grid_edited)
        form_grid.addRow("FFT Grid N×N:", self.combo_grid_n)

        self.spin_dt_fs = QDoubleSpinBox()
        self.spin_dt_fs.setRange(0.5, 25.0)
        self.spin_dt_fs.setDecimals(2)
        self.spin_dt_fs.setSingleStep(0.25)
        self.spin_dt_fs.setValue(3.5)
        self.spin_dt_fs.valueChanged.connect(self._on_custom_grid_edited)
        form_grid.addRow("Delay Step Δτ (fs):", self.spin_dt_fs)

        self.spin_n_steps = QSpinBox()
        self.spin_n_steps.setRange(16, 512)
        self.spin_n_steps.setValue(128)
        self.spin_n_steps.valueChanged.connect(self._on_param_edited)
        form_grid.addRow("Piezo Delay Steps:", self.spin_n_steps)

        self.combo_strategy = QComboBox()
        self.combo_strategy.addItem(
            "Progressive (3-Pass Live)", ScanStrategy.PROGRESSIVE.value
        )
        self.combo_strategy.addItem(
            "Monotonic Linear", ScanStrategy.LINEAR.value
        )
        self.combo_strategy.currentIndexChanged.connect(self._on_param_edited)
        form_grid.addRow("Scan Order:", self.combo_strategy)

        self.spin_settle_um = QDoubleSpinBox()
        self.spin_settle_um.setRange(0.005, 0.500)
        self.spin_settle_um.setDecimals(3)
        self.spin_settle_um.setSingleStep(0.005)
        self.spin_settle_um.setValue(0.030)
        self.spin_settle_um.valueChanged.connect(self._on_param_edited)
        form_grid.addRow("CL Settle Tol (µm):", self.spin_settle_um)

        self.spin_fund_wl = QDoubleSpinBox()
        self.spin_fund_wl.setRange(400.0, 2200.0)
        self.spin_fund_wl.setDecimals(1)
        self.spin_fund_wl.setValue(1064.0)
        self.spin_fund_wl.valueChanged.connect(self._on_param_edited)
        form_grid.addRow("Fundamental λ₀ (nm):", self.spin_fund_wl)
        ctrl_layout.addWidget(grp_grid)

        # Group 2: Live Retrieval & Oscilloscope Loop
        grp_ret = QGroupBox("2. Live Retrieval && Oscilloscope")
        form_ret = QFormLayout(grp_ret)
        form_ret.setSpacing(6)

        self.chk_live_ret = QCheckBox("Enable Live Pulse Retrieval")
        self.chk_live_ret.setChecked(True)
        self.chk_live_ret.toggled.connect(self._on_param_edited)
        form_ret.addRow(self.chk_live_ret)

        self.combo_live_algo = QComboBox()
        self.combo_live_algo.addItem(
            "PCGPA (Fast Warm-Start)", RetrievalAlgorithm.PCGPA.value
        )
        self.combo_live_algo.addItem(
            "COPRA (Local + L-BFGS)", RetrievalAlgorithm.COPRA.value
        )
        self.combo_live_algo.currentIndexChanged.connect(self._on_param_edited)
        form_ret.addRow("Live Solver:", self.combo_live_algo)

        self.spin_live_iter = QSpinBox()
        self.spin_live_iter.setRange(10, 200)
        self.spin_live_iter.setValue(35)
        self.spin_live_iter.valueChanged.connect(self._on_param_edited)
        form_ret.addRow("Live Max Iters:", self.spin_live_iter)

        self.chk_oscilloscope = QCheckBox("Continuous Oscilloscope Loop")
        self.chk_oscilloscope.setToolTip(
            "Continuously repeats sweeps with warm-started retrieval for real-time "
            "compressor / chirped-mirror dispersion tuning"
        )
        self.chk_oscilloscope.toggled.connect(self._on_param_edited)
        form_ret.addRow(self.chk_oscilloscope)

        self.chk_residual_view = QCheckBox("Show Trace Residual (Top-Right)")
        self.chk_residual_view.toggled.connect(self._on_residual_toggled)
        form_ret.addRow(self.chk_residual_view)
        ctrl_layout.addWidget(grp_ret)

        # Group 3: Execution & Handoff Actions
        grp_act = QGroupBox("3. Acquisition && Actions")
        v_act = QVBoxLayout(grp_act)
        v_act.setSpacing(6)

        self.btn_start = QPushButton("▶ Start FROG Scan")
        self.btn_start.setObjectName("btn_primary")
        self.btn_start.clicked.connect(self.start_scan_requested.emit)
        v_act.addWidget(self.btn_start)

        self.btn_stop = QPushButton("■ Stop Scan")
        self.btn_stop.setObjectName("btn_danger")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_scan_requested.emit)
        v_act.addWidget(self.btn_stop)

        self.bar_scan = QProgressBar()
        self.bar_scan.setRange(0, 100)
        self.bar_scan.setValue(0)
        self.bar_scan.setFormat("Idle")
        v_act.addWidget(self.bar_scan)

        self.btn_flip = QPushButton("⇄ Flip SHG Parity (E(t) ↔ E*(-t))")
        self.btn_flip.clicked.connect(self.flip_ambiguity_requested.emit)
        v_act.addWidget(self.btn_flip)

        self.btn_to_analysis = QPushButton("Open in Precision Analysis →")
        self.btn_to_analysis.setObjectName("btn_accent")
        self.btn_to_analysis.clicked.connect(self.send_to_analysis_requested.emit)
        v_act.addWidget(self.btn_to_analysis)

        self.btn_save_h5 = QPushButton("💾 Save Session HDF5 (.h5)...")
        self.btn_save_h5.clicked.connect(self.save_hdf5_requested.emit)
        v_act.addWidget(self.btn_save_h5)
        ctrl_layout.addWidget(grp_act)

        ctrl_layout.addStretch()
        scroll.setWidget(ctrl)
        splitter.addWidget(scroll)

        # -- Right KPI Ribbon & 2x2 Live PyQtGraph Neon Canvas ---------------
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(4, 0, 0, 0)
        right_layout.setSpacing(6)

        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(6)
        self.kpi_fwhm = make_kpi_card("PULSE FWHM", "--", "fs", CYAN)
        self.kpi_spec = make_kpi_card("SPECTRAL FWHM", "--", "nm", GREEN)
        self.kpi_tbp = make_kpi_card("TIME-BANDWIDTH", "--", "TBP", PURPLE)
        self.kpi_gdd = make_kpi_card("CHIRP GDD", "--", "fs²", PINK)
        self.kpi_g = make_kpi_card("FROG ERROR G", "--", "rms", AMBER)
        for card in (
            self.kpi_fwhm,
            self.kpi_spec,
            self.kpi_tbp,
            self.kpi_gdd,
            self.kpi_g,
        ):
            kpi_row.addWidget(card)
        right_layout.addLayout(kpi_row)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(6)

        self.plot_meas_trace = NeonSpectrogramPlot(
            title="Measured SHG-FROG Trace I_meas(λ, τ)",
            x_label="Delay τ (fs)",
            y_label="SHG Wavelength (nm)",
            colormap_kind="spectrogram",
        )
        self.plot_ret_trace = NeonSpectrogramPlot(
            title="Retrieved SHG-FROG Trace μ·I_ret(λ, τ)",
            x_label="Delay τ (fs)",
            y_label="SHG Wavelength (nm)",
            colormap_kind="spectrogram",
        )
        self.plot_temporal = NeonDualAxisPulsePlot(
            title="Retrieved Temporal Pulse I(t) & Phase φ(t)",
            x_label="Time t (fs)",
            intensity_label="Norm. Intensity",
            phase_label="Phase φ (rad)",
        )
        self.plot_spectral = NeonDualAxisPulsePlot(
            title="Retrieved Fundamental Spectrum S(λ) & Phase ψ(λ)",
            x_label="Fundamental Wavelength (nm)",
            intensity_label="Norm. Spectrum",
            phase_label="Phase ψ (rad)",
        )
        self.plot_spectral.lbl_legend.setText("━ S(λ)   ╌╌ ψ(λ)")

        grid.addWidget(self.plot_meas_trace, 0, 0)
        grid.addWidget(self.plot_ret_trace, 0, 1)
        grid.addWidget(self.plot_temporal, 1, 0)
        grid.addWidget(self.plot_spectral, 1, 1)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

        right_layout.addLayout(grid, 1)
        splitter.addWidget(right)
        splitter.setSizes([345, 960])

    def _on_preset_selected(self, idx: int) -> None:
        if self._loading_ui or idx < 0 or idx >= len(SCAN_PRESETS):
            return
        preset = SCAN_PRESETS[idx]
        self._loading_ui = True
        try:
            n_idx = self.combo_grid_n.findData(preset.grid_n)
            if n_idx >= 0:
                self.combo_grid_n.setCurrentIndex(n_idx)
            self.spin_dt_fs.setValue(preset.dt_fs)
            self.spin_n_steps.setValue(preset.grid_n)
        finally:
            self._loading_ui = False
        self.config_edited.emit()

    def _on_custom_grid_edited(self) -> None:
        if self._loading_ui:
            return
        self._loading_ui = True
        try:
            self.combo_preset.setCurrentIndex(len(SCAN_PRESETS))
        finally:
            self._loading_ui = False
        self.config_edited.emit()

    def _on_param_edited(self) -> None:
        if not self._loading_ui:
            self.config_edited.emit()

    def set_scanning_active(self, active: bool) -> None:
        self.btn_start.setEnabled(not active)
        self.btn_stop.setEnabled(active)

    def apply_to_config(self, cfg: ScanConfig) -> ScanConfig:
        cfg.center_pos_um = float(self.spin_x0.value())
        cfg.grid_n = int(self.combo_grid_n.currentData() or 128)
        cfg.dt_fs = float(self.spin_dt_fs.value())
        cfg.n_delay_steps = int(self.spin_n_steps.value())
        cfg.strategy = ScanStrategy(str(self.combo_strategy.currentData()))
        cfg.settle_tol_um = float(self.spin_settle_um.value())
        cfg.fundamental_wavelength_nm = float(self.spin_fund_wl.value())
        cfg.live_retrieval = bool(self.chk_live_ret.isChecked())
        cfg.live_algorithm = RetrievalAlgorithm(
            str(self.combo_live_algo.currentData())
        )
        cfg.live_max_iter = int(self.spin_live_iter.value())
        cfg.continuous_loop = bool(self.chk_oscilloscope.isChecked())
        return cfg

    def load_from_config(self, cfg: ScanConfig) -> None:
        self._loading_ui = True
        try:
            self.spin_x0.setValue(cfg.center_pos_um)
            n_idx = self.combo_grid_n.findData(cfg.grid_n)
            if n_idx >= 0:
                self.combo_grid_n.setCurrentIndex(n_idx)
            self.spin_dt_fs.setValue(cfg.dt_fs)
            self.spin_n_steps.setValue(cfg.n_delay_steps)
            s_idx = self.combo_strategy.findData(cfg.strategy.value)
            if s_idx >= 0:
                self.combo_strategy.setCurrentIndex(s_idx)
            self.spin_settle_um.setValue(cfg.settle_tol_um)
            self.spin_fund_wl.setValue(cfg.fundamental_wavelength_nm)
            self.chk_live_ret.setChecked(cfg.live_retrieval)
            a_idx = self.combo_live_algo.findData(cfg.live_algorithm.value)
            if a_idx >= 0:
                self.combo_live_algo.setCurrentIndex(a_idx)
            self.spin_live_iter.setValue(cfg.live_max_iter)
            self.chk_oscilloscope.setChecked(cfg.continuous_loop)

            matched_preset = len(SCAN_PRESETS)
            for idx, p in enumerate(SCAN_PRESETS):
                if (
                    p.grid_n == cfg.grid_n
                    and abs(p.dt_fs - cfg.dt_fs) < 1.0e-3
                    and cfg.n_delay_steps == cfg.grid_n
                ):
                    matched_preset = idx
                    break
            self.combo_preset.setCurrentIndex(matched_preset)
        finally:
            self._loading_ui = False

    def update_raw_scan_progress(
        self,
        sweep_idx: int,
        steps_done: int,
        total_steps: int,
        raw_scan: RawFrogScan,
        roi_bounds_nm: tuple[float, float],
    ) -> None:
        pct = int(round(100.0 * float(steps_done) / max(float(total_steps), 1.0)))
        self.bar_scan.setValue(pct)
        self.bar_scan.setFormat(
            f"Sweep #{sweep_idx}: {steps_done}/{total_steps} ({pct}%)"
        )

        # Render live filling raw spectrogram within ROI
        lo, hi = min(roi_bounds_nm), max(roi_bounds_nm)
        wl = raw_scan.wavelengths_nm
        mask = (wl >= lo) & (wl <= hi)
        if int(np.count_nonzero(mask)) < 8:
            mask = np.ones_like(wl, dtype=bool)
        mat = raw_scan.raw_counts[mask, :].copy()
        if raw_scan.dark_counts is not None and (
            raw_scan.dark_counts.shape[0] == wl.shape[0]
        ):
            mat = np.maximum(mat - raw_scan.dark_counts[mask, None], 0.0)
        self.plot_meas_trace.set_spectrogram(
            raw_scan.delays_fs,
            wl[mask],
            mat,
            wl_bounds_nm=(lo, hi),
        )

    def display_retrieval(
        self,
        sweep_idx: int,
        preprocessed: PreprocessedTrace,
        result: RetrievalResult,
        roi_bounds_nm: tuple[float, float],
    ) -> None:
        self._last_retrieval = result
        m = result.metrics
        self.kpi_fwhm.set_data(
            f"{m.temporal_fwhm_fs:.2f}",
            "fs",
            detail=f"TL: {m.transform_limited_fwhm_fs:.2f} fs",
        )
        self.kpi_spec.set_data(
            f"{m.spectral_fwhm_nm:.2f}",
            "nm",
            detail=f"{m.spectral_fwhm_thz:.2f} THz",
        )
        self.kpi_tbp.set_data(
            f"{m.tbp:.3f}",
            "TBP",
            detail="Gauss TL: 0.441",
        )
        self.kpi_gdd.set_data(
            f"{m.gdd_fs2:+.0f}",
            "fs²",
            detail=f"TOD: {m.tod_fs3:+.0f} fs³",
        )
        self.kpi_g.set_data(
            f"{m.frog_error_g:.4f}",
            f"({result.algorithm.value.upper()})",
            detail=f"Sweep #{sweep_idx} • {result.iterations_run} iters",
        )

        lo, hi = min(roi_bounds_nm), max(roi_bounds_nm)
        self.plot_meas_trace.set_spectrogram(
            preprocessed.delay_fs,
            preprocessed.shg_wavelength_nm,
            result.measured_trace,
            wl_bounds_nm=(lo, hi),
        )
        self._refresh_top_right_trace(roi_bounds_nm=(lo, hi))

        self.plot_temporal.set_pulse_data(
            result.time_fs,
            result.temporal_intensity,
            result.temporal_phase_rad,
            reference_intensity=result.transform_limited_intensity,
        )

        # Restrict fundamental spectrum display to clean physical window around 1064 nm
        fund_wl = result.fundamental_wavelength_nm
        valid = (fund_wl >= 700.0) & (fund_wl <= 1650.0)
        if int(np.count_nonzero(valid)) >= 8:
            self.plot_spectral.set_pulse_data(
                fund_wl[valid],
                result.spectral_intensity[valid],
                result.spectral_phase_rad[valid],
            )
        else:
            self.plot_spectral.set_pulse_data(
                fund_wl,
                result.spectral_intensity,
                result.spectral_phase_rad,
            )

    def _on_residual_toggled(self, checked: bool) -> None:
        self._show_residual = checked
        self._refresh_top_right_trace()

    def _refresh_top_right_trace(
        self, roi_bounds_nm: tuple[float, float] | None = None
    ) -> None:
        res = self._last_retrieval
        if res is None:
            return
        bounds = roi_bounds_nm or (480.0, 585.0)
        if self._show_residual:
            self.plot_ret_trace.set_colormap_kind(
                "residual", title="Trace Residual Map (I_meas - μ·I_ret)"
            )
            diff = res.measured_trace - res.retrieved_trace
            self.plot_ret_trace.set_spectrogram(
                res.delay_fs,
                res.shg_wavelength_nm,
                diff,
                wl_bounds_nm=bounds,
                symmetric_levels=True,
            )
        else:
            self.plot_ret_trace.set_colormap_kind(
                "spectrogram", title="Retrieved SHG-FROG Trace μ·I_ret(λ, τ)"
            )
            self.plot_ret_trace.set_spectrogram(
                res.delay_fs,
                res.shg_wavelength_nm,
                res.retrieved_trace,
                wl_bounds_nm=bounds,
                symmetric_levels=False,
            )
