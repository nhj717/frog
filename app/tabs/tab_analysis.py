"""Tab 3: Multi-Start COPRA Precision Analysis, Virtual GDD Compressor & I/O."""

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
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app.theme import AMBER, CYAN, GREEN, PINK, PURPLE, make_kpi_card
from app.widgets.neon_plots import (
    NeonCurvePlot,
    NeonDualAxisPulsePlot,
    NeonSpectrogramPlot,
)
from src.frog_forward import compute_shg_frog_trace
from src.models import (
    PreprocessedTrace,
    RetrievalAlgorithm,
    RetrievalResult,
    ScanConfig,
)
from src.physics import (
    apply_spectral_dispersion,
    compute_fwhm,
    unwrap_and_mask_phase,
)
from src.preprocessing import compute_fundamental_autoconvolution_marginal


class AnalysisTab(QWidget):
    """Deep post-processing, multi-start COPRA, virtual compressor, and archival."""

    load_hdf5_requested = Signal()
    save_hdf5_requested = Signal()
    export_csv_requested = Signal()
    export_png_requested = Signal()
    load_osa_requested = Signal()
    run_precision_requested = Signal(str, int, int, float)
    flip_ambiguity_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._preprocessed: PreprocessedTrace | None = None
        self._result: RetrievalResult | None = None
        self._osa_spectrum: tuple[np.ndarray, np.ndarray] | None = None
        self._live_iters: list[int] = []
        self._live_g: list[float] = []
        self._syncing_comp = False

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

        # Group 1: Session File I/O
        grp_io = QGroupBox("1. Session && Export I/O")
        v_io = QVBoxLayout(grp_io)
        v_io.setSpacing(6)

        self.btn_load_h5 = QPushButton("📂 Load HDF5 Session (.h5)...")
        self.btn_load_h5.clicked.connect(self.load_hdf5_requested.emit)
        v_io.addWidget(self.btn_load_h5)

        self.btn_save_h5 = QPushButton("💾 Save HDF5 Session (.h5)...")
        self.btn_save_h5.clicked.connect(self.save_hdf5_requested.emit)
        v_io.addWidget(self.btn_save_h5)

        self.btn_export_csv = QPushButton("📄 Export Retrieved Pulse CSV...")
        self.btn_export_csv.clicked.connect(self.export_csv_requested.emit)
        v_io.addWidget(self.btn_export_csv)

        self.btn_export_png = QPushButton("🖼 Export Snapshot PNG...")
        self.btn_export_png.clicked.connect(self.export_png_requested.emit)
        v_io.addWidget(self.btn_export_png)
        ctrl_layout.addWidget(grp_io)

        # Group 2: Preprocessing & Multi-Start COPRA Polish
        grp_copra = QGroupBox("2. Multi-Start Precision Retrieval")
        form_copra = QFormLayout(grp_copra)
        form_copra.setSpacing(6)

        self.combo_algo = QComboBox()
        self.combo_algo.addItem(
            "COPRA (Local + L-BFGS-B)", RetrievalAlgorithm.COPRA.value
        )
        self.combo_algo.addItem(
            "PCGPA (Takagi SVD)", RetrievalAlgorithm.PCGPA.value
        )
        form_copra.addRow("Solver:", self.combo_algo)

        self.spin_multistart = QSpinBox()
        self.spin_multistart.setRange(1, 16)
        self.spin_multistart.setValue(4)
        form_copra.addRow("Multi-Start Seeds:", self.spin_multistart)

        self.spin_max_iter = QSpinBox()
        self.spin_max_iter.setRange(20, 600)
        self.spin_max_iter.setValue(120)
        form_copra.addRow("Max Iterations:", self.spin_max_iter)

        self.spin_noise_floor = QDoubleSpinBox()
        self.spin_noise_floor.setRange(0.0, 5.0)
        self.spin_noise_floor.setDecimals(2)
        self.spin_noise_floor.setSingleStep(0.05)
        self.spin_noise_floor.setValue(0.20)
        form_copra.addRow("Noise Floor (%):", self.spin_noise_floor)

        self.spin_tau_shift = QDoubleSpinBox()
        self.spin_tau_shift.setRange(-200.0, 200.0)
        self.spin_tau_shift.setDecimals(2)
        self.spin_tau_shift.setValue(0.0)
        form_copra.addRow("Fine Δτ₀ Shift (fs):", self.spin_tau_shift)

        self.chk_hot_px = QCheckBox("3-px Median Hot-Pixel Filter")
        self.chk_hot_px.setChecked(True)
        form_copra.addRow(self.chk_hot_px)

        self.btn_run_precision = QPushButton("⚡ Run Precision Retrieval")
        self.btn_run_precision.setObjectName("btn_primary")
        self.btn_run_precision.clicked.connect(self._emit_run_precision)
        form_copra.addRow(self.btn_run_precision)

        self.btn_flip = QPushButton("⇄ Flip SHG Parity (E(t) ↔ E*(-t))")
        self.btn_flip.clicked.connect(self.flip_ambiguity_requested.emit)
        form_copra.addRow(self.btn_flip)
        ctrl_layout.addWidget(grp_copra)

        # Group 3: Virtual Dispersion Compressor & Marginal Validation
        grp_comp = QGroupBox("3. Virtual Compressor && Marginals")
        v_comp = QVBoxLayout(grp_comp)
        v_comp.setSpacing(6)

        row_c = QHBoxLayout()
        self.spin_comp_gdd = QDoubleSpinBox()
        self.spin_comp_gdd.setRange(-6000.0, 6000.0)
        self.spin_comp_gdd.setSingleStep(25.0)
        self.spin_comp_gdd.setDecimals(1)
        self.spin_comp_gdd.setSuffix(" fs²")
        self.spin_comp_gdd.setValue(0.0)
        self.spin_comp_gdd.valueChanged.connect(self._on_comp_spin_changed)
        row_c.addWidget(self.spin_comp_gdd)

        self.btn_auto_comp = QPushButton("Auto -GDD")
        self.btn_auto_comp.setToolTip(
            "Set virtual compressor to cancel retrieved quadratic chirp (-GDD)"
        )
        self.btn_auto_comp.clicked.connect(self._auto_cancel_gdd)
        row_c.addWidget(self.btn_auto_comp)
        v_comp.addLayout(row_c)

        self.slider_comp_gdd = QSlider(Qt.Orientation.Horizontal)
        self.slider_comp_gdd.setRange(-6000, 6000)
        self.slider_comp_gdd.setValue(0)
        self.slider_comp_gdd.valueChanged.connect(self._on_comp_slider_changed)
        v_comp.addWidget(self.slider_comp_gdd)

        self.btn_reset_comp = QPushButton("Reset Virtual Compressor (0 fs²)")
        self.btn_reset_comp.clicked.connect(
            lambda: self.spin_comp_gdd.setValue(0.0)
        )
        v_comp.addWidget(self.btn_reset_comp)

        self.btn_load_osa = QPushButton("Load 1064 nm OSA Spectrum (.txt/.csv)")
        self.btn_load_osa.setToolTip(
            "Compare measured SHG frequency marginal against [S_fund * S_fund] "
            "to diagnose BBO phase-matching bandwidth clipping"
        )
        self.btn_load_osa.clicked.connect(self.load_osa_requested.emit)
        v_comp.addWidget(self.btn_load_osa)
        ctrl_layout.addWidget(grp_comp)

        ctrl_layout.addStretch()
        scroll.setWidget(ctrl)
        splitter.addWidget(scroll)

        # -- Right KPI Ribbon & 2x2 Diagnostic Canvas ------------------------
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(4, 0, 0, 0)
        right_layout.setSpacing(6)

        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(6)
        self.kpi_ret_fwhm = make_kpi_card("RETRIEVED FWHM", "--", "fs", CYAN)
        self.kpi_comp_fwhm = make_kpi_card(
            "VIRTUAL COMPRESSED", "--", "fs", GREEN
        )
        self.kpi_gdd = make_kpi_card("MEASURED GDD", "--", "fs²", PINK)
        self.kpi_tod = make_kpi_card("MEASURED TOD", "--", "fs³", PURPLE)
        self.kpi_final_g = make_kpi_card("FINAL FROG G", "--", "rms", AMBER)
        for card in (
            self.kpi_ret_fwhm,
            self.kpi_comp_fwhm,
            self.kpi_gdd,
            self.kpi_tod,
            self.kpi_final_g,
        ):
            kpi_row.addWidget(card)
        right_layout.addLayout(kpi_row)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(6)

        self.plot_residual = NeonSpectrogramPlot(
            title="Signed Trace Residual (I_meas - μ·I_ret)",
            x_label="Delay τ (fs)",
            y_label="SHG Wavelength (nm)",
            colormap_kind="residual",
        )
        self.plot_convergence = NeonCurvePlot(
            title="Solver Convergence Trajectory log₁₀(G)",
            x_label="Iteration",
            y_label="log₁₀(FROG Error G)",
            curve_color=CYAN,
        )
        self.plot_virtual_pulse = NeonDualAxisPulsePlot(
            title="Virtual Compressor: Compressed vs As-Measured",
            x_label="Time t (fs)",
            intensity_label="Norm. Intensity",
            phase_label="Compressed φ (rad)",
        )
        self.plot_virtual_pulse.lbl_legend.setText(
            "━ Comp   ┈┈ Meas   ╌╌ φ"
        )
        self.plot_marginals = NeonCurvePlot(
            title="SHG Frequency Marginal (Meas / Ret / OSA*OSA)",
            x_label="SHG Wavelength (nm)",
            y_label="Norm. Marginal",
            curve_color=CYAN,
        )

        grid.addWidget(self.plot_residual, 0, 0)
        grid.addWidget(self.plot_convergence, 0, 1)
        grid.addWidget(self.plot_virtual_pulse, 1, 0)
        grid.addWidget(self.plot_marginals, 1, 1)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

        right_layout.addLayout(grid, 1)
        splitter.addWidget(right)
        splitter.setSizes([345, 960])

    def _emit_run_precision(self) -> None:
        self._live_iters.clear()
        self._live_g.clear()
        self.run_precision_requested.emit(
            str(self.combo_algo.currentData()),
            int(self.spin_max_iter.value()),
            int(self.spin_multistart.value()),
            float(self.spin_tau_shift.value()),
        )

    def apply_conditioning_to_config(self, cfg: ScanConfig) -> ScanConfig:
        cfg.noise_floor_fraction = float(self.spin_noise_floor.value()) * 0.01
        cfg.median_hot_pixel = bool(self.chk_hot_px.isChecked())
        cfg.precision_max_iter = int(self.spin_max_iter.value())
        cfg.precision_multistart = int(self.spin_multistart.value())
        return cfg

    def record_iteration_progress(self, iter_idx: int, g_val: float) -> None:
        self._live_iters.append(iter_idx)
        self._live_g.append(np.log10(max(g_val, 1.0e-10)))
        self.plot_convergence.set_curve_data(
            np.asarray(self._live_iters, dtype=np.float64),
            np.asarray(self._live_g, dtype=np.float64),
        )

    def set_external_osa_spectrum(
        self, wl_nm: np.ndarray, counts: np.ndarray
    ) -> None:
        self._osa_spectrum = (wl_nm.copy(), counts.copy())
        self._refresh_marginals_plot()

    def display_analysis_result(
        self,
        preprocessed: PreprocessedTrace,
        result: RetrievalResult,
        roi_bounds_nm: tuple[float, float] = (480.0, 585.0),
    ) -> None:
        self._preprocessed = preprocessed
        self._result = result
        m = result.metrics

        self.kpi_ret_fwhm.set_data(
            f"{m.temporal_fwhm_fs:.2f}",
            "fs",
            detail=f"TL: {m.transform_limited_fwhm_fs:.2f} fs",
        )
        self.kpi_gdd.set_data(f"{m.gdd_fs2:+.1f}", "fs²")
        self.kpi_tod.set_data(f"{m.tod_fs3:+.0f}", "fs³")
        self.kpi_final_g.set_data(
            f"{m.frog_error_g:.5f}",
            f"({result.algorithm.value.upper()})",
            detail=f"{result.iterations_run} iterations",
        )

        diff = result.measured_trace - result.retrieved_trace
        self.plot_residual.set_spectrogram(
            result.delay_fs,
            result.shg_wavelength_nm,
            diff,
            wl_bounds_nm=roi_bounds_nm,
            symmetric_levels=True,
        )

        if result.error_history.size >= 1:
            it_x = np.arange(1, result.error_history.size + 1, dtype=np.float64)
            log_g = np.log10(np.maximum(result.error_history, 1.0e-10))
            self.plot_convergence.set_curve_data(it_x, log_g)

        self._refresh_virtual_compressor()
        self._refresh_marginals_plot()

    def _on_comp_spin_changed(self, val: float) -> None:
        if self._syncing_comp:
            return
        self._syncing_comp = True
        try:
            self.slider_comp_gdd.setValue(int(round(val)))
        finally:
            self._syncing_comp = False
        self._refresh_virtual_compressor()

    def _on_comp_slider_changed(self, val: int) -> None:
        if self._syncing_comp:
            return
        self._syncing_comp = True
        try:
            self.spin_comp_gdd.setValue(float(val))
        finally:
            self._syncing_comp = False
        self._refresh_virtual_compressor()

    def _auto_cancel_gdd(self) -> None:
        if self._result is None:
            return
        self.spin_comp_gdd.setValue(-float(self._result.metrics.gdd_fs2))

    def _refresh_virtual_compressor(self) -> None:
        if self._result is None or self._preprocessed is None:
            return
        dt_s = float(self._preprocessed.dt_fs) * 1.0e-15
        delta_gdd = float(self.spin_comp_gdd.value())
        e_comp = apply_spectral_dispersion(
            self._result.e_time, dt_s=dt_s, gdd_fs2=delta_gdd
        )
        i_comp = np.abs(e_comp) ** 2
        peak = float(np.max(i_comp)) if i_comp.size > 0 else 0.0
        i_comp_norm = i_comp / peak if peak > 0.0 else i_comp
        comp_fwhm = compute_fwhm(self._result.time_fs, i_comp_norm)
        phase_masked, _ = unwrap_and_mask_phase(e_comp, threshold_fraction=0.01)

        self.kpi_comp_fwhm.set_data(
            f"{comp_fwhm:.2f}",
            "fs",
            detail=f"ΔGDD = {delta_gdd:+.0f} fs²",
        )
        self.plot_virtual_pulse.set_pulse_data(
            self._result.time_fs,
            i_comp_norm,
            phase_masked,
            reference_intensity=self._result.temporal_intensity,
        )

    def _refresh_marginals_plot(self) -> None:
        if self._preprocessed is None or self._result is None:
            return
        pre = self._preprocessed
        res = self._result
        wl_shg = pre.shg_wavelength_nm
        valid = (wl_shg >= 450.0) & (wl_shg <= 620.0)
        if int(np.count_nonzero(valid)) < 8:
            valid = np.ones_like(wl_shg, dtype=bool)

        order = np.argsort(wl_shg[valid])
        x_wl = wl_shg[valid][order]

        m_meas = pre.freq_marginal[valid][order]
        if float(np.max(m_meas)) > 0.0:
            m_meas = m_meas / float(np.max(m_meas))

        dt_s = float(pre.dt_fs) * 1.0e-15
        ret_trace = compute_shg_frog_trace(res.e_time, dt_s, normalize=False)
        m_ret_full = np.sum(ret_trace, axis=1)
        m_ret = m_ret_full[valid][order]
        if float(np.max(m_ret)) > 0.0:
            m_ret = m_ret / float(np.max(m_ret))

        m_osa: np.ndarray | None = None
        if self._osa_spectrum is not None:
            osa_wl, osa_cts = self._osa_spectrum
            osa_full = compute_fundamental_autoconvolution_marginal(
                osa_wl, osa_cts, pre
            )
            m_osa = osa_full[valid][order]

        self.plot_marginals.set_curve_data(
            x_wl, m_meas, secondary_y=m_ret, tertiary_y=m_osa
        )
