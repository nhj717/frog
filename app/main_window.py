"""Main SHG-FROG Workstation window: persistent Hardware HUD + 3 workflow tabs."""

from __future__ import annotations

import contextlib
import threading
from pathlib import Path

import numpy as np
from PySide6.QtCore import QLocale, Qt, QThread, QTimer
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.tabs.tab_alignment import AlignmentTab
from app.tabs.tab_analysis import AnalysisTab
from app.tabs.tab_live_frog import LiveFrogTab
from app.theme import build_cyberpunk_qss, set_application_font
from app.widgets.hardware_hud import HardwareHud
from app.widgets.no_wheel import install_no_wheel_filter
from app.workers import (
    FrogScanWorker,
    LiveSpectrumWorker,
    PrecisionRetrieveWorker,
    ZeroDelayScoutWorker,
)
from src.hardware import (
    NV401CLEPiezoDriver,
    PiezoBackend,
    SpectrometerBackend,
    USB2000PlusDriver,
    VirtualPiezoStage,
    VirtualUSB2000Plus,
    create_virtual_lab_bench,
    list_available_serial_ports,
)
from src.io_hdf5 import (
    export_retrieved_pulse_csv,
    load_config_json,
    load_frog_session_hdf5,
    load_two_column_spectrum_txt,
    save_config_json,
    save_frog_session_hdf5,
)
from src.models import (
    PreprocessedTrace,
    RawFrogScan,
    RetrievalAlgorithm,
    RetrievalResult,
    ScanConfig,
    SimulatorSpec,
)
from src.physics import stage_um_to_delay_fs
from src.retrieval import flip_time_direction


class MainWindow(QMainWindow):
    """Non-Collinear SHG-FROG Measurement & Live Retrieval Workstation."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        start_in_simulator: bool = True,
    ) -> None:
        super().__init__()
        install_no_wheel_filter()
        QLocale.setDefault(QLocale.c())
        self.setLocale(QLocale.c())
        set_application_font()

        self.setWindowTitle(
            "SHG-FROG Workstation (1064→532 nm | NV 40/1 CLE + USB2000+)"
        )
        self.resize(1320, 840)
        self.setStyleSheet(build_cyberpunk_qss())

        self.config_path = Path(config_path) if config_path else None
        self.scan_config = ScanConfig()
        self._hw_lock = threading.RLock()
        self._is_simulator = True
        self._piezo: PiezoBackend
        self._spectrometer: SpectrometerBackend
        self._piezo, self._spectrometer = create_virtual_lab_bench()

        self._dark_counts: np.ndarray | None = None
        self._last_raw_scan: RawFrogScan | None = None
        self._last_preprocessed: PreprocessedTrace | None = None
        self._last_retrieval: RetrievalResult | None = None

        self._live_worker: LiveSpectrumWorker | None = None
        self._scout_worker: ZeroDelayScoutWorker | None = None
        self._scan_worker: FrogScanWorker | None = None
        self._precision_worker: PrecisionRetrieveWorker | None = None
        self._closed = False

        # -- Central Layout: Persistent Hardware HUD + 3 Tabs ----------------
        central = QWidget()
        v_main = QVBoxLayout(central)
        v_main.setContentsMargins(8, 8, 8, 6)
        v_main.setSpacing(6)

        self.hud = HardwareHud()
        v_main.addWidget(self.hud, 0)

        self.tab_alignment = AlignmentTab()
        self.tab_live_frog = LiveFrogTab()
        self.tab_analysis = AnalysisTab()

        self.tabs = QTabWidget()
        self.tabs.addTab(
            self.tab_alignment, "1. Alignment && Zero-Delay Scout"
        )
        self.tabs.addTab(
            self.tab_live_frog, "2. FROG Scan && Live Oscilloscope"
        )
        self.tabs.addTab(
            self.tab_analysis, "3. Precision COPRA && Diagnostics"
        )
        bar = self.tabs.tabBar()
        bar.setElideMode(Qt.TextElideMode.ElideNone)
        bar.setUsesScrollButtons(True)
        bar.setExpanding(False)
        v_main.addWidget(self.tabs, 1)
        self.setCentralWidget(central)

        self.setStatusBar(QStatusBar(self))
        self._build_menu()
        self._wire_signals()

        # Debounced config autosave
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(450)
        self._autosave_timer.timeout.connect(self._autosave_config)

        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._on_about_to_quit)

        if self.config_path is not None and self.config_path.is_file():
            with contextlib.suppress(Exception):
                self.load_config(self.config_path)
        else:
            self._sync_ui_from_config()

        self._refresh_serial_ports()
        if not start_in_simulator:
            self.hud.combo_mode.setCurrentIndex(1)
            self._connect_backend(use_simulator=False, port="")
        else:
            self._refresh_hud_status()
            self.statusBar().showMessage(
                "Virtual Lab Simulator ready (1064→532 nm, 50 fs, PX 100 SG 80 µm)."
            )

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("&File")

        act_load_h5 = QAction("&Open FROG Session (.h5)...", self)
        act_load_h5.setShortcut("Ctrl+O")
        act_load_h5.triggered.connect(self._on_load_hdf5_dialog)
        file_menu.addAction(act_load_h5)

        act_save_h5 = QAction("&Save FROG Session (.h5)...", self)
        act_save_h5.setShortcut("Ctrl+S")
        act_save_h5.triggered.connect(self._on_save_hdf5_dialog)
        file_menu.addAction(act_save_h5)

        file_menu.addSeparator()
        act_load_cfg = QAction("Load Config (.json)...", self)
        act_load_cfg.triggered.connect(self._on_load_config_dialog)
        file_menu.addAction(act_load_cfg)

        act_save_cfg = QAction("Save Config (.json)...", self)
        act_save_cfg.triggered.connect(self._on_save_config_dialog)
        file_menu.addAction(act_save_cfg)

        file_menu.addSeparator()
        act_exit = QAction("E&xit", self)
        act_exit.triggered.connect(self.close)
        file_menu.addAction(act_exit)

    def _wire_signals(self) -> None:
        # HUD signals
        self.hud.mode_connect_requested.connect(self._connect_backend)
        self.hud.refresh_ports_requested.connect(self._refresh_serial_ports)
        self.hud.remote_toggle_requested.connect(self._toggle_remote_lock)
        self.hud.park_mid_requested.connect(self.park_piezo_mid_range)
        self.hud.goto_zero_requested.connect(self.move_piezo_to_zero_delay)
        self.hud.max_travel_changed.connect(self._on_max_travel_changed)
        self.hud.exposure_changed.connect(self._on_exposure_changed)
        self.hud.capture_dark_requested.connect(self.capture_dark_frame)
        self.hud.clear_dark_requested.connect(self.clear_dark_frame)
        self.hud.emergency_stop_requested.connect(self.stop_all_workers)

        # Tab 1: Alignment & Scout
        self.tab_alignment.live_preview_toggled.connect(
            self._set_live_preview_running
        )
        self.tab_alignment.dither_search_toggled.connect(
            self._on_dither_toggled
        )
        self.tab_alignment.roi_bounds_changed.connect(self._on_roi_changed)
        self.tab_alignment.park_mid_requested.connect(self.park_piezo_mid_range)
        self.tab_alignment.set_current_as_zero_requested.connect(
            self.pin_current_position_as_zero
        )
        self.tab_alignment.run_scout_requested.connect(self.start_zero_delay_scout)
        self.tab_alignment.apply_auto_window_requested.connect(
            self._apply_scout_window_to_scan
        )
        self.tab_alignment.simulator_spec_changed.connect(
            self._on_simulator_spec_changed
        )

        # Tab 2: Live FROG Scan
        self.tab_live_frog.start_scan_requested.connect(self.start_frog_scan)
        self.tab_live_frog.stop_scan_requested.connect(self.stop_frog_scan)
        self.tab_live_frog.flip_ambiguity_requested.connect(
            self.flip_current_retrieval_parity
        )
        self.tab_live_frog.send_to_analysis_requested.connect(
            self._send_current_to_analysis_tab
        )
        self.tab_live_frog.save_hdf5_requested.connect(self._on_save_hdf5_dialog)
        self.tab_live_frog.config_edited.connect(self._on_ui_config_edited)

        # Tab 3: Precision Analysis
        self.tab_analysis.load_hdf5_requested.connect(self._on_load_hdf5_dialog)
        self.tab_analysis.save_hdf5_requested.connect(self._on_save_hdf5_dialog)
        self.tab_analysis.export_csv_requested.connect(self._on_export_csv_dialog)
        self.tab_analysis.export_png_requested.connect(self._on_export_png_dialog)
        self.tab_analysis.load_osa_requested.connect(self._on_load_osa_dialog)
        self.tab_analysis.run_precision_requested.connect(
            self.start_precision_retrieval
        )
        self.tab_analysis.flip_ambiguity_requested.connect(
            self.flip_current_retrieval_parity
        )

    # -- Hardware & Simulator Lifecycle --------------------------------------
    def _refresh_serial_ports(self) -> None:
        ports = list_available_serial_ports()
        self.hud.set_serial_ports(ports)

    def _connect_backend(self, use_simulator: bool, port: str) -> None:
        self.stop_all_workers()
        with self._hw_lock:
            with contextlib.suppress(Exception):
                self._spectrometer.close()
            with contextlib.suppress(Exception):
                self._piezo.close()

            if use_simulator:
                sim_spec = self.tab_alignment.current_simulator_spec()
                sim_spec.max_travel_um = float(self.hud.spin_max_travel.value())
                self._piezo, self._spectrometer = create_virtual_lab_bench(
                    sim_spec
                )
                self._is_simulator = True
                self.tab_alignment.set_simulator_visible(True)
                self.statusBar().showMessage(
                    "Connected to Virtual SHG-FROG Lab Simulator."
                )
            else:
                chosen_port = port
                if not chosen_port:
                    avail = list_available_serial_ports()
                    chosen_port = avail[0] if avail else ""
                piezo = NV401CLEPiezoDriver(
                    port=chosen_port,
                    max_travel_um=float(self.hud.spin_max_travel.value()),
                )
                spec = USB2000PlusDriver()
                try:
                    piezo.connect()
                    spec.connect()
                except Exception as exc:  # noqa: BLE001
                    with contextlib.suppress(Exception):
                        piezo.close()
                    with contextlib.suppress(Exception):
                        spec.close()
                    self.statusBar().showMessage(
                        f"Hardware connect failed ({exc}) — keeping Virtual Simulator."
                    )
                    self.hud.combo_mode.setCurrentIndex(0)
                    self._piezo, self._spectrometer = create_virtual_lab_bench(
                        self.tab_alignment.current_simulator_spec()
                    )
                    self._is_simulator = True
                    self.tab_alignment.set_simulator_visible(True)
                    self._refresh_hud_status()
                    return

                self._piezo = piezo
                self._spectrometer = spec
                self._is_simulator = False
                self.tab_alignment.set_simulator_visible(False)
                self.statusBar().showMessage(
                    f"Connected: {spec.model_name} ({spec.serial_number}) + "
                    f"NV 40/1 CL E on {chosen_port}."
                )

            self._spectrometer.set_integration_time_ms(
                float(self.hud.spin_exposure_ms.value())
            )
            self._refresh_hud_status()

    def _refresh_hud_status(self) -> None:
        connected = self._piezo.is_connected and self._spectrometer.is_connected
        self.hud.update_connection_status(
            connected=connected,
            is_simulator=self._is_simulator,
            remote_locked=self._piezo.remote_enabled if connected else False,
            spec_serial=(
                self._spectrometer.serial_number if connected else "NONE"
            ),
            stage_id=self._piezo.stage_id if connected else "NONE",
        )
        if self._piezo.is_connected:
            with contextlib.suppress(Exception), self._hw_lock:
                pos = self._piezo.read_position_um()
                tau = float(
                    stage_um_to_delay_fs(
                        pos,
                        zero_pos_um=self.scan_config.center_pos_um,
                        multipass_factor=self.scan_config.multipass_factor,
                    )
                )
                self.hud.update_position_readout(pos, tau)

    def _toggle_remote_lock(self) -> None:
        if not self._piezo.is_connected:
            return
        try:
            with self._hw_lock:
                if self._piezo.remote_enabled:
                    self._piezo.release_to_manual_knob()
                    self.statusBar().showMessage(
                        "Released i0: front-panel DC-LEVEL knob active."
                    )
                else:
                    synced_um = self._piezo.enable_remote_bumpless(
                        closed_loop=True
                    )
                    self.statusBar().showMessage(
                        f"Bumpless remote lock (i1 + cl) synced at {synced_um:.3f} µm."
                    )
            self._refresh_hud_status()
        except Exception as exc:  # noqa: BLE001
            self.statusBar().showMessage(f"Piezo remote toggle error: {exc}")

    def park_piezo_mid_range(self) -> None:
        """Park piezo at 50% closed-loop stroke (40.0 µm on PX 100 SG)."""
        if not self._piezo.is_connected:
            return
        try:
            with self._hw_lock:
                mid_um = 0.5 * self._piezo.max_travel_um
                meas_um = self._piezo.move_to_um(mid_um)
            self._refresh_hud_status()
            self.statusBar().showMessage(
                f"Piezo parked at mid-range ({meas_um:.3f} µm) for manual "
                "M-SDS65 coarse overlap."
            )
        except Exception as exc:  # noqa: BLE001
            self.statusBar().showMessage(f"Mid-range park error: {exc}")

    def move_piezo_to_zero_delay(self) -> None:
        if not self._piezo.is_connected:
            return
        try:
            with self._hw_lock:
                meas_um = self._piezo.move_to_um(self.scan_config.center_pos_um)
            self._refresh_hud_status()
            self.statusBar().showMessage(
                f"Moved piezo to τ = 0 ({meas_um:.3f} µm)."
            )
        except Exception as exc:  # noqa: BLE001
            self.statusBar().showMessage(f"Move to τ=0 error: {exc}")

    def pin_current_position_as_zero(self) -> None:
        if not self._piezo.is_connected:
            return
        try:
            with self._hw_lock:
                pos_um = self._piezo.read_position_um()
            self.scan_config.center_pos_um = pos_um
            self.tab_live_frog.spin_x0.setValue(pos_um)
            self.tab_alignment.kpi_x0.set_data(
                f"{pos_um:.3f}", "µm", detail="Pinned manually"
            )
            self._refresh_hud_status()
            self._schedule_autosave()
            self.statusBar().showMessage(
                f"Pinned current piezo position ({pos_um:.3f} µm) as τ = 0."
            )
        except Exception as exc:  # noqa: BLE001
            self.statusBar().showMessage(f"Pin τ=0 error: {exc}")

    def _on_max_travel_changed(self, max_um: float) -> None:
        self.scan_config.max_travel_um = float(max_um)
        if self._piezo.is_connected:
            with contextlib.suppress(Exception), self._hw_lock:
                self._piezo.max_travel_um = float(max_um)
        self._schedule_autosave()

    def _on_exposure_changed(self, exposure_ms: float, averages: int) -> None:
        self.scan_config.integration_time_ms = float(exposure_ms)
        self.scan_config.averages_per_step = int(averages)
        if self._spectrometer.is_connected:
            with contextlib.suppress(Exception), self._hw_lock:
                self._spectrometer.set_integration_time_ms(exposure_ms)
        if self._live_worker is not None and self._live_worker.isRunning():
            self._live_worker.update_live_params(averages=averages)
        self._schedule_autosave()

    def _on_roi_changed(self, lo_nm: float, hi_nm: float) -> None:
        self.scan_config.roi_wl_min_nm = float(lo_nm)
        self.scan_config.roi_wl_max_nm = float(hi_nm)
        if self._live_worker is not None and self._live_worker.isRunning():
            self._live_worker.update_live_params(roi_bounds_nm=(lo_nm, hi_nm))
        self._schedule_autosave()

    def _on_dither_toggled(self, enabled: bool) -> None:
        if self._live_worker is not None and self._live_worker.isRunning():
            self._live_worker.update_live_params(dither_enabled=enabled)
        elif enabled:
            self.tab_alignment.set_live_button_state(True)
            self._set_live_preview_running(True)

    def _on_simulator_spec_changed(self, spec: SimulatorSpec) -> None:
        if isinstance(self._spectrometer, VirtualUSB2000Plus):
            spec.max_travel_um = float(self.hud.spin_max_travel.value())
            with self._hw_lock:
                self._spectrometer.update_simulator_spec(spec)

    def capture_dark_frame(self) -> None:
        """Capture 5-frame averaged optical dark spectrum."""
        if not self._spectrometer.is_connected:
            return
        try:
            with self._hw_lock:
                if isinstance(self._spectrometer, VirtualUSB2000Plus):
                    prev = self._spectrometer.shutter_blocked
                    self._spectrometer.shutter_blocked = True
                    try:
                        dark = self._spectrometer.acquire_spectrum(
                            averages=5, flush_stale=True
                        )
                    finally:
                        self._spectrometer.shutter_blocked = prev
                else:
                    dark = self._spectrometer.acquire_spectrum(
                        averages=5, flush_stale=True
                    )
            self._dark_counts = dark
            self.hud.update_dark_status(True)
            if self._live_worker is not None and self._live_worker.isRunning():
                self._live_worker.update_live_params(dark_counts=dark)
            self.statusBar().showMessage(
                f"Captured 5-frame optical dark spectrum "
                f"(mean = {float(np.mean(dark)):.1f} counts)."
            )
        except Exception as exc:  # noqa: BLE001
            self.statusBar().showMessage(f"Dark capture failed: {exc}")

    def clear_dark_frame(self) -> None:
        self._dark_counts = None
        self.hud.update_dark_status(False)
        if self._live_worker is not None and self._live_worker.isRunning():
            self._live_worker.update_live_params(clear_dark=True)
        self.statusBar().showMessage("Cleared optical dark frame.")

    # -- Worker Orchestration ------------------------------------------------
    def _stop_worker(self, worker: QThread | None) -> None:
        if worker is not None and worker.isRunning():
            if hasattr(worker, "cancel"):
                worker.cancel()
            worker.wait(2000)

    def stop_all_workers(self) -> None:
        self._set_live_preview_running(False)
        self._stop_worker(self._scout_worker)
        self.stop_frog_scan()
        self._stop_worker(self._precision_worker)
        self.statusBar().showMessage("All active tasks stopped.")

    def _set_live_preview_running(self, run_preview: bool) -> None:
        if not run_preview:
            self._stop_worker(self._live_worker)
            self._live_worker = None
            self.tab_alignment.set_live_button_state(False)
            return

        if self._scan_worker is not None and self._scan_worker.isRunning():
            self.tab_alignment.set_live_button_state(False)
            return
        self._stop_worker(self._live_worker)

        roi = (
            self.scan_config.roi_wl_min_nm,
            self.scan_config.roi_wl_max_nm,
        )
        worker = LiveSpectrumWorker(
            spectrometer=self._spectrometer,
            piezo=self._piezo,
            hw_lock=self._hw_lock,
            roi_bounds_nm=roi,
            dark_counts=self._dark_counts,
            subtract_dark=self.scan_config.subtract_dark,
            averages=self.scan_config.averages_per_step,
            dither_enabled=self.tab_alignment.chk_dither.isChecked(),
            parent=self,
        )
        worker.frame_ready.connect(self._on_live_frame)
        worker.error_occurred.connect(self._on_worker_error)
        self._live_worker = worker
        self.tab_alignment.set_live_button_state(True)
        worker.start()

    def _on_live_frame(
        self,
        wl_nm: np.ndarray,
        counts: np.ndarray,
        pos_um: float,
        roi_sig: float,
        peak_adc: float,
    ) -> None:
        tau_fs = float(
            stage_um_to_delay_fs(
                pos_um,
                zero_pos_um=self.scan_config.center_pos_um,
                multipass_factor=self.scan_config.multipass_factor,
            )
        )
        self.hud.update_position_readout(pos_um, tau_fs)
        self.hud.update_adc_headroom(
            peak_adc, self._spectrometer.max_adc_counts
        )
        self.tab_alignment.update_live_frame(wl_nm, counts, roi_sig)

    def start_zero_delay_scout(self, n_points: int = 36) -> None:
        if self._scan_worker is not None and self._scan_worker.isRunning():
            return
        self._set_live_preview_running(False)
        self._stop_worker(self._scout_worker)

        roi = (
            self.scan_config.roi_wl_min_nm,
            self.scan_config.roi_wl_max_nm,
        )
        worker = ZeroDelayScoutWorker(
            spectrometer=self._spectrometer,
            piezo=self._piezo,
            hw_lock=self._hw_lock,
            n_points=n_points,
            roi_bounds_nm=roi,
            dark_counts=self._dark_counts,
            multipass_factor=self.scan_config.multipass_factor,
            parent=self,
        )
        worker.point_acquired.connect(
            lambda pos, sig, _f: self.tab_alignment.update_scout_progress(
                pos, sig
            )
        )
        worker.scout_completed.connect(self._on_scout_completed)
        worker.status_changed.connect(self.statusBar().showMessage)
        worker.error_occurred.connect(self._on_worker_error)
        self._scout_worker = worker
        worker.start()

    def _on_scout_completed(
        self,
        x0_um: float,
        ac_fwhm_fs: float,
        pos_arr: np.ndarray,
        sig_arr: np.ndarray,
    ) -> None:
        self.scan_config.center_pos_um = x0_um
        self.tab_live_frog.spin_x0.setValue(x0_um)
        self.tab_alignment.apply_scout_result(
            x0_um, ac_fwhm_fs, pos_arr, sig_arr
        )
        self._refresh_hud_status()
        self._schedule_autosave()

    def _apply_scout_window_to_scan(
        self, x0_um: float, est_pulse_fwhm_fs: float
    ) -> None:
        self.scan_config.center_pos_um = float(x0_um)
        # Target window ~ 8.5x pulse FWHM, clamped inside available piezo delay
        max_avail_um = 2.0 * min(
            x0_um, max(self.scan_config.max_travel_um - x0_um, 5.0)
        )
        max_span_fs = float(
            stage_um_to_delay_fs(
                max_avail_um,
                zero_pos_um=0.0,
                multipass_factor=self.scan_config.multipass_factor,
            )
        )
        desired_span_fs = float(
            np.clip(8.5 * max(est_pulse_fwhm_fs, 20.0), 160.0, max_span_fs)
        )
        grid_n = int(self.tab_live_frog.combo_grid_n.currentData() or 128)
        dt_fs = round(max(desired_span_fs / float(grid_n), 1.0), 2)

        self.scan_config.grid_n = grid_n
        self.scan_config.dt_fs = dt_fs
        self.scan_config.n_delay_steps = grid_n
        self.tab_live_frog.load_from_config(self.scan_config)
        self.tabs.setCurrentWidget(self.tab_live_frog)
        self._schedule_autosave()
        self.statusBar().showMessage(
            f"Applied Scout window: x₀ = {x0_um:.3f} µm, {grid_n}×{grid_n} @ "
            f"Δτ = {dt_fs:.2f} fs (span {grid_n * dt_fs:.0f} fs)."
        )

    def start_frog_scan(self) -> None:
        if self._scan_worker is not None and self._scan_worker.isRunning():
            return
        self._set_live_preview_running(False)
        self._stop_worker(self._scout_worker)
        self._sync_config_from_ui()

        worker = FrogScanWorker(
            spectrometer=self._spectrometer,
            piezo=self._piezo,
            hw_lock=self._hw_lock,
            config=self.scan_config,
            dark_counts=self._dark_counts,
            parent=self,
        )
        worker.step_updated.connect(self._on_scan_step)
        worker.live_retrieval_ready.connect(self._on_live_retrieval_ready)
        worker.scan_completed.connect(self._on_scan_completed)
        worker.status_changed.connect(self.statusBar().showMessage)
        worker.error_occurred.connect(self._on_worker_error)
        worker.finished.connect(
            lambda: self.tab_live_frog.set_scanning_active(False)
        )
        self._scan_worker = worker
        self.tab_live_frog.set_scanning_active(True)
        worker.start()

    def stop_frog_scan(self) -> None:
        self._stop_worker(self._scan_worker)
        self.tab_live_frog.set_scanning_active(False)

    def _on_scan_step(
        self,
        sweep_idx: int,
        steps_done: int,
        total_steps: int,
        meas_um: float,
        raw_scan: RawFrogScan,
    ) -> None:
        self._last_raw_scan = raw_scan
        tau_fs = float(
            stage_um_to_delay_fs(
                meas_um,
                zero_pos_um=self.scan_config.center_pos_um,
                multipass_factor=self.scan_config.multipass_factor,
            )
        )
        self.hud.update_position_readout(meas_um, tau_fs)
        peak_adc = float(np.max(raw_scan.raw_counts))
        self.hud.update_adc_headroom(
            peak_adc, self._spectrometer.max_adc_counts
        )
        roi = (
            self.scan_config.roi_wl_min_nm,
            self.scan_config.roi_wl_max_nm,
        )
        self.tab_live_frog.update_raw_scan_progress(
            sweep_idx, steps_done, total_steps, raw_scan, roi
        )

    def _on_live_retrieval_ready(
        self,
        sweep_idx: int,
        raw_scan: RawFrogScan,
        preprocessed: PreprocessedTrace,
        result: RetrievalResult,
    ) -> None:
        self._last_raw_scan = raw_scan
        self._last_preprocessed = preprocessed
        self._last_retrieval = result
        roi = (
            self.scan_config.roi_wl_min_nm,
            self.scan_config.roi_wl_max_nm,
        )
        self.tab_live_frog.display_retrieval(
            sweep_idx, preprocessed, result, roi
        )
        self.tab_analysis.display_analysis_result(preprocessed, result, roi)

    def _on_scan_completed(
        self,
        raw_scan: RawFrogScan,
        preprocessed: PreprocessedTrace | None,
        retrieval: RetrievalResult | None,
    ) -> None:
        self._last_raw_scan = raw_scan
        if preprocessed is not None:
            self._last_preprocessed = preprocessed
        if retrieval is not None:
            self._last_retrieval = retrieval
        self.tab_live_frog.set_scanning_active(False)
        self._refresh_hud_status()

    def start_precision_retrieval(
        self,
        algo_str: str,
        max_iter: int,
        multistart: int,
        tau_shift_fs: float,
    ) -> None:
        if self._last_raw_scan is None:
            self.statusBar().showMessage(
                "No FROG scan loaded — acquire a scan or open an .h5 file first."
            )
            return
        self._stop_worker(self._precision_worker)
        self._sync_config_from_ui()
        self.tab_analysis.apply_conditioning_to_config(self.scan_config)

        worker = PrecisionRetrieveWorker(
            raw_scan=self._last_raw_scan,
            config=self.scan_config,
            algorithm=RetrievalAlgorithm(algo_str),
            max_iter=max_iter,
            multistart=multistart,
            auto_center_delay=True,
            manual_tau_shift_fs=tau_shift_fs,
            parent=self,
        )
        worker.iteration_updated.connect(
            self.tab_analysis.record_iteration_progress
        )
        worker.result_ready.connect(self._on_precision_ready)
        worker.status_changed.connect(self.statusBar().showMessage)
        worker.error_occurred.connect(self._on_worker_error)
        self._precision_worker = worker
        worker.start()

    def _on_precision_ready(
        self,
        preprocessed: PreprocessedTrace,
        result: RetrievalResult,
    ) -> None:
        self._last_preprocessed = preprocessed
        self._last_retrieval = result
        roi = (
            self.scan_config.roi_wl_min_nm,
            self.scan_config.roi_wl_max_nm,
        )
        self.tab_analysis.display_analysis_result(preprocessed, result, roi)
        self.tab_live_frog.display_retrieval(1, preprocessed, result, roi)

    def flip_current_retrieval_parity(self) -> None:
        if self._last_retrieval is None or self._last_preprocessed is None:
            return
        flipped = flip_time_direction(
            self._last_retrieval,
            self._last_preprocessed,
            phase_mask_threshold=self.scan_config.phase_mask_threshold,
        )
        self._last_retrieval = flipped
        roi = (
            self.scan_config.roi_wl_min_nm,
            self.scan_config.roi_wl_max_nm,
        )
        self.tab_live_frog.display_retrieval(
            1, self._last_preprocessed, flipped, roi
        )
        self.tab_analysis.display_analysis_result(
            self._last_preprocessed, flipped, roi
        )
        self.statusBar().showMessage(
            f"Toggled SHG time-reversal parity: GDD = "
            f"{flipped.metrics.gdd_fs2:+.1f} fs²."
        )

    def _send_current_to_analysis_tab(self) -> None:
        self.tabs.setCurrentWidget(self.tab_analysis)

    def _on_worker_error(self, msg: str) -> None:
        self.tab_live_frog.set_scanning_active(False)
        self.tab_alignment.set_live_button_state(False)
        self.statusBar().showMessage(msg)

    # -- Configuration & File I/O --------------------------------------------
    def _sync_config_from_ui(self) -> None:
        self.scan_config.max_travel_um = float(self.hud.spin_max_travel.value())
        self.scan_config.integration_time_ms = float(
            self.hud.spin_exposure_ms.value()
        )
        self.scan_config.averages_per_step = int(self.hud.spin_averages.value())
        self.scan_config.roi_wl_min_nm = float(
            min(
                self.tab_alignment.spin_roi_min.value(),
                self.tab_alignment.spin_roi_max.value(),
            )
        )
        self.scan_config.roi_wl_max_nm = float(
            max(
                self.tab_alignment.spin_roi_min.value(),
                self.tab_alignment.spin_roi_max.value(),
            )
        )
        self.tab_live_frog.apply_to_config(self.scan_config)
        self.tab_analysis.apply_conditioning_to_config(self.scan_config)

    def _sync_ui_from_config(self) -> None:
        cfg = self.scan_config
        self.hud.spin_max_travel.setValue(cfg.max_travel_um)
        self.hud.spin_exposure_ms.setValue(cfg.integration_time_ms)
        self.hud.spin_averages.setValue(cfg.averages_per_step)
        self.tab_alignment.set_roi_bounds(cfg.roi_wl_min_nm, cfg.roi_wl_max_nm)
        self.tab_live_frog.load_from_config(cfg)

    def _on_ui_config_edited(self) -> None:
        self._sync_config_from_ui()
        self._schedule_autosave()

    def _schedule_autosave(self) -> None:
        if self.config_path is not None and not self._closed:
            self._autosave_timer.start()

    def _autosave_config(self) -> None:
        if self.config_path is not None:
            self._sync_config_from_ui()
            with contextlib.suppress(Exception):
                save_config_json(self.scan_config, self.config_path)

    def load_config(self, path: str | Path) -> None:
        self.scan_config = load_config_json(path)
        self._sync_ui_from_config()

    def save_config(self, path: str | Path) -> None:
        self._sync_config_from_ui()
        save_config_json(self.scan_config, path)

    def save_session_hdf5(self, path: str | Path) -> None:
        if self._last_raw_scan is None:
            raise ValueError("No raw FROG scan available to save")
        self._sync_config_from_ui()
        save_frog_session_hdf5(
            path,
            raw_scan=self._last_raw_scan,
            config=self.scan_config,
            preprocessed=self._last_preprocessed,
            retrieval=self._last_retrieval,
        )

    def load_session_hdf5(self, path: str | Path) -> None:
        raw, cfg, pre, ret = load_frog_session_hdf5(path)
        self._last_raw_scan = raw
        self.scan_config = cfg
        self._dark_counts = raw.dark_counts
        self.hud.update_dark_status(raw.dark_counts is not None)
        self._sync_ui_from_config()
        roi = (cfg.roi_wl_min_nm, cfg.roi_wl_max_nm)
        n_done = int(np.count_nonzero(raw.valid_mask))
        self.tab_live_frog.update_raw_scan_progress(
            1, n_done, raw.valid_mask.size, raw, roi
        )
        if pre is not None and ret is not None:
            self._last_preprocessed = pre
            self._last_retrieval = ret
            self.tab_live_frog.display_retrieval(1, pre, ret, roi)
            self.tab_analysis.display_analysis_result(pre, ret, roi)
        self.statusBar().showMessage(f"Loaded SHG-FROG session from {path}")

    def _on_save_hdf5_dialog(self) -> None:
        if self._last_raw_scan is None:
            QMessageBox.information(
                self, "No Scan Data", "Run a FROG scan before saving an HDF5 file."
            )
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save FROG Session", "frog_measurement.h5", "HDF5 Files (*.h5)"
        )
        if path:
            self.save_session_hdf5(path)
            self.statusBar().showMessage(f"Saved HDF5 session to {path}")

    def _on_load_hdf5_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open FROG Session", "", "HDF5 Files (*.h5 *.hdf5)"
        )
        if path:
            self.load_session_hdf5(path)

    def _on_export_csv_dialog(self) -> None:
        if self._last_retrieval is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Retrieved Pulse", "retrieved_pulse.csv", "CSV (*.csv)"
        )
        if path:
            export_retrieved_pulse_csv(path, self._last_retrieval)
            self.statusBar().showMessage(f"Exported pulse CSV to {path}")

    def _on_export_png_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Workstation Snapshot", "frog_snapshot.png", "PNG (*.png)"
        )
        if path:
            self.grab().save(path)
            self.statusBar().showMessage(f"Saved PNG snapshot to {path}")

    def _on_load_osa_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load External 1064 nm Fundamental Spectrum",
            "",
            "Spectrum Files (*.txt *.csv *.dat);;All Files (*)",
        )
        if path:
            try:
                wl, cts = load_two_column_spectrum_txt(path)
                self.tab_analysis.set_external_osa_spectrum(wl, cts)
                self.statusBar().showMessage(
                    f"Loaded fundamental OSA reference ({wl.size} pts) from {path}"
                )
            except Exception as exc:  # noqa: BLE001
                self.statusBar().showMessage(f"OSA load failed: {exc}")

    def _on_load_config_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Config", "", "JSON (*.json)"
        )
        if path:
            self.load_config(path)

    def _on_save_config_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Config", "frog_config.json", "JSON (*.json)"
        )
        if path:
            self.save_config(path)

    # -- Safe Shutdown (Guarantees NV 40/1 CL E i0 Remote Release) -----------
    def _shutdown_cleanly(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._autosave_timer.stop()
        self.stop_all_workers()
        if self.config_path is not None:
            self._autosave_config()
        with self._hw_lock:
            with contextlib.suppress(Exception):
                self._spectrometer.close()
            with contextlib.suppress(Exception):
                self._piezo.close()

    def _on_about_to_quit(self) -> None:
        self._shutdown_cleanly()

    def closeEvent(self, event) -> None:  # noqa: N802
        app = QApplication.instance()
        if app is not None:
            with contextlib.suppress(RuntimeError, TypeError):
                app.aboutToQuit.disconnect(self._on_about_to_quit)
        self._shutdown_cleanly()
        super().closeEvent(event)

    @property
    def virtual_piezo(self) -> VirtualPiezoStage | None:
        return (
            self._piezo if isinstance(self._piezo, VirtualPiezoStage) else None
        )

    @property
    def virtual_spectrometer(self) -> VirtualUSB2000Plus | None:
        return (
            self._spectrometer
            if isinstance(self._spectrometer, VirtualUSB2000Plus)
            else None
        )
