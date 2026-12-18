"""Background QThread workers with cooperative cancellation and thread lock.

Ensures spectrometer USB I/O, serial piezo polling, and vectorized PCGPA/COPRA
retrievals never block or crash the PySide6 GUI event loop.
"""

from __future__ import annotations

import copy
import datetime as dt
import threading
import time

import numpy as np
from PySide6.QtCore import QThread, Signal

from src.hardware.base import (
    PiezoBackend,
    SpectrometerBackend,
    build_scan_passes,
)
from src.models import (
    PreprocessedTrace,
    RawFrogScan,
    RetrievalAlgorithm,
    RetrievalResult,
    ScanConfig,
)
from src.physics import delay_fs_to_stage_um, stage_um_to_delay_fs
from src.preprocessing import (
    estimate_autocorrelation_center_and_fwhm,
    preprocess_frog_scan,
)
from src.retrieval import retrieve_shg_pulse


def _snapshot_raw_scan(scan: RawFrogScan) -> RawFrogScan:
    """Create a thread-safe deep array copy of ``RawFrogScan`` for Qt signals."""
    return RawFrogScan(
        wavelengths_nm=scan.wavelengths_nm.copy(),
        target_positions_um=scan.target_positions_um.copy(),
        measured_positions_um=scan.measured_positions_um.copy(),
        delays_fs=scan.delays_fs.copy(),
        raw_counts=scan.raw_counts.copy(),
        valid_mask=scan.valid_mask.copy(),
        dark_counts=(
            None if scan.dark_counts is None else scan.dark_counts.copy()
        ),
        center_pos_um=scan.center_pos_um,
        multipass_factor=scan.multipass_factor,
        fundamental_wavelength_nm=scan.fundamental_wavelength_nm,
        integration_time_ms=scan.integration_time_ms,
        spectrometer_serial=scan.spectrometer_serial,
        stage_id=scan.stage_id,
        timestamp_iso=scan.timestamp_iso,
    )


class _CancellableWorker(QThread):
    """Base QThread worker supporting cooperative ``threading.Event`` stop."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    @property
    def cancel_event(self) -> threading.Event:
        return self._cancel_event


class LiveSpectrumWorker(_CancellableWorker):
    """Continuous ~20 FPS live spectrum & coarse M-SDS65 overlap monitor."""

    frame_ready = Signal(object, object, float, float, float)
    error_occurred = Signal(str)

    def __init__(
        self,
        spectrometer: SpectrometerBackend,
        piezo: PiezoBackend,
        hw_lock: threading.RLock,
        roi_bounds_nm: tuple[float, float] = (480.0, 585.0),
        dark_counts: np.ndarray | None = None,
        subtract_dark: bool = True,
        averages: int = 1,
        dither_enabled: bool = False,
        interval_s: float = 0.045,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._spec = spectrometer
        self._piezo = piezo
        self._lock = hw_lock
        self._roi = roi_bounds_nm
        self._dark = None if dark_counts is None else dark_counts.copy()
        self._subtract_dark = subtract_dark
        self._averages = max(1, int(averages))
        self._dither = dither_enabled
        self._interval_s = max(0.005, float(interval_s))

    def update_live_params(
        self,
        roi_bounds_nm: tuple[float, float] | None = None,
        dark_counts: np.ndarray | None = None,
        clear_dark: bool = False,
        subtract_dark: bool | None = None,
        averages: int | None = None,
        dither_enabled: bool | None = None,
    ) -> None:
        if roi_bounds_nm is not None:
            self._roi = roi_bounds_nm
        if clear_dark:
            self._dark = None
        elif dark_counts is not None:
            self._dark = dark_counts.copy()
        if subtract_dark is not None:
            self._subtract_dark = bool(subtract_dark)
        if averages is not None:
            self._averages = max(1, int(averages))
        if dither_enabled is not None:
            self._dither = bool(dither_enabled)

    def run(self) -> None:
        dither_phase = 0
        n_dither = 16
        try:
            with self._lock:
                wl_nm = self._spec.wavelengths_nm()
        except Exception as exc:  # noqa: BLE001
            self.error_occurred.emit(f"Live preview init error: {exc}")
            return

        while not self._cancel_event.is_set():
            t0 = time.monotonic()
            try:
                with self._lock:
                    if self._dither and self._piezo.is_connected:
                        lim = self._piezo.max_travel_um
                        # Triangle sweep across 10% .. 90% of travel range
                        tri = abs((dither_phase % (2 * n_dither)) - n_dither)
                        frac = 0.10 + 0.80 * (float(tri) / float(n_dither))
                        pos_um = self._piezo.move_to_um(
                            frac * lim, settle_tol_um=0.15, timeout_s=0.08
                        )
                        dither_phase += 1
                    elif self._piezo.is_connected:
                        pos_um = self._piezo.read_position_um()
                    else:
                        pos_um = 0.0

                    raw = self._spec.acquire_spectrum(
                        averages=self._averages, flush_stale=self._dither
                    )

                peak_adc = float(np.max(raw)) if raw.size > 0 else 0.0
                disp = raw.copy()
                if (
                    self._subtract_dark
                    and self._dark is not None
                    and self._dark.shape == disp.shape
                ):
                    disp = np.maximum(disp - self._dark, 0.0)

                lo, hi = min(self._roi), max(self._roi)
                roi_mask = (wl_nm >= lo) & (wl_nm <= hi)
                if np.any(roi_mask):
                    roi_sig = float(np.trapezoid(disp[roi_mask], x=wl_nm[roi_mask]))
                else:
                    roi_sig = float(np.sum(disp))

                self.frame_ready.emit(wl_nm, disp, pos_um, roi_sig, peak_adc)
            except Exception as exc:  # noqa: BLE001
                self.error_occurred.emit(f"Live preview error: {exc}")
                return

            elapsed = time.monotonic() - t0
            rem = self._interval_s - elapsed
            if rem > 0.0:
                self._cancel_event.wait(rem)


class ZeroDelayScoutWorker(_CancellableWorker):
    """Fast coarse piezo sweep finding SHG autocorrelation center x_0 & FWHM."""

    point_acquired = Signal(object, object, float)
    scout_completed = Signal(float, float, object, object)
    status_changed = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        spectrometer: SpectrometerBackend,
        piezo: PiezoBackend,
        hw_lock: threading.RLock,
        n_points: int = 36,
        roi_bounds_nm: tuple[float, float] = (480.0, 585.0),
        dark_counts: np.ndarray | None = None,
        multipass_factor: int = 2,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._spec = spectrometer
        self._piezo = piezo
        self._lock = hw_lock
        self._n_points = max(8, int(n_points))
        self._roi = roi_bounds_nm
        self._dark = None if dark_counts is None else dark_counts.copy()
        self._multipass = multipass_factor

    def run(self) -> None:
        self.status_changed.emit("Running Zero-Delay Piezo Scout...")
        try:
            with self._lock:
                wl_nm = self._spec.wavelengths_nm()
                max_um = self._piezo.max_travel_um
                if not self._piezo.remote_enabled:
                    self._piezo.enable_remote_bumpless(closed_loop=True)

            targets = np.linspace(0.5, max(1.0, max_um - 0.5), self._n_points)
            lo, hi = min(self._roi), max(self._roi)
            roi_mask = (wl_nm >= lo) & (wl_nm <= hi)
            if not np.any(roi_mask):
                roi_mask = np.ones_like(wl_nm, dtype=bool)

            meas_pos: list[float] = []
            signals: list[float] = []

            for idx, tgt in enumerate(targets):
                if self._cancel_event.is_set():
                    self.status_changed.emit("Zero-Delay Scout cancelled.")
                    return
                with self._lock:
                    pos = self._piezo.move_to_um(
                        float(tgt), settle_tol_um=0.06, timeout_s=0.35
                    )
                    spec = self._spec.acquire_spectrum(averages=1, flush_stale=True)

                if self._dark is not None and self._dark.shape == spec.shape:
                    spec = np.maximum(spec - self._dark, 0.0)
                sig = float(np.trapezoid(spec[roi_mask], x=wl_nm[roi_mask]))
                meas_pos.append(pos)
                signals.append(sig)
                self.point_acquired.emit(
                    np.asarray(meas_pos, dtype=np.float64),
                    np.asarray(signals, dtype=np.float64),
                    float(idx + 1) / float(self._n_points),
                )

            pos_arr = np.asarray(meas_pos, dtype=np.float64)
            sig_arr = np.asarray(signals, dtype=np.float64)
            x0_um, ac_fwhm_fs = estimate_autocorrelation_center_and_fwhm(
                pos_arr, sig_arr, multipass_factor=self._multipass
            )
            with self._lock:
                self._piezo.move_to_um(x0_um, settle_tol_um=0.03, timeout_s=0.45)

            self.status_changed.emit(
                f"Zero-delay locked at x0 = {x0_um:.3f} um "
                f"(AC FWHM = {ac_fwhm_fs:.1f} fs)"
            )
            self.scout_completed.emit(x0_um, ac_fwhm_fs, pos_arr, sig_arr)
        except Exception as exc:  # noqa: BLE001
            self.error_occurred.emit(f"Zero-Delay Scout failed: {exc}")


class FrogScanWorker(_CancellableWorker):
    """Progressive / Continuous Oscilloscope SHG-FROG scanner + live retriever."""

    step_updated = Signal(int, int, int, float, object)
    live_retrieval_ready = Signal(int, object, object, object)
    scan_completed = Signal(object, object, object)
    status_changed = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        spectrometer: SpectrometerBackend,
        piezo: PiezoBackend,
        hw_lock: threading.RLock,
        config: ScanConfig,
        dark_counts: np.ndarray | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._spec = spectrometer
        self._piezo = piezo
        self._lock = hw_lock
        self._config = copy.deepcopy(config)
        self._dark = None if dark_counts is None else dark_counts.copy()

    def run(self) -> None:
        cfg = self._config
        try:
            with self._lock:
                self._spec.set_integration_time_ms(cfg.integration_time_ms)
                wl_nm = self._spec.wavelengths_nm()
                serial_str = self._spec.serial_number
                stage_str = self._piezo.stage_id
                max_um = min(cfg.max_travel_um, self._piezo.max_travel_um)
                if not self._piezo.remote_enabled:
                    self._piezo.enable_remote_bumpless(closed_loop=True)

            span_fs = float(cfg.grid_n) * float(cfg.dt_fs)
            desired_delays_fs = np.linspace(
                -0.5 * span_fs,
                0.5 * span_fs - float(cfg.dt_fs),
                cfg.n_delay_steps,
            )
            raw_targets_um = np.asarray(
                delay_fs_to_stage_um(
                    desired_delays_fs,
                    zero_pos_um=cfg.center_pos_um,
                    multipass_factor=cfg.multipass_factor,
                ),
                dtype=np.float64,
            )
            target_positions_um = np.clip(raw_targets_um, 0.0, max_um)
            passes = build_scan_passes(cfg.n_delay_steps, cfg.strategy)

            warm_e_time: np.ndarray | None = None
            last_scan: RawFrogScan | None = None
            last_pre: PreprocessedTrace | None = None
            last_ret: RetrievalResult | None = None

            sweep_idx = 0
            while not self._cancel_event.is_set():
                sweep_idx += 1
                now_iso = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
                scan = RawFrogScan(
                    wavelengths_nm=wl_nm.copy(),
                    target_positions_um=target_positions_um.copy(),
                    measured_positions_um=target_positions_um.copy(),
                    delays_fs=np.asarray(
                        stage_um_to_delay_fs(
                            target_positions_um,
                            zero_pos_um=cfg.center_pos_um,
                            multipass_factor=cfg.multipass_factor,
                        ),
                        dtype=np.float64,
                    ),
                    raw_counts=np.zeros(
                        (wl_nm.size, cfg.n_delay_steps), dtype=np.float64
                    ),
                    valid_mask=np.zeros(cfg.n_delay_steps, dtype=bool),
                    dark_counts=(
                        None if self._dark is None else self._dark.copy()
                    ),
                    center_pos_um=cfg.center_pos_um,
                    multipass_factor=cfg.multipass_factor,
                    fundamental_wavelength_nm=cfg.fundamental_wavelength_nm,
                    integration_time_ms=cfg.integration_time_ms,
                    spectrometer_serial=serial_str,
                    stage_id=stage_str,
                    timestamp_iso=now_iso,
                )

                steps_done = 0
                last_ui_emit = 0.0

                for pass_num, pass_indices in enumerate(passes, start=1):
                    for k_raw in pass_indices:
                        if self._cancel_event.is_set():
                            break
                        k = int(k_raw)
                        tgt_um = float(target_positions_um[k])
                        with self._lock:
                            meas_um = self._piezo.move_to_um(
                                tgt_um,
                                settle_tol_um=cfg.settle_tol_um,
                                timeout_s=cfg.settle_timeout_s,
                            )
                            spectrum = self._spec.acquire_spectrum(
                                averages=cfg.averages_per_step,
                                flush_stale=True,
                            )

                        scan.measured_positions_um[k] = meas_um
                        scan.delays_fs[k] = float(
                            stage_um_to_delay_fs(
                                meas_um,
                                zero_pos_um=cfg.center_pos_um,
                                multipass_factor=cfg.multipass_factor,
                            )
                        )
                        scan.raw_counts[:, k] = spectrum
                        scan.valid_mask[k] = True
                        steps_done += 1

                        now_t = time.monotonic()
                        if (
                            now_t - last_ui_emit >= 0.05
                            or steps_done == cfg.n_delay_steps
                        ):
                            last_ui_emit = now_t
                            self.step_updated.emit(
                                sweep_idx,
                                steps_done,
                                cfg.n_delay_steps,
                                meas_um,
                                _snapshot_raw_scan(scan),
                            )

                    if self._cancel_event.is_set():
                        break

                    if cfg.live_retrieval and int(np.sum(scan.valid_mask)) >= 8:
                        self.status_changed.emit(
                            f"Sweep #{sweep_idx} pass {pass_num}/{len(passes)}: "
                            f"running live {cfg.live_algorithm.value.upper()}..."
                        )
                        pre = preprocess_frog_scan(scan, cfg)
                        ret = retrieve_shg_pulse(
                            pre,
                            algorithm=cfg.live_algorithm,
                            max_iter=cfg.live_max_iter,
                            initial_guess=warm_e_time,
                            multistart=1,
                            seed=sweep_idx,
                            phase_mask_threshold=cfg.phase_mask_threshold,
                            warm_start_reference=warm_e_time,
                            cancel_event=self._cancel_event,
                        )
                        # Cold-restart guard if pulse shape changed drastically
                        if warm_e_time is not None and ret.metrics.frog_error_g > 0.05:
                            ret_cold = retrieve_shg_pulse(
                                pre,
                                algorithm=cfg.live_algorithm,
                                max_iter=cfg.live_max_iter + 15,
                                initial_guess=None,
                                multistart=2,
                                seed=sweep_idx + 100,
                                phase_mask_threshold=cfg.phase_mask_threshold,
                                warm_start_reference=warm_e_time,
                                cancel_event=self._cancel_event,
                            )
                            if (
                                ret_cold.metrics.frog_error_g
                                < ret.metrics.frog_error_g
                            ):
                                ret = ret_cold

                        warm_e_time = ret.e_time.copy()
                        last_pre = pre
                        last_ret = ret
                        last_scan = _snapshot_raw_scan(scan)
                        self.live_retrieval_ready.emit(
                            sweep_idx, last_scan, pre, ret
                        )

                if last_scan is None and int(np.sum(scan.valid_mask)) >= 4:
                    last_scan = _snapshot_raw_scan(scan)

                # Return stage gently to zero-delay center between single scans
                if not cfg.continuous_loop or self._cancel_event.is_set():
                    with self._lock:
                        self._piezo.move_to_um(
                            cfg.center_pos_um,
                            settle_tol_um=cfg.settle_tol_um,
                            timeout_s=cfg.settle_timeout_s,
                        )
                    break

            if last_scan is not None:
                if last_pre is None and int(np.sum(last_scan.valid_mask)) >= 4:
                    last_pre = preprocess_frog_scan(last_scan, cfg)
                self.status_changed.emit(
                    f"Scan finished ({sweep_idx} sweep(s) completed)."
                )
                self.scan_completed.emit(last_scan, last_pre, last_ret)
            else:
                self.status_changed.emit("Scan stopped before data completion.")
        except Exception as exc:  # noqa: BLE001
            self.error_occurred.emit(f"FROG scan error: {exc}")


class PrecisionRetrieveWorker(_CancellableWorker):
    """Multi-start COPRA / PCGPA precision post-processing worker (Tab 3)."""

    iteration_updated = Signal(int, float)
    result_ready = Signal(object, object)
    status_changed = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        raw_scan: RawFrogScan,
        config: ScanConfig,
        algorithm: RetrievalAlgorithm = RetrievalAlgorithm.COPRA,
        max_iter: int = 120,
        multistart: int = 4,
        auto_center_delay: bool = True,
        manual_tau_shift_fs: float = 0.0,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._scan = _snapshot_raw_scan(raw_scan)
        self._config = copy.deepcopy(config)
        self._algorithm = algorithm
        self._max_iter = max(10, int(max_iter))
        self._multistart = max(1, int(multistart))
        self._auto_center = auto_center_delay
        self._tau_shift = manual_tau_shift_fs

    def run(self) -> None:
        self.status_changed.emit(
            f"Running {self._multistart}-start {self._algorithm.value.upper()} "
            f"({self._max_iter} iters)..."
        )
        try:
            pre = preprocess_frog_scan(
                self._scan,
                self._config,
                auto_center_delay=self._auto_center,
                manual_tau_shift_fs=self._tau_shift,
            )
            ret = retrieve_shg_pulse(
                pre,
                algorithm=self._algorithm,
                max_iter=self._max_iter,
                multistart=self._multistart,
                seed=7,
                phase_mask_threshold=self._config.phase_mask_threshold,
                cancel_event=self._cancel_event,
                on_iteration=lambda it, g: self.iteration_updated.emit(it, g),
            )
            self.status_changed.emit(
                f"{self._algorithm.value.upper()} complete: "
                f"FWHM = {ret.metrics.temporal_fwhm_fs:.2f} fs, "
                f"G = {ret.metrics.frog_error_g:.4e}"
            )
            self.result_ready.emit(pre, ret)
        except Exception as exc:  # noqa: BLE001
            self.error_occurred.emit(f"Precision retrieval failed: {exc}")
