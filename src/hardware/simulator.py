"""Coupled Virtual SHG-FROG Lab Bench (1064 -> 532 nm, 50 fs, 80 um piezo).

Simulates an Ocean Optics USB2000+ (2048 pixels) optically coupled to a
piezosystem jena PX 100 SG / NV 40/1 CL E closed-loop delay line so the full
workstation (coarse overlap search, dark subtraction, zero-delay scout, live
progressive/oscilloscope retrieval, and COPRA analysis) works deterministically
offline and in automated CI tests.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from src.frog_forward import compute_shg_frog_trace
from src.hardware.base import (
    PiezoBackend,
    PiezoControllerError,
    SpectrometerBackend,
    SpectrometerError,
)
from src.models import SimulatorSpec
from src.physics import (
    C_LIGHT_M_S,
    TWO_PI,
    apply_spectral_dispersion,
    make_conjugate_grid,
    stage_um_to_delay_fs,
)


class VirtualPiezoStage(PiezoBackend):
    """Simulated NV 40/1 CL E + PX 100 SG closed-loop piezo stage."""

    def __init__(self, spec: SimulatorSpec | None = None) -> None:
        s = spec or SimulatorSpec()
        self._max_travel_um = float(s.max_travel_um)
        self._manual_knob_um = 41.2  # Slight realistic offset from 40.0 um
        self._position_um = self._manual_knob_um
        self._connected = False
        self._remote = False
        self._closed_loop = True
        self._stage_id = "SIM-116524 X"
        self._rng = np.random.default_rng(s.seed)

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def stage_id(self) -> str:
        return self._stage_id

    @property
    def remote_enabled(self) -> bool:
        return self._remote

    @property
    def closed_loop_enabled(self) -> bool:
        return self._closed_loop

    @property
    def max_travel_um(self) -> float:
        return self._max_travel_um

    @max_travel_um.setter
    def max_travel_um(self, limit_um: float) -> None:
        if limit_um <= 0.0 or limit_um > 500.0:
            raise ValueError("max_travel_um must be in (0, 500] um")
        self._max_travel_um = float(limit_um)
        self._position_um = float(
            np.clip(self._position_um, 0.0, self._max_travel_um)
        )

    def set_manual_knob_um(self, knob_um: float) -> None:
        """Simulate turning the front-panel DC-LEVEL knob when remote is off."""
        self._manual_knob_um = float(
            np.clip(knob_um, 0.0, self._max_travel_um)
        )
        if not self._remote:
            self._position_um = self._manual_knob_um

    def connect(self) -> None:
        self._connected = True

    def close(self) -> None:
        if self._connected and self._remote:
            self.release_to_manual_knob()
        self._connected = False

    def read_position_um(self) -> float:
        if not self._connected:
            raise PiezoControllerError("Virtual NV 40/1 CL E is not connected")
        # 2 nm closed-loop strain-gauge noise floor
        jitter = float(self._rng.normal(0.0, 0.002))
        return float(
            np.clip(self._position_um + jitter, 0.0, self._max_travel_um)
        )

    def enable_remote_bumpless(self, closed_loop: bool = True) -> float:
        current = self.read_position_um()
        self._closed_loop = bool(closed_loop)
        self._remote = True
        self._position_um = float(np.clip(current, 0.0, self._max_travel_um))
        return self.read_position_um()

    def release_to_manual_knob(self) -> None:
        if not self._connected:
            raise PiezoControllerError("Virtual NV 40/1 CL E is not connected")
        self._manual_knob_um = self._position_um
        self._remote = False

    def move_to_um(
        self,
        target_um: float,
        settle_tol_um: float = 0.03,
        timeout_s: float = 0.50,
    ) -> float:
        _ = (settle_tol_um, timeout_s)
        if not self._connected:
            raise PiezoControllerError("Virtual NV 40/1 CL E is not connected")
        if not self._remote:
            self.enable_remote_bumpless(closed_loop=True)
        self._position_um = float(
            np.clip(float(target_um), 0.0, self._max_travel_um)
        )
        return self.read_position_um()


class VirtualUSB2000Plus(SpectrometerBackend):
    """Simulated Ocean Optics USB2000+ coupled to a ``VirtualPiezoStage``."""

    def __init__(
        self,
        piezo: VirtualPiezoStage,
        spec: SimulatorSpec | None = None,
    ) -> None:
        self._piezo = piezo
        self._spec = spec or SimulatorSpec()
        self._connected = False
        self._integration_ms = 10.0
        self._shutter_blocked = False
        self._rng = np.random.default_rng(
            None if self._spec.seed is None else self._spec.seed + 101
        )

        # Realistic 2048-pixel USB2000+ grating dispersion (340 .. 1025 nm)
        px = np.arange(2048, dtype=np.float64)
        self._wavelengths_nm = (
            340.0 + 0.362 * px - 1.32e-5 * (px**2)
        )
        # Fixed-pattern pixel dark baseline (subtracted by Capture Dark!)
        fpn_rng = np.random.default_rng(11050)
        self._pixel_dark_offset = self._spec.dark_baseline_counts + fpn_rng.normal(
            0.0, 12.0, size=2048
        )
        self._ground_truth_e_time: np.ndarray | None = None
        self._ground_truth_time_fs: np.ndarray | None = None
        self._interp: RegularGridInterpolator | None = None
        self._rebuild_optical_field()

    @property
    def shutter_blocked(self) -> bool:
        """True when virtual laser beam is blocked for optical dark capture."""
        return self._shutter_blocked

    @shutter_blocked.setter
    def shutter_blocked(self, blocked: bool) -> None:
        self._shutter_blocked = bool(blocked)

    @property
    def ground_truth_pulse(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(time_fs, e_time)`` ground-truth simulated complex pulse."""
        assert self._ground_truth_time_fs is not None
        assert self._ground_truth_e_time is not None
        return self._ground_truth_time_fs.copy(), self._ground_truth_e_time.copy()

    def update_simulator_spec(self, spec: SimulatorSpec) -> None:
        """Update simulated pulse chirp/duration dynamically during live runs."""
        self._spec = spec
        self._rebuild_optical_field()

    def _rebuild_optical_field(self) -> None:
        grid_n = 512
        dt_fs = 1.6
        grid = make_conjugate_grid(
            grid_n=grid_n,
            dt_fs=dt_fs,
            fundamental_wavelength_nm=self._spec.fundamental_wavelength_nm,
        )
        dt_s = float(grid["dt_s"])
        time_fs = np.asarray(grid["time_fs"], dtype=np.float64)

        tau_0_fs = max(self._spec.pulse_fwhm_fs, 5.0) / (
            2.0 * np.sqrt(np.log(2.0))
        )
        e_tl = np.exp(-0.5 * ((time_fs / tau_0_fs) ** 2)).astype(np.complex128)

        if (
            self._spec.double_pulse_sep_fs > 0.0
            and self._spec.double_pulse_ratio > 0.0
        ):
            half_sep = 0.5 * self._spec.double_pulse_sep_fs
            amp2 = np.sqrt(self._spec.double_pulse_ratio)
            e_tl = (
                np.exp(-0.5 * (((time_fs + half_sep) / tau_0_fs) ** 2))
                + amp2 * np.exp(-0.5 * (((time_fs - half_sep) / tau_0_fs) ** 2))
            ).astype(np.complex128)

        e_chirped = apply_spectral_dispersion(
            e_tl,
            dt_s=dt_s,
            gdd_fs2=self._spec.gdd_fs2,
            tod_fs3=self._spec.tod_fs3,
        )
        self._ground_truth_time_fs = time_fs
        self._ground_truth_e_time = e_chirped

        # Compute exact I_omega(Omega_SHG, tau) and map to I_lambda(lambda)
        trace_omega = compute_shg_frog_trace(e_chirped, dt_s, normalize=True)
        shg_omega = (
            float(grid["shg_carrier_omega_rad_s"])
            + np.asarray(grid["detuning_rad_s"], dtype=np.float64)
        )
        delay_fs = np.asarray(grid["delay_fs"], dtype=np.float64)

        self._interp = RegularGridInterpolator(
            (shg_omega, delay_fs),
            trace_omega,
            method="linear",
            bounds_error=False,
            fill_value=0.0,
        )

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def serial_number(self) -> str:
        return "SIM-USB2+H11050"

    @property
    def model_name(self) -> str:
        return "USB2000PLUS-SIM"

    @property
    def integration_time_limits_ms(self) -> tuple[float, float]:
        return (1.0, 65000.0)

    def connect(self) -> None:
        self._connected = True

    def close(self) -> None:
        self._connected = False

    def set_integration_time_ms(self, integration_ms: float) -> float:
        if not self._connected:
            raise SpectrometerError("Virtual USB2000+ is not connected")
        lo, hi = self.integration_time_limits_ms
        self._integration_ms = float(np.clip(float(integration_ms), lo, hi))
        return self._integration_ms

    def get_integration_time_ms(self) -> float:
        return self._integration_ms

    def wavelengths_nm(self) -> np.ndarray:
        if not self._connected:
            raise SpectrometerError("Virtual USB2000+ is not connected")
        return self._wavelengths_nm.copy()

    def acquire_spectrum(
        self,
        averages: int = 1,
        flush_stale: bool = False,
    ) -> np.ndarray:
        if not self._connected:
            raise SpectrometerError("Virtual USB2000+ is not connected")
        _ = flush_stale
        n_avg = max(1, int(averages))
        noise_scale = self._spec.read_noise_counts / np.sqrt(float(n_avg))
        noise = self._rng.normal(0.0, noise_scale, size=self._wavelengths_nm.size)

        if self._shutter_blocked or not self._piezo.is_connected:
            return np.clip(self._pixel_dark_offset + noise, 0.0, self.max_adc_counts)

        pos_um = self._piezo.read_position_um()
        tau_fs = float(
            stage_um_to_delay_fs(
                pos_um,
                zero_pos_um=self._spec.true_zero_pos_um,
                multipass_factor=2,
            )
        )

        wl_m = self._wavelengths_nm * 1.0e-9
        omega_px = (TWO_PI * C_LIGHT_M_S) / wl_m
        pts = np.column_stack(
            [omega_px, np.full_like(omega_px, tau_fs)]
        )
        assert self._interp is not None
        i_omega = self._interp(pts)

        # Inverse Jacobian:
        # I_lambda(lambda) ~ I_omega(omega) * |d(omega)/d(lambda)| ~ 1 / lambda^2
        shg_center_m = 0.5 * self._spec.fundamental_wavelength_nm * 1.0e-9
        inv_jac_rel = (shg_center_m / wl_m) ** 2
        i_lambda_rel = i_omega * inv_jac_rel

        exposure_gain = self._integration_ms / 10.0
        signal_counts = (
            self._spec.peak_counts_at_10ms * exposure_gain * i_lambda_rel
        )
        # Shot noise proportional to sqrt(signal) at 10 MHz high-rep integration
        shot_noise = self._rng.normal(
            0.0,
            0.08 * np.sqrt(np.maximum(signal_counts, 0.0)) / np.sqrt(float(n_avg)),
        )
        total = self._pixel_dark_offset + signal_counts + shot_noise + noise
        return np.clip(total, 0.0, self.max_adc_counts)


def create_virtual_lab_bench(
    spec: SimulatorSpec | None = None,
) -> tuple[VirtualPiezoStage, VirtualUSB2000Plus]:
    """Instantiate and connect a paired virtual piezo stage and spectrometer."""
    cfg = spec or SimulatorSpec()
    piezo = VirtualPiezoStage(cfg)
    spectrometer = VirtualUSB2000Plus(piezo, cfg)
    piezo.connect()
    spectrometer.connect()
    return piezo, spectrometer
