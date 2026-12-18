"""Canonical typed data models and presets for the SHG-FROG workstation.

All physical quantities specify their explicit domain units in attribute names
(``_nm``, ``_um``, ``_fs``, ``_ms``, ``_mhz``, ``_rad_s``, ``_hz``, ``_fs2``,
``_fs3``). Complex electric-field arrays always use ``np.complex128``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np


class ScanStrategy(StrEnum):
    """Delay-line acquisition ordering strategies."""

    PROGRESSIVE = "progressive"
    LINEAR = "linear"


class RetrievalAlgorithm(StrEnum):
    """Supported SHG-FROG phase retrieval algorithms."""

    PCGPA = "pcgpa"
    COPRA = "copra"


@dataclass(frozen=True)
class LaserSpec:
    """Target ultrafast laser parameters (defaults: 1064 nm, 50 fs, 10 MHz)."""

    center_wavelength_nm: float = 1064.0
    nominal_fwhm_fs: float = 50.0
    rep_rate_mhz: float = 10.0

    @property
    def shg_wavelength_nm(self) -> float:
        """Expected second-harmonic central wavelength in nm."""
        return 0.5 * self.center_wavelength_nm


@dataclass(frozen=True)
class StageSpec:
    """Closed-loop piezo delay stage parameters (piezosystem jena PX 100 SG)."""

    stage_id: str = "116524 X"
    max_travel_um: float = 80.0
    mid_park_um: float = 40.0
    multipass_factor: int = 2
    settle_tol_um: float = 0.03
    settle_timeout_s: float = 0.50


@dataclass(frozen=True)
class ScanPreset:
    """Conjugate FFT grid preset tailored to the 80 um / 1064 nm regime."""

    name: str
    grid_n: int
    dt_fs: float
    description: str

    @property
    def span_fs(self) -> float:
        """Total delay window in fs."""
        return float(self.grid_n) * self.dt_fs


SCAN_PRESETS: tuple[ScanPreset, ...] = (
    ScanPreset(
        name="Fast Live (64x64)",
        grid_n=64,
        dt_fs=5.0,
        description="320 fs span (48.0 um) for ~1 Hz continuous oscilloscope tuning",
    ),
    ScanPreset(
        name="Balanced Standard (128x128)",
        grid_n=128,
        dt_fs=3.5,
        description="448 fs span (67.2 um), optimal temporal & spectral sampling",
    ),
    ScanPreset(
        name="High-Resolution (256x256)",
        grid_n=256,
        dt_fs=2.0,
        description="512 fs span (76.8 um) for broad-bandwidth or chirped pulses",
    ),
)


@dataclass
class ScanConfig:
    """Mutable user configuration for SHG-FROG acquisition and live retrieval."""

    center_pos_um: float = 40.0
    max_travel_um: float = 80.0
    multipass_factor: int = 2
    settle_tol_um: float = 0.03
    settle_timeout_s: float = 0.50
    grid_n: int = 128
    dt_fs: float = 3.5
    n_delay_steps: int = 128
    integration_time_ms: float = 10.0
    averages_per_step: int = 1
    fundamental_wavelength_nm: float = 1064.0
    roi_wl_min_nm: float = 480.0
    roi_wl_max_nm: float = 585.0
    strategy: ScanStrategy = ScanStrategy.PROGRESSIVE
    continuous_loop: bool = False
    live_retrieval: bool = True
    live_algorithm: RetrievalAlgorithm = RetrievalAlgorithm.PCGPA
    live_max_iter: int = 35
    precision_max_iter: int = 120
    precision_multistart: int = 4
    subtract_dark: bool = True
    median_hot_pixel: bool = True
    noise_floor_fraction: float = 0.002
    phase_mask_threshold: float = 0.01


@dataclass
class SimulatorSpec:
    """Parameters of the synthetic 1064->532 nm SHG-FROG hardware simulator."""

    fundamental_wavelength_nm: float = 1064.0
    pulse_fwhm_fs: float = 50.0
    gdd_fs2: float = 750.0
    tod_fs3: float = 12000.0
    double_pulse_sep_fs: float = 0.0
    double_pulse_ratio: float = 0.0
    true_zero_pos_um: float = 40.0
    max_travel_um: float = 80.0
    peak_counts_at_10ms: float = 42000.0
    dark_baseline_counts: float = 180.0
    read_noise_counts: float = 6.0
    seed: int | None = 42


@dataclass
class RawFrogScan:
    """Raw experimental (or simulated) 2D SHG-FROG spectrometer scan.

    ``raw_counts`` has shape ``(N_pixels, N_delays)`` so each column corresponds
    to one measured closed-loop piezo position ``measured_positions_um[k]``.
    """

    wavelengths_nm: np.ndarray
    target_positions_um: np.ndarray
    measured_positions_um: np.ndarray
    delays_fs: np.ndarray
    raw_counts: np.ndarray
    valid_mask: np.ndarray
    dark_counts: np.ndarray | None = None
    center_pos_um: float = 40.0
    multipass_factor: int = 2
    fundamental_wavelength_nm: float = 1064.0
    integration_time_ms: float = 10.0
    spectrometer_serial: str = "SIM-USB2+H11050"
    stage_id: str = "116524 X"
    timestamp_iso: str = ""


@dataclass
class PreprocessedTrace:
    """Background-subtracted, Jacobian-corrected SHG-FROG trace on an FFT grid.

    ``trace_intensity`` has shape ``(N_freq, N_delay)`` = ``(grid_n, grid_n)``,
    normalized to ``[0.0, 1.0]`` with peak ``1.0``.
    """

    grid_n: int
    dt_fs: float
    time_fs: np.ndarray
    delay_fs: np.ndarray
    detuning_rad_s: np.ndarray
    shg_freq_hz: np.ndarray
    shg_wavelength_nm: np.ndarray
    fundamental_freq_hz: np.ndarray
    fundamental_wavelength_nm: np.ndarray
    carrier_omega_rad_s: float
    trace_intensity: np.ndarray
    delay_marginal: np.ndarray
    freq_marginal: np.ndarray
    estimated_tau0_shift_fs: float = 0.0


@dataclass(frozen=True)
class PulseMetrics:
    """Diagnostic scalar KPIs of a retrieved ultrashort laser pulse."""

    temporal_fwhm_fs: float
    transform_limited_fwhm_fs: float
    spectral_fwhm_nm: float
    spectral_fwhm_thz: float
    tbp: float
    gdd_fs2: float
    tod_fs3: float
    frog_error_g: float
    scale_factor_mu: float


@dataclass
class RetrievalResult:
    """Complete output of an SHG-FROG phase retrieval run."""

    algorithm: RetrievalAlgorithm
    iterations_run: int
    converged: bool
    time_fs: np.ndarray
    e_time: np.ndarray
    temporal_intensity: np.ndarray
    temporal_phase_rad: np.ndarray
    temporal_phase_unmasked_rad: np.ndarray
    transform_limited_intensity: np.ndarray
    detuning_rad_s: np.ndarray
    fundamental_wavelength_nm: np.ndarray
    e_freq: np.ndarray
    spectral_intensity: np.ndarray
    spectral_phase_rad: np.ndarray
    spectral_phase_unmasked_rad: np.ndarray
    measured_trace: np.ndarray
    retrieved_trace: np.ndarray
    shg_wavelength_nm: np.ndarray
    delay_fs: np.ndarray
    error_history: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float64)
    )
    metrics: PulseMetrics = field(
        default_factory=lambda: PulseMetrics(
            temporal_fwhm_fs=0.0,
            transform_limited_fwhm_fs=0.0,
            spectral_fwhm_nm=0.0,
            spectral_fwhm_thz=0.0,
            tbp=0.0,
            gdd_fs2=0.0,
            tod_fs3=0.0,
            frog_error_g=1.0,
            scale_factor_mu=1.0,
        )
    )
    time_reversed: bool = False
