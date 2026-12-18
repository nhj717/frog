"""Experimental SHG-FROG data conditioning and conjugate FFT-grid resampling.

Transforms raw uneven ``(wavelength_nm, measured_pos_um)`` spectrometer scans
into clean, background-subtracted, Jacobian-corrected ``(N, N)`` conjugate FFT
traces ready for ``PCGPA`` and ``COPRA`` phase retrieval.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import median_filter

from src.models import PreprocessedTrace, RawFrogScan, ScanConfig
from src.physics import (
    compute_fwhm,
    jacobian_nm_to_omega,
    make_conjugate_grid,
    stage_um_to_delay_fs,
)


def estimate_autocorrelation_center_and_fwhm(
    positions_um: np.ndarray,
    integrated_signal: np.ndarray,
    multipass_factor: int = 2,
) -> tuple[float, float]:
    """Estimate zero-delay stage position (um) and autocorrelation FWHM (fs).

    Uses background-subtracted intensity-weighted centroid around the peak
    region (>= 25% of peak above baseline) for sub-step stability against noise.
    """
    pos = np.asarray(positions_um, dtype=np.float64)
    sig = np.asarray(integrated_signal, dtype=np.float64)
    if pos.size == 0 or sig.size != pos.size:
        return 40.0, 0.0

    order = np.argsort(pos)
    pos = pos[order]
    sig = sig[order]

    baseline = float(np.percentile(sig, 10.0))
    clean = np.maximum(sig - baseline, 0.0)
    peak = float(np.max(clean))
    if peak <= 0.0:
        return float(np.mean(pos)), 0.0

    core = clean >= 0.25 * peak
    if int(np.count_nonzero(core)) >= 2:
        weights = clean[core]
        center_um = float(np.sum(pos[core] * weights) / np.sum(weights))
    else:
        center_um = float(pos[int(np.argmax(clean))])

    delays_fs = np.asarray(
        stage_um_to_delay_fs(
            pos, zero_pos_um=center_um, multipass_factor=multipass_factor
        ),
        dtype=np.float64,
    )
    ac_fwhm_fs = compute_fwhm(delays_fs, clean)
    return center_um, ac_fwhm_fs


def preprocess_frog_scan(
    scan: RawFrogScan,
    config: ScanConfig,
    auto_center_delay: bool = True,
    manual_tau_shift_fs: float = 0.0,
) -> PreprocessedTrace:
    """Convert a raw (or partial progressive) scan to a conjugate N x N trace.

    Steps:
    1. Filter to valid acquired delay columns (supports live progressive scans).
    2. Subtract recorded optical dark spectrum + corner-delay ambient floor.
    3. Apply optional 3-pixel median hot-pixel filter along wavelength axis.
    4. Restrict to SHG ROI ``[roi_wl_min_nm, roi_wl_max_nm]``.
    5. Apply wavelength-to-frequency Jacobian ``I(omega) ~ I(lambda)*lambda^2``.
    6. Auto-center delay ``tau_0`` (if enabled) and interpolate onto the exact
       conjugate ``(grid_n, dt_fs)`` FFT grid with ``0.0`` wing clamping.
    """
    valid_cols = np.asarray(scan.valid_mask, dtype=bool)
    if int(np.count_nonzero(valid_cols)) < 4:
        raise ValueError(
            "At least 4 acquired delay steps are required to preprocess"
        )

    wl_nm = np.asarray(scan.wavelengths_nm, dtype=np.float64)
    meas_pos_um = np.asarray(
        scan.measured_positions_um[valid_cols], dtype=np.float64
    )
    counts = np.asarray(scan.raw_counts[:, valid_cols], dtype=np.float64).copy()

    # 1. Optical dark subtraction
    if config.subtract_dark and scan.dark_counts is not None:
        dark = np.asarray(scan.dark_counts, dtype=np.float64)
        if dark.shape[0] == counts.shape[0]:
            counts = counts - dark[:, None]

    # 2. Hot-pixel median filter along wavelength pixels (axis 0)
    if config.median_hot_pixel and counts.shape[0] >= 5:
        counts = median_filter(counts, size=(3, 1), mode="nearest")

    # 3. Crop to SHG wavelength ROI
    wl_lo = min(config.roi_wl_min_nm, config.roi_wl_max_nm)
    wl_hi = max(config.roi_wl_min_nm, config.roi_wl_max_nm)
    roi_mask = (wl_nm >= wl_lo) & (wl_nm <= wl_hi)
    if int(np.count_nonzero(roi_mask)) < 8:
        roi_mask = np.ones_like(wl_nm, dtype=bool)

    wl_roi = wl_nm[roi_mask]
    counts_roi = counts[roi_mask, :]

    # Sort delays monotonically using actual closed-loop measured stage positions
    delays_raw_fs = np.asarray(
        stage_um_to_delay_fs(
            meas_pos_um,
            zero_pos_um=scan.center_pos_um,
            multipass_factor=scan.multipass_factor,
        ),
        dtype=np.float64,
    )
    tau_order = np.argsort(delays_raw_fs)
    delays_sorted_fs = delays_raw_fs[tau_order]
    counts_roi = counts_roi[:, tau_order]

    # Deduplicate identical closed-loop readbacks if any
    unique_tau, unique_idx = np.unique(delays_sorted_fs, return_index=True)
    if unique_tau.size >= 4:
        delays_sorted_fs = unique_tau
        counts_roi = counts_roi[:, unique_idx]

    # Residual edge-delay background subtraction (outermost 5% delay wings)
    n_edge = max(1, delays_sorted_fs.size // 20)
    wing_bg = 0.5 * (
        np.median(counts_roi[:, :n_edge], axis=1)
        + np.median(counts_roi[:, -n_edge:], axis=1)
    )
    counts_roi = np.maximum(counts_roi - wing_bg[:, None], 0.0)

    # Soft noise-floor threshold
    raw_peak = float(np.max(counts_roi)) if counts_roi.size > 0 else 0.0
    if raw_peak > 0.0 and config.noise_floor_fraction > 0.0:
        floor = float(config.noise_floor_fraction) * raw_peak
        counts_roi = np.maximum(counts_roi - floor, 0.0)

    # 4. Energy-conserving Jacobian: I_nm(lambda_nm, tau) -> I_omega(omega, tau)
    omega_asc, i_omega_tau = jacobian_nm_to_omega(wl_roi, counts_roi)

    # 5. Delay centering estimate from frequency-integrated autocorrelation
    ac_delay = np.trapezoid(i_omega_tau, x=omega_asc, axis=0)
    ac_peak = float(np.max(ac_delay)) if ac_delay.size > 0 else 0.0
    tau0_shift_fs = 0.0
    if auto_center_delay and ac_peak > 0.0:
        core_mask = ac_delay >= 0.25 * ac_peak
        if int(np.count_nonzero(core_mask)) >= 2:
            w = ac_delay[core_mask]
            tau0_shift_fs = float(
                np.sum(delays_sorted_fs[core_mask] * w) / np.sum(w)
            )
        else:
            tau0_shift_fs = float(delays_sorted_fs[int(np.argmax(ac_delay))])

    centered_delays_fs = delays_sorted_fs - tau0_shift_fs - float(manual_tau_shift_fs)

    # 6. Build conjugate FFT target grid and interpolate along omega then delay
    grid = make_conjugate_grid(
        grid_n=config.grid_n,
        dt_fs=config.dt_fs,
        fundamental_wavelength_nm=config.fundamental_wavelength_nm,
    )
    target_delay_fs = np.asarray(grid["delay_fs"], dtype=np.float64)
    target_shg_omega = (
        float(grid["shg_carrier_omega_rad_s"])
        + np.asarray(grid["detuning_rad_s"], dtype=np.float64)
    )

    interp_omega = interp1d(
        omega_asc,
        i_omega_tau,
        kind="linear",
        axis=0,
        bounds_error=False,
        fill_value=0.0,
        assume_sorted=True,
    )
    on_target_omega = interp_omega(target_shg_omega)

    interp_delay = interp1d(
        centered_delays_fs,
        on_target_omega,
        kind="linear",
        axis=1,
        bounds_error=False,
        fill_value=0.0,
        assume_sorted=True,
    )
    trace_grid = np.maximum(interp_delay(target_delay_fs), 0.0)

    peak_val = float(np.max(trace_grid)) if trace_grid.size > 0 else 0.0
    if peak_val > 0.0:
        trace_grid = trace_grid / peak_val

    detuning_rad_s = np.asarray(grid["detuning_rad_s"], dtype=np.float64)
    domega = (
        float(detuning_rad_s[1] - detuning_rad_s[0])
        if detuning_rad_s.size > 1
        else 1.0
    )
    delay_marginal = np.sum(trace_grid, axis=0) * domega
    freq_marginal = np.sum(trace_grid, axis=1) * float(config.dt_fs)

    return PreprocessedTrace(
        grid_n=config.grid_n,
        dt_fs=config.dt_fs,
        time_fs=np.asarray(grid["time_fs"], dtype=np.float64),
        delay_fs=target_delay_fs,
        detuning_rad_s=detuning_rad_s,
        shg_freq_hz=np.asarray(grid["shg_freq_hz"], dtype=np.float64),
        shg_wavelength_nm=np.asarray(grid["shg_wavelength_nm"], dtype=np.float64),
        fundamental_freq_hz=np.asarray(
            grid["fundamental_freq_hz"], dtype=np.float64
        ),
        fundamental_wavelength_nm=np.asarray(
            grid["fundamental_wavelength_nm"], dtype=np.float64
        ),
        carrier_omega_rad_s=float(grid["carrier_omega_rad_s"]),
        trace_intensity=np.asarray(trace_grid, dtype=np.float64),
        delay_marginal=np.asarray(delay_marginal, dtype=np.float64),
        freq_marginal=np.asarray(freq_marginal, dtype=np.float64),
        estimated_tau0_shift_fs=tau0_shift_fs,
    )


def compute_fundamental_autoconvolution_marginal(
    fundamental_wl_nm: np.ndarray,
    fundamental_counts: np.ndarray,
    preprocessed: PreprocessedTrace,
) -> np.ndarray:
    """Compute theoretical SHG frequency marginal [S_fund * S_fund](Omega).

    Used in Tab 3 to validate crystal phase-matching bandwidth against an
    independently recorded fundamental spectrum (e.g. external 1064 nm OSA).
    """
    omega_asc, s_omega = jacobian_nm_to_omega(
        np.asarray(fundamental_wl_nm, dtype=np.float64),
        np.maximum(np.asarray(fundamental_counts, dtype=np.float64), 0.0),
    )
    target_fund_omega = (
        preprocessed.carrier_omega_rad_s + preprocessed.detuning_rad_s
    )
    s_grid = np.interp(
        target_fund_omega, omega_asc, s_omega, left=0.0, right=0.0
    )
    # Autoconvolution centered around 2 * omega_0:
    # (S * S)(2*omega_0 + dOmega) = integral S(omega_0 + u) S(omega_0 + dOmega - u) du
    conv_full = np.convolve(s_grid, s_grid, mode="full")
    n = preprocessed.grid_n
    # Index n // 2 in s_grid corresponds to u = 0, so u1 + u2 = 0 sits at index n!
    # Wait: if u_i = (i - n/2) * dw, then u_i + u_j = (i + j - n) * dw.
    # Target dOmega_k = (k - n/2) * dw => i + j - n == k - n/2 => i + j == k + n/2!
    start = n // 2
    marginal = conv_full[start : start + n].astype(np.float64)
    peak = float(np.max(marginal)) if marginal.size > 0 else 0.0
    if peak > 0.0:
        marginal = marginal / peak
    return marginal
