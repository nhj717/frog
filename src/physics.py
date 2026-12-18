"""Physical constants, unit conversions, FFT grids, Jacobian, and pulse metrics.

Mathematical & Sign Conventions
-------------------------------
* Internal calculations run in SI units (``s``, ``m``, ``Hz``, ``rad/s``) with
  explicit ultrafast adapters (``fs``, ``um``, ``nm``, ``THz``, ``fs^2``, ``fs^3``).
* Angular frequency: ``omega = 2 * pi * f = 2 * pi * c / lambda``.
* Fourier transform pair (standard NumPy ``np.fft`` on centered grids):
    ``E_freq(domega) = fftshift(fft(ifftshift(E_time))) * dt_s``
    ``E_time(t)      = fftshift(ifft(ifftshift(E_freq))) / dt_s``
  which satisfies continuous Parseval energy conservation:
    ``sum(|E_time|^2) * dt_s == sum(|E_freq|^2) * domega / (2 * pi)``.
* Spectral phase expansion around ``omega_0``:
    ``psi(domega) = arg(E_freq(domega))``
    ``= psi_0 + psi_1*domega + 0.5*GDD*domega^2 + (1/6)*TOD*domega^3``.
  Under this sign convention, applying ``GDD > 0`` to a transform-limited
  Gaussian ``exp(-0.5 * (t / tau_0)^2)`` produces
  ``E(t) ~ exp(-0.5 * (1 + i*C) * (t / tau_p)^2)``
  with ``C = GDD / tau_0^2 > 0`` and ``tau_p = tau_0 * sqrt(1 + C^2)``.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from src.models import PulseMetrics

C_LIGHT_M_S: float = 299_792_458.0
TWO_PI: float = float(2.0 * np.pi)


def stage_um_to_delay_fs(
    pos_um: float | np.ndarray,
    zero_pos_um: float = 40.0,
    multipass_factor: int = 2,
) -> float | np.ndarray:
    """Convert piezo stage position(s) in um to optical delay tau in fs.

    ``tau = multipass_factor * (x - x_0) / c``. For ``multipass_factor = 2``
    (standard retroreflector delay arm), ``1.0 um`` equals ``6.671281904 fs``.
    """
    if multipass_factor <= 0:
        raise ValueError("multipass_factor must be strictly positive")
    scale_fs_per_um = (float(multipass_factor) * 1.0e9) / C_LIGHT_M_S
    if np.ndim(pos_um) == 0:
        return float((float(pos_um) - float(zero_pos_um)) * scale_fs_per_um)
    arr = np.asarray(pos_um, dtype=np.float64)
    return (arr - float(zero_pos_um)) * scale_fs_per_um


def delay_fs_to_stage_um(
    delay_fs: float | np.ndarray,
    zero_pos_um: float = 40.0,
    multipass_factor: int = 2,
) -> float | np.ndarray:
    """Convert optical delay tau in fs back to piezo stage position(s) in um."""
    if multipass_factor <= 0:
        raise ValueError("multipass_factor must be strictly positive")
    scale_um_per_fs = C_LIGHT_M_S / (float(multipass_factor) * 1.0e9)
    if np.ndim(delay_fs) == 0:
        return float(float(zero_pos_um) + float(delay_fs) * scale_um_per_fs)
    arr = np.asarray(delay_fs, dtype=np.float64)
    return float(zero_pos_um) + arr * scale_um_per_fs


def wavelength_nm_to_omega_rad_s(
    wavelength_nm: float | np.ndarray,
) -> float | np.ndarray:
    """Convert vacuum wavelength(s) in nm to angular frequency omega in rad/s."""
    if np.ndim(wavelength_nm) == 0:
        wl_m = max(float(wavelength_nm) * 1.0e-9, 1.0e-15)
        return float(TWO_PI * C_LIGHT_M_S / wl_m)
    wl_m_arr = np.maximum(
        np.asarray(wavelength_nm, dtype=np.float64) * 1.0e-9, 1.0e-15
    )
    return (TWO_PI * C_LIGHT_M_S) / wl_m_arr


def omega_rad_s_to_wavelength_nm(
    omega_rad_s: float | np.ndarray,
) -> float | np.ndarray:
    """Convert angular frequency omega in rad/s to vacuum wavelength(s) in nm."""
    if np.ndim(omega_rad_s) == 0:
        om = max(float(omega_rad_s), 1.0e6)
        return float((TWO_PI * C_LIGHT_M_S / om) * 1.0e9)
    om_arr = np.maximum(np.asarray(omega_rad_s, dtype=np.float64), 1.0e6)
    return ((TWO_PI * C_LIGHT_M_S) / om_arr) * 1.0e9


def make_conjugate_grid(
    grid_n: int,
    dt_fs: float,
    fundamental_wavelength_nm: float = 1064.0,
) -> dict[str, np.ndarray | float]:
    """Build centered time, delay, and conjugate angular-frequency grids.

    Satisfies ``dt_s * domega_rad_s == 2 * pi / grid_n`` with ``t[grid_n // 2] == 0``
    and ``detuning_rad_s[grid_n // 2] == 0``.
    """
    if grid_n < 8 or grid_n % 2 != 0:
        raise ValueError("grid_n must be an even integer >= 8")
    if dt_fs <= 0.0:
        raise ValueError("dt_fs must be positive")

    dt_s = float(dt_fs) * 1.0e-15
    idx = np.arange(grid_n, dtype=np.float64) - float(grid_n // 2)
    time_s = idx * dt_s
    time_fs = idx * float(dt_fs)
    freq_offset_hz = np.fft.fftshift(np.fft.fftfreq(grid_n, d=dt_s))
    detuning_rad_s = TWO_PI * freq_offset_hz

    omega0 = float(wavelength_nm_to_omega_rad_s(fundamental_wavelength_nm))
    shg_omega0 = 2.0 * omega0

    fund_omega = omega0 + detuning_rad_s
    shg_omega = shg_omega0 + detuning_rad_s

    fund_wl_nm = np.asarray(
        omega_rad_s_to_wavelength_nm(fund_omega), dtype=np.float64
    )
    shg_wl_nm = np.asarray(
        omega_rad_s_to_wavelength_nm(shg_omega), dtype=np.float64
    )

    return {
        "dt_s": dt_s,
        "time_s": time_s,
        "time_fs": time_fs,
        "delay_fs": time_fs.copy(),
        "detuning_rad_s": detuning_rad_s,
        "carrier_omega_rad_s": omega0,
        "shg_carrier_omega_rad_s": shg_omega0,
        "fundamental_freq_hz": fund_omega / TWO_PI,
        "shg_freq_hz": shg_omega / TWO_PI,
        "fundamental_wavelength_nm": fund_wl_nm,
        "shg_wavelength_nm": shg_wl_nm,
    }


def time_to_freq(
    field_t: np.ndarray, dt_s: float, axis: int = -1
) -> np.ndarray:
    """Continuous-scaled centered FFT from time domain to angular detuning."""
    arr = np.asarray(field_t, dtype=np.complex128)
    shifted = np.fft.ifftshift(arr, axes=axis)
    spec = np.fft.fft(shifted, axis=axis)
    return np.asarray(
        np.fft.fftshift(spec, axes=axis) * float(dt_s), dtype=np.complex128
    )


def freq_to_time(
    field_w: np.ndarray, dt_s: float, axis: int = -1
) -> np.ndarray:
    """Inverse continuous-scaled centered IFFT from angular detuning to time."""
    arr = np.asarray(field_w, dtype=np.complex128)
    shifted = np.fft.ifftshift(arr, axes=axis)
    sig = np.fft.ifft(shifted, axis=axis)
    return np.asarray(
        np.fft.fftshift(sig, axes=axis) / float(dt_s), dtype=np.complex128
    )


def jacobian_nm_to_omega(
    wavelength_nm: np.ndarray,
    intensity_per_nm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert spectral density I(lambda_nm) to I(omega_rad_s) conserving energy.

    Applies ``I_omega(omega) = I_nm(lambda_nm) * |d(lambda_nm) / d(omega)|``
    where ``|d(lambda_nm) / d(omega)| = 1e9 * lambda_m^2 / (2 * pi * c)``, so
    ``integral I_nm d(lambda_nm) == integral I_omega d(omega)``.

    Supports 1D ``(N_wl,)`` or 2D ``(N_wl, N_delay)`` intensity arrays and
    returns arrays sorted in strictly ascending ``omega_rad_s`` order.
    """
    wl_nm = np.asarray(wavelength_nm, dtype=np.float64)
    intens = np.asarray(intensity_per_nm, dtype=np.float64)
    if wl_nm.ndim != 1:
        raise ValueError("wavelength_nm must be 1D")
    if intens.shape[0] != wl_nm.shape[0]:
        raise ValueError("intensity_per_nm axis 0 must match wavelength_nm")

    wl_m = np.maximum(wl_nm * 1.0e-9, 1.0e-15)
    omega = (TWO_PI * C_LIGHT_M_S) / wl_m
    jacobian = 1.0e9 * (wl_m * wl_m) / (TWO_PI * C_LIGHT_M_S)

    if intens.ndim == 1:
        i_omega = intens * jacobian
    elif intens.ndim == 2:
        i_omega = intens * jacobian[:, None]
    else:
        raise ValueError("intensity_per_nm must be 1D or 2D")

    order = np.argsort(omega)
    return omega[order], i_omega[order]


def apply_spectral_dispersion(
    e_time: np.ndarray,
    dt_s: float,
    gdd_fs2: float = 0.0,
    tod_fs3: float = 0.0,
) -> np.ndarray:
    """Apply GDD (fs^2) and TOD (fs^3) spectral phase to a complex pulse E(t)."""
    arr = np.asarray(e_time, dtype=np.complex128)
    n = arr.shape[0]
    detuning = TWO_PI * np.fft.fftshift(np.fft.fftfreq(n, d=dt_s))
    gdd_s2 = float(gdd_fs2) * 1.0e-30
    tod_s3 = float(tod_fs3) * 1.0e-45
    phase = 0.5 * gdd_s2 * (detuning**2) + (1.0 / 6.0) * tod_s3 * (detuning**3)
    e_freq = time_to_freq(arr, dt_s)
    return freq_to_time(e_freq * np.exp(1j * phase), dt_s)


def transform_limited_pulse(e_time: np.ndarray, dt_s: float) -> np.ndarray:
    """Return the zero-phase transform-limited complex field of ``e_time``."""
    e_freq = time_to_freq(np.asarray(e_time, dtype=np.complex128), dt_s)
    tl_time = freq_to_time(np.abs(e_freq).astype(np.complex128), dt_s)
    return tl_time


def _bracketed_spline_crossing(
    x: np.ndarray, y: np.ndarray, half: float, i0: int, i1: int
) -> float:
    """Find ``y(x*) == half`` strictly inside ``[x[i0], x[i1]]`` via cubic spline."""
    y0, y1 = float(y[i0]), float(y[i1])
    x0, x1 = float(x[i0]), float(x[i1])
    if abs(y1 - y0) <= 1.0e-30:
        return 0.5 * (x0 + x1)
    lin_x = x0 + ((half - y0) / (y1 - y0)) * (x1 - x0)
    if x.size < 4:
        return lin_x
    lo = max(0, i0 - 2)
    hi = min(x.size, i1 + 3)
    xs = x[lo:hi]
    ys = y[lo:hi] - half
    if xs.size < 4 or not np.all(np.diff(xs) > 0.0):
        return lin_x
    cs = CubicSpline(xs, ys, bc_type="not-a-knot")
    fa, fb = float(cs(x0)), float(cs(x1))
    if fa == 0.0:
        return x0
    if fb == 0.0:
        return x1
    if (fa < 0.0 < fb) or (fb < 0.0 < fa):
        root = float(brentq(cs, x0, x1, xtol=1.0e-12 * max(abs(x1 - x0), 1.0)))
        return float(np.clip(root, min(x0, x1), max(x0, x1)))
    return lin_x


def compute_fwhm(axis: np.ndarray, intensity: np.ndarray) -> float:
    """Bracketed cubic-spline interpolated full-width at half-maximum."""
    x = np.asarray(axis, dtype=np.float64)
    y = np.asarray(intensity, dtype=np.float64)
    if x.size < 2 or y.size != x.size:
        return 0.0
    if x[0] > x[-1]:
        x = x[::-1]
        y = y[::-1]
    peak = float(np.max(y))
    if not np.isfinite(peak) or peak <= 0.0:
        return 0.0
    half = 0.5 * peak
    above = np.flatnonzero(y >= half)
    if above.size == 0:
        return 0.0

    i_left = int(above[0])
    if i_left > 0:
        x_left = _bracketed_spline_crossing(x, y, half, i_left - 1, i_left)
    else:
        x_left = float(x[0])

    i_right = int(above[-1])
    if i_right < x.size - 1:
        x_right = _bracketed_spline_crossing(x, y, half, i_right, i_right + 1)
    else:
        x_right = float(x[-1])

    return max(0.0, float(x_right - x_left))


def unwrap_and_mask_phase(
    complex_field: np.ndarray,
    threshold_fraction: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Unwrap phase anchored at peak intensity and mask low-intensity wings.

    Returns ``(masked_phase_rad, unmasked_phase_rad)`` where ``masked_phase_rad``
    places ``np.nan`` wherever ``|field|^2 < threshold_fraction * max(|field|^2)``.
    Uses ``+ 0.0`` floor before ``arctan2`` to prevent signed-zero phase jumps.
    """
    field = np.asarray(complex_field, dtype=np.complex128)
    intensity = np.abs(field) ** 2
    peak = float(np.max(intensity)) if intensity.size > 0 else 0.0
    raw_angle = np.arctan2(field.imag + 0.0, field.real + 0.0)
    unwrapped = np.unwrap(raw_angle)
    if intensity.size > 0 and peak > 0.0:
        i_peak = int(np.argmax(intensity))
        unwrapped = unwrapped - float(unwrapped[i_peak])

    masked = unwrapped.copy()
    if peak <= 0.0:
        masked[:] = np.nan
    else:
        masked[intensity < float(threshold_fraction) * peak] = np.nan
    return masked, unwrapped


def fit_spectral_dispersion(
    detuning_rad_s: np.ndarray,
    e_freq: np.ndarray,
    fit_threshold: float = 0.05,
) -> tuple[float, float]:
    """Intensity-weighted polynomial fit of GDD (fs^2) and TOD (fs^3).

    Fits ``psi(u) = c3 * u^3 + c2 * u^2 + c1 * u + c0`` in dimensionless
    ``u = detuning_rad_s * 1e-15`` (``rad/fs``), returning
    ``GDD = 2 * c2`` (``fs^2``) and ``TOD = 6 * c3`` (``fs^3``).
    """
    u_rad_fs = np.asarray(detuning_rad_s, dtype=np.float64) * 1.0e-15
    spec = np.asarray(e_freq, dtype=np.complex128)
    weights = np.abs(spec) ** 2
    peak = float(np.max(weights)) if weights.size > 0 else 0.0
    if peak <= 0.0:
        return 0.0, 0.0

    mask = weights >= float(fit_threshold) * peak
    if int(np.count_nonzero(mask)) < 5:
        return 0.0, 0.0

    _, phase = unwrap_and_mask_phase(spec, threshold_fraction=fit_threshold)
    u_sel = u_rad_fs[mask]
    p_sel = phase[mask]
    w_sel = weights[mask] / peak

    deg = 3 if u_sel.size >= 6 else 2
    coeffs = np.polyfit(u_sel, p_sel, deg=deg, w=w_sel)
    if deg == 3:
        c3, c2 = float(coeffs[0]), float(coeffs[1])
    else:
        c3, c2 = 0.0, float(coeffs[0])
    return 2.0 * c2, 6.0 * c3


def optimal_trace_scale_and_g_error(
    measured_trace: np.ndarray,
    simulated_trace: np.ndarray,
) -> tuple[float, float]:
    """Compute scale-invariant least-squares factor mu and FROG G-error.

    Normalizes ``simulated_trace`` by its peak internally before taking inner
    products so SI femtosecond traces (``~ 10^-27 s^2``, squared ``~ 10^-54``)
    never underflow or hit arbitrary absolute thresholds.
    """
    i_meas = np.asarray(measured_trace, dtype=np.float64)
    i_sim = np.asarray(simulated_trace, dtype=np.float64)
    sim_peak = float(np.max(np.abs(i_sim))) if i_sim.size > 0 else 0.0
    if not np.isfinite(sim_peak) or sim_peak <= 0.0:
        return 0.0, float(np.sqrt(np.mean(i_meas * i_meas)))
    i_sim_unit = i_sim / sim_peak
    denom_unit = float(np.sum(i_sim_unit * i_sim_unit))
    if denom_unit <= 0.0:
        return 0.0, float(np.sqrt(np.mean(i_meas * i_meas)))
    mu_unit = float(np.sum(i_meas * i_sim_unit)) / denom_unit
    mu = mu_unit / sim_peak
    diff = i_meas - mu_unit * i_sim_unit
    g_err = float(np.sqrt(np.mean(diff * diff)))
    return mu, g_err


def compute_pulse_metrics(
    time_fs: np.ndarray,
    detuning_rad_s: np.ndarray,
    fundamental_wavelength_nm: np.ndarray,
    e_time: np.ndarray,
    measured_trace: np.ndarray,
    simulated_trace: np.ndarray,
) -> PulseMetrics:
    """Compute canonical pulse diagnostic metrics for a retrieved electric field."""
    t_fs = np.asarray(time_fs, dtype=np.float64)
    dt_s = float(t_fs[1] - t_fs[0]) * 1.0e-15 if t_fs.size > 1 else 1.0e-15
    field_t = np.asarray(e_time, dtype=np.complex128)

    i_time = np.abs(field_t) ** 2
    tl_time = transform_limited_pulse(field_t, dt_s)
    i_tl = np.abs(tl_time) ** 2

    e_freq = time_to_freq(field_t, dt_s)
    i_freq = np.abs(e_freq) ** 2
    freq_thz = np.asarray(detuning_rad_s, dtype=np.float64) / (TWO_PI * 1.0e12)

    fwhm_t = compute_fwhm(t_fs, i_time)
    fwhm_tl = compute_fwhm(t_fs, i_tl)
    fwhm_thz = compute_fwhm(freq_thz, i_freq)

    wl_nm = np.asarray(fundamental_wavelength_nm, dtype=np.float64)
    valid_wl = (wl_nm > 100.0) & (wl_nm < 10000.0)
    if int(np.count_nonzero(valid_wl)) >= 4:
        # Weight spectral intensity back to per-nm density for true wavelength FWHM
        wl_sub = wl_nm[valid_wl]
        i_wl = i_freq[valid_wl] / np.maximum(wl_sub**2, 1.0)
        fwhm_nm = compute_fwhm(wl_sub, i_wl)
    else:
        fwhm_nm = 0.0

    tbp = fwhm_t * fwhm_thz * 1.0e-3  # fs * THz * 1e-3 = s * Hz (dimensionless)
    gdd_fs2, tod_fs3 = fit_spectral_dispersion(detuning_rad_s, e_freq)
    mu, g_err = optimal_trace_scale_and_g_error(measured_trace, simulated_trace)

    return PulseMetrics(
        temporal_fwhm_fs=fwhm_t,
        transform_limited_fwhm_fs=fwhm_tl,
        spectral_fwhm_nm=fwhm_nm,
        spectral_fwhm_thz=fwhm_thz,
        tbp=tbp,
        gdd_fs2=gdd_fs2,
        tod_fs3=tod_fs3,
        frog_error_g=g_err,
        scale_factor_mu=mu,
    )
