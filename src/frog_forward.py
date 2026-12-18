"""Exact SHG-FROG forward operators, closed-form Gaussian anchors, and gradients.

Discrete Grid Convention
------------------------
On an even-N centered grid ``t_n = (n - N/2) * dt`` and ``tau_m = (m - N/2) * dt``:
  ``t_n - tau_m = ((n - m + N/2) - N/2) * dt``,
so the signal matrix ``S[n, m] = E(t_n) * E(t_n - tau_m)`` maps from the
complex-symmetric outer product ``O[n, j] = E_n * E_j`` via the exact
involution ``j(n, m) = (n - m + N/2) mod N`` (``outer_to_signal`` ==
``signal_to_outer``).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from src.physics import (
    freq_to_time,
    optimal_trace_scale_and_g_error,
    time_to_freq,
)


@lru_cache(maxsize=16)
def shg_shift_indices(grid_n: int) -> tuple[np.ndarray, np.ndarray]:
    """Cached self-inverse index matrices ``(row_idx, col_shift_idx)``."""
    if grid_n < 2 or grid_n % 2 != 0:
        raise ValueError("grid_n must be a positive even integer")
    row_idx = np.arange(grid_n, dtype=np.intp)[:, None]
    col_idx = np.arange(grid_n, dtype=np.intp)[None, :]
    shift_idx = (row_idx - col_idx + (grid_n // 2)) % grid_n
    return row_idx, shift_idx


def outer_to_signal(outer_mat: np.ndarray) -> np.ndarray:
    """Permute outer product ``O[n, j] = E_n E_j`` to ``S[n, m]``."""
    mat = np.asarray(outer_mat, dtype=np.complex128)
    n = mat.shape[0]
    row_idx, shift_idx = shg_shift_indices(n)
    return mat[row_idx, shift_idx]


def signal_to_outer(sig_mat: np.ndarray) -> np.ndarray:
    """Inverse permutation from ``S[n, m]`` back to outer-product ``O[n, j]``."""
    mat = np.asarray(sig_mat, dtype=np.complex128)
    n = mat.shape[0]
    row_idx, shift_idx = shg_shift_indices(n)
    return mat[row_idx, shift_idx]


def compute_shg_frog_field(e_time: np.ndarray, dt_s: float) -> np.ndarray:
    """Compute complex SHG-FROG spectrogram amplitude ``S_freq[k, m]``."""
    field = np.asarray(e_time, dtype=np.complex128)
    if field.ndim != 1:
        raise ValueError("e_time must be a 1D complex array")
    outer_mat = field[:, None] * field[None, :]
    sig_time = outer_to_signal(outer_mat)
    return time_to_freq(sig_time, dt_s, axis=0)


def compute_shg_frog_trace(
    e_time: np.ndarray,
    dt_s: float,
    normalize: bool = False,
) -> np.ndarray:
    """Compute 2D SHG-FROG spectrogram intensity ``I[k_freq, m_delay]``."""
    s_freq = compute_shg_frog_field(e_time, dt_s)
    trace = np.abs(s_freq) ** 2
    if normalize:
        peak = float(np.max(trace)) if trace.size > 0 else 0.0
        if peak > 0.0:
            trace = trace / peak
    return np.asarray(trace, dtype=np.float64)


def analytical_chirped_gaussian_pulse(
    time_s: np.ndarray,
    tau_p_s: float,
    chirp_c: float = 0.0,
) -> np.ndarray:
    """Closed-form linearly chirped Gaussian pulse envelope.

    ``E(t) = exp(-0.5 * (1 + i*C) * (t / tau_p)^2)``, with intensity FWHM
    ``Delta_t_FWHM = 2 * sqrt(ln 2) * tau_p``.
    """
    if tau_p_s <= 0.0:
        raise ValueError("tau_p_s must be positive")
    t = np.asarray(time_s, dtype=np.float64)
    u2 = (t / float(tau_p_s)) ** 2
    exponent = -0.5 * (1.0 + 1j * float(chirp_c)) * u2
    return np.asarray(np.exp(exponent), dtype=np.complex128)


def analytical_chirped_gaussian_shg_trace(
    detuning_rad_s: np.ndarray,
    delay_s: np.ndarray,
    tau_p_s: float,
    chirp_c: float = 0.0,
    normalize: bool = False,
) -> np.ndarray:
    """Exact closed-form SHG-FROG trace of ``analytical_chirped_gaussian_pulse``.

    ``I_exact(Omega, tau) = (pi * tau_p^2 / sqrt(1 + C^2))``
                          ``* exp(-tau_p^2 * Omega^2 / (2 * (1 + C^2)))``
                          ``* exp(-tau^2 / (2 * tau_p^2))``.
    """
    if tau_p_s <= 0.0:
        raise ValueError("tau_p_s must be positive")
    omega = np.asarray(detuning_rad_s, dtype=np.float64)
    tau = np.asarray(delay_s, dtype=np.float64)
    tp = float(tau_p_s)
    c_val = float(chirp_c)
    one_plus_c2 = 1.0 + c_val * c_val

    prefactor = (np.pi * tp * tp) / np.sqrt(one_plus_c2)
    spec_env = np.exp(-0.5 * (tp * tp / one_plus_c2) * (omega**2))
    delay_env = np.exp(-0.5 * ((tau / tp) ** 2))
    trace = prefactor * (spec_env[:, None] * delay_env[None, :])
    if normalize:
        peak = float(np.max(trace)) if trace.size > 0 else 0.0
        if peak > 0.0:
            trace = trace / peak
    return np.asarray(trace, dtype=np.float64)


def shg_trace_loss_and_gradient(
    e_time: np.ndarray,
    dt_s: float,
    measured_trace: np.ndarray,
    fixed_mu: float | None = None,
) -> tuple[float, np.ndarray, float]:
    """Exact least-squares FROG loss and complex Euclidean gradient.

    Evaluates ``L(E) = 0.5 * sum_{k,m} (I_meas[k, m] - mu * |S_freq[k, m]|^2)^2``
    and returns ``(loss, dL_dRe + 1j * dL_dIm, mu)``. When ``fixed_mu`` is
    ``None``, ``mu`` is evaluated at the optimal projection scale (note that at
    optimal ``mu*(E)``, ``dL/dmu == 0`` by the envelope theorem, so the total
    derivative wrt ``E`` matches the fixed-``mu`` partial derivative identically).
    """
    field = np.asarray(e_time, dtype=np.complex128)
    i_meas = np.asarray(measured_trace, dtype=np.float64)
    n = field.shape[0]

    s_freq = compute_shg_frog_field(field, dt_s)
    i_sim = np.abs(s_freq) ** 2

    if fixed_mu is None:
        mu, _ = optimal_trace_scale_and_g_error(i_meas, i_sim)
    else:
        mu = float(fixed_mu)

    residual = i_meas - mu * i_sim
    loss = 0.5 * float(np.sum(residual * residual))

    # Wirtinger adjoint through centered scaled FFT: F^H = N * dt^2 * freq_to_time
    w_freq = (-mu * residual) * s_freq
    g_time = (float(n) * float(dt_s) * float(dt_s)) * freq_to_time(
        w_freq, dt_s, axis=0
    )
    o_grad = signal_to_outer(g_time)
    grad_complex = 2.0 * ((o_grad + o_grad.T) @ field.conj())
    return loss, np.asarray(grad_complex, dtype=np.complex128), mu
