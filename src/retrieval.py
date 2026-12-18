"""Vectorized SHG-FROG phase retrieval: warm-start PCGPA and multi-start COPRA.

Implements:
1. ``PCGPA`` (Principal Component Generalized Projections, Kane 1999) with
   complex-symmetric Takagi rank-1 extraction ``O = E E^T`` for real-time
   ~15-40 ms live oscilloscope updates.
2. ``COPRA`` (Common Pulse Retrieval Algorithm, Geib et al., Optica 6, 495,
   2019): shuffled local delay projections (Stage 1) followed by global
   analytical-gradient L-BFGS-B refinement (Stage 2) for high-accuracy
   experimental pulse reconstruction.
3. Canonical SHG-FROG ambiguity removal (time centering, zero peak phase, and
   deterministic or continuity-preserving ``E(t) <-> E*(-t)`` parity).
"""

from __future__ import annotations

import threading
from collections.abc import Callable

import numpy as np
from scipy.optimize import minimize

from src.frog_forward import (
    compute_shg_frog_field,
    compute_shg_frog_trace,
    shg_trace_loss_and_gradient,
    signal_to_outer,
)
from src.models import PreprocessedTrace, RetrievalAlgorithm, RetrievalResult
from src.physics import (
    compute_fwhm,
    compute_pulse_metrics,
    fit_spectral_dispersion,
    freq_to_time,
    optimal_trace_scale_and_g_error,
    time_to_freq,
    transform_limited_pulse,
    unwrap_and_mask_phase,
)

IterationCallback = Callable[[int, float], None]


def _target_field_l2_norm(measured_trace: np.ndarray, dt_s: float) -> float:
    """Exact L2 norm ||E||_2 yielding optimal trace scale factor mu ~ 1."""
    n = measured_trace.shape[0]
    trace_sum = max(float(np.sum(measured_trace)), 0.0)
    norm_sq = np.sqrt(trace_sum / max(float(n) * dt_s * dt_s, 1.0e-60))
    return float(np.sqrt(max(norm_sq, 1.0e-30)))


def build_initial_guess(
    preprocessed: PreprocessedTrace,
    seed: int = 0,
    chirp_hint: float = 0.0,
) -> np.ndarray:
    """Construct a physically scaled initial complex pulse guess from marginals."""
    dt_s = float(preprocessed.dt_fs) * 1.0e-15
    t_fs = preprocessed.time_fs
    ac_fwhm_fs = compute_fwhm(preprocessed.delay_fs, preprocessed.delay_marginal)
    est_fwhm_fs = max(ac_fwhm_fs / np.sqrt(2.0), 2.5 * float(preprocessed.dt_fs))
    tau_p_fs = est_fwhm_fs / (2.0 * np.sqrt(np.log(2.0)))

    rng = np.random.default_rng(seed)
    env = np.exp(-0.5 * ((t_fs / max(tau_p_fs, 1.0e-3)) ** 2))
    quad_phase = -0.5 * float(chirp_hint) * ((t_fs / max(tau_p_fs, 1.0e-3)) ** 2)
    rand_phase = rng.normal(0.0, 0.35 if seed > 0 else 0.12, size=t_fs.shape[0])
    # Smooth random phase so initial spectrum sits inside the grid window
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    smooth_rand = np.convolve(rand_phase, kernel, mode="same")

    guess = (env * np.exp(1j * (quad_phase + smooth_rand))).astype(np.complex128)
    cur_norm = float(np.linalg.norm(guess))
    target_norm = _target_field_l2_norm(preprocessed.trace_intensity, dt_s)
    if cur_norm > 1.0e-30:
        guess = guess * (target_norm / cur_norm)
    return guess


def canonicalize_shg_pulse(
    e_time: np.ndarray,
    time_fs: np.ndarray,
    detuning_rad_s: np.ndarray,
    reference_e_time: np.ndarray | None = None,
    prefer_positive_gdd: bool = True,
) -> tuple[np.ndarray, bool]:
    """Remove trivial SHG-FROG ambiguities (time shift, global phase, parity).

    Returns ``(canonical_e_time, was_time_reversed)``.
    """
    field = np.asarray(e_time, dtype=np.complex128).copy()
    n = field.shape[0]
    if n == 0:
        return field, False
    dt_s = float(time_fs[1] - time_fs[0]) * 1.0e-15 if n > 1 else 1.0e-15

    # 1. Integer roll peak near center index N // 2 first to avoid wrap split
    intens = np.abs(field) ** 2
    peak = float(np.max(intens))
    if peak <= 1.0e-30:
        return field, False
    center_idx = n // 2
    peak_idx = int(np.argmax(intens))
    field = np.roll(field, center_idx - peak_idx)

    # 2. Sub-sample continuous Fourier shift of core intensity centroid to t = 0
    intens = np.abs(field) ** 2
    core = intens >= 0.05 * float(np.max(intens))
    if int(np.count_nonzero(core)) >= 2:
        t_mean_fs = float(np.sum(time_fs[core] * intens[core]) / np.sum(intens[core]))
        if abs(t_mean_fs) > 1.0e-6:
            e_freq = time_to_freq(field, dt_s)
            shift_phase = np.exp(1j * detuning_rad_s * (t_mean_fs * 1.0e-15))
            field = freq_to_time(e_freq * shift_phase, dt_s)

    # 3. Resolve SHG time-reversal parity E(t) <-> E*(-t)
    # On centered grid t_n = (n - N/2)*dt, -t_n maps to index (N - n) mod N
    rev_idx = (-np.arange(n, dtype=np.intp)) % n
    # Wait: t_n = (n - N/2)*dt => -t_n = (N/2 - n)*dt = ((N - n) - N/2)*dt!
    rev_idx = (n - np.arange(n, dtype=np.intp)) % n
    field_rev = field[rev_idx].conj()

    flipped = False
    if reference_e_time is not None and reference_e_time.shape == field.shape:
        ref = np.asarray(reference_e_time, dtype=np.complex128)
        ov_keep = abs(complex(np.vdot(ref, field)))
        ov_flip = abs(complex(np.vdot(ref, field_rev)))
        if ov_flip > ov_keep * 1.001:
            field = field_rev
            flipped = True
    elif prefer_positive_gdd:
        e_freq = time_to_freq(field, dt_s)
        gdd_fs2, tod_fs3 = fit_spectral_dispersion(detuning_rad_s, e_freq)
        if abs(gdd_fs2) > 5.0:
            if gdd_fs2 < 0.0:
                field = field_rev
                flipped = True
        elif tod_fs3 < -10.0:
            field = field_rev
            flipped = True

    # 4. Anchor constant phase phi(t = 0) = 0
    c_val = field[center_idx]
    c_abs = abs(c_val)
    if c_abs > 1.0e-30:
        field = field * (c_val.conj() / c_abs)
    return np.asarray(field, dtype=np.complex128), flipped


def _takagi_rank1_extract(
    o_sym: np.ndarray,
    prev_e: np.ndarray,
    use_svd: bool = False,
) -> np.ndarray:
    """Extract principal complex-symmetric factor E from O_sym ~ E E^T."""
    if use_svd:
        u_mat, _, _ = np.linalg.svd(o_sym, full_matrices=False)
        u1 = u_mat[:, 0]
    else:
        u1 = prev_e.copy()
        norm_u = float(np.linalg.norm(u1))
        if norm_u <= 1.0e-30:
            u_mat, _, _ = np.linalg.svd(o_sym, full_matrices=False)
            u1 = u_mat[:, 0]
        else:
            u1 = u1 / norm_u
            for _ in range(3):
                u_next = o_sym @ u1.conj()
                n_next = float(np.linalg.norm(u_next))
                if n_next <= 1.0e-30:
                    break
                u1 = u_next / n_next

    # Exact Takagi complex scalar: alpha^2 = u1^H O_sym u1*
    alpha_sq = complex(np.vdot(u1, o_sym @ u1.conj()))
    alpha = np.sqrt(alpha_sq + 0.0j)
    candidate = alpha * u1
    # Keep sign continuous with prev_e (E and -E yield identical E E^T)
    if np.real(np.vdot(prev_e, candidate)) < 0.0:
        candidate = -candidate
    return np.asarray(candidate, dtype=np.complex128)


def _run_pcgpa_core(
    i_meas: np.ndarray,
    dt_s: float,
    e_init: np.ndarray,
    max_iter: int,
    tol_g: float,
    cancel_event: threading.Event | None,
    on_iter: IterationCallback | None,
) -> tuple[np.ndarray, list[float], bool]:
    """Run vectorized PCGPA iterations returning ``(best_e, g_history, converged)``."""
    a_meas = np.sqrt(np.maximum(i_meas, 0.0))
    e_cur = np.asarray(e_init, dtype=np.complex128).copy()
    best_e = e_cur.copy()
    best_g = float("inf")
    history: list[float] = []
    converged = False

    for it in range(max_iter):
        if cancel_event is not None and cancel_event.is_set():
            break

        s_freq = compute_shg_frog_field(e_cur, dt_s)
        i_sim = np.abs(s_freq) ** 2
        _, g_err = optimal_trace_scale_and_g_error(i_meas, i_sim)
        history.append(g_err)
        if g_err < best_g:
            best_g = g_err
            best_e = e_cur.copy()
        if on_iter is not None:
            on_iter(it + 1, best_g)
        if best_g <= tol_g:
            converged = True
            break

        mag = np.abs(s_freq)
        safe_mag = np.maximum(mag, 1.0e-30)
        unit_phase = np.where(mag > 1.0e-30, s_freq / safe_mag, 1.0 + 0.0j)
        s_freq_proj = a_meas * unit_phase

        s_time_proj = freq_to_time(s_freq_proj, dt_s, axis=0)
        o_proj = signal_to_outer(s_time_proj)
        o_sym = 0.5 * (o_proj + o_proj.T)

        use_svd = (it == 0) or (it % 10 == 9)
        e_cur = _takagi_rank1_extract(o_sym, e_cur, use_svd=use_svd)

    # Final evaluation after last update
    s_freq = compute_shg_frog_field(e_cur, dt_s)
    _, g_err = optimal_trace_scale_and_g_error(i_meas, np.abs(s_freq) ** 2)
    if g_err < best_g:
        best_g = g_err
        best_e = e_cur.copy()
        if history:
            history[-1] = best_g
        else:
            history.append(best_g)
    if best_g <= tol_g:
        converged = True
    return best_e, history, converged


def _run_copra_core(
    i_meas: np.ndarray,
    dt_s: float,
    e_init: np.ndarray,
    max_iter: int,
    tol_g: float,
    seed: int,
    cancel_event: threading.Event | None,
    on_iter: IterationCallback | None,
) -> tuple[np.ndarray, list[float], bool]:
    """Run two-stage COPRA (shuffled local projections + analytical L-BFGS-B)."""
    n = i_meas.shape[0]
    e_cur = np.asarray(e_init, dtype=np.complex128).copy()
    best_e = e_cur.copy()
    best_g = float("inf")
    history: list[float] = []
    converged = False
    rng = np.random.default_rng(seed)

    n_local = max(8, int(0.45 * max_iter))
    n_global = max(5, max_iter - n_local)

    # Estimate initial scale factor mu and step denominator bound
    i_sim0 = compute_shg_frog_trace(e_cur, dt_s)
    mu, g0 = optimal_trace_scale_and_g_error(i_meas, i_sim0)
    mu = max(mu, 1.0e-30)
    best_g = g0
    gamma_denom_est = 0.0

    # Stage 1: Shuffled local delay-by-delay COPRA sweeps (Geib et al. 2019)
    for it in range(n_local):
        if cancel_event is not None and cancel_event.is_set():
            return best_e, history, converged

        perm = rng.permutation(n)
        inv_sqrt_mu = 1.0 / np.sqrt(max(mu, 1.0e-30))
        for m_idx in perm:
            m = int(m_idx)
            shift = m - (n // 2)
            e_shifted = np.roll(e_cur, shift)
            s_t = e_cur * e_shifted
            s_w = time_to_freq(s_t, dt_s)

            mag = np.abs(s_w)
            safe_mag = np.maximum(mag, 1.0e-30)
            unit_p = np.where(mag > 1.0e-30, s_w / safe_mag, 1.0 + 0.0j)
            target_amp = np.sqrt(np.maximum(i_meas[:, m], 0.0)) * inv_sqrt_mu
            s_w_proj = target_amp * unit_p
            s_t_proj = freq_to_time(s_w_proj, dt_s)

            delta_s = s_t_proj - s_t
            dist_sq = float(np.sum(np.abs(delta_s) ** 2))
            if dist_sq <= 1.0e-30:
                continue

            # Local Wirtinger grad wrt E*:
            # -(delta_s * E_shift* + roll(delta_s * E*, -shift))
            grad_local = -(
                delta_s * e_shifted.conj()
                + np.roll(delta_s * e_cur.conj(), -shift)
            )
            grad_norm_sq = float(np.sum(np.abs(grad_local) ** 2))
            gamma_denom_est = max(grad_norm_sq, 0.9 * gamma_denom_est)
            if gamma_denom_est > 1.0e-30:
                step = dist_sq / gamma_denom_est
                e_cur = e_cur - step * grad_local

        i_sim = compute_shg_frog_trace(e_cur, dt_s)
        mu, g_err = optimal_trace_scale_and_g_error(i_meas, i_sim)
        mu = max(mu, 1.0e-30)
        history.append(g_err)
        if g_err < best_g:
            best_g = g_err
            best_e = e_cur.copy()
        if on_iter is not None:
            on_iter(it + 1, best_g)
        if best_g <= tol_g:
            return best_e, history, True

    # Stage 2: Global analytical-gradient L-BFGS-B polish
    e_start = best_e.copy()
    scale_norm = max(float(np.linalg.norm(e_start)), 1.0e-30)
    x0 = np.concatenate([(e_start.real / scale_norm), (e_start.imag / scale_norm)])

    class _CancelledError(Exception):
        pass

    def _obj_and_grad(x_vec: np.ndarray) -> tuple[float, np.ndarray]:
        if cancel_event is not None and cancel_event.is_set():
            raise _CancelledError
        e_vec = (x_vec[:n] + 1j * x_vec[n:]) * scale_norm
        loss, grad_c, _ = shg_trace_loss_and_gradient(e_vec, dt_s, i_meas)
        # Chain rule wrt scaled real vector x_vec
        grad_x = np.concatenate(
            [grad_c.real * scale_norm, grad_c.imag * scale_norm]
        )
        return loss, np.asarray(grad_x, dtype=np.float64)

    def _callback(x_vec: np.ndarray) -> None:
        nonlocal best_g, best_e, converged
        e_vec = (x_vec[:n] + 1j * x_vec[n:]) * scale_norm
        i_sim = compute_shg_frog_trace(e_vec, dt_s)
        _, g_val = optimal_trace_scale_and_g_error(i_meas, i_sim)
        history.append(g_val)
        if g_val < best_g:
            best_g = g_val
            best_e = e_vec.copy()
        if on_iter is not None:
            on_iter(len(history), best_g)
        if best_g <= tol_g:
            converged = True
            raise _CancelledError

    try:
        res = minimize(
            _obj_and_grad,
            x0,
            method="L-BFGS-B",
            jac=True,
            callback=_callback,
            options={"maxiter": n_global, "ftol": 1.0e-14, "gtol": 1.0e-12},
        )
        e_fin = (res.x[:n] + 1j * res.x[n:]) * scale_norm
        i_sim_fin = compute_shg_frog_trace(e_fin, dt_s)
        _, g_fin = optimal_trace_scale_and_g_error(i_meas, i_sim_fin)
        if g_fin < best_g:
            best_g = g_fin
            best_e = e_fin.copy()
            if not history or history[-1] != best_g:
                history.append(best_g)
    except _CancelledError:
        pass

    if best_g <= tol_g:
        converged = True
    return best_e, history, converged


def pack_retrieval_result(
    preprocessed: PreprocessedTrace,
    e_time_raw: np.ndarray,
    algorithm: RetrievalAlgorithm,
    error_history: list[float] | np.ndarray,
    converged: bool,
    phase_mask_threshold: float = 0.01,
    reference_e_time: np.ndarray | None = None,
    prefer_positive_gdd: bool = True,
) -> RetrievalResult:
    """Canonicalize pulse and package all time/spectral fields, traces, and KPIs."""
    dt_s = float(preprocessed.dt_fs) * 1.0e-15
    e_can, was_flipped = canonicalize_shg_pulse(
        e_time_raw,
        preprocessed.time_fs,
        preprocessed.detuning_rad_s,
        reference_e_time=reference_e_time,
        prefer_positive_gdd=prefer_positive_gdd,
    )

    sim_trace_raw = compute_shg_frog_trace(e_can, dt_s, normalize=False)
    metrics = compute_pulse_metrics(
        time_fs=preprocessed.time_fs,
        detuning_rad_s=preprocessed.detuning_rad_s,
        fundamental_wavelength_nm=preprocessed.fundamental_wavelength_nm,
        e_time=e_can,
        measured_trace=preprocessed.trace_intensity,
        simulated_trace=sim_trace_raw,
    )
    scaled_ret_trace = metrics.scale_factor_mu * sim_trace_raw

    # Normalize pulse peak temporal intensity to 1.0 for clean plotting while
    # preserving complex128 phase in e_time
    i_time = np.abs(e_can) ** 2
    peak_t = float(np.max(i_time)) if i_time.size > 0 else 0.0
    if peak_t > 0.0:
        e_norm = e_can / np.sqrt(peak_t)
        i_time_norm = i_time / peak_t
    else:
        e_norm = e_can
        i_time_norm = i_time

    tl_field = transform_limited_pulse(e_norm, dt_s)
    i_tl = np.abs(tl_field) ** 2
    peak_tl = float(np.max(i_tl)) if i_tl.size > 0 else 0.0
    i_tl_norm = i_tl / peak_tl if peak_tl > 0.0 else i_tl

    t_phase_masked, t_phase_raw = unwrap_and_mask_phase(
        e_norm, threshold_fraction=phase_mask_threshold
    )

    e_freq = time_to_freq(e_norm, dt_s)
    i_spec = np.abs(e_freq) ** 2
    peak_s = float(np.max(i_spec)) if i_spec.size > 0 else 0.0
    i_spec_norm = i_spec / peak_s if peak_s > 0.0 else i_spec
    s_phase_masked, s_phase_raw = unwrap_and_mask_phase(
        e_freq, threshold_fraction=phase_mask_threshold
    )

    hist_arr = np.asarray(error_history, dtype=np.float64)
    return RetrievalResult(
        algorithm=algorithm,
        iterations_run=int(hist_arr.size),
        converged=converged,
        time_fs=preprocessed.time_fs.copy(),
        e_time=np.asarray(e_norm, dtype=np.complex128),
        temporal_intensity=np.asarray(i_time_norm, dtype=np.float64),
        temporal_phase_rad=t_phase_masked,
        temporal_phase_unmasked_rad=t_phase_raw,
        transform_limited_intensity=np.asarray(i_tl_norm, dtype=np.float64),
        detuning_rad_s=preprocessed.detuning_rad_s.copy(),
        fundamental_wavelength_nm=preprocessed.fundamental_wavelength_nm.copy(),
        e_freq=np.asarray(e_freq, dtype=np.complex128),
        spectral_intensity=np.asarray(i_spec_norm, dtype=np.float64),
        spectral_phase_rad=s_phase_masked,
        spectral_phase_unmasked_rad=s_phase_raw,
        measured_trace=preprocessed.trace_intensity.copy(),
        retrieved_trace=np.asarray(scaled_ret_trace, dtype=np.float64),
        shg_wavelength_nm=preprocessed.shg_wavelength_nm.copy(),
        delay_fs=preprocessed.delay_fs.copy(),
        error_history=hist_arr,
        metrics=metrics,
        time_reversed=was_flipped,
    )


def retrieve_shg_pulse(
    preprocessed: PreprocessedTrace,
    algorithm: RetrievalAlgorithm = RetrievalAlgorithm.PCGPA,
    max_iter: int = 60,
    tol_g: float = 1.0e-5,
    initial_guess: np.ndarray | None = None,
    multistart: int = 1,
    seed: int = 0,
    phase_mask_threshold: float = 0.01,
    warm_start_reference: np.ndarray | None = None,
    cancel_event: threading.Event | None = None,
    on_iteration: IterationCallback | None = None,
) -> RetrievalResult:
    """Unified entry point for live warm-start PCGPA and multi-start COPRA."""
    dt_s = float(preprocessed.dt_fs) * 1.0e-15
    i_meas = preprocessed.trace_intensity
    n_starts = max(1, int(multistart))
    chirp_hints = (0.0, 1.2, -1.2, 2.5, -2.5)

    best_e: np.ndarray | None = None
    best_hist: list[float] = []
    best_conv = False
    best_g = float("inf")

    for s_idx in range(n_starts):
        if cancel_event is not None and cancel_event.is_set():
            break

        if s_idx == 0 and initial_guess is not None and (
            initial_guess.shape == (preprocessed.grid_n,)
        ):
            e0 = np.asarray(initial_guess, dtype=np.complex128).copy()
            n0 = float(np.linalg.norm(e0))
            t_norm = _target_field_l2_norm(i_meas, dt_s)
            if n0 > 1.0e-30:
                e0 = e0 * (t_norm / n0)
            else:
                e0 = build_initial_guess(preprocessed, seed=seed)
        else:
            c_hint = chirp_hints[s_idx % len(chirp_hints)]
            e0 = build_initial_guess(
                preprocessed, seed=seed + 17 * s_idx, chirp_hint=c_hint
            )
            if algorithm == RetrievalAlgorithm.COPRA:
                # 12-iteration fast PCGPA pre-warm puts COPRA right near basin
                e0, _, _ = _run_pcgpa_core(
                    i_meas, dt_s, e0, max_iter=12, tol_g=tol_g,
                    cancel_event=cancel_event, on_iter=None,
                )

        if algorithm == RetrievalAlgorithm.PCGPA:
            e_run, hist, conv = _run_pcgpa_core(
                i_meas,
                dt_s,
                e0,
                max_iter=max_iter,
                tol_g=tol_g,
                cancel_event=cancel_event,
                on_iter=on_iteration if s_idx == 0 else None,
            )
        else:
            e_run, hist, conv = _run_copra_core(
                i_meas,
                dt_s,
                e0,
                max_iter=max_iter,
                tol_g=tol_g,
                seed=seed + 31 * s_idx,
                cancel_event=cancel_event,
                on_iter=on_iteration if s_idx == 0 else None,
            )

        g_final = hist[-1] if hist else float("inf")
        if best_e is None or g_final < best_g:
            best_g = g_final
            best_e = e_run
            best_hist = hist
            best_conv = conv
        if best_conv:
            break

    if best_e is None:
        best_e = build_initial_guess(preprocessed, seed=seed)

    return pack_retrieval_result(
        preprocessed=preprocessed,
        e_time_raw=best_e,
        algorithm=algorithm,
        error_history=best_hist,
        converged=best_conv,
        phase_mask_threshold=phase_mask_threshold,
        reference_e_time=warm_start_reference,
    )


def flip_time_direction(
    result: RetrievalResult,
    preprocessed: PreprocessedTrace,
    phase_mask_threshold: float = 0.01,
) -> RetrievalResult:
    """Toggle SHG-FROG's inherent time-reversal parity E(t) <-> E*(-t)."""
    n = result.e_time.shape[0]
    rev_idx = (n - np.arange(n, dtype=np.intp)) % n
    e_flipped = result.e_time[rev_idx].conj()
    packed = pack_retrieval_result(
        preprocessed=preprocessed,
        e_time_raw=e_flipped,
        algorithm=result.algorithm,
        error_history=result.error_history,
        converged=result.converged,
        phase_mask_threshold=phase_mask_threshold,
        reference_e_time=e_flipped,
        prefer_positive_gdd=False,
    )
    packed.time_reversed = not result.time_reversed
    return packed
