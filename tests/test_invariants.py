"""Mandatory physical invariants and closed-form analytical anchors.

Executed under ``pytest tests/test_invariants.py -W error::RuntimeWarning``.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.frog_forward import (
    analytical_chirped_gaussian_pulse,
    analytical_chirped_gaussian_shg_trace,
    compute_shg_frog_trace,
    outer_to_signal,
    shg_trace_loss_and_gradient,
    signal_to_outer,
)
from src.physics import (
    C_LIGHT_M_S,
    TWO_PI,
    apply_spectral_dispersion,
    compute_pulse_metrics,
    delay_fs_to_stage_um,
    fit_spectral_dispersion,
    freq_to_time,
    jacobian_nm_to_omega,
    make_conjugate_grid,
    stage_um_to_delay_fs,
    time_to_freq,
    unwrap_and_mask_phase,
)


@pytest.mark.parametrize("chirp_c", [0.0, 1.5, -2.0])
def test_closed_form_chirped_gaussian_shg_frog_anchor(chirp_c: float) -> None:
    """Forward SHG-FROG operator matches exact analytical 2D Gaussian integral."""
    grid = make_conjugate_grid(
        grid_n=256, dt_fs=2.0, fundamental_wavelength_nm=1064.0
    )
    dt_s = float(grid["dt_s"])
    time_s = np.asarray(grid["time_s"], dtype=np.float64)
    detuning = np.asarray(grid["detuning_rad_s"], dtype=np.float64)

    # 50 fs FWHM pulse -> tau_p = 50 fs / (2 * sqrt(ln 2))
    fwhm_s = 50.0e-15
    tau_p_s = fwhm_s / (2.0 * np.sqrt(np.log(2.0)))

    e_time = analytical_chirped_gaussian_pulse(time_s, tau_p_s, chirp_c=chirp_c)
    assert e_time.dtype == np.complex128

    num_trace = compute_shg_frog_trace(e_time, dt_s, normalize=False)
    ana_trace = analytical_chirped_gaussian_shg_trace(
        detuning, time_s, tau_p_s, chirp_c=chirp_c, normalize=False
    )

    # Both absolute integral scale and 2D profile match to < 1e-6
    assert np.allclose(num_trace, ana_trace, rtol=1.0e-6, atol=1.0e-34)

    num_norm = compute_shg_frog_trace(e_time, dt_s, normalize=True)
    ana_norm = analytical_chirped_gaussian_shg_trace(
        detuning, time_s, tau_p_s, chirp_c=chirp_c, normalize=True
    )
    assert np.allclose(num_norm, ana_norm, rtol=1.0e-6, atol=1.0e-8)
    assert float(np.min(num_norm)) >= 0.0
    assert np.isclose(float(np.max(num_norm)), 1.0, rtol=1.0e-12)

    # Exact delay parity I(Omega, -tau_m) == I(Omega, +tau_m) for m = 1..N-1
    assert np.allclose(
        num_norm[:, 1:], num_norm[:, :0:-1], rtol=1.0e-12, atol=1.0e-14
    )

    # Analytical TBP = (2 * ln 2 / pi) * sqrt(1 + C^2) and GDD = C * tau_p^2 / (1 + C^2)
    metrics = compute_pulse_metrics(
        time_fs=np.asarray(grid["time_fs"]),
        detuning_rad_s=detuning,
        fundamental_wavelength_nm=np.asarray(grid["fundamental_wavelength_nm"]),
        e_time=e_time,
        measured_trace=ana_norm,
        simulated_trace=num_trace,
    )
    expected_tbp = (2.0 * np.log(2.0) / np.pi) * np.sqrt(1.0 + chirp_c**2)
    expected_gdd_fs2 = (
        (chirp_c * (tau_p_s**2)) / (1.0 + chirp_c**2)
    ) * 1.0e30
    assert np.isclose(metrics.temporal_fwhm_fs, 50.0, rtol=1.0e-3)
    assert np.isclose(metrics.tbp, expected_tbp, rtol=1.5e-3)
    assert np.isclose(metrics.gdd_fs2, expected_gdd_fs2, atol=0.5, rtol=1.0e-3)


def test_parseval_conservation_and_unitary_dispersion_inversion() -> None:
    """Centered FFT pair obeys continuous Parseval energy and unitary dispersion."""
    grid = make_conjugate_grid(
        grid_n=128, dt_fs=3.5, fundamental_wavelength_nm=1064.0
    )
    dt_s = float(grid["dt_s"])
    time_s = np.asarray(grid["time_s"])
    detuning = np.asarray(grid["detuning_rad_s"])
    domega = float(detuning[1] - detuning[0])

    e0 = analytical_chirped_gaussian_pulse(time_s, 30.0e-15, chirp_c=0.8)
    ew = time_to_freq(e0, dt_s)
    e_roundtrip = freq_to_time(ew, dt_s)
    assert np.allclose(e_roundtrip, e0, rtol=1.0e-12, atol=1.0e-14)

    energy_time = float(np.sum(np.abs(e0) ** 2) * dt_s)
    energy_freq = float(np.sum(np.abs(ew) ** 2) * domega / TWO_PI)
    assert np.isclose(energy_time, energy_freq, rtol=1.0e-12)

    # Unitary dispersion propagation & exact compression back to e0
    e_disp = apply_spectral_dispersion(
        e0, dt_s=dt_s, gdd_fs2=1350.0, tod_fs3=-24000.0
    )
    energy_disp = float(np.sum(np.abs(e_disp) ** 2) * dt_s)
    assert np.isclose(energy_disp, energy_time, rtol=1.0e-12)

    gdd_fit, tod_fit = fit_spectral_dispersion(
        detuning, time_to_freq(e_disp, dt_s)
    )
    _, _ = gdd_fit, tod_fit
    e_recompressed = apply_spectral_dispersion(
        e_disp, dt_s=dt_s, gdd_fs2=-1350.0, tod_fs3=24000.0
    )
    assert np.allclose(e_recompressed, e0, rtol=1.0e-11, atol=1.0e-13)


def test_jacobian_energy_conservation_and_80um_stage_delay_scale() -> None:
    """Wavelength-to-omega Jacobian preserves total integrated spectral energy."""
    wl_nm = np.linspace(480.0, 585.0, 1200)
    # Asymmetric bimodal spectrum inside [480, 585] nm with zero boundaries
    spec_nm = np.exp(-0.5 * ((wl_nm - 530.0) / 6.5) ** 2) + 0.4 * np.exp(
        -0.5 * ((wl_nm - 542.0) / 4.5) ** 2
    )
    integral_nm = float(np.trapezoid(spec_nm, x=wl_nm))

    omega_asc, spec_omega = jacobian_nm_to_omega(wl_nm, spec_nm)
    assert np.all(np.diff(omega_asc) > 0.0)
    integral_omega = float(np.trapezoid(spec_omega, x=omega_asc))
    assert np.isclose(integral_nm, integral_omega, rtol=1.0e-5)

    # 2D spectrogram Jacobian conservation across multiple delay slices
    spec_2d = spec_nm[:, None] * np.array([[1.0, 0.5, 2.0]])
    om2, s2_om = jacobian_nm_to_omega(wl_nm, spec_2d)
    int_2d_nm = np.trapezoid(spec_2d, x=wl_nm, axis=0)
    int_2d_om = np.trapezoid(s2_om, x=om2, axis=0)
    assert np.allclose(int_2d_nm, int_2d_om, rtol=1.0e-5)

    # Exact PX 100 SG 80.0 um double-pass optical delay anchor
    expected_80um_fs = (2.0 * 80.0e-6 / C_LIGHT_M_S) * 1.0e15
    calc_fs = stage_um_to_delay_fs(80.0, zero_pos_um=0.0, multipass_factor=2)
    assert np.isclose(calc_fs, expected_80um_fs, rtol=1.0e-13)
    assert np.isclose(
        delay_fs_to_stage_um(calc_fs, zero_pos_um=40.0, multipass_factor=2),
        120.0,
        rtol=1.0e-13,
    )


def test_outer_signal_involution_and_wirtinger_gradient_finite_difference() -> None:
    """Analytical FROG loss gradient matches centered finite differences to 1e-6."""
    n = 32
    grid = make_conjugate_grid(
        grid_n=n, dt_fs=4.0, fundamental_wavelength_nm=1064.0
    )
    dt_s = float(grid["dt_s"])
    rng = np.random.default_rng(12345)

    mat = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    assert np.allclose(signal_to_outer(outer_to_signal(mat)), mat, rtol=1.0e-14)

    time_s = np.asarray(grid["time_s"])
    e_target = apply_spectral_dispersion(
        analytical_chirped_gaussian_pulse(time_s, 25.0e-15, chirp_c=1.1),
        dt_s=dt_s,
        tod_fs3=18000.0,
    )
    i_meas = compute_shg_frog_trace(e_target, dt_s, normalize=True)

    # Evaluate gradient at a distinct complex test vector
    e_probe = apply_spectral_dispersion(
        analytical_chirped_gaussian_pulse(time_s, 32.0e-15, chirp_c=-0.6),
        dt_s=dt_s,
        tod_fs3=-9000.0,
    ) + 0.05 * (rng.normal(size=n) + 1j * rng.normal(size=n))

    _, grad_analytic, _ = shg_trace_loss_and_gradient(e_probe, dt_s, i_meas)

    eps = 1.0e-6
    grad_fd = np.zeros(n, dtype=np.complex128)
    for idx in range(n):
        dp_re = np.zeros(n, dtype=np.complex128)
        dp_re[idx] = eps
        loss_p, _, _ = shg_trace_loss_and_gradient(e_probe + dp_re, dt_s, i_meas)
        loss_m, _, _ = shg_trace_loss_and_gradient(e_probe - dp_re, dt_s, i_meas)
        d_re = (loss_p - loss_m) / (2.0 * eps)

        dp_im = np.zeros(n, dtype=np.complex128)
        dp_im[idx] = 1j * eps
        loss_pi, _, _ = shg_trace_loss_and_gradient(e_probe + dp_im, dt_s, i_meas)
        loss_mi, _, _ = shg_trace_loss_and_gradient(e_probe - dp_im, dt_s, i_meas)
        d_im = (loss_pi - loss_mi) / (2.0 * eps)

        grad_fd[idx] = d_re + 1j * d_im

    assert np.allclose(grad_analytic, grad_fd, rtol=1.0e-6, atol=1.0e-8)


def test_grid_refinement_convergence_and_zero_field_runtime_warning_safety() -> None:
    """Observables vary < 0.5% under N -> 2N refinement; zero fields never warn."""
    results = []
    for grid_n, dt_fs in ((128, 3.5), (256, 1.75)):
        g = make_conjugate_grid(
            grid_n=grid_n, dt_fs=dt_fs, fundamental_wavelength_nm=1064.0
        )
        dt_s = float(g["dt_s"])
        t_s = np.asarray(g["time_s"])
        e_t = apply_spectral_dispersion(
            analytical_chirped_gaussian_pulse(t_s, 30.0e-15, chirp_c=0.0),
            dt_s=dt_s,
            gdd_fs2=900.0,
            tod_fs3=15000.0,
        )
        tr = compute_shg_frog_trace(e_t, dt_s, normalize=True)
        m = compute_pulse_metrics(
            time_fs=np.asarray(g["time_fs"]),
            detuning_rad_s=np.asarray(g["detuning_rad_s"]),
            fundamental_wavelength_nm=np.asarray(g["fundamental_wavelength_nm"]),
            e_time=e_t,
            measured_trace=tr,
            simulated_trace=tr,
        )
        results.append(m)

    m128, m256 = results
    fwhm_rel = (
        abs(m128.temporal_fwhm_fs - m256.temporal_fwhm_fs)
        / m256.temporal_fwhm_fs
    )
    assert fwhm_rel < 0.005
    assert abs(m128.tbp - m256.tbp) / m256.tbp < 0.005
    assert abs(m128.gdd_fs2 - m256.gdd_fs2) / abs(m256.gdd_fs2) < 0.005

    # Degenerate all-zero field safety under -W error::RuntimeWarning
    z = np.zeros(64, dtype=np.complex128)
    z_tr = compute_shg_frog_trace(z, 3.5e-15, normalize=True)
    assert np.all(z_tr == 0.0)
    masked_p, raw_p = unwrap_and_mask_phase(z)
    assert np.all(np.isnan(masked_p))
    assert np.all(np.isfinite(raw_p))
