"""Unit and integration tests for PCGPA & COPRA retrieval and HDF5 archival."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.frog_forward import compute_shg_frog_trace
from src.hardware import create_virtual_lab_bench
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
    ScanConfig,
    SimulatorSpec,
)
from src.physics import (
    apply_spectral_dispersion,
    compute_pulse_metrics,
    delay_fs_to_stage_um,
    make_conjugate_grid,
    stage_um_to_delay_fs,
)
from src.preprocessing import preprocess_frog_scan
from src.retrieval import flip_time_direction, retrieve_shg_pulse


def _make_synthetic_preprocessed(
    grid_n: int = 64,
    dt_fs: float = 4.5,
    tl_fwhm_fs: float = 50.0,
    gdd_fs2: float = 1100.0,
    tod_fs3: float = 0.0,
) -> tuple[PreprocessedTrace, np.ndarray]:
    grid = make_conjugate_grid(
        grid_n=grid_n, dt_fs=dt_fs, fundamental_wavelength_nm=1064.0
    )
    dt_s = float(grid["dt_s"])
    time_fs = np.asarray(grid["time_fs"], dtype=np.float64)
    tau_0_fs = tl_fwhm_fs / (2.0 * np.sqrt(np.log(2.0)))
    e_tl = np.exp(-0.5 * ((time_fs / tau_0_fs) ** 2)).astype(np.complex128)
    e_true = apply_spectral_dispersion(
        e_tl, dt_s=dt_s, gdd_fs2=gdd_fs2, tod_fs3=tod_fs3
    )
    trace = compute_shg_frog_trace(e_true, dt_s, normalize=True)

    detuning = np.asarray(grid["detuning_rad_s"], dtype=np.float64)
    domega = float(detuning[1] - detuning[0])
    pre = PreprocessedTrace(
        grid_n=grid_n,
        dt_fs=dt_fs,
        time_fs=time_fs,
        delay_fs=np.asarray(grid["delay_fs"], dtype=np.float64),
        detuning_rad_s=detuning,
        shg_freq_hz=np.asarray(grid["shg_freq_hz"], dtype=np.float64),
        shg_wavelength_nm=np.asarray(grid["shg_wavelength_nm"], dtype=np.float64),
        fundamental_freq_hz=np.asarray(
            grid["fundamental_freq_hz"], dtype=np.float64
        ),
        fundamental_wavelength_nm=np.asarray(
            grid["fundamental_wavelength_nm"], dtype=np.float64
        ),
        carrier_omega_rad_s=float(grid["carrier_omega_rad_s"]),
        trace_intensity=trace,
        delay_marginal=np.sum(trace, axis=0) * domega,
        freq_marginal=np.sum(trace, axis=1) * dt_fs,
    )
    return pre, e_true


@pytest.mark.parametrize(
    "algo", [RetrievalAlgorithm.PCGPA, RetrievalAlgorithm.COPRA]
)
def test_blind_chirped_50fs_1064nm_pulse_recovery(
    algo: RetrievalAlgorithm,
) -> None:
    """Both PCGPA and COPRA recover blind 1064 nm chirped pulse with G < 1e-3."""
    pre, e_true = _make_synthetic_preprocessed(
        grid_n=64, dt_fs=4.5, tl_fwhm_fs=50.0, gdd_fs2=1200.0, tod_fs3=15000.0
    )
    true_metrics = compute_pulse_metrics(
        time_fs=pre.time_fs,
        detuning_rad_s=pre.detuning_rad_s,
        fundamental_wavelength_nm=pre.fundamental_wavelength_nm,
        e_time=e_true,
        measured_trace=pre.trace_intensity,
        simulated_trace=pre.trace_intensity,
    )

    ret = retrieve_shg_pulse(
        pre,
        algorithm=algo,
        max_iter=90,
        multistart=3,
        seed=11,
    )
    assert ret.metrics.frog_error_g < 1.0e-3
    assert np.isclose(
        ret.metrics.temporal_fwhm_fs,
        true_metrics.temporal_fwhm_fs,
        rtol=0.01,
    )
    assert np.isclose(
        abs(ret.metrics.gdd_fs2),
        abs(true_metrics.gdd_fs2),
        rtol=0.015,
    )

    # Flipping SHG parity negates GDD & TOD while keeping FROG G identical
    flipped = flip_time_direction(ret, pre)
    assert flipped.time_reversed != ret.time_reversed
    assert np.isclose(
        flipped.metrics.frog_error_g, ret.metrics.frog_error_g, rtol=1.0e-8
    )
    assert np.isclose(
        flipped.metrics.gdd_fs2, -ret.metrics.gdd_fs2, rtol=1.0e-4
    )


def test_live_warm_start_continuity_and_full_virtual_scan_hdf5_roundtrip(
    tmp_path: Path,
) -> None:
    """Warm-started PCGPA tracks live GDD tuning; virtual bench round-trips HDF5."""
    pre1, _ = _make_synthetic_preprocessed(
        grid_n=64, dt_fs=4.5, tl_fwhm_fs=50.0, gdd_fs2=700.0
    )
    ret1 = retrieve_shg_pulse(
        pre1, algorithm=RetrievalAlgorithm.PCGPA, max_iter=60, multistart=2
    )
    assert ret1.metrics.frog_error_g < 1.0e-3

    # Warm-start next oscilloscope sweep with GDD shifted to +850 fs^2
    pre2, _ = _make_synthetic_preprocessed(
        grid_n=64, dt_fs=4.5, tl_fwhm_fs=50.0, gdd_fs2=850.0
    )
    ret2 = retrieve_shg_pulse(
        pre2,
        algorithm=RetrievalAlgorithm.PCGPA,
        max_iter=25,
        initial_guess=ret1.e_time,
        warm_start_reference=ret1.e_time,
    )
    assert ret2.metrics.frog_error_g < 2.0e-3
    assert ret2.metrics.gdd_fs2 > 780.0

    # End-to-end virtual lab bench acquisition -> preprocess -> COPRA -> HDF5
    sim_spec = SimulatorSpec(
        pulse_fwhm_fs=50.0, gdd_fs2=750.0, tod_fs3=10000.0, read_noise_counts=2.0
    )
    piezo, spec = create_virtual_lab_bench(sim_spec)
    cfg = ScanConfig(grid_n=64, dt_fs=4.5, n_delay_steps=64)

    spec.shutter_blocked = True
    dark = spec.acquire_spectrum(averages=4)
    spec.shutter_blocked = False

    wl_nm = spec.wavelengths_nm()
    span_fs = cfg.grid_n * cfg.dt_fs
    delays_fs = np.linspace(-0.5 * span_fs, 0.5 * span_fs - cfg.dt_fs, 64)
    targets_um = np.asarray(
        delay_fs_to_stage_um(delays_fs, zero_pos_um=40.0), dtype=np.float64
    )
    meas_um = np.zeros_like(targets_um)
    counts = np.zeros((wl_nm.size, 64), dtype=np.float64)
    for k, tgt in enumerate(targets_um):
        meas_um[k] = piezo.move_to_um(float(tgt))
        counts[:, k] = spec.acquire_spectrum(averages=2, flush_stale=True)

    raw_scan = RawFrogScan(
        wavelengths_nm=wl_nm,
        target_positions_um=targets_um,
        measured_positions_um=meas_um,
        delays_fs=np.asarray(stage_um_to_delay_fs(meas_um, zero_pos_um=40.0)),
        raw_counts=counts,
        valid_mask=np.ones(64, dtype=bool),
        dark_counts=dark,
        center_pos_um=40.0,
    )
    pre_exp = preprocess_frog_scan(raw_scan, cfg)
    ret_exp = retrieve_shg_pulse(
        pre_exp, algorithm=RetrievalAlgorithm.COPRA, max_iter=80, multistart=2
    )
    assert ret_exp.metrics.frog_error_g < 0.015
    assert np.isclose(
        ret_exp.metrics.transform_limited_fwhm_fs, 50.0, rtol=0.06
    )

    h5_path = tmp_path / "session.h5"
    save_frog_session_hdf5(h5_path, raw_scan, cfg, pre_exp, ret_exp)
    raw_loaded, cfg_loaded, pre_loaded, ret_loaded = load_frog_session_hdf5(
        h5_path
    )
    assert cfg_loaded.grid_n == 64
    assert np.allclose(raw_loaded.raw_counts, raw_scan.raw_counts)
    assert pre_loaded is not None and ret_loaded is not None
    assert np.allclose(ret_loaded.e_time, ret_exp.e_time)

    csv_path = tmp_path / "pulse.csv"
    export_retrieved_pulse_csv(csv_path, ret_exp)
    wl_parsed, i_parsed = load_two_column_spectrum_txt(csv_path)
    assert wl_parsed.size == 64 and i_parsed.size == 64

    cfg_path = tmp_path / "cfg.json"
    save_config_json(cfg, cfg_path)
    assert load_config_json(cfg_path).dt_fs == 4.5
