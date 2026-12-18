"""HDF5 session archival, JSON configuration persistence, and spectrum CSV I/O."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import h5py
import numpy as np

from src.models import (
    PreprocessedTrace,
    PulseMetrics,
    RawFrogScan,
    RetrievalAlgorithm,
    RetrievalResult,
    ScanConfig,
    ScanStrategy,
)


def default_user_config_path() -> Path:
    """Return user config path ``~/.config/frog-workstation/config.json``."""
    return Path.home() / ".config" / "frog-workstation" / "config.json"


def save_config_json(config: ScanConfig, path: str | Path) -> None:
    """Serialize ``ScanConfig`` cleanly to UTF-8 JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = dataclasses.asdict(config)
    payload["strategy"] = str(config.strategy.value)
    payload["live_algorithm"] = str(config.live_algorithm.value)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_config_json(path: str | Path) -> ScanConfig:
    """Load ``ScanConfig`` from JSON, ignoring unknown legacy keys safely."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    valid_fields = {f.name for f in dataclasses.fields(ScanConfig)}
    filtered = {k: v for k, v in raw.items() if k in valid_fields}
    if "strategy" in filtered:
        filtered["strategy"] = ScanStrategy(filtered["strategy"])
    if "live_algorithm" in filtered:
        filtered["live_algorithm"] = RetrievalAlgorithm(filtered["live_algorithm"])
    return ScanConfig(**filtered)


def save_frog_session_hdf5(
    path: str | Path,
    raw_scan: RawFrogScan,
    config: ScanConfig,
    preprocessed: PreprocessedTrace | None = None,
    retrieval: RetrievalResult | None = None,
) -> None:
    """Archive raw scan, true piezo readbacks, preprocessed trace, and retrieval."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(target, "w") as h5:
        h5.attrs["format_version"] = "1.0"
        cfg_dict = dataclasses.asdict(config)
        cfg_dict["strategy"] = str(config.strategy.value)
        cfg_dict["live_algorithm"] = str(config.live_algorithm.value)
        h5.attrs["scan_config_json"] = json.dumps(cfg_dict)

        g_raw = h5.create_group("raw_scan")
        g_raw.create_dataset("wavelengths_nm", data=raw_scan.wavelengths_nm)
        g_raw.create_dataset("target_positions_um", data=raw_scan.target_positions_um)
        g_raw.create_dataset(
            "measured_positions_um", data=raw_scan.measured_positions_um
        )
        g_raw.create_dataset("delays_fs", data=raw_scan.delays_fs)
        g_raw.create_dataset(
            "raw_counts", data=raw_scan.raw_counts, compression="gzip"
        )
        g_raw.create_dataset("valid_mask", data=raw_scan.valid_mask)
        if raw_scan.dark_counts is not None:
            g_raw.create_dataset("dark_counts", data=raw_scan.dark_counts)
        g_raw.attrs["center_pos_um"] = float(raw_scan.center_pos_um)
        g_raw.attrs["multipass_factor"] = int(raw_scan.multipass_factor)
        g_raw.attrs["fundamental_wavelength_nm"] = float(
            raw_scan.fundamental_wavelength_nm
        )
        g_raw.attrs["integration_time_ms"] = float(raw_scan.integration_time_ms)
        g_raw.attrs["spectrometer_serial"] = str(raw_scan.spectrometer_serial)
        g_raw.attrs["stage_id"] = str(raw_scan.stage_id)
        g_raw.attrs["timestamp_iso"] = str(raw_scan.timestamp_iso)

        if preprocessed is not None:
            g_pre = h5.create_group("preprocessed")
            g_pre.attrs["grid_n"] = int(preprocessed.grid_n)
            g_pre.attrs["dt_fs"] = float(preprocessed.dt_fs)
            g_pre.attrs["carrier_omega_rad_s"] = float(
                preprocessed.carrier_omega_rad_s
            )
            g_pre.attrs["estimated_tau0_shift_fs"] = float(
                preprocessed.estimated_tau0_shift_fs
            )
            for key in (
                "time_fs",
                "delay_fs",
                "detuning_rad_s",
                "shg_freq_hz",
                "shg_wavelength_nm",
                "fundamental_freq_hz",
                "fundamental_wavelength_nm",
                "trace_intensity",
                "delay_marginal",
                "freq_marginal",
            ):
                g_pre.create_dataset(key, data=getattr(preprocessed, key))

        if retrieval is not None:
            g_ret = h5.create_group("retrieval")
            g_ret.attrs["algorithm"] = str(retrieval.algorithm.value)
            g_ret.attrs["iterations_run"] = int(retrieval.iterations_run)
            g_ret.attrs["converged"] = bool(retrieval.converged)
            g_ret.attrs["time_reversed"] = bool(retrieval.time_reversed)
            g_ret.attrs["metrics_json"] = json.dumps(
                dataclasses.asdict(retrieval.metrics)
            )
            for key in (
                "time_fs",
                "e_time",
                "temporal_intensity",
                "temporal_phase_rad",
                "temporal_phase_unmasked_rad",
                "transform_limited_intensity",
                "detuning_rad_s",
                "fundamental_wavelength_nm",
                "e_freq",
                "spectral_intensity",
                "spectral_phase_rad",
                "spectral_phase_unmasked_rad",
                "measured_trace",
                "retrieved_trace",
                "shg_wavelength_nm",
                "delay_fs",
                "error_history",
            ):
                g_ret.create_dataset(key, data=getattr(retrieval, key))


def load_frog_session_hdf5(
    path: str | Path,
) -> tuple[
    RawFrogScan,
    ScanConfig,
    PreprocessedTrace | None,
    RetrievalResult | None,
]:
    """Load an archived SHG-FROG HDF5 measurement session."""
    with h5py.File(Path(path), "r") as h5:
        cfg_raw = json.loads(str(h5.attrs.get("scan_config_json", "{}")))
        valid_fields = {f.name for f in dataclasses.fields(ScanConfig)}
        cfg_clean = {k: v for k, v in cfg_raw.items() if k in valid_fields}
        if "strategy" in cfg_clean:
            cfg_clean["strategy"] = ScanStrategy(cfg_clean["strategy"])
        if "live_algorithm" in cfg_clean:
            cfg_clean["live_algorithm"] = RetrievalAlgorithm(
                cfg_clean["live_algorithm"]
            )
        config = ScanConfig(**cfg_clean)

        g_raw = h5["raw_scan"]
        dark = (
            np.asarray(g_raw["dark_counts"], dtype=np.float64)
            if "dark_counts" in g_raw
            else None
        )
        raw_scan = RawFrogScan(
            wavelengths_nm=np.asarray(g_raw["wavelengths_nm"], dtype=np.float64),
            target_positions_um=np.asarray(
                g_raw["target_positions_um"], dtype=np.float64
            ),
            measured_positions_um=np.asarray(
                g_raw["measured_positions_um"], dtype=np.float64
            ),
            delays_fs=np.asarray(g_raw["delays_fs"], dtype=np.float64),
            raw_counts=np.asarray(g_raw["raw_counts"], dtype=np.float64),
            valid_mask=np.asarray(g_raw["valid_mask"], dtype=bool),
            dark_counts=dark,
            center_pos_um=float(g_raw.attrs.get("center_pos_um", 40.0)),
            multipass_factor=int(g_raw.attrs.get("multipass_factor", 2)),
            fundamental_wavelength_nm=float(
                g_raw.attrs.get("fundamental_wavelength_nm", 1064.0)
            ),
            integration_time_ms=float(g_raw.attrs.get("integration_time_ms", 10.0)),
            spectrometer_serial=str(g_raw.attrs.get("spectrometer_serial", "")),
            stage_id=str(g_raw.attrs.get("stage_id", "116524 X")),
            timestamp_iso=str(g_raw.attrs.get("timestamp_iso", "")),
        )

        preprocessed: PreprocessedTrace | None = None
        if "preprocessed" in h5:
            gp = h5["preprocessed"]
            preprocessed = PreprocessedTrace(
                grid_n=int(gp.attrs["grid_n"]),
                dt_fs=float(gp.attrs["dt_fs"]),
                time_fs=np.asarray(gp["time_fs"], dtype=np.float64),
                delay_fs=np.asarray(gp["delay_fs"], dtype=np.float64),
                detuning_rad_s=np.asarray(gp["detuning_rad_s"], dtype=np.float64),
                shg_freq_hz=np.asarray(gp["shg_freq_hz"], dtype=np.float64),
                shg_wavelength_nm=np.asarray(
                    gp["shg_wavelength_nm"], dtype=np.float64
                ),
                fundamental_freq_hz=np.asarray(
                    gp["fundamental_freq_hz"], dtype=np.float64
                ),
                fundamental_wavelength_nm=np.asarray(
                    gp["fundamental_wavelength_nm"], dtype=np.float64
                ),
                carrier_omega_rad_s=float(gp.attrs["carrier_omega_rad_s"]),
                trace_intensity=np.asarray(gp["trace_intensity"], dtype=np.float64),
                delay_marginal=np.asarray(gp["delay_marginal"], dtype=np.float64),
                freq_marginal=np.asarray(gp["freq_marginal"], dtype=np.float64),
                estimated_tau0_shift_fs=float(
                    gp.attrs.get("estimated_tau0_shift_fs", 0.0)
                ),
            )

        retrieval: RetrievalResult | None = None
        if "retrieval" in h5:
            gr = h5["retrieval"]
            m_dict = json.loads(str(gr.attrs["metrics_json"]))
            metrics = PulseMetrics(**m_dict)
            retrieval = RetrievalResult(
                algorithm=RetrievalAlgorithm(str(gr.attrs["algorithm"])),
                iterations_run=int(gr.attrs["iterations_run"]),
                converged=bool(gr.attrs["converged"]),
                time_fs=np.asarray(gr["time_fs"], dtype=np.float64),
                e_time=np.asarray(gr["e_time"], dtype=np.complex128),
                temporal_intensity=np.asarray(
                    gr["temporal_intensity"], dtype=np.float64
                ),
                temporal_phase_rad=np.asarray(
                    gr["temporal_phase_rad"], dtype=np.float64
                ),
                temporal_phase_unmasked_rad=np.asarray(
                    gr["temporal_phase_unmasked_rad"], dtype=np.float64
                ),
                transform_limited_intensity=np.asarray(
                    gr["transform_limited_intensity"], dtype=np.float64
                ),
                detuning_rad_s=np.asarray(gr["detuning_rad_s"], dtype=np.float64),
                fundamental_wavelength_nm=np.asarray(
                    gr["fundamental_wavelength_nm"], dtype=np.float64
                ),
                e_freq=np.asarray(gr["e_freq"], dtype=np.complex128),
                spectral_intensity=np.asarray(
                    gr["spectral_intensity"], dtype=np.float64
                ),
                spectral_phase_rad=np.asarray(
                    gr["spectral_phase_rad"], dtype=np.float64
                ),
                spectral_phase_unmasked_rad=np.asarray(
                    gr["spectral_phase_unmasked_rad"], dtype=np.float64
                ),
                measured_trace=np.asarray(gr["measured_trace"], dtype=np.float64),
                retrieved_trace=np.asarray(gr["retrieved_trace"], dtype=np.float64),
                shg_wavelength_nm=np.asarray(
                    gr["shg_wavelength_nm"], dtype=np.float64
                ),
                delay_fs=np.asarray(gr["delay_fs"], dtype=np.float64),
                error_history=np.asarray(gr["error_history"], dtype=np.float64),
                metrics=metrics,
                time_reversed=bool(gr.attrs.get("time_reversed", False)),
            )

    return raw_scan, config, preprocessed, retrieval


def export_retrieved_pulse_csv(path: str | Path, result: RetrievalResult) -> None:
    """Export retrieved temporal and spectral profiles to two-block UTF-8 CSV."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# SHG-FROG Retrieved Pulse ({result.algorithm.value.upper()})\n"
        f"# FWHM_t_fs={result.metrics.temporal_fwhm_fs:.3f}, "
        f"TL_FWHM_fs={result.metrics.transform_limited_fwhm_fs:.3f}, "
        f"TBP={result.metrics.tbp:.4f}, "
        f"GDD_fs2={result.metrics.gdd_fs2:.2f}, "
        f"TOD_fs3={result.metrics.tod_fs3:.1f}, "
        f"G={result.metrics.frog_error_g:.6e}\n"
        "time_fs,temporal_intensity,temporal_phase_rad,"
        "fundamental_wavelength_nm,spectral_intensity,spectral_phase_rad\n"
    )
    rows = np.column_stack(
        [
            result.time_fs,
            result.temporal_intensity,
            result.temporal_phase_unmasked_rad,
            result.fundamental_wavelength_nm,
            result.spectral_intensity,
            result.spectral_phase_unmasked_rad,
        ]
    )
    lines = [header] + [
        ",".join(f"{val:.8g}" for val in row) + "\n" for row in rows
    ]
    target.write_text("".join(lines), encoding="utf-8")


def load_two_column_spectrum_txt(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse external OSA/spectrometer 2-column (wavelength_nm, intensity) file."""
    lines = Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()
    wls: list[float] = []
    vals: list[float] = []
    for raw in lines:
        s = raw.strip()
        if not s or s[0] in ("#", "%", ";", "/"):
            continue
        parts = s.replace(",", " ").replace("\t", " ").split()
        if len(parts) < 2:
            continue
        try:
            w = float(parts[0])
            v = float(parts[1])
        except ValueError:
            continue
        if np.isfinite(w) and np.isfinite(v):
            wls.append(w)
            vals.append(v)
    if len(wls) < 4:
        raise ValueError(f"Could not parse >= 4 numeric (nm, intensity) rows in {path}")
    wl_arr = np.asarray(wls, dtype=np.float64)
    val_arr = np.asarray(vals, dtype=np.float64)
    # Auto-convert meters to nm if an OSA exported SI meters (e.g. 1.064e-6)
    if float(np.median(wl_arr)) < 1.0e-3:
        wl_arr = wl_arr * 1.0e9
    order = np.argsort(wl_arr)
    return wl_arr[order], val_arr[order]
