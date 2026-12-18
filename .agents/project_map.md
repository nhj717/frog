# Project Map & Canonical Reuse Registry

> Parallel-session safe shared index (`<= 150` lines). Do NOT overwrite as a single-task lock.
> Keep aligned whenever canonical `src/` or `app/` modules change.

## 1. Ground-Truth File Map
- **Core Physics, Preprocessing, Retrieval & I/O (`src/`):**
  - `models.py` (Typed dataclasses & enums: `LaserSpec`, `StageSpec`, `ScanPreset`, `SCAN_PRESETS`, `ScanConfig`, `SimulatorSpec`, `RawFrogScan`, `PreprocessedTrace`, `PulseMetrics`, `RetrievalResult`, `ScanStrategy`, `RetrievalAlgorithm`)
  - `physics.py` (SI constants, `stage_um_to_delay_fs`, `delay_fs_to_stage_um`, `wavelength_nm_to_omega_rad_s`, `omega_rad_s_to_wavelength_nm`, `make_conjugate_grid`, `time_to_freq`, `freq_to_time`, `jacobian_nm_to_omega`, `apply_spectral_dispersion`, `transform_limited_pulse`, `compute_fwhm`, `unwrap_and_mask_phase`, `fit_spectral_dispersion`, `optimal_trace_scale_and_g_error`, `compute_pulse_metrics`)
  - `frog_forward.py` (`shg_shift_indices`, `outer_to_signal`, `signal_to_outer`, `compute_shg_frog_field`, `compute_shg_frog_trace`, `analytical_chirped_gaussian_pulse`, `analytical_chirped_gaussian_shg_trace`, `shg_trace_loss_and_gradient`)
  - `preprocessing.py` (`estimate_autocorrelation_center_and_fwhm`, `preprocess_frog_scan`, `compute_fundamental_autoconvolution_marginal`)
  - `retrieval.py` (`build_initial_guess`, `canonicalize_shg_pulse`, `pack_retrieval_result`, `retrieve_shg_pulse` [PCGPA + COPRA], `flip_time_direction`)
  - `io_hdf5.py` (`default_user_config_path`, `save_config_json`, `load_config_json`, `save_frog_session_hdf5`, `load_frog_session_hdf5`, `export_retrieved_pulse_csv`, `load_two_column_spectrum_txt`)
- **Hardware Abstraction & Virtual Lab Bench (`src/hardware/`):**
  - `base.py` (`SpectrometerBackend`, `PiezoBackend`, `HardwareError`, `PiezoControllerError`, `SpectrometerError`, `build_scan_passes`)
  - `nv401cle.py` (`NV401CLEPiezoDriver` RS-232/USB 9600/19200 8N1 XON/XOFF driver with bumpless `rd->wr->i1` sync, `0..80 um` bounds, closed-loop settle loop, `i0` release, `list_available_serial_ports`)
  - `usb2000plus.py` (`USB2000PlusDriver` `python-seabreeze` driver with electric dark, EEPROM nonlinearity, exposure clamping, stale-frame flush, `list_seabreeze_devices`)
  - `simulator.py` (`VirtualPiezoStage`, `VirtualUSB2000Plus`, `create_virtual_lab_bench` coupled `1064->532 nm` `50 fs` `80 um` SHG-FROG simulator)
- **PySide6 + PyQtGraph Cyberpunk Neon Workstation (`app/`):**
  - `main.py` (`frog-gui` CLI entry, `--config`, `--hardware`, `--self-check`), `theme.py` (Cyberpunk Neon QSS, font resolvers, `KpiCard`, `make_neon_colormap`), `workers.py` (`LiveSpectrumWorker`, `ZeroDelayScoutWorker`, `FrogScanWorker`, `PrecisionRetrieveWorker`), `main_window.py` (`MainWindow`)
  - `widgets/{no_wheel,hardware_hud,neon_plots}.py` (`NoWheelEventFilter`, `HardwareHud`, `NeonCurvePlot`, `NeonDualAxisPulsePlot`, `NeonSpectrogramPlot`)
  - `tabs/{tab_alignment,tab_live_frog,tab_analysis}.py` (`AlignmentTab`, `LiveFrogTab`, `AnalysisTab`)
- **Verification Suite (`tests/`):**
  - `conftest.py`, `test_invariants.py`, `test_retrieval.py`, `test_hardware_drivers.py`, `test_gui_smoke.py`

## 2. Canonical Reuse Registry (Check Before Writing Any Helper)
- **Delay & Spectral Units / Jacobian:** `src.physics.{stage_um_to_delay_fs,delay_fs_to_stage_um,wavelength_nm_to_omega_rad_s,omega_rad_s_to_wavelength_nm,jacobian_nm_to_omega,make_conjugate_grid}`
- **Centered Unitary FFT & Dispersion:** `src.physics.{time_to_freq,freq_to_time,apply_spectral_dispersion,transform_limited_pulse,fit_spectral_dispersion,unwrap_and_mask_phase,compute_fwhm,compute_pulse_metrics}`
- **SHG-FROG Forward & Loss Gradient:** `src.frog_forward.{outer_to_signal,signal_to_outer,compute_shg_frog_field,compute_shg_frog_trace,shg_trace_loss_and_gradient}`
- **Conditioning & Retrieval:** `src.preprocessing.{estimate_autocorrelation_center_and_fwhm,preprocess_frog_scan,compute_fundamental_autoconvolution_marginal}`, `src.retrieval.{retrieve_shg_pulse,flip_time_direction,canonicalize_shg_pulse}`
- **Hardware & UI Shared:** `src.hardware.base.build_scan_passes`, `app.theme.{build_cyberpunk_qss,make_kpi_card,make_neon_colormap}`, `app.widgets.no_wheel.install_no_wheel_filter`, `app.widgets.neon_plots.{NeonCurvePlot,NeonDualAxisPulsePlot,NeonSpectrogramPlot}`

## 3. Hard Domain Invariants & Decisions
- Units: SI (`m`, `s`, `Hz`, `rad/s`) internally with explicit domain suffixes (`_nm`, `_um`, `_fs`, `_ms`, `_fs2`, `_fs3`); $\omega = 2\pi f$.
- Target optical baseline: `1064.0 nm` fundamental (`532.0 nm` SHG, `[480, 585] nm` default ROI), `50 fs` pulse, `10 MHz` rep rate, `80.0 um` (`533.7 fs` double-pass) `PX 100 SG` closed-loop piezo travel.
- FFT & Phase: Centered `np.fft` scaled by `dt_s`; $\psi(\Delta\omega) = \arg(\tilde{E}(\Delta\omega)) = \psi_0 + \psi_1\Delta\omega + \frac{1}{2}\mathrm{GDD}\,\Delta\omega^2 + \frac{1}{6}\mathrm{TOD}\,\Delta\omega^3$; wavelength-to-frequency Jacobian enforces $\int I_{\mathrm{nm}} d\lambda_{\mathrm{nm}} = \int I_\omega d\omega$.
- Hardware safety: `NV401CLEPiezoDriver` must always read `rd` before `i1` (`enable_remote_bumpless`) and issue `i0` on shutdown (`close()`).
