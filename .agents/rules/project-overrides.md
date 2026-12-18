---
trigger: always_on
---

# Repository-Specific Scientific Overrides

Place project-specific paths, unit conventions, canonical registries, and view-to-test `-k` mappings here inside `<repo>/.agents/rules/project-overrides.md` so global plugins in `~/.gemini/config/plugins.json` stay clean and reusable across all projects.

## 1. Project Conventions
- **Runner:** `uv run python -m pytest`, `.venv/bin/ruff check .` (`hand_written`, `data`, `results` excluded via `[tool.ruff]`).
- **Physical Units & Sign Convention:** SI default (`m`, `s`, `Hz`, `rad/s`) with explicit ultrafast domain adapters (`nm`, `um`, `fs`, `ms`, `THz`, `fs^2`, `fs^3`); centered continuous-scaled NumPy `np.fft` pair (`src.physics.time_to_freq` / `freq_to_time`) and angular frequency $\omega = 2\pi f$.
- **Invariant Test Suite:** `tests/test_invariants.py` (mandatory gate with `-W error::RuntimeWarning` whenever `src/` or `app/` changes).

## 2. Scoped Test Mapping & UI / Hardware Conventions
- `src/physics.py`, `src/frog_forward.py` -> `tests/test_invariants.py`
- `src/preprocessing.py`, `src/retrieval.py`, `src/io_hdf5.py` -> `tests/test_retrieval.py`
- `src/hardware/*.py` -> `tests/test_hardware_drivers.py`
- `app/*.py`, `app/tabs/*.py`, `app/widgets/*.py` -> `tests/test_gui_smoke.py`
- **Hardware Abstraction:** Hardware drivers (`USB2000PlusDriver`, `NV401CLEPiezoDriver`) must operate deterministically behind mock transports (`tests/test_hardware_drivers.py`) and the coupled virtual simulator (`src/hardware/simulator.py`) without physical USB/RS-232 devices attached.
- **Offscreen Qt Smoke Command:** `QT_QPA_PLATFORM=offscreen uv run python -m pytest tests/test_gui_smoke.py -q`
