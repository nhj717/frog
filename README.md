# Non-Collinear SHG-FROG Ultrafast Pulse Workstation

A native **PySide6 + PyQtGraph** desktop workstation for **non-collinear SHG-FROG** pulse characterization and **live pulse retrieval**, designed for:
- **Target Laser Baseline:** `1064 nm` fundamental (`532 nm` SHG), `~50 fs` pulses, `10 MHz` repetition rate
- **Spectrometer:** **Ocean Optics `USB2000+`** (`python-seabreeze`, 2048-pixel 16-bit CCD, electric-dark & EEPROM nonlinearity correction)
- **Fine Delay Line:** **piezosystem jena `NV 40/1 CL E` + `PX 100 SG`** (`pyserial` RS-232/USB, `80.0 µm` closed-loop travel = `533.7 fs` double-pass optical delay) stacked on a manual **Newport `M-SDS65`** coarse translation stage

## Quick Start

```bash
# 1. Install dependencies with uv
uv sync

# 2. (Hardware USB driver prerequisite for Ocean Optics USB2000+)
# macOS:
brew install libusb
# Windows: use Zadig to bind USB2000+ (VID 0x2457) to WinUSB / libusb-win32

# 3. Launch the workstation (boots in Virtual Lab Simulator mode by default;
#    switch to Physical Hardware anytime from the top Hardware HUD)
uv run frog-gui

# Or attempt physical USB2000+ & NV 40/1 CL E connection immediately on launch:
uv run frog-gui --hardware
```

## Workflow Tabs

1. **Alignment & Zero-Delay Scout:**
   - Live `532 nm` SHG spectrum with ADC saturation headroom bar and 1-click **Optical Dark Capture**.
   - **Coarse `M-SDS65` Overlap Helper:** 1-click **Park Piezo at Mid-Range (`40.0 µm`)**, rolling SHG ROI integral strip-chart, and optional full-stroke piezo dither search while dialing the manual micrometer.
   - **Zero-Delay Piezo Scout:** Fast coarse sweep across `0..80 µm` that fits the SHG autocorrelation peak, locks $x_0$, estimates pulse FWHM, and auto-populates the scan grid.
2. **FROG Scan & Live Oscilloscope:**
   - **Progressive 3-Pass Dyadic Scanning** (delivers an initial live pulse retrieval within ~1–2 s after Pass 1 and refines through Passes 2 & 3) or **Continuous Oscilloscope Mode** (warm-started real-time `PCGPA` loop for live compressor / mirror tuning).
   - `2 × 2` Cyberpunk Neon PyQtGraph canvas: Measured Trace, Retrieved Trace / Residual Map, Temporal $I(t)$ + masked $\phi(t)$ + Transform-Limited reference, and Fundamental `1064 nm` Spectrum $S(\lambda)$ + $\psi(\lambda)$.
3. **Precision COPRA & Diagnostics:**
   - Multi-start **COPRA** (Geib et al., *Optica* 2019: shuffled local projections + analytical-gradient `L-BFGS-B` polish).
   - **Virtual GDD Compressor** slider (`fs²`) showing exact dispersion needed to reach the transform limit, external `1064 nm` OSA fundamental spectrum marginal check, SHG time-reversal parity toggle ($E(t) \leftrightarrow E^*(-t)$), and self-contained **HDF5 (`.h5`)** archival.

## Verification

```bash
.venv/bin/ruff check .
QT_QPA_PLATFORM=offscreen uv run python -m pytest -W error::RuntimeWarning -q
```
