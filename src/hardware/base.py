"""Abstract hardware interfaces and scan pass scheduler for SHG-FROG."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from src.models import ScanStrategy


class HardwareError(RuntimeError):
    """Base exception for spectrometer or piezo hardware communication errors."""


class PiezoControllerError(HardwareError):
    """Raised on NV 40/1 CL E protocol errors or serial timeouts."""


class SpectrometerError(HardwareError):
    """Raised on Ocean Optics USB2000+ USB/seabreeze acquisition errors."""


class SpectrometerBackend(ABC):
    """Hardware-agnostic interface for a 1D array fiber spectrometer."""

    @abstractmethod
    def connect(self) -> None:
        """Open connection to the spectrometer."""

    @abstractmethod
    def close(self) -> None:
        """Release the spectrometer connection safely."""

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Return True when the device is active and ready."""

    @property
    @abstractmethod
    def serial_number(self) -> str:
        """Device serial string (e.g. ``USB2+H11050``)."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Spectrometer model name (e.g. ``USB2000PLUS``)."""

    @property
    def max_adc_counts(self) -> float:
        """Full-scale ADC counts for saturation monitoring (16-bit default)."""
        return 65535.0

    @property
    @abstractmethod
    def integration_time_limits_ms(self) -> tuple[float, float]:
        """Allowable ``(min_ms, max_ms)`` exposure bounds."""

    @abstractmethod
    def set_integration_time_ms(self, integration_ms: float) -> float:
        """Clamp and apply integration time in ms; return applied value in ms."""

    @abstractmethod
    def get_integration_time_ms(self) -> float:
        """Return current integration time in ms."""

    @abstractmethod
    def wavelengths_nm(self) -> np.ndarray:
        """Return 1D calibrated pixel wavelength array in nm (float64)."""

    @abstractmethod
    def acquire_spectrum(
        self,
        averages: int = 1,
        flush_stale: bool = False,
    ) -> np.ndarray:
        """Acquire (optionally flushed and averaged) intensity spectrum."""


class PiezoBackend(ABC):
    """Hardware-agnostic interface for a closed-loop 1-axis piezo stage."""

    @abstractmethod
    def connect(self) -> None:
        """Open connection to the piezo controller."""

    @abstractmethod
    def close(self) -> None:
        """Release remote lock (``i0``) and close the transport."""

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Return True when connected."""

    @property
    @abstractmethod
    def stage_id(self) -> str:
        """Calibrated actuator identifier (e.g. ``116524 X``)."""

    @property
    @abstractmethod
    def remote_enabled(self) -> bool:
        """True when computer remote lock (``i1``) is active."""

    @property
    @abstractmethod
    def closed_loop_enabled(self) -> bool:
        """True when closed-loop sensor feedback (``cl``) is active."""

    @property
    @abstractmethod
    def max_travel_um(self) -> float:
        """Configured closed-loop upper travel limit in um."""

    @max_travel_um.setter
    @abstractmethod
    def max_travel_um(self, limit_um: float) -> None:
        """Update software closed-loop travel limit in um."""

    @abstractmethod
    def read_position_um(self) -> float:
        """Query current measured stage position in um (``rd``)."""

    @abstractmethod
    def enable_remote_bumpless(self, closed_loop: bool = True) -> float:
        """Sync setpoint to live knob reading BEFORE enabling remote ``i1``."""

    @abstractmethod
    def release_to_manual_knob(self) -> None:
        """Deactivate remote lock (``i0``) returning control to front knob."""

    @abstractmethod
    def move_to_um(
        self,
        target_um: float,
        settle_tol_um: float = 0.03,
        timeout_s: float = 0.50,
    ) -> float:
        """Command closed-loop target and poll until settled; return true um."""


def build_scan_passes(
    n_steps: int,
    strategy: ScanStrategy = ScanStrategy.PROGRESSIVE,
) -> list[np.ndarray]:
    """Partition ``0 .. n_steps - 1`` into monotonic acquisition passes.

    * ``LINEAR``: single monotonic pass ``[0, 1, ..., n_steps - 1]``.
    * ``PROGRESSIVE``: 3 disjoint monotonic dyadic passes covering the full
      delay window on Pass 1 (every 4th point + upper endpoint), doubling to
      every 2nd point on Pass 2, and filling odd points on Pass 3 so live
      retrieval produces a pulse estimate within ~1 second.
    """
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    if strategy == ScanStrategy.LINEAR or n_steps < 8:
        return [np.arange(n_steps, dtype=np.intp)]

    p1_set = set(range(0, n_steps, 4))
    p1_set.add(n_steps - 1)
    p1 = np.array(sorted(p1_set), dtype=np.intp)

    p2_set = set(range(2, n_steps, 4)) - p1_set
    p2 = np.array(sorted(p2_set), dtype=np.intp)

    used = p1_set | p2_set
    p3 = np.array([i for i in range(n_steps) if i not in used], dtype=np.intp)

    return [arr for arr in (p1, p2, p3) if arr.size > 0]
