"""Ocean Optics USB2000+ spectrometer driver wrapping python-seabreeze.

Supports hardware electric-dark pixel subtraction, on-board EEPROM nonlinearity
linearization, integration-time bounds enforcement, and post-piezo-step stale
frame flushing.
"""

from __future__ import annotations

import contextlib
from typing import Any

import numpy as np

from src.hardware.base import SpectrometerBackend, SpectrometerError


def list_seabreeze_devices() -> list[str]:
    """Return serial numbers of attached Ocean Optics USB spectrometers."""
    try:
        import seabreeze.spectrometers as sb

        return [str(d.serial_number) for d in sb.list_devices()]
    except Exception:  # noqa: BLE001
        return []


class USB2000PlusDriver(SpectrometerBackend):
    """Wrapper around ``seabreeze.spectrometers.Spectrometer`` for USB2000+."""

    def __init__(
        self,
        serial_number: str | None = None,
        prefer_pyseabreeze: bool = False,
        correct_electric_dark: bool = True,
        correct_nonlinearity: bool = True,
        device_override: Any | None = None,
    ) -> None:
        self._requested_serial = serial_number
        self._prefer_pyseabreeze = prefer_pyseabreeze
        self._correct_dark = correct_electric_dark
        self._correct_nl = correct_nonlinearity
        self._spec: Any | None = device_override
        self._owns_device = device_override is None
        self._connected = False
        self._wavelengths: np.ndarray | None = None
        self._limits_ms: tuple[float, float] = (1.0, 65000.0)
        self._integration_ms: float = 10.0
        self._serial: str = serial_number or ""
        self._model: str = "USB2000PLUS"

    @property
    def is_connected(self) -> bool:
        return bool(self._connected and self._spec is not None)

    @property
    def serial_number(self) -> str:
        return self._serial

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def integration_time_limits_ms(self) -> tuple[float, float]:
        return self._limits_ms

    def connect(self) -> None:
        """Initialize USB2000+ via seabreeze (with pyseabreeze fallback)."""
        if self._spec is None:
            self._spec = self._open_seabreeze_spectrometer()

        try:
            self._serial = str(getattr(self._spec, "serial_number", "USB2000+"))
            self._model = str(getattr(self._spec, "model", "USB2000PLUS"))
            limits_us = getattr(
                self._spec, "integration_time_micros_limits", (1000, 65_000_000)
            )
            self._limits_ms = (
                max(float(limits_us[0]) * 1.0e-3, 0.1),
                float(limits_us[1]) * 1.0e-3,
            )
            self._wavelengths = np.asarray(
                self._spec.wavelengths(), dtype=np.float64
            )
            self._connected = True
            self.set_integration_time_ms(self._integration_ms)
        except Exception as exc:  # noqa: BLE001
            self._connected = False
            raise SpectrometerError(
                f"Failed to initialize Ocean Optics USB2000+: {exc}"
            ) from exc

    def _open_seabreeze_spectrometer(self) -> Any:
        backends = (
            ("pyseabreeze", "cseabreeze")
            if self._prefer_pyseabreeze
            else ("cseabreeze", "pyseabreeze")
        )
        last_exc: Exception | None = None
        for backend_name in backends:
            try:
                import seabreeze

                with contextlib.suppress(Exception):
                    seabreeze.use(backend_name)
                import seabreeze.spectrometers as sb

                if self._requested_serial:
                    return sb.Spectrometer.from_serial_number(
                        self._requested_serial
                    )
                return sb.Spectrometer.from_first_available()
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
        raise SpectrometerError(
            f"No Ocean Optics USB2000+ spectrometer detected: {last_exc}"
        )

    def close(self) -> None:
        """Close underlying seabreeze handle."""
        if self._spec is not None and self._owns_device:
            with contextlib.suppress(Exception):
                self._spec.close()
        self._connected = False

    def set_integration_time_ms(self, integration_ms: float) -> float:
        """Clamp exposure to hardware limits and send in microseconds."""
        if not self.is_connected or self._spec is None:
            raise SpectrometerError("USB2000+ is not connected")
        lo, hi = self._limits_ms
        clamped_ms = float(np.clip(float(integration_ms), lo, hi))
        micros = int(round(clamped_ms * 1000.0))
        self._spec.integration_time_micros(micros)
        self._integration_ms = micros * 1.0e-3
        return self._integration_ms

    def get_integration_time_ms(self) -> float:
        return self._integration_ms

    def wavelengths_nm(self) -> np.ndarray:
        if not self.is_connected or self._wavelengths is None:
            raise SpectrometerError("USB2000+ is not connected")
        return self._wavelengths.copy()

    def _read_single_frame(self) -> np.ndarray:
        assert self._spec is not None
        try:
            frame = self._spec.intensities(
                correct_dark_counts=self._correct_dark,
                correct_nonlinearity=self._correct_nl,
            )
        except Exception:  # noqa: BLE001
            # Fallback if a specific firmware lacks EEPROM dark/NL tables
            frame = self._spec.intensities(
                correct_dark_counts=False,
                correct_nonlinearity=False,
            )
        return np.asarray(frame, dtype=np.float64)

    def acquire_spectrum(
        self,
        averages: int = 1,
        flush_stale: bool = False,
    ) -> np.ndarray:
        """Acquire averaged CCD spectrum, optionally discarding a stale frame."""
        if not self.is_connected or self._spec is None:
            raise SpectrometerError("USB2000+ is not connected")
        try:
            if flush_stale:
                _ = self._read_single_frame()
            n_avg = max(1, int(averages))
            acc = self._read_single_frame()
            for _ in range(n_avg - 1):
                acc = acc + self._read_single_frame()
            return acc / float(n_avg)
        except Exception as exc:  # noqa: BLE001
            raise SpectrometerError(
                f"USB2000+ spectrum acquisition failed: {exc}"
            ) from exc
