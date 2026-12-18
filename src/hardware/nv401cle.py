"""piezosystem jena NV 40/1 CL E closed-loop piezo controller RS-232/USB driver.

Implements the NV 40/1 CLE ASCII protocol (``9600`` baud 8N1 with ``19200``
auto-fallback, ``xonxoff=True``, ``\\r`` command terminator):
* ``rd\\r``         -> ``rd,<value>\\r\\n`` (read live position in um or V)
* ``wr,<value>\\r`` -> command setpoint
* ``cl\\r`` / ``ol\\r`` -> closed-loop (um) / open-loop (V) mode
* ``i1\\r`` / ``i0\\r`` -> remote computer control on / off (front knob lock)
* ``err,<code>``    -> diagnostic error decoding (codes 1..6)
"""

from __future__ import annotations

import contextlib
import time
from typing import Protocol

import numpy as np
import serial
import serial.tools.list_ports

from src.hardware.base import PiezoBackend, PiezoControllerError

_NV40_ERROR_CODES: dict[int, str] = {
    1: "Unknown command (err,1)",
    2: "Command string too long (err,2)",
    3: "Parameter out of range or too long (err,3)",
    4: "Too many parameters (err,4)",
    5: "Invalid character in parameter (err,5)",
    6: "Invalid delimiter (err,6)",
}


class SerialLike(Protocol):
    """Minimal pyserial-compatible transport protocol for unit testing."""

    is_open: bool

    def write(self, data: bytes) -> int | None: ...
    def read_until(self, expected: bytes = b"\r") -> bytes: ...
    def reset_input_buffer(self) -> None: ...
    def close(self) -> None: ...
    @property
    def in_waiting(self) -> int: ...
    def read(self, size: int = 1) -> bytes: ...


def list_available_serial_ports() -> list[str]:
    """Return sorted list of detected OS serial / USB-COM port device names."""
    ports = [p.device for p in serial.tools.list_ports.comports() if p.device]
    return sorted(ports)


class NV401CLEPiezoDriver(PiezoBackend):
    """Driver for piezosystem jena NV 40/1 CL E paired with PX 100 SG."""

    def __init__(
        self,
        port: str = "",
        baudrate: int = 9600,
        max_travel_um: float = 80.0,
        stage_id: str = "116524 X",
        transport: SerialLike | None = None,
        poll_interval_s: float = 0.008,
    ) -> None:
        if max_travel_um <= 0.0:
            raise ValueError("max_travel_um must be positive")
        self._port = port
        self._baudrate = baudrate
        self._max_travel_um = float(max_travel_um)
        self._stage_id = stage_id
        self._transport: SerialLike | None = transport
        self._owns_transport = transport is None
        self._poll_interval_s = max(0.0, float(poll_interval_s))
        self._connected = False
        self._remote_enabled = False
        self._closed_loop = True

    @property
    def is_connected(self) -> bool:
        return bool(
            self._connected
            and self._transport is not None
            and self._transport.is_open
        )

    @property
    def stage_id(self) -> str:
        return self._stage_id

    @property
    def remote_enabled(self) -> bool:
        return self._remote_enabled

    @property
    def closed_loop_enabled(self) -> bool:
        return self._closed_loop

    @property
    def max_travel_um(self) -> float:
        return self._max_travel_um

    @max_travel_um.setter
    def max_travel_um(self, limit_um: float) -> None:
        if limit_um <= 0.0 or limit_um > 500.0:
            raise ValueError("max_travel_um must be in (0, 500] um")
        self._max_travel_um = float(limit_um)

    def connect(self) -> None:
        """Open serial port (9600 baud with 19200 fallback) and probe ``rd``."""
        if self._transport is not None:
            self._connected = True
            _ = self.read_position_um()
            return

        if not self._port:
            raise PiezoControllerError("No serial port specified for NV 40/1 CL E")

        candidate_bauds = [self._baudrate]
        for alt in (9600, 19200):
            if alt not in candidate_bauds:
                candidate_bauds.append(alt)

        last_exc: Exception | None = None
        for baud in candidate_bauds:
            ser: serial.Serial | None = None
            try:
                ser = serial.Serial(
                    port=self._port,
                    baudrate=baud,
                    bytesize=serial.EIGHTBITS,
                    parity=serial.PARITY_NONE,
                    stopbits=serial.STOPBITS_ONE,
                    xonxoff=True,
                    rtscts=False,
                    dsrdtr=False,
                    timeout=0.35,
                    write_timeout=0.35,
                )
                self._transport = ser
                self._connected = True
                _ = self.read_position_um()
                self._baudrate = baud
                return
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                self._connected = False
                self._transport = None
                if ser is not None and ser.is_open:
                    with contextlib.suppress(Exception):
                        ser.close()

        raise PiezoControllerError(
            f"Could not connect to NV 40/1 CL E on {self._port}: {last_exc}"
        )

    def close(self) -> None:
        """Release remote lock back to manual front-panel knob and close port."""
        if self.is_connected and self._remote_enabled:
            with contextlib.suppress(Exception):
                self.release_to_manual_knob()
        if self._transport is not None and self._owns_transport:
            with contextlib.suppress(Exception):
                self._transport.close()
        self._connected = False
        self._remote_enabled = False

    def _clean_reply(self, raw_bytes: bytes) -> str:
        text = raw_bytes.decode("ascii", errors="ignore")
        cleaned = text.replace("\x11", "").replace("\x13", "").strip()
        lower = cleaned.lower()
        if lower.startswith("err"):
            parts = lower.split(",")
            code = -1
            if len(parts) >= 2:
                with contextlib.suppress(ValueError):
                    code = int(parts[1].strip())
            msg = _NV40_ERROR_CODES.get(code, f"NV 40/1 CL E error: {cleaned}")
            raise PiezoControllerError(msg)
        return cleaned

    def _send_command(self, cmd: str, expect_reply: bool = False) -> str:
        if not self.is_connected or self._transport is None:
            raise PiezoControllerError("NV 40/1 CL E is not connected")

        with contextlib.suppress(Exception):
            self._transport.reset_input_buffer()

        payload = (cmd.strip() + "\r").encode("ascii")
        self._transport.write(payload)

        if not expect_reply:
            # Drain any immediate echo/error acknowledgement if buffered
            if self._poll_interval_s > 0.0:
                time.sleep(min(0.015, self._poll_interval_s))
            waiting = getattr(self._transport, "in_waiting", 0)
            if waiting > 0:
                raw = self._transport.read(waiting)
                return self._clean_reply(raw)
            return ""

        raw_line = self._transport.read_until(b"\r")
        # Also consume trailing \n or XON if queued
        waiting = getattr(self._transport, "in_waiting", 0)
        if waiting > 0:
            raw_line += self._transport.read(waiting)
        reply = self._clean_reply(raw_line)
        if not reply:
            raise PiezoControllerError(
                f"Timeout waiting for reply to '{cmd}' from NV 40/1 CL E"
            )
        return reply

    @staticmethod
    def _parse_rd_value(reply: str) -> float:
        """Parse ``rd,12.34`` or ``12.34`` response string into float um."""
        tokens = [t.strip() for t in reply.replace("\n", ",").split(",") if t.strip()]
        for tok in reversed(tokens):
            if tok.lower() == "rd":
                continue
            try:
                val = float(tok)
                if np.isfinite(val):
                    return val
            except ValueError:
                continue
        raise PiezoControllerError(f"Unrecognized NV 40/1 CL E rd response: {reply!r}")

    def read_position_um(self) -> float:
        """Query live sensor position via ``rd\\r``."""
        reply = self._send_command("rd", expect_reply=True)
        return self._parse_rd_value(reply)

    def enable_remote_bumpless(self, closed_loop: bool = True) -> float:
        """Sync setpoint to current ``rd`` reading BEFORE locking remote ``i1``."""
        current_um = self.read_position_um()
        safe_um = float(np.clip(current_um, 0.0, self._max_travel_um))
        self._send_command("cl" if closed_loop else "ol", expect_reply=False)
        self._closed_loop = bool(closed_loop)
        self._send_command("i1", expect_reply=False)
        self._remote_enabled = True
        self._send_command(f"wr,{safe_um:.3f}", expect_reply=False)
        return self.read_position_um()

    def release_to_manual_knob(self) -> None:
        """Send ``i0\\r`` so front-panel DC-LEVEL knob regains local control."""
        self._send_command("i0", expect_reply=False)
        self._remote_enabled = False

    def move_to_um(
        self,
        target_um: float,
        settle_tol_um: float = 0.03,
        timeout_s: float = 0.50,
    ) -> float:
        """Command clamped target in um and poll ``rd`` until settled."""
        if not self._remote_enabled:
            self.enable_remote_bumpless(closed_loop=True)

        clamped_um = float(np.clip(float(target_um), 0.0, self._max_travel_um))
        tol = max(float(settle_tol_um), 0.002)
        self._send_command(f"wr,{clamped_um:.3f}", expect_reply=False)

        deadline = time.monotonic() + max(float(timeout_s), 0.01)
        meas_um = self.read_position_um()
        while abs(meas_um - clamped_um) > tol and time.monotonic() < deadline:
            if self._poll_interval_s > 0.0:
                time.sleep(self._poll_interval_s)
            meas_um = self.read_position_um()
        return meas_um
