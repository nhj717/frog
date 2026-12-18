"""Hardware driver protocol tests for NV 40/1 CL E and Ocean Optics USB2000+."""

from __future__ import annotations

from collections import deque

import numpy as np
import pytest

from src.hardware import (
    NV401CLEPiezoDriver,
    PiezoControllerError,
    USB2000PlusDriver,
    build_scan_passes,
)
from src.models import ScanStrategy


class FakeNV40Transport:
    """Deterministic fake RS-232 serial transport mimicking NV 40/1 CL E."""

    def __init__(self, initial_knob_um: float = 43.75) -> None:
        self.is_open = True
        self.commands_sent: list[str] = []
        self.knob_um = initial_knob_um
        self.pos_um = initial_knob_um
        self.target_um = initial_knob_um
        self.remote = False
        self.closed_loop = False
        self._rx_queue: deque[bytes] = deque()
        self.inject_error: str | None = None

    @property
    def in_waiting(self) -> int:
        return sum(len(chunk) for chunk in self._rx_queue)

    def reset_input_buffer(self) -> None:
        self._rx_queue.clear()

    def write(self, data: bytes) -> int:
        cmd = data.decode("ascii").strip("\r\n")
        self.commands_sent.append(cmd)

        if self.inject_error is not None:
            err = self.inject_error
            self.inject_error = None
            self._rx_queue.append(f"\x11{err}\r\n\x13".encode("ascii"))
            return len(data)

        if cmd == "rd":
            # Step 60% of remaining error on each poll to test closed-loop settle
            if self.remote:
                self.pos_um += 0.65 * (self.target_um - self.pos_um)
            reply = f"\x11rd,{self.pos_um:.3f}\r\n"
            self._rx_queue.append(reply.encode("ascii"))
        elif cmd == "i1":
            self.remote = True
            # Hardware quirk simulated: if wr wasn't synced, setpoint starts at 0!
            self.target_um = 0.0
        elif cmd == "i0":
            self.remote = False
            self.knob_um = self.pos_um
        elif cmd == "cl":
            self.closed_loop = True
        elif cmd == "ol":
            self.closed_loop = False
        elif cmd.startswith("wr,"):
            val = float(cmd.split(",")[1])
            if val < 0.0 or val > 80.0:
                self._rx_queue.append(b"err,3\r\n")
            else:
                self.target_um = val
        else:
            self._rx_queue.append(b"err,1\r\n")
        return len(data)

    def read_until(self, expected: bytes = b"\r") -> bytes:
        _ = expected
        if not self._rx_queue:
            return b""
        return self._rx_queue.popleft()

    def read(self, size: int = 1) -> bytes:
        out = bytearray()
        while self._rx_queue and len(out) < size:
            out.extend(self._rx_queue.popleft())
        return bytes(out)

    def close(self) -> None:
        self.is_open = False


def test_nv401cle_bumpless_handover_settling_bounds_and_i0_shutdown() -> None:
    """NV 40/1 CL E syncs rd before i1, polls closed-loop settle, and releases i0."""
    transport = FakeNV40Transport(initial_knob_um=43.750)
    driver = NV401CLEPiezoDriver(
        max_travel_um=80.0,
        transport=transport,
        poll_interval_s=0.0,
    )
    driver.connect()
    assert driver.is_connected

    # Bumpless handover MUST read 43.750 um BEFORE sending i1 and immediately wr,43.750
    synced = driver.enable_remote_bumpless(closed_loop=True)
    assert driver.remote_enabled and driver.closed_loop_enabled
    assert np.isclose(synced, 43.750, atol=1.0e-3)
    i1_idx = transport.commands_sent.index("i1")
    assert "rd" in transport.commands_sent[:i1_idx]
    assert any(
        c.startswith("wr,43.750") for c in transport.commands_sent[i1_idx:]
    )

    # Closed-loop move polls rd multiple times until within settle_tol_um
    rd_before = transport.commands_sent.count("rd")
    settled = driver.move_to_um(18.500, settle_tol_um=0.02, timeout_s=0.5)
    rd_after = transport.commands_sent.count("rd")
    assert abs(settled - 18.500) <= 0.02
    assert (rd_after - rd_before) >= 3

    # Software safety clamp prevents exceeding 80.0 um PX 100 SG ceiling
    clamped = driver.move_to_um(95.0, settle_tol_um=0.02, timeout_s=0.5)
    assert abs(clamped - 80.0) <= 0.02

    # Controller err,1..6 replies raise typed PiezoControllerError
    transport.inject_error = "err,3"
    with pytest.raises(PiezoControllerError, match="err,3"):
        driver.read_position_um()

    # Closing driver guarantees i0 is issued to unlock front-panel knob
    driver.close()
    assert transport.commands_sent[-1] == "i0"
    assert not driver.remote_enabled


class FakeSeabreezeDevice:
    """Mock seabreeze spectrometer tracking stale-frame flush and exposure."""

    serial_number = "USB2+H11050"
    model = "USB2000PLUS"
    integration_time_micros_limits = (1000, 65_000_000)

    def __init__(self) -> None:
        self.micros = 10000
        self.call_count = 0
        self.closed = False

    def integration_time_micros(self, val: int) -> None:
        self.micros = val

    def wavelengths(self) -> np.ndarray:
        return np.linspace(340.0, 1020.0, 2048)

    def intensities(
        self,
        correct_dark_counts: bool = False,
        correct_nonlinearity: bool = False,
    ) -> np.ndarray:
        assert correct_dark_counts and correct_nonlinearity
        self.call_count += 1
        # Frame 1 simulates a motion-blurred stale frame (99999); >=2 are clean (1000)
        val = 9999.0 if self.call_count == 1 else 1000.0
        return np.full(2048, val, dtype=np.float64)

    def close(self) -> None:
        self.closed = True


def test_usb2000plus_stale_frame_flush_and_progressive_pass_partition() -> None:
    """USB2000+ discards motion-blurred stale frame when flush_stale=True."""
    fake = FakeSeabreezeDevice()
    spec = USB2000PlusDriver(device_override=fake)
    spec.connect()
    assert spec.serial_number == "USB2+H11050"
    assert spec.set_integration_time_ms(0.2) == 1.0  # Clamped to 1000 us min
    assert fake.micros == 1000

    # flush_stale=True discards call #1 (9999.0) and averages calls #2 and #3 (1000.0)
    avg_spec = spec.acquire_spectrum(averages=2, flush_stale=True)
    assert fake.call_count == 3
    assert np.allclose(avg_spec, 1000.0)
    spec.close()

    # Verify progressive dyadic passes partition 0..127 monotonically with 0 duplicates
    passes = build_scan_passes(128, ScanStrategy.PROGRESSIVE)
    assert len(passes) == 3
    for p in passes:
        assert np.all(np.diff(p) > 0)
    combined = np.concatenate(passes)
    assert combined.size == 128
    assert np.array_equal(np.sort(combined), np.arange(128))
