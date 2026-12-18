"""Hardware abstraction layer for Ocean Optics USB2000+ and NV 40/1 CL E."""

from __future__ import annotations

from src.hardware.base import (
    HardwareError,
    PiezoBackend,
    PiezoControllerError,
    SpectrometerBackend,
    SpectrometerError,
    build_scan_passes,
)
from src.hardware.nv401cle import (
    NV401CLEPiezoDriver,
    list_available_serial_ports,
)
from src.hardware.simulator import (
    VirtualPiezoStage,
    VirtualUSB2000Plus,
    create_virtual_lab_bench,
)
from src.hardware.usb2000plus import (
    USB2000PlusDriver,
    list_seabreeze_devices,
)

__all__ = [
    "HardwareError",
    "NV401CLEPiezoDriver",
    "PiezoBackend",
    "PiezoControllerError",
    "SpectrometerBackend",
    "SpectrometerError",
    "USB2000PlusDriver",
    "VirtualPiezoStage",
    "VirtualUSB2000Plus",
    "build_scan_passes",
    "create_virtual_lab_bench",
    "list_available_serial_ports",
    "list_seabreeze_devices",
]
