"""Application entry point for the Non-Collinear SHG-FROG Workstation.

Run via ``uv run frog-gui`` or ``uv run python -m app.main``.
Supports ``--config <path>``, ``--hardware`` (attempt physical connect on boot),
and ``--self-check`` (headless import & solver verification without opening UI).
"""

from __future__ import annotations

import argparse
import importlib
import multiprocessing
import sys
from pathlib import Path

from PySide6.QtCore import QLocale
from PySide6.QtWidgets import QApplication

from app.main_window import MainWindow
from app.widgets.no_wheel import install_no_wheel_filter
from src.io_hdf5 import default_user_config_path

__all__ = ["main"]

_APP_NAME = "FROG-Workstation"
_APP_DISPLAY_NAME = "SHG-FROG Ultrafast Pulse Workstation"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="frog-gui",
        description=(
            "Non-Collinear SHG-FROG measurement and live pulse retrieval "
            "workstation (Ocean Optics USB2000+ & piezosystem jena NV 40/1 CLE)."
        ),
    )
    parser.add_argument(
        "--config",
        default=None,
        help="path to a .json configuration file to load/auto-save",
    )
    parser.add_argument(
        "--hardware",
        action="store_true",
        help="attempt physical USB2000+ & NV 40/1 CL E connection at startup",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="verify imports and physics core without launching the Qt event loop",
    )
    return parser.parse_args(argv)


def _set_windows_app_user_model_id() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "mpl.SHG-FROG-Workstation"
        )
    except (OSError, AttributeError):  # pragma: no cover
        pass


def _self_check() -> int:
    failures: list[str] = []
    for mod in (
        "src",
        "src.models",
        "src.physics",
        "src.frog_forward",
        "src.preprocessing",
        "src.retrieval",
        "src.io_hdf5",
        "src.hardware",
        "app",
        "app.theme",
        "app.main_window",
    ):
        try:
            importlib.import_module(mod)
        except Exception as exc:  # noqa: BLE001
            failures.append(f"cannot import {mod}: {exc}")

    if failures:
        for f in failures:
            print(f"self-check FAILED: {f}", file=sys.stderr)
        return 1
    print("self-check OK: all src, hardware, and app modules resolved cleanly")
    return 0


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    args = _parse_args(argv)
    if args.self_check:
        return _self_check()

    QLocale.setDefault(QLocale.c())
    _set_windows_app_user_model_id()
    app = QApplication.instance() or QApplication(
        ["frog-gui"] if argv is not None else sys.argv
    )
    app.setApplicationName(_APP_NAME)
    app.setApplicationDisplayName(_APP_DISPLAY_NAME)
    install_no_wheel_filter(app)

    cfg_path = (
        Path(args.config) if args.config else default_user_config_path()
    )
    window = MainWindow(
        config_path=cfg_path,
        start_in_simulator=not bool(args.hardware),
    )
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
