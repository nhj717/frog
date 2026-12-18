"""Offscreen PySide6 + PyQtGraph workstation smoke and end-to-end GUI tests."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QCoreApplication, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication

from app.main import main as cli_main
from app.main_window import MainWindow
from src.models import ScanStrategy


def _wait_until(predicate, timeout_s: float = 12.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        QApplication.processEvents()
        if predicate():
            return True
        time.sleep(0.015)
    QApplication.processEvents()
    return bool(predicate())


def test_cli_self_check_and_no_wheel_guard(qapp, tmp_path: Path) -> None:
    """--self-check succeeds and mouse-wheel events never mutate spinboxes."""
    _ = qapp
    assert cli_main(["--self-check"]) == 0

    win = MainWindow(config_path=tmp_path / "ui_cfg.json")
    win.show()
    QApplication.processEvents()

    spin = win.tab_live_frog.spin_dt_fs
    initial_dt = spin.value()
    wheel = QWheelEvent(
        QPointF(5.0, 5.0),
        QPointF(50.0, 50.0),
        QPointF(0.0, 120.0).toPoint(),
        QPointF(0.0, 120.0).toPoint(),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QCoreApplication.sendEvent(spin, wheel)
    QApplication.processEvents()
    assert spin.value() == initial_dt
    win.close()


def test_end_to_end_virtual_scout_live_scan_compressor_and_hdf5(
    qapp, tmp_path: Path
) -> None:
    """Full journey: Dark -> Scout -> Live Scan -> Compressor -> HDF5."""
    _ = qapp
    cfg_file = tmp_path / "frog_cfg.json"
    win = MainWindow(config_path=cfg_file, start_in_simulator=True)
    win.resize(1280, 820)
    win.show()
    QApplication.processEvents()

    # 1. Bumpless remote lock + Park 40 um + Capture Dark
    win._toggle_remote_lock()
    assert win.virtual_piezo is not None and win.virtual_piezo.remote_enabled
    win.park_piezo_mid_range()
    win.capture_dark_frame()
    assert win.hud.lbl_dark_status.text() == "Dark: ACTIVE"

    # 2. Run Zero-Delay Piezo Scout and apply auto-window to Scan tab
    win.start_zero_delay_scout(n_points=25)
    assert _wait_until(
        lambda: win._scout_worker is not None
        and not win._scout_worker.isRunning()
    )
    assert abs(win.scan_config.center_pos_um - 40.0) < 1.2
    win.tab_alignment.btn_apply_window.click()
    QApplication.processEvents()
    assert win.tabs.currentWidget() is win.tab_live_frog

    # 3. Configure fast 64x64 progressive scan with live PCGPA retrieval
    win.tab_live_frog.combo_preset.setCurrentIndex(0)  # Fast Live (64x64)
    win.tab_live_frog.spin_live_iter.setValue(40)
    assert (
        win.tab_live_frog.combo_strategy.currentData()
        == ScanStrategy.PROGRESSIVE.value
    )
    win.start_frog_scan()
    assert _wait_until(
        lambda: win._scan_worker is not None
        and not win._scan_worker.isRunning(),
        timeout_s=15.0,
    )
    QApplication.processEvents()

    assert win._last_retrieval is not None
    ret = win._last_retrieval
    assert ret.metrics.frog_error_g < 0.02
    assert ret.metrics.temporal_fwhm_fs > 55.0  # Broadened by +750 fs^2 GDD

    # 4. Tab 3 Virtual GDD Compressor cancels GDD back near 50 fs transform limit
    win.tabs.setCurrentWidget(win.tab_analysis)
    win.tab_analysis.btn_auto_comp.click()
    QApplication.processEvents()
    comp_fwhm = float(win.tab_analysis.kpi_comp_fwhm.value_text())
    assert 45.0 <= comp_fwhm <= 56.0

    # 5. External 1064 nm OSA fundamental spectrum marginal overlay
    osa_wl = np.linspace(1010.0, 1120.0, 200)
    osa_i = np.exp(-0.5 * ((osa_wl - 1064.0) / 14.1) ** 2)
    win.tab_analysis.set_external_osa_spectrum(osa_wl, osa_i)

    # 6. HDF5 archive save & reload round-trip
    h5_file = tmp_path / "gui_roundtrip.h5"
    win.save_session_hdf5(h5_file)
    assert h5_file.is_file()
    win.load_session_hdf5(h5_file)

    # 7. Clean shutdown releases remote control i0
    v_piezo = win.virtual_piezo
    win.close()
    QApplication.processEvents()
    assert v_piezo is not None and not v_piezo.remote_enabled
