"""Persistent top Hardware HUD: simulator/hardware switch, bumpless sync, ADC bar."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.theme import (
    BORDER_SUBTLE,
    CYAN,
    GREEN,
    PINK,
    RED,
    SURFACE,
    SURFACE_LOW,
    SURFACE_LOWEST,
    TEXT_MUTED,
    TEXT_PRIMARY,
    mono_font_family,
)


class HardwareHud(QFrame):
    """Top persistent hardware telemetry and control ribbon."""

    mode_connect_requested = Signal(bool, str)  # (use_simulator, serial_port)
    refresh_ports_requested = Signal()
    remote_toggle_requested = Signal()
    park_mid_requested = Signal()
    goto_zero_requested = Signal()
    max_travel_changed = Signal(float)
    exposure_changed = Signal(float, int)  # (integration_ms, averages)
    capture_dark_requested = Signal()
    clear_dark_requested = Signal()
    emergency_stop_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._last_adc_color = ""
        self.setStyleSheet(
            f"HardwareHud {{ background-color: {SURFACE_LOW};"
            f" border: 1px solid {BORDER_SUBTLE}; border-radius: 6px; }}"
        )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 6, 10, 6)
        outer.setSpacing(5)

        # Row 1: Backend selection, Serial port, Piezo telemetry & bumpless controls
        row1 = QHBoxLayout()
        row1.setSpacing(8)

        self.lbl_badge = QLabel("● SIMULATOR CL")
        self._style_badge(GREEN)
        row1.addWidget(self.lbl_badge)

        self.combo_mode = QComboBox()
        self.combo_mode.addItems(
            [
                "Virtual Simulator (1064→532 nm)",
                "Hardware (USB2000+ & NV 40/1 CLE)",
            ]
        )
        row1.addWidget(self.combo_mode)

        row1.addWidget(QLabel("Port:"))
        self.combo_port = QComboBox()
        self.combo_port.setEditable(True)
        self.combo_port.setMinimumWidth(105)
        self.combo_port.addItem("AUTO")
        row1.addWidget(self.combo_port)

        self.btn_refresh_ports = QPushButton("Ports")
        self.btn_refresh_ports.setToolTip("Refresh serial / USB-COM ports")
        self.btn_refresh_ports.clicked.connect(self.refresh_ports_requested.emit)
        row1.addWidget(self.btn_refresh_ports)

        self.btn_connect = QPushButton("Connect")
        self.btn_connect.setObjectName("btn_primary")
        self.btn_connect.clicked.connect(self._emit_connect)
        row1.addWidget(self.btn_connect)

        row1.addSpacing(8)

        self.lbl_piezo_pos = QLabel("x = 40.000 µm  |  τ = +0.0 fs")
        self.lbl_piezo_pos.setStyleSheet(
            f"background-color: {SURFACE_LOWEST}; color: {CYAN};"
            f" font-family: '{mono_font_family()}'; font-weight: 700;"
            f" padding: 4px 8px; border-radius: 4px;"
            f" border: 1px solid {BORDER_SUBTLE};"
        )
        row1.addWidget(self.lbl_piezo_pos)

        self.btn_remote = QPushButton("Remote Lock (i1)")
        self.btn_remote.setToolTip(
            "Bumpless handover: syncs setpoint to live rd before asserting i1 "
            "or releases i0 back to front-panel DC-LEVEL knob"
        )
        self.btn_remote.clicked.connect(self.remote_toggle_requested.emit)
        row1.addWidget(self.btn_remote)

        self.btn_park_mid = QPushButton("Park 40 µm")
        self.btn_park_mid.setToolTip(
            "Park piezo at 50% mid-stroke (40.0 µm) for manual M-SDS65 overlap"
        )
        self.btn_park_mid.clicked.connect(self.park_mid_requested.emit)
        row1.addWidget(self.btn_park_mid)

        self.btn_goto_zero = QPushButton("Go τ=0")
        self.btn_goto_zero.setToolTip("Move piezo to calibrated zero-delay x₀")
        self.btn_goto_zero.clicked.connect(self.goto_zero_requested.emit)
        row1.addWidget(self.btn_goto_zero)

        row1.addStretch()

        self.btn_stop = QPushButton("■ STOP")
        self.btn_stop.setObjectName("btn_danger")
        self.btn_stop.clicked.connect(self.emergency_stop_requested.emit)
        row1.addWidget(self.btn_stop)
        outer.addLayout(row1)

        # Row 2: Stage ceiling, Spectrometer exposure, ADC headroom, Dark frame
        row2 = QHBoxLayout()
        row2.setSpacing(8)

        row2.addWidget(QLabel("Max Piezo (µm):"))
        self.spin_max_travel = QDoubleSpinBox()
        self.spin_max_travel.setRange(10.0, 400.0)
        self.spin_max_travel.setDecimals(1)
        self.spin_max_travel.setSingleStep(5.0)
        self.spin_max_travel.setValue(80.0)
        self.spin_max_travel.setToolTip(
            "Closed-loop travel ceiling (80.0 µm for PX 100 SG, 32.0 µm for PX 38 SG)"
        )
        self.spin_max_travel.valueChanged.connect(self.max_travel_changed.emit)
        row2.addWidget(self.spin_max_travel)

        row2.addSpacing(6)
        row2.addWidget(QLabel("Exposure (ms):"))
        self.spin_exposure_ms = QDoubleSpinBox()
        self.spin_exposure_ms.setRange(1.0, 5000.0)
        self.spin_exposure_ms.setDecimals(1)
        self.spin_exposure_ms.setSingleStep(2.0)
        self.spin_exposure_ms.setValue(10.0)
        self.spin_exposure_ms.valueChanged.connect(self._emit_exposure)
        row2.addWidget(self.spin_exposure_ms)

        row2.addWidget(QLabel("Avg:"))
        self.spin_averages = QSpinBox()
        self.spin_averages.setRange(1, 50)
        self.spin_averages.setValue(1)
        self.spin_averages.valueChanged.connect(self._emit_exposure)
        row2.addWidget(self.spin_averages)

        row2.addSpacing(6)
        row2.addWidget(QLabel("ADC Headroom:"))
        self.bar_adc = QProgressBar()
        self.bar_adc.setRange(0, 100)
        self.bar_adc.setValue(0)
        self.bar_adc.setFixedWidth(135)
        self.bar_adc.setFixedHeight(18)
        self.bar_adc.setFormat("0% (0 cts)")
        row2.addWidget(self.bar_adc)

        row2.addSpacing(6)
        self.btn_capture_dark = QPushButton("Capture Dark")
        self.btn_capture_dark.clicked.connect(self.capture_dark_requested.emit)
        row2.addWidget(self.btn_capture_dark)

        self.btn_clear_dark = QPushButton("Clear Dark")
        self.btn_clear_dark.clicked.connect(self.clear_dark_requested.emit)
        row2.addWidget(self.btn_clear_dark)

        self.lbl_dark_status = QLabel("Dark: NONE")
        self.lbl_dark_status.setStyleSheet(
            f"color: {TEXT_MUTED}; font-family: '{mono_font_family()}';"
            " font-size: 10px; font-weight: 600;"
        )
        row2.addWidget(self.lbl_dark_status)

        row2.addStretch()
        self.lbl_spec_id = QLabel("Spec: SIM-USB2+H11050  |  Stage: SIM-116524 X")
        self.lbl_spec_id.setStyleSheet(
            f"color: {TEXT_MUTED}; font-family: '{mono_font_family()}';"
            " font-size: 10px;"
        )
        row2.addWidget(self.lbl_spec_id)
        outer.addLayout(row2)

    def _style_badge(self, color_hex: str) -> None:
        self.lbl_badge.setStyleSheet(
            f"color: {color_hex}; background-color: {SURFACE};"
            f" font-family: '{mono_font_family()}'; font-weight: 800;"
            f" padding: 4px 8px; border-radius: 4px;"
            f" border: 1px solid {color_hex};"
        )

    def _emit_connect(self) -> None:
        use_sim = self.combo_mode.currentIndex() == 0
        port = self.combo_port.currentText().strip()
        self.mode_connect_requested.emit(use_sim, "" if port == "AUTO" else port)

    def _emit_exposure(self) -> None:
        self.exposure_changed.emit(
            float(self.spin_exposure_ms.value()),
            int(self.spin_averages.value()),
        )

    def set_serial_ports(self, ports: list[str]) -> None:
        cur = self.combo_port.currentText()
        self.combo_port.blockSignals(True)
        self.combo_port.clear()
        self.combo_port.addItem("AUTO")
        for p in ports:
            self.combo_port.addItem(p)
        idx = self.combo_port.findText(cur)
        if idx >= 0:
            self.combo_port.setCurrentIndex(idx)
        self.combo_port.blockSignals(False)

    def update_connection_status(
        self,
        connected: bool,
        is_simulator: bool,
        remote_locked: bool,
        spec_serial: str,
        stage_id: str,
    ) -> None:
        if not connected:
            self.lbl_badge.setText("● DISCONNECTED")
            self._style_badge(RED)
        elif is_simulator:
            self.lbl_badge.setText("● SIMULATOR CL")
            self._style_badge(GREEN)
        else:
            self.lbl_badge.setText("● HARDWARE CL")
            self._style_badge(CYAN)

        if remote_locked:
            self.btn_remote.setText("Release Knob (i0)")
            self.btn_remote.setStyleSheet(
                f"border: 1px solid {CYAN}; color: {CYAN};"
            )
        else:
            self.btn_remote.setText("Remote Lock (i1)")
            self.btn_remote.setStyleSheet("")

        self.lbl_spec_id.setText(f"Spec: {spec_serial}  |  Stage: {stage_id}")

    def update_position_readout(self, pos_um: float, delay_fs: float) -> None:
        self.lbl_piezo_pos.setText(
            f"x = {pos_um:6.3f} µm  |  τ = {delay_fs:+6.1f} fs"
        )

    def update_adc_headroom(
        self, peak_counts: float, max_counts: float = 65535.0
    ) -> None:
        pct = int(round(100.0 * min(max(peak_counts / max_counts, 0.0), 1.0)))
        self.bar_adc.setValue(pct)
        self.bar_adc.setFormat(f"{pct}% ({int(round(peak_counts))})")
        if pct >= 97:
            tier = "adc_crit"
        elif pct >= 82:
            tier = "adc_warn"
        else:
            tier = "adc_ok"
        if tier != self._last_adc_color:
            self._last_adc_color = tier
            self.bar_adc.setObjectName(tier)
            st = self.bar_adc.style()
            if st is not None:
                st.unpolish(self.bar_adc)
                st.polish(self.bar_adc)

    def update_dark_status(self, has_dark: bool) -> None:
        if has_dark:
            self.lbl_dark_status.setText("Dark: ACTIVE")
            self.lbl_dark_status.setStyleSheet(
                f"color: {GREEN}; font-family: '{mono_font_family()}';"
                " font-size: 10px; font-weight: 700;"
            )
        else:
            self.lbl_dark_status.setText("Dark: NONE")
            self.lbl_dark_status.setStyleSheet(
                f"color: {TEXT_MUTED}; font-family: '{mono_font_family()}';"
                " font-size: 10px; font-weight: 600;"
            )

    def set_text_primary_hint(self, text: str) -> None:
        self.lbl_spec_id.setText(text)
        self.lbl_spec_id.setStyleSheet(
            f"color: {TEXT_PRIMARY}; font-family: '{mono_font_family()}';"
            f" font-size: 10px; border-bottom: 1px solid {PINK};"
        )
