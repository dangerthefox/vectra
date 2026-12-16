"""In-app Nintendo Joy-Con connection and raw IMU monitor."""
from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QListWidget, QMessageBox, QPushButton, QVBoxLayout
)

from vectra.imu.joycon import JoyConIMUReader, discover_joycons


class JoyConDialog(QDialog):
    """Small VECTRA-owned dialog for discovering and monitoring Joy-Cons."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("VECTRA · Joy-Con IMU")
        self.resize(520, 390)
        self._readers: dict[str, JoyConIMUReader] = {}
        self._devices = []
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Pair both controllers in Windows Bluetooth settings first. "
            "Select a Joy-Con below, then connect it to VECTRA."
        ))
        self.device_list = QListWidget()
        layout.addWidget(self.device_list, 1)
        buttons = QHBoxLayout()
        self.scan_button = QPushButton("Scan Bluetooth HID")
        self.scan_button.clicked.connect(self.scan_devices)
        buttons.addWidget(self.scan_button)
        self.connect_button = QPushButton("Connect selected")
        self.connect_button.clicked.connect(self.connect_selected)
        buttons.addWidget(self.connect_button)
        self.disconnect_button = QPushButton("Disconnect all")
        self.disconnect_button.clicked.connect(self.disconnect_all)
        buttons.addWidget(self.disconnect_button)
        layout.addLayout(buttons)
        self.status = QLabel("Not scanned yet")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self.refresh_samples)
        self._timer.start()
        self.scan_devices()

    def scan_devices(self) -> None:
        try:
            self._devices = discover_joycons()
        except RuntimeError as error:
            self.status.setText(str(error))
            self.device_list.clear()
            return
        self.device_list.clear()
        for device in self._devices:
            state = "Connected" if device.side in self._readers else "Available"
            self.device_list.addItem(f"{device.name} · {state} · {device.serial_number or 'No serial'}")
        if not self._devices:
            self.status.setText(
                "No Joy-Cons found. Pair them in Windows Settings → Bluetooth & devices, "
                "then scan again."
            )
        else:
            self.status.setText(f"Found {len(self._devices)} Joy-Con HID device(s).")

    def connect_selected(self) -> None:
        index = self.device_list.currentRow()
        if index < 0 or index >= len(self._devices):
            self.status.setText("Select a Joy-Con first.")
            return
        device = self._devices[index]
        if device.side in self._readers:
            self.status.setText(f"{device.name} is already connected.")
            return
        reader = JoyConIMUReader(device)
        try:
            reader.start()
        except Exception as error:
            QMessageBox.warning(self, "Joy-Con connection failed", str(error))
            return
        self._readers[device.side] = reader
        self.scan_devices()
        self.status.setText(f"Connected to {device.name}; waiting for IMU samples…")

    def refresh_samples(self) -> None:
        lines = []
        for side, reader in self._readers.items():
            sample = reader.latest_sample
            if reader.error:
                lines.append(f"{side.title()}: reader error — {reader.error}")
            elif sample is None:
                lines.append(f"{side.title()}: connected; waiting for sensor report")
            else:
                lines.append(
                    f"{side.title()}: accel {sample.accelerometer} · gyro {sample.gyroscope}"
                )
        if lines:
            self.status.setText("\n".join(lines))

    def disconnect_all(self) -> None:
        for reader in self._readers.values():
            reader.stop()
        self._readers.clear()
        self.scan_devices()
        self.status.setText("All Joy-Cons disconnected.")

    def closeEvent(self, event) -> None:
        self._timer.stop()
        self.disconnect_all()
        super().closeEvent(event)
