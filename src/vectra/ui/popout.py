"""Detachable camera preview window for multi-monitor studio layouts."""
from __future__ import annotations
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QDialog, QLabel, QVBoxLayout


class CameraPopoutWindow(QDialog):
    """Resizable independent preview window fed by a camera worker's frames."""
    def __init__(self, camera_name: str, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle(f"Vectra · {camera_name}")
        self.resize(960,540)
        self.preview=QLabel("Waiting for camera frames…")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(320,180)
        self.preview.setStyleSheet("background:#090b0e;color:#8993a4;")
        layout=QVBoxLayout(self); layout.setContentsMargins(6,6,6,6); layout.addWidget(self.preview)

    def set_frame(self, image: QImage) -> None:
        self.preview.setPixmap(QPixmap.fromImage(image).scaled(
            self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        ))
