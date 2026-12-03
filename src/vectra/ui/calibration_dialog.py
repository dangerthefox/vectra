"""Interactive per-camera ChArUco intrinsic calibration dialog."""
from __future__ import annotations
from pathlib import Path
import re

import cv2
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout
)

from vectra.calibration.charuco import CharucoBoardConfig, CharucoCalibrationSession
from vectra.cameras.preview import CameraPreviewWorker


class CalibrationWizardDialog(QDialog):
    """Capture ChArUco board views from one live camera and save intrinsics."""
    def __init__(self, source: int | str, camera_name: str, output_dir: Path,
                 parent=None, sha256_fingerprint: str | None = None,
                 preview_worker: CameraPreviewWorker | None = None):
        super().__init__(parent)
        self.source=source
        self.camera_name=camera_name
        self.output_dir=Path(output_dir)
        self.session=CharucoCalibrationSession(CharucoBoardConfig())
        self._last_frame=None
        self.setWindowTitle(f"Vectra · Calibrate {camera_name}")
        self.resize(900,650)
        layout=QVBoxLayout(self)
        self.preview=QLabel("Connecting to camera…")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(640,360)
        self.preview.setStyleSheet("background:#090b0e;color:#aab2c0;")
        layout.addWidget(self.preview,1)
        self.status=QLabel("Show the full ChArUco board and capture at least 5 different views.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        actions=QHBoxLayout()
        self.capture_button=QPushButton("Capture Board View")
        self.capture_button.clicked.connect(self.capture_sample)
        actions.addWidget(self.capture_button)
        board_button=QPushButton("Save Printable Board PNG")
        board_button.clicked.connect(self.save_board)
        actions.addWidget(board_button)
        self.solve_button=QPushButton("Solve & Save Intrinsics")
        self.solve_button.setEnabled(False)
        self.solve_button.clicked.connect(self.solve)
        actions.addWidget(self.solve_button)
        close_button=QPushButton("Close")
        close_button.clicked.connect(self.accept)
        actions.addWidget(close_button)
        layout.addLayout(actions)
        self._owns_worker = preview_worker is None
        self.worker = preview_worker or CameraPreviewWorker(
            source, self, sha256_fingerprint=sha256_fingerprint
        )
        self.worker.frame_ready.connect(self.show_frame)
        self.worker.raw_frame_ready.connect(self.store_frame)
        self.worker.error_occurred.connect(self.show_error)
        self.worker.connection_changed.connect(self.status.setText)
        if self._owns_worker:
            self.worker.start()

    def store_frame(self, frame) -> None:
        self._last_frame=frame

    def show_frame(self, image) -> None:
        self.preview.setPixmap(QPixmap.fromImage(image).scaled(
            self.preview.size(),Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        ))

    def show_error(self, message: str) -> None:
        self.status.setText(message)

    def capture_sample(self) -> None:
        if self._last_frame is None:
            self.status.setText("Waiting for a camera frame.")
            return
        try:
            count=self.session.add_frame(self._last_frame)
        except ValueError as error:
            QMessageBox.warning(self,"Calibration sample rejected",str(error))
            return
        if count:
            self.status.setText(
                f"Captured {count} ChArUco corners · {self.session.sample_count} valid views. "
                "Move the board to a different angle or position before capturing again."
            )
            self.solve_button.setEnabled(self.session.sample_count>=5)
        else:
            self.status.setText("Board not detected clearly enough. Show more of the board and try again.")

    def save_board(self) -> None:
        selected, _ = QFileDialog.getSaveFileName(
            self, "Save ChArUco Board", str(self.output_dir / "charuco_board.png"),
            "PNG image (*.png);;All files (*.*)"
        )
        if not selected:
            return
        destination = Path(selected)
        if destination.suffix.lower() != ".png":
            destination = destination.with_suffix(".png")
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            self.session.config.save_image(destination)
        except OSError as error:
            QMessageBox.critical(self,"Could not save board",str(error))
            return
        self.status.setText(f"Printable board saved: {destination}")

    def solve(self) -> None:
        try:
            profile=self.session.calibrate()
            safe_name=re.sub(r"[^a-zA-Z0-9_-]+","_",self.camera_name).strip("_") or "camera"
            selected, _ = QFileDialog.getSaveFileName(
                self, "Save Camera Intrinsics",
                str(self.output_dir / f"{safe_name}_intrinsics.json"),
                "JSON calibration (*.json);;All files (*.*)"
            )
            if not selected:
                return
            destination = Path(selected)
            if destination.suffix.lower() != ".json":
                destination = destination.with_suffix(".json")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination = profile.save_json(destination)
        except (RuntimeError,ValueError,OSError,cv2.error) as error:
            QMessageBox.critical(self,"Calibration failed",str(error))
            return
        QMessageBox.information(
            self,"Calibration saved",
            f"Saved intrinsics for {self.camera_name}.\n"
            f"Reprojection error: {profile.reprojection_error:.3f} px\n"
            f"Samples: {profile.samples_used}\n\n{destination}"
        )
        self.status.setText(f"Calibration saved · reprojection error {profile.reprojection_error:.3f} px")

    def closeEvent(self,event) -> None:
        for signal, slot in (
            (self.worker.frame_ready, self.show_frame),
            (self.worker.raw_frame_ready, self.store_frame),
            (self.worker.error_occurred, self.show_error),
            (self.worker.connection_changed, self.status.setText),
        ):
            try:
                signal.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        if self._owns_worker:
            self.worker.stop()
        super().closeEvent(event)
