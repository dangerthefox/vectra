"""Interactive per-camera ArUco intrinsic calibration dialog."""
from __future__ import annotations
from pathlib import Path
import re

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton,
    QProgressBar, QVBoxLayout
)

from vectra.calibration.charuco import ArucoMarkerConfig
from vectra.calibration.quality_session import QualityAwareArucoMarkerCalibrationSession
from vectra.cameras.preview import CameraPreviewWorker


class CalibrationWizardDialog(QDialog):
    """Capture views of one ArUco marker from a live camera and save intrinsics."""
    def __init__(self, source: int | str, camera_name: str, output_dir: Path,
                 parent=None, sha256_fingerprint: str | None = None,
                 preview_worker: CameraPreviewWorker | None = None):
        super().__init__(parent)
        self.source=source
        self.camera_name=camera_name
        self.output_dir=Path(output_dir)
        self.session=QualityAwareArucoMarkerCalibrationSession(ArucoMarkerConfig())
        self._last_frame=None
        self._last_corner_count = 0
        self.setWindowTitle(f"Vectra · Calibrate {camera_name}")
        self.resize(900,650)
        layout=QVBoxLayout(self)
        self.preview=QLabel("Connecting to camera…")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(640,360)
        self.preview.setStyleSheet("background:#090b0e;color:#aab2c0;")
        layout.addWidget(self.preview,1)
        self.connection_status=QLabel("Connecting to camera…")
        self.connection_status.setStyleSheet("color:#9aa7b8;font-weight:600;")
        layout.addWidget(self.connection_status)
        self.status=QLabel("Show the single ArUco marker clearly. Marker ID 0 · 4x4_50 dictionary · 20 cm physical side length. Capture at least 10 views with varied tilt, distance, and position.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.detection_status=QLabel("Single-marker detection: waiting for frames")
        self.detection_status.setStyleSheet("color:#aab2c0;")
        layout.addWidget(self.detection_status)
        self.quality_status=QLabel("Camera quality: waiting for frames")
        self.quality_status.setWordWrap(True)
        self.quality_status.setStyleSheet("color:#aab2c0;")
        layout.addWidget(self.quality_status)
        self.progress=QProgressBar()
        self.progress.setRange(0,10)
        self.progress.setValue(0)
        self.progress.setFormat("Calibration views: %v / 10 minimum")
        layout.addWidget(self.progress)
        self.sample_details=QLabel("No views captured · Minimum 10 views · Print marker square at exactly 20 cm · Keep camera resolution unchanged")
        self.sample_details.setWordWrap(True)
        self.sample_details.setStyleSheet("color:#8793a3;")
        layout.addWidget(self.sample_details)
        actions=QHBoxLayout()
        self.capture_button=QPushButton("Capture Marker View")
        self.capture_button.clicked.connect(self.capture_sample)
        actions.addWidget(self.capture_button)
        self.clear_button=QPushButton("Clear Captures")
        self.clear_button.setEnabled(False)
        self.clear_button.clicked.connect(self.clear_samples)
        actions.addWidget(self.clear_button)
        board_button=QPushButton("Save Single ArUco Marker PNG")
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
        self.worker.connection_changed.connect(self.connection_status.setText)
        if self._owns_worker:
            self.worker.start()

    def store_frame(self, frame) -> None:
        self._last_frame=frame
        if frame is None or frame.size == 0:
            return
        overlay=frame.copy()
        try:
            marker_corners, marker_ids, marker_overlay_corners, marker_overlay_ids = (
                self.session.detect_frame(frame)
            )
            marker_count = 0 if marker_ids is None else len(marker_ids)
            quality = self.session.last_quality
            if quality is not None:
                color = "#7bd88f" if quality.status == "good" else "#e5bd65" if quality.status in ("fair", "poor") else "#ff6b6b"
                details = " · ".join(quality.reasons)
                self.quality_status.setText(
                    f"Camera quality: {quality.status.upper()} · score {quality.score:.0%} · "
                    f"{quality.width}×{quality.height} · brightness {quality.brightness:.0f} · "
                    f"sharpness {quality.sharpness:.1f} · noise {quality.noise_estimate:.1f}\n{details}"
                )
                self.quality_status.setStyleSheet(f"color:{color};")
            if marker_ids is not None and marker_count:
                cv2.aruco.drawDetectedMarkers(overlay, marker_corners, marker_ids)
            corner_count = marker_count
            self._last_corner_count = corner_count
            height, width = overlay.shape[:2]
            self.detection_status.setText(
                f"Detected {corner_count} matching marker · "
                f"{width} × {height}"
            )
            self.capture_button.setEnabled(
                corner_count >= 1 and quality is not None and quality.usable_for_calibration
            )
            if overlay.ndim == 2:
                overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2RGB)
                image = QImage(
                    overlay.data, width, height, overlay.strides[0],
                    QImage.Format.Format_RGB888
                ).copy()
            else:
                image = QImage(
                    overlay.data, width, height, overlay.strides[0],
                    QImage.Format.Format_BGR888
                ).copy()
            self.preview.setPixmap(QPixmap.fromImage(image).scaled(
                self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            ))
        except cv2.error as error:
            self.detection_status.setText(f"Marker detection error: {error}")

    def show_frame(self, image) -> None:
        self.preview.setPixmap(QPixmap.fromImage(image).scaled(
            self.preview.size(),Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        ))

    def show_error(self, message: str) -> None:
        self.connection_status.setText(message)

    def _refresh_sample_progress(self) -> None:
        count=self.session.sample_count
        self.progress.setValue(min(count,self.session.minimum_views))
        self.progress.setFormat(
            f"Calibration views: {count} / {self.session.minimum_views} minimum"
            if count < self.session.minimum_views else f"Calibration views: {count} · ready to solve"
        )
        self.sample_details.setText(
            f"{count} accepted views · Latest detection: {self._last_corner_count} matching marker · "
            "Move and tilt the marker between captures; avoid repeating the same view."
        )
        self.solve_button.setEnabled(count >= self.session.minimum_views)
        self.clear_button.setEnabled(count > 0)

    def clear_samples(self) -> None:
        if not self.session.sample_count:
            return
        answer=QMessageBox.question(
            self, "Clear calibration views",
            "Discard all captured marker views?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.session.clear()
            self._refresh_sample_progress()
            self.status.setText("Captures cleared. Reposition and tilt the marker before capturing new views.")

    def capture_sample(self) -> None:
        if self._last_frame is None:
            self.status.setText("Waiting for a camera frame.")
            return
        quality = self.session.last_quality
        if quality is None or not quality.usable_for_calibration:
            reasons = " ".join(quality.reasons) if quality is not None else "No quality reading yet."
            self.status.setText(f"Frame rejected by quality checks. {reasons}")
            return
        if self._last_corner_count < 1:
            self.status.setText(
                "The configured marker ID is not visible. Show the marker clearly and try again."
            )
            return
        try:
            count=self.session.add_frame(self._last_frame)
        except ValueError as error:
            QMessageBox.warning(self,"Calibration sample rejected",str(error))
            return
        if count:
            self._refresh_sample_progress()
            quality = self.session.last_quality
            score = f" · quality {quality.score:.0%} ({quality.status})" if quality else ""
            self.status.setText(
                f"Marker view captured{score}. "
                "Change the marker position or angle before the next capture."
            )
        else:
            self.status.setText("The configured marker was not detected. Show it clearly and try again.")

    def save_board(self) -> None:
        selected, _ = QFileDialog.getSaveFileName(
            self, "Save Single ArUco Marker", str(self.output_dir / "aruco_marker_0.png"),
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
            QMessageBox.critical(self,"Could not save marker",str(error))
            return
        self.status.setText(f"Printable marker saved: {destination}. Print the black marker square exactly 20 cm wide.")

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
            (self.worker.connection_changed, self.connection_status.setText),
        ):
            try:
                signal.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        if self._owns_worker:
            self.worker.stop()
        super().closeEvent(event)
