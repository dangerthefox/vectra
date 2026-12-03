"""Interactive per-camera ChArUco intrinsic calibration dialog."""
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
        self.status=QLabel("Place the entire board in view. Capture it from several positions and angles.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.detection_status=QLabel("Board detection: waiting for frames")
        self.detection_status.setStyleSheet("color:#aab2c0;")
        layout.addWidget(self.detection_status)
        self.progress=QProgressBar()
        self.progress.setRange(0,5)
        self.progress.setValue(0)
        self.progress.setFormat("Calibration views: %v / 5 minimum")
        layout.addWidget(self.progress)
        self.sample_details=QLabel("No views captured · Minimum 5 views · Keep the camera resolution unchanged")
        self.sample_details.setWordWrap(True)
        self.sample_details.setStyleSheet("color:#8793a3;")
        layout.addWidget(self.sample_details)
        actions=QHBoxLayout()
        self.capture_button=QPushButton("Capture Board View")
        self.capture_button.clicked.connect(self.capture_sample)
        actions.addWidget(self.capture_button)
        self.clear_button=QPushButton("Clear Captures")
        self.clear_button.setEnabled(False)
        self.clear_button.clicked.connect(self.clear_samples)
        actions.addWidget(self.clear_button)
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
        self.worker.connection_changed.connect(self.connection_status.setText)
        if self._owns_worker:
            self.worker.start()

    def store_frame(self, frame) -> None:
        self._last_frame=frame
        if frame is None or frame.size == 0:
            return
        overlay=frame.copy()
        try:
            marker_corners, marker_ids, charuco_corners, charuco_ids = (
                self.session.detect_frame(frame)
            )
            corner_count = 0
            if marker_ids is not None and len(marker_ids):
                cv2.aruco.drawDetectedMarkers(overlay, marker_corners, marker_ids)
            if charuco_corners is not None and charuco_ids is not None:
                corners_array = np.asarray(charuco_corners).reshape(-1, 2)
                ids_array = np.asarray(charuco_ids).reshape(-1)
                # OpenCV 5.1 can return mismatched corner/id arrays from
                # CharucoDetector; draw points ourselves instead of calling
                # drawDetectedCornersCharuco(), which asserts on that mismatch.
                if len(corners_array) == len(ids_array):
                    corner_count = len(ids_array)
                    for point, corner_id in zip(corners_array, ids_array, strict=True):
                        x, y = np.rint(point).astype(int)
                        cv2.circle(overlay, (int(x), int(y)), 5, (0, 220, 255), -1)
                        cv2.putText(
                            overlay, str(int(corner_id)), (int(x) + 6, int(y) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1,
                            cv2.LINE_AA,
                        )
                else:
                    corner_count = 0
            self._last_corner_count = corner_count
            height, width = overlay.shape[:2]
            self.detection_status.setText(
                f"Board detection: {corner_count} ChArUco corners · "
                f"{len(marker_ids) if marker_ids is not None else 0} ArUco markers · "
                f"{width} × {height}"
            )
            if corner_count >= self.session.minimum_corners:
                self.capture_button.setEnabled(True)
            else:
                self.capture_button.setEnabled(False)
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
            self.detection_status.setText(f"Board detection error: {error}")

    def show_frame(self, image) -> None:
        self.preview.setPixmap(QPixmap.fromImage(image).scaled(
            self.preview.size(),Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        ))

    def show_error(self, message: str) -> None:
        self.connection_status.setText(message)

    def _refresh_sample_progress(self) -> None:
        count=self.session.sample_count
        self.progress.setValue(min(count,5))
        self.progress.setFormat(
            f"Calibration views: {count} / 5 minimum"
            if count < 5 else f"Calibration views: {count} · ready to solve"
        )
        self.sample_details.setText(
            f"{count} accepted views · Latest detection: {self._last_corner_count} corners · "
            "Move the board between captures to cover different positions and angles."
        )
        self.solve_button.setEnabled(count >= 5)
        self.clear_button.setEnabled(count > 0)

    def clear_samples(self) -> None:
        if not self.session.sample_count:
            return
        answer=QMessageBox.question(
            self, "Clear calibration views",
            "Discard all captured board views?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.session.clear()
            self._refresh_sample_progress()
            self.status.setText("Captures cleared. Reposition the board and capture new views.")

    def capture_sample(self) -> None:
        if self._last_frame is None:
            self.status.setText("Waiting for a camera frame.")
            return
        if self._last_corner_count < self.session.minimum_corners:
            self.status.setText(
                f"Only {self._last_corner_count} corners detected. "
                f"At least {self.session.minimum_corners} are needed for a useful view."
            )
            return
        try:
            count=self.session.add_frame(self._last_frame)
        except ValueError as error:
            QMessageBox.warning(self,"Calibration sample rejected",str(error))
            return
        if count:
            self._refresh_sample_progress()
            self.status.setText(
                f"View captured with {count} ChArUco corners. "
                "Change the board position or angle before the next capture."
            )
        else:
            self.status.setText("This view was not accepted. Show more of the board and try again.")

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
            (self.worker.connection_changed, self.connection_status.setText),
        ):
            try:
                signal.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        if self._owns_worker:
            self.worker.stop()
        super().closeEvent(event)
