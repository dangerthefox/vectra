"""Repeated synchronized shared-marker multi-camera extrinsic calibration wizard."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import re
import time

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton,
    QDoubleSpinBox, QVBoxLayout,
)

from vectra.calibration.charuco import ArucoMarkerConfig, CameraIntrinsics
from vectra.calibration.extrinsics import (
    BoardPose, average_relative_extrinsics, relative_extrinsics,
)
from vectra.calibration.profile import CalibrationProfile, CameraCalibration, save_profile
from vectra.cameras.preview import CameraPreviewWorker


class ExtrinsicsWizardDialog(QDialog):
    """Collect repeated synchronized marker poses and validate camera geometry."""

    packet_received = Signal(str, object)
    camera_state_received = Signal(str, str)
    camera_error_received = Signal(str)

    MINIMUM_CAPTURES = 8
    MAX_FRAME_SKEW_MS = 80.0
    MAX_FRAME_AGE_MS = 500.0

    def __init__(self, cameras: list[tuple[str, int | str, str, str | None]],
                 output_dir: Path, parent=None):
        super().__init__(parent)
        if len(cameras) < 2:
            raise ValueError("Extrinsic calibration requires at least two cameras.")
        self.cameras = cameras
        self.output_dir = Path(output_dir)
        self.marker_config = ArucoMarkerConfig()
        dictionary = cv2.aruco.getPredefinedDictionary(self.marker_config.dictionary_id)
        self.detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
        self.latest_packets = {}
        self.preview_labels: dict[str, QLabel] = {}
        self.workers = []
        self.intrinsics = {}
        self.intrinsics_paths = {}
        self.pose_samples: list[dict[str, BoardPose]] = []
        self.last_capture_sequences: dict[str, int] = {}
        self.marker_visible: dict[str, bool] = {}
        self.packet_received.connect(self._store_packet)
        self.camera_state_received.connect(self._update_status)

        for camera_id, _source, name, _fingerprint in cameras:
            safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_") or "camera"
            suggested = self.output_dir / f"{safe}_intrinsics.json"
            selected, _ = QFileDialog.getOpenFileName(
                self, f"Choose {name} Intrinsics", str(suggested),
                "JSON calibration (*.json);;All files (*.*)",
            )
            if not selected:
                raise ValueError(f"No intrinsic calibration selected for {name}.")
            path = Path(selected)
            profile = CameraIntrinsics.load_json(path)
            self.intrinsics_paths[camera_id] = path
            self.intrinsics[camera_id] = (
                np.asarray(profile.camera_matrix, dtype=float),
                np.asarray(profile.distortion_coefficients, dtype=float),
                (int(profile.image_width), int(profile.image_height)),
            )

        self.setWindowTitle("Vectra · Multi-Camera Extrinsics")
        self.resize(1100, 760)
        layout = QVBoxLayout(self)

        preview_row = QHBoxLayout()
        preview_row.setSpacing(10)
        for camera_id, _source, name, _fingerprint in cameras:
            preview_panel = QVBoxLayout()
            preview_title = QLabel(name)
            preview_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
            preview_title.setStyleSheet("font-weight: 600; color: #d8e0eb;")
            preview_panel.addWidget(preview_title)
            preview = QLabel("Connecting…")
            preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
            preview.setMinimumSize(320, 220)
            preview.setStyleSheet(
                "background: #090b0e; color: #aab2c0; "
                "border: 1px solid #303946; border-radius: 4px;"
            )
            self.preview_labels[camera_id] = preview
            preview_panel.addWidget(preview, 1)
            preview_row.addLayout(preview_panel, 1)
        layout.addLayout(preview_row, 1)

        marker_size_row = QHBoxLayout()
        marker_size_row.addWidget(QLabel("ArUco marker side length:"))
        self.marker_length_input = QDoubleSpinBox()
        self.marker_length_input.setRange(0.1, 200.0)
        self.marker_length_input.setDecimals(2)
        self.marker_length_input.setSingleStep(0.25)
        self.marker_length_input.setSuffix(" in")
        self.marker_length_input.setValue(self.marker_config.marker_length * 39.37007874015748)
        self.marker_length_input.setToolTip(
            "Measure the black ArUco square itself, outside edge to outside edge."
        )
        self.marker_length_input.valueChanged.connect(self._update_marker_config)
        marker_size_row.addWidget(self.marker_length_input)
        marker_size_row.addStretch(1)
        layout.addLayout(marker_size_row)

        self.instructions = QLabel()
        self.instructions.setWordWrap(True)
        self._update_marker_config(self.marker_length_input.value())
        layout.addWidget(self.instructions)
        self.diagnostics = QLabel("Camera diagnostics: waiting for live frames…")
        self.diagnostics.setWordWrap(True)
        self.diagnostics.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.diagnostics.setStyleSheet(
            "background: #151b24; color: #d8e0eb; padding: 8px; "
            "border: 1px solid #303946; border-radius: 4px;"
        )
        layout.addWidget(self.diagnostics)

        self.status = QLabel("Connecting to cameras…")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.camera_error_received.connect(self.status.setText)
        self.diagnostics_timer = QTimer(self)
        self.diagnostics_timer.setInterval(350)
        self.diagnostics_timer.timeout.connect(self._refresh_diagnostics)
        self.diagnostics_timer.start()

        actions = QHBoxLayout()
        self.capture_button = QPushButton(f"Capture Pose (0/{self.MINIMUM_CAPTURES})")
        self.capture_button.clicked.connect(self.capture_pose)
        self.capture_button.setEnabled(False)
        actions.addWidget(self.capture_button)
        self.save_button = QPushButton("Validate & Save Calibration")
        self.save_button.clicked.connect(self.save_calibration)
        self.save_button.setEnabled(False)
        actions.addWidget(self.save_button)
        board_button = QPushButton("Save Marker PNG")
        board_button.clicked.connect(self.save_board)
        actions.addWidget(board_button)
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.accept)
        actions.addWidget(close_button)
        layout.addLayout(actions)

        for camera_id, source, name, fingerprint in cameras:
            worker = CameraPreviewWorker(source, self, sha256_fingerprint=fingerprint)
            worker.frame_packet_ready.connect(
                lambda packet, key=camera_id: self.packet_received.emit(key, packet)
            )
            worker.connection_changed.connect(
                lambda state, key=name: self.camera_state_received.emit(key, state)
            )
            worker.error_occurred.connect(self.camera_error_received.emit)
            self.workers.append(worker)
            worker.start()

    def _store_packet(self, camera_id, packet):
        self.latest_packets[camera_id] = packet
        preview = self.preview_labels.get(camera_id)
        if preview is not None and packet.frame is not None and packet.frame.size:
            frame = packet.frame
            height, width = frame.shape[:2]
            image = QImage(
                frame.data, width, height, frame.strides[0],
                QImage.Format.Format_BGR888,
            ).copy()
            preview.setPixmap(QPixmap.fromImage(image).scaled(
                preview.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))
        ready = len(self.latest_packets)
        self.capture_button.setEnabled(ready == len(self.cameras))
        if ready < len(self.cameras):
            self.status.setText(f"Waiting for frames · {ready}/{len(self.cameras)} cameras")

    def _refresh_diagnostics(self):
        """Show live marker visibility, frame age, and host-arrival skew."""
        now_ns = time.monotonic_ns()
        lines = ["LIVE CALIBRATION CHECKS"]
        stamps = []
        ready = 0
        self.marker_visible = {}
        for camera_id, _source, name, _fingerprint in self.cameras:
            packet = self.latest_packets.get(camera_id)
            if packet is None or packet.frame is None:
                lines.append(f"{name}: NO FRAME — check the IP Webcam stream/connection")
                continue
            ready += 1
            age_ms = max(0.0, (now_ns - packet.timestamp_ns) / 1_000_000.0)
            stamps.append(packet.timestamp_ns)
            frame = packet.frame
            try:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                _corners, marker_ids, _ = self.detector.detectMarkers(gray)
                found = marker_ids is not None and self.marker_config.marker_id in marker_ids.reshape(-1)
                marker_text = (
                    f"MARKER ID {self.marker_config.marker_id} VISIBLE"
                    if found else f"MARKER ID {self.marker_config.marker_id} NOT FOUND"
                )
            except cv2.error:
                marker_text = "MARKER CHECK FAILED"
            freshness = "FRESH" if age_ms <= self.MAX_FRAME_AGE_MS else "STALE"
            self.marker_visible[camera_id] = bool(found and age_ms <= self.MAX_FRAME_AGE_MS)
            lines.append(
                f"{name}: {marker_text} · frame {frame.shape[1]}×{frame.shape[0]} · "
                f"{freshness} ({age_ms:.0f} ms old)"
            )
        if len(stamps) == len(self.cameras):
            skew_ms = (max(stamps) - min(stamps)) / 1_000_000.0
            sync = "WITHIN LIMIT" if skew_ms <= self.MAX_FRAME_SKEW_MS else "OVER LIMIT"
            lines.append(
                f"Pair skew: {skew_ms:.1f} ms — {sync} "
                f"(capture limit {self.MAX_FRAME_SKEW_MS:.0f} ms; PC receive-time, not sensor sync)"
            )
        else:
            lines.append(f"Pair skew: unavailable · frames ready {ready}/{len(self.cameras)}")
        lines.append(
            f"Accepted poses: {len(self.pose_samples)}/{self.MINIMUM_CAPTURES} · "
            "keep phones fixed; move the marker between captures"
        )
        lines.append("The complete black marker border must be visible in every camera.")
        self.diagnostics.setText("\n".join(lines))
        fresh_all = ready == len(self.cameras) and all(
            self.marker_visible.get(camera_id, False) for camera_id, *_ in self.cameras
        )
        within_skew = len(stamps) == len(self.cameras) and (
            max(stamps) - min(stamps)
        ) / 1_000_000.0 <= self.MAX_FRAME_SKEW_MS
        self.capture_button.setEnabled(fresh_all and within_skew)

    def _update_status(self, name, state):
        self.status.setText(f"{name}: {state}")

    def _update_marker_config(self, inches: float) -> None:
        """Apply the user-measured marker side length to every extrinsic solve."""
        marker_length_m = float(inches) / 39.37007874015748
        self.marker_config = ArucoMarkerConfig(
            marker_length=marker_length_m,
            marker_id=self.marker_config.marker_id,
            dictionary_id=self.marker_config.dictionary_id,
        )
        if hasattr(self, "instructions"):
            self.instructions.setText(
                f"Keep both cameras fixed. Show the same {float(inches):.2f} in "
                "ArUco marker to every camera. Measure the black square itself, "
                "outside edge to outside edge. Capture it in at least 8 different "
                "positions and angles across the shared tracking area. Move the "
                "marker between captures; do not move the cameras. Each capture is "
                f"accepted only when camera frame timestamps are within "
                f"{self.MAX_FRAME_SKEW_MS:.0f} ms."
            )

    def _scaled_intrinsics(self, camera_id, frame):
        matrix, distortion, (cal_width, cal_height) = self.intrinsics[camera_id]
        height, width = frame.shape[:2]
        if cal_width <= 0 or cal_height <= 0:
            raise ValueError(f"Invalid intrinsic image size for {camera_id}.")
        old_aspect = cal_width / cal_height
        new_aspect = width / height
        if abs(old_aspect - new_aspect) / old_aspect > 0.01:
            raise ValueError(
                f"{camera_id}: live frame aspect ratio {new_aspect:.4f} does not match "
                f"intrinsic calibration {old_aspect:.4f}. Recalibrate at the stream's "
                "actual aspect ratio and orientation."
            )
        scaled = matrix.copy()
        scaled[0, :] *= width / cal_width
        scaled[1, :] *= height / cal_height
        return scaled, distortion

    def capture_pose(self):
        if len(self.latest_packets) != len(self.cameras):
            self.status.setText("Waiting for a fresh frame from every camera.")
            return
        packets = {camera_id: self.latest_packets[camera_id] for camera_id, *_ in self.cameras}
        now_ns = time.monotonic_ns()
        stale = [camera_id for camera_id, packet in packets.items()
                 if (now_ns - packet.timestamp_ns) / 1_000_000.0 > self.MAX_FRAME_AGE_MS]
        if stale:
            self.status.setText(
                "Capture rejected: stale camera frame(s) from " + ", ".join(stale)
                + ". Wait for fresh frames from every camera."
            )
            return
        if any(
            packet.sequence <= self.last_capture_sequences.get(camera_id, 0)
            for camera_id, packet in packets.items()
        ):
            self.status.setText("Waiting for a new frame from every camera before the next capture.")
            return
        stamps = [packet.timestamp_ns for packet in packets.values()]
        skew_ms = (max(stamps) - min(stamps)) / 1_000_000.0
        if skew_ms > self.MAX_FRAME_SKEW_MS:
            self.status.setText(
                f"Capture rejected: camera frame skew is {skew_ms:.1f} ms "
                f"(limit {self.MAX_FRAME_SKEW_MS:.0f} ms). Wait for synchronized frames."
            )
            return

        board_poses = {}
        try:
            for camera_id, _source, name, _fingerprint in self.cameras:
                frame = packets[camera_id].frame
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                marker_corners, marker_ids, _ = self.detector.detectMarkers(gray)
                if marker_ids is None:
                    raise ValueError(
                        f"MARKER NOT VISIBLE in {name}: show the complete black square and all four borders."
                    )
                matches = [
                    index for index, marker_id in enumerate(marker_ids.reshape(-1))
                    if int(marker_id) == self.marker_config.marker_id
                ]
                if not matches:
                    raise ValueError(
                        f"WRONG/UNREADABLE MARKER in {name}: expected ArUco ID "
                        f"{self.marker_config.marker_id}; check glare, blur and full border visibility."
                    )
                image_points = np.asarray(
                    marker_corners[matches[0]], dtype=np.float32
                ).reshape(4, 2)
                matrix, distortion = self._scaled_intrinsics(camera_id, frame)
                ok, rvec, tvec = cv2.solvePnP(
                    self.marker_config.object_corners(), image_points,
                    matrix, distortion, flags=cv2.SOLVEPNP_IPPE_SQUARE,
                )
                if not ok or float(tvec.reshape(3)[2]) <= 0:
                    raise ValueError(f"Could not obtain a valid front-facing marker pose in {name}.")
                rotation, _ = cv2.Rodrigues(rvec)
                board_poses[camera_id] = BoardPose(rotation, tvec.reshape(3))

            reference = self.cameras[0][0]
            relative = relative_extrinsics(board_poses, reference)
            self.pose_samples.append(relative)
            self.last_capture_sequences = {
                camera_id: packet.sequence for camera_id, packet in packets.items()
            }
        except (ValueError, cv2.error) as error:
            self.status.setText(f"Capture rejected: {error}")
            return

        count = len(self.pose_samples)
        self.capture_button.setText(f"Capture Pose ({count}/{self.MINIMUM_CAPTURES})")
        self.save_button.setEnabled(count >= self.MINIMUM_CAPTURES)
        self.status.setText(
            f"Accepted pose {count}/{self.MINIMUM_CAPTURES} · frame skew {skew_ms:.1f} ms. "
            "Move the marker to a different position and tilt it before the next capture."
        )

    def save_board(self):
        selected, _ = QFileDialog.getSaveFileName(
            self, "Save Single ArUco Marker", str(self.output_dir / "aruco_marker_0.png"),
            "PNG image (*.png);;All files (*.*)",
        )
        if not selected:
            return
        destination = Path(selected)
        if destination.suffix.lower() != ".png":
            destination = destination.with_suffix(".png")
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            self.marker_config.save_image(destination)
        except OSError as error:
            QMessageBox.critical(self, "Could not save marker", str(error))
            return
        self.status.setText(f"Printable marker saved: {destination}")

    def save_calibration(self):
        if len(self.pose_samples) < self.MINIMUM_CAPTURES:
            self.status.setText(f"Capture at least {self.MINIMUM_CAPTURES} marker poses first.")
            return
        reference = self.cameras[0][0]
        try:
            poses, diagnostics = average_relative_extrinsics(
                self.pose_samples, reference, minimum_samples=6,
            )
            camera_profiles = {
                camera_id: CameraCalibration(
                    intrinsics=CameraIntrinsics.load_json(self.intrinsics_paths[camera_id]),
                    rotation_matrix=poses[camera_id].rotation.astype(float).tolist(),
                    translation_vector=poses[camera_id].translation.astype(float).tolist(),
                )
                for camera_id, *_ in self.cameras
            }
            profile = CalibrationProfile(
                name="Vectra Studio",
                board_config={
                    "type": "single_aruco_marker_multi_pose",
                    **asdict(self.marker_config),
                    "captures": len(self.pose_samples),
                },
                cameras=camera_profiles,
            )
            selected, _ = QFileDialog.getSaveFileName(
                self, "Save Multi-Camera Calibration",
                str(self.output_dir / "studio_multicamera.json"),
                "JSON calibration (*.json);;All files (*.*)",
            )
            if not selected:
                return
            destination = Path(selected)
            if destination.suffix.lower() != ".json":
                destination = destination.with_suffix(".json")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination = save_profile(profile, destination)
        except (ValueError, RuntimeError, OSError, cv2.error) as error:
            QMessageBox.critical(self, "Calibration validation failed", str(error))
            return

        details = []
        for camera_id, stats in diagnostics.items():
            if camera_id == reference:
                continue
            details.append(
                f"{camera_id}: {int(stats['samples_used'])} accepted, "
                f"{int(stats['samples_rejected'])} rejected · "
                f"{stats['translation_spread_m']:.3f} m translation spread · "
                f"{stats['rotation_spread_deg']:.2f}° rotation spread"
            )
        QMessageBox.information(
            self, "Multi-camera calibration saved",
            f"Reference camera: {reference}\nCaptures: {len(self.pose_samples)}\n"
            + "\n".join(details) + f"\n\n{destination}",
        )
        self.status.setText(f"Validated multi-pose calibration saved: {destination}")

    def closeEvent(self, event):
        self.diagnostics_timer.stop()
        for worker in self.workers:
            worker.stop()
        super().closeEvent(event)
