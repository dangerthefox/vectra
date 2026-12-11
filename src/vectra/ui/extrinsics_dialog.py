"""Live shared-board multi-camera extrinsic calibration wizard."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import re

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout

from vectra.calibration.charuco import ArucoMarkerConfig, CameraIntrinsics
from vectra.calibration.camera_quality import assess_frame_quality, prepare_marker_detection_image
from vectra.calibration.extrinsics import BoardPose, relative_extrinsics
from vectra.calibration.profile import CalibrationProfile, CameraCalibration, save_profile
from vectra.cameras.preview import CameraPreviewWorker


class ExtrinsicsWizardDialog(QDialog):
    """Capture one stationary board pose in all cameras and save a shared profile."""
    def __init__(self, cameras: list[tuple[str,int|str,str,str|None]], output_dir: Path, parent=None):
        super().__init__(parent)
        if len(cameras)<2:
            raise ValueError("Extrinsic calibration requires at least two cameras.")
        self.cameras=cameras
        self.output_dir=Path(output_dir)
        self.marker_config=ArucoMarkerConfig()
        self.dictionary=cv2.aruco.getPredefinedDictionary(self.marker_config.dictionary_id)
        self.detector=cv2.aruco.ArucoDetector(self.dictionary, cv2.aruco.DetectorParameters())
        self.latest_frames={}
        self.workers=[]
        self.intrinsics={}
        self.intrinsic_dimensions={}
        self.intrinsics_paths={}
        self.frame_quality={}
        self.captures={}
        for camera_id,_source,name,_fingerprint in cameras:
            safe=re.sub(r"[^a-zA-Z0-9_-]+","_",name).strip("_") or "camera"
            suggested = self.output_dir / f"{safe}_intrinsics.json"
            selected, _ = QFileDialog.getOpenFileName(
                self, f"Choose {name} Intrinsics", str(suggested),
                "JSON calibration (*.json);;All files (*.*)"
            )
            if not selected:
                raise ValueError(f"No intrinsic calibration selected for {name}.")
            path=Path(selected)
            profile=CameraIntrinsics.load_json(path)
            self.intrinsics_paths[camera_id]=path
            self.intrinsic_dimensions[camera_id]=(profile.image_width,profile.image_height)
            self.intrinsics[camera_id]=(np.asarray(profile.camera_matrix,dtype=float),
                                        np.asarray(profile.distortion_coefficients,dtype=float))
        self.setWindowTitle("Vectra · Multi-Camera Extrinsics")
        self.resize(650,260)
        layout=QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Keep the single ArUco marker still and visible to every camera. "
            "Capture one shared marker pose to solve camera positions relative to the first camera."
        ))
        self.status=QLabel("Connecting to cameras…")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        actions=QHBoxLayout()
        self.capture_button=QPushButton("Capture Shared Marker Pose")
        self.capture_button.clicked.connect(self.capture_and_solve)
        self.capture_button.setEnabled(False)
        actions.addWidget(self.capture_button)
        board_button=QPushButton("Save Single Marker PNG")
        board_button.clicked.connect(self.save_board)
        actions.addWidget(board_button)
        close_button=QPushButton("Close")
        close_button.clicked.connect(self.accept)
        actions.addWidget(close_button)
        layout.addLayout(actions)
        for camera_id,source,name,fingerprint in cameras:
            worker=CameraPreviewWorker(source,self,sha256_fingerprint=fingerprint)
            worker.raw_frame_ready.connect(lambda frame,key=camera_id:self._store_frame(key,frame))
            worker.connection_changed.connect(lambda state,key=name:self._update_status(key,state))
            worker.error_occurred.connect(lambda message:self.status.setText(message))
            self.workers.append(worker)
            worker.start()

    def _store_frame(self,camera_id,frame):
        if frame is None or frame.size == 0:
            return
        self.latest_frames[camera_id]=frame
        quality=assess_frame_quality(frame)
        self.frame_quality[camera_id]=quality
        ready=len(self.latest_frames)
        details=[]
        for key,_source,name,_fingerprint in self.cameras:
            item=self.frame_quality.get(key)
            if item is None:
                details.append(f"{name}: waiting")
            else:
                details.append(f"{name}: {item.status} {item.score:.0%}")
        self.status.setText("Camera quality · " + " | ".join(details))
        self.capture_button.setEnabled(
            ready==len(self.cameras)
            and all(item.usable_for_calibration for item in self.frame_quality.values())
        )

    def _update_status(self,name,state):
        self.status.setText(f"{name}: {state}")

    def save_board(self):
        selected, _ = QFileDialog.getSaveFileName(
            self, "Save Single ArUco Marker",
            str(self.output_dir / "aruco_marker_0.png"),
            "PNG image (*.png);;All files (*.*)"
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
            QMessageBox.critical(self,"Could not save board",str(error))
            return
        self.status.setText(f"Printable board saved: {destination}")

    def capture_and_solve(self):
        if len(self.latest_frames)!=len(self.cameras):
            self.status.setText("Waiting for frames from every camera.")
            return
        captures={}
        for camera_id,_source,name,_fingerprint in self.cameras:
            frame=self.latest_frames[camera_id]
            quality=self.frame_quality.get(camera_id)
            if quality is None or not quality.usable_for_calibration:
                reasons=" ".join(quality.reasons) if quality is not None else "No quality reading."
                self.status.setText(f"Capture blocked for {name}: {reasons}")
                return
            height,width=frame.shape[:2]
            expected_width,expected_height=self.intrinsic_dimensions[camera_id]
            if (width,height)!=(expected_width,expected_height):
                self.status.setText(
                    f"{name} frame is {width}×{height}, but its intrinsics were calibrated at "
                    f"{expected_width}×{expected_height}. Use the same camera resolution."
                )
                return
            gray=prepare_marker_detection_image(frame)
            marker_corners,marker_ids,_=self.detector.detectMarkers(gray)
            if marker_ids is None:
                self.status.setText(f"Single ArUco marker not detected in {name}.")
                return
            matches=[i for i,value in enumerate(marker_ids.reshape(-1))
                     if int(value)==self.marker_config.marker_id]
            if not matches:
                self.status.setText(f"Marker ID {self.marker_config.marker_id} not visible in {name}.")
                return
            image_points=np.asarray(marker_corners[matches[0]],dtype=np.float32).reshape(4,2)
            ok,rvec,tvec=cv2.solvePnP(
                self.marker_config.object_corners(),image_points,
                self.intrinsics[camera_id][0],self.intrinsics[camera_id][1],
                flags=cv2.SOLVEPNP_IPPE_SQUARE,
            )
            if not ok:
                self.status.setText(f"Could not solve marker pose in {name}.")
                return
            rotation,_=cv2.Rodrigues(rvec)
            captures[camera_id]=BoardPose(rotation,tvec.reshape(3))
        try:
            reference=self.cameras[0][0]
            poses=relative_extrinsics(captures,reference)
            camera_profiles={
                camera_id:CameraCalibration(
                    intrinsics=CameraIntrinsics.load_json(
                        self.intrinsics_paths[camera_id]
                    ),
                    rotation_matrix=poses[camera_id].rotation.astype(float).tolist(),
                    translation_vector=poses[camera_id].translation.astype(float).tolist(),
                )
                for camera_id,_source,name,_fingerprint in self.cameras
            }
            profile=CalibrationProfile(
                name="Vectra Studio",
                board_config={"type":"single_aruco_marker",**asdict(self.marker_config)},
                cameras=camera_profiles,
            )
            selected, _ = QFileDialog.getSaveFileName(
                self, "Save Multi-Camera Calibration",
                str(self.output_dir / "studio_multicamera.json"),
                "JSON calibration (*.json);;All files (*.*)"
            )
            if not selected:
                return
            destination = Path(selected)
            if destination.suffix.lower() != ".json":
                destination = destination.with_suffix(".json")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination = save_profile(profile, destination)
        except (ValueError,RuntimeError,OSError,cv2.error) as error:
            QMessageBox.critical(self,"Extrinsic calibration failed",str(error))
            return
        QMessageBox.information(
            self,"Multi-camera calibration saved",
            f"Reference camera: {reference}\nCameras calibrated: {len(poses)}\n\n{destination}"
        )
        self.status.setText(f"Saved shared single-marker multi-camera calibration · {len(poses)} cameras")

    def closeEvent(self,event):
        for worker in self.workers:
            worker.stop()
        super().closeEvent(event)
