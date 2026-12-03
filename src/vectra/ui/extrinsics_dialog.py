"""Live shared-board multi-camera extrinsic calibration wizard."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import re

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout

from vectra.calibration.charuco import CharucoBoardConfig, CameraIntrinsics
from vectra.calibration.extrinsics import calibrate_shared_board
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
        self.board_config=CharucoBoardConfig()
        self.board=self.board_config.create_board()
        self.dictionary=cv2.aruco.getPredefinedDictionary(self.board_config.dictionary_id)
        self.latest_frames={}
        self.workers=[]
        self.intrinsics={}
        self.intrinsics_paths={}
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
            self.intrinsics[camera_id]=(np.asarray(profile.camera_matrix,dtype=float),
                                        np.asarray(profile.distortion_coefficients,dtype=float))
        self.setWindowTitle("Vectra · Multi-Camera Extrinsics")
        self.resize(650,260)
        layout=QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Keep the ChArUco board still and visible to every camera. "
            "Capture one shared board pose to solve camera positions relative to the first camera."
        ))
        self.status=QLabel("Connecting to cameras…")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        actions=QHBoxLayout()
        self.capture_button=QPushButton("Capture Shared Board Pose")
        self.capture_button.clicked.connect(self.capture_and_solve)
        self.capture_button.setEnabled(False)
        actions.addWidget(self.capture_button)
        board_button=QPushButton("Save Printable Board")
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
        self.latest_frames[camera_id]=frame
        ready=len(self.latest_frames)
        self.status.setText(f"Latest frames from {ready}/{len(self.cameras)} cameras")
        self.capture_button.setEnabled(ready==len(self.cameras))

    def _update_status(self,name,state):
        self.status.setText(f"{name}: {state}")

    def save_board(self):
        selected, _ = QFileDialog.getSaveFileName(
            self, "Save ChArUco Board",
            str(self.output_dir / "charuco_board.png"),
            "PNG image (*.png);;All files (*.*)"
        )
        if not selected:
            return
        destination = Path(selected)
        if destination.suffix.lower() != ".png":
            destination = destination.with_suffix(".png")
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            self.board_config.save_image(destination)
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
            gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            detector=cv2.aruco.ArucoDetector(self.dictionary)
            marker_corners,marker_ids,_=detector.detectMarkers(gray)
            if marker_ids is None or len(marker_ids)==0:
                self.status.setText(f"ChArUco board not detected in {name}.")
                return
            count,corners,ids=cv2.aruco.interpolateCornersCharuco(
                marker_corners,marker_ids,gray,self.board
            )
            if corners is None or ids is None or int(count)<6:
                self.status.setText(f"Need at least 6 ChArUco corners visible in {name}; found {int(count or 0)}.")
                return
            captures[camera_id]=(corners,ids)
        try:
            reference=self.cameras[0][0]
            poses=calibrate_shared_board(captures,self.intrinsics,self.board,reference)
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
                board_config=asdict(self.board_config),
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
        self.status.setText(f"Saved shared multi-camera calibration · {len(poses)} cameras")

    def closeEvent(self,event):
        for worker in self.workers:
            worker.stop()
        super().closeEvent(event)
