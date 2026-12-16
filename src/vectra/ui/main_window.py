"""Main Vectra motion-capture studio workspace."""

import json
import ssl
import time
from pathlib import Path
from datetime import datetime

from PySide6.QtCore import QTimer, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QLineEdit,
    QInputDialog,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSlider,
    QTextEdit,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from loguru import logger

from vectra.cameras.manager import CameraManager
from vectra.cameras.network import (
    NetworkCameraProfile,
    NetworkCameraStore,
    discover_https_certificate_sha256,
    validate_stream_url,
)
from vectra.cameras.preview import CameraPreviewWorker
from vectra.cameras.sync import MultiCameraSynchronizer
from vectra.config import config
from vectra.runtime import DemoTrackingRuntime
from vectra.calibration.profile import load_profile
from vectra.pose.estimator import MediaPipePoseEstimator, PoseEstimator
from vectra.pose.multicam import MultiCameraPoseEngine
from vectra.pose.singlecam import SingleCameraPoseEngine
from vectra.osc.slimevr import SlimeVRVMCStreamer
from vectra.osc.streamer import OSCStreamer
from vectra.pose.worker import PoseTrackingWorker
from vectra.ui.viewport3d import create_viewport
from vectra.ui.popout import CameraPopoutWindow
from vectra.ui.calibration_dialog import CalibrationWizardDialog
from vectra.ui.extrinsics_dialog import ExtrinsicsWizardDialog
from vectra.ui.model_manager import PoseModelManagerDialog
from vectra.ui.joycon_dialog import JoyConDialog


def make_panel(title: str) -> tuple[QFrame, QVBoxLayout]:
    """Create a consistently styled workspace panel."""
    frame = QFrame()
    frame.setObjectName("Panel")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(12, 12, 12, 12)
    layout.setSpacing(10)
    heading = QLabel(title.upper())
    heading.setObjectName("SectionTitle")
    layout.addWidget(heading)
    return frame, layout


def muted(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("Muted")
    label.setWordWrap(True)
    return label


class MainWindow(QMainWindow):
    """Dark studio shell with project, camera, viewport, and inspector panels."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Vectra | Motion Capture Studio")
        self.resize(1600, 950)
        self.setMinimumSize(1100, 700)
        self.camera_manager = CameraManager()
        self._preview_workers: dict[int | str, CameraPreviewWorker] = {}
        self._camera_cards: dict[int | str, tuple[QFrame, QLabel, QPushButton]] = {}
        self._camera_popouts: dict[int | str, CameraPopoutWindow] = {}
        self._recorded_clips: dict[str, str] = {}
        self.project_camera_list: QListWidget | None = None
        self._camera_layout: QVBoxLayout | None = None
        self.network_store = NetworkCameraStore(config.config_dir / "network_cameras.json")
        self.synchronizer = MultiCameraSynchronizer()
        # Camera setups are intentionally opt-in: a fresh app launch starts empty.
        # Network profiles are restored only when the user imports a camera JSON file.
        self._network_profiles: list[NetworkCameraProfile] = []
        self._network_by_url: dict[str, NetworkCameraProfile] = {}
        self._camera_empty: QLabel | None = None
        self.runtime = DemoTrackingRuntime()
        self.slimevr = SlimeVRVMCStreamer()
        self._record_path = None
        self._pose_worker: PoseTrackingWorker | None = None
        self._tracking_monitor: QDialog | None = None
        self._tracking_monitor_status: QLabel | None = None
        self._tracking_monitor_details: QTextEdit | None = None
        self._live_pose_sources: list[int | str] = []
        self._live_camera_ids: dict[int | str, str] = {}
        self._active_calibration_profile = None
        self._tracking_state = "Idle"
        self._pose_model_loaded = False
        self._filter_active = False
        self._camera_connection_states: dict[int | str, str] = {}
        self._last_live_trackers = {}
        default_model = config.models_dir / "yolo11n-pose.pt"
        self._selected_pose_model = str(default_model) if default_model.is_file() else "yolo11n-pose.pt"
        self._selected_pose_engine = "yolo"
        self._playback_frames = []
        self._playback_index = 0
        self._playback_timer = QTimer(self)
        self._playback_timer.setInterval(33)
        self._playback_timer.timeout.connect(self._playback_tick)
        self._build_workspace()
        self._refresh_inspector()
        self.statusBar().showMessage("Ready · Empty camera workspace")

    def _build_workspace(self) -> None:
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(12, 10, 12, 8)
        root_layout.setSpacing(10)

        header = QHBoxLayout()
        brand = QLabel("VECTRA")
        brand.setStyleSheet(
            "font-size: 19pt; font-weight: 800; letter-spacing: 3px; color: #f3f4f6;"
        )
        subtitle = muted("MOTION CAPTURE STUDIO  /  WORKSPACE")
        header.addWidget(brand)
        header.addSpacing(12)
        header.addWidget(subtitle)
        header.addStretch(1)
        self.session_label = QLabel("●  IDLE")
        self.session_label.setStyleSheet("color: #a1a1aa; font-weight: 700;")
        header.addWidget(self.session_label)
        root_layout.addLayout(header)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._project_panel())
        splitter.addWidget(self._camera_panel())
        splitter.addWidget(self._viewport_panel())
        splitter.addWidget(self._inspector_panel())
        splitter.setSizes([190, 280, 750, 280])
        root_layout.addWidget(splitter, 1)
        self.setCentralWidget(root)

    def _refresh_inspector(self) -> None:
        """Reflect live application state instead of static placeholder values."""
        connected = sum(
            state.startswith("Connected") for state in self._camera_connection_states.values()
        )
        camera_total = len(self._camera_cards)
        profile = self._active_calibration_profile
        calibrated = sum(
            camera.rotation_matrix is not None and camera.translation_vector is not None
            for camera in profile.cameras.values()
        ) if profile is not None else 0
        profile_name = profile.name if profile is not None else "None loaded"
        model_name = (
            "MediaPipe Pose" if self._selected_pose_engine == "mediapipe"
            else Path(self._selected_pose_model).name
        )
        model_state = "Loaded" if self._pose_model_loaded else "Not loaded"
        tracked = len(self._last_live_trackers)
        self.inspector_labels["session"].setText(
            f"State: {self._tracking_state} · Cameras streaming: {connected}/{camera_total}"
        )
        self.inspector_labels["calibration"].setText(
            f"Cameras calibrated: {calibrated} · Profile: {profile_name}"
        )
        self.inspector_labels["tracking"].setText(
            f"Pose model: {model_state} · {model_name} · Tracked persons: {tracked}"
        )
        self.inspector_labels["filter"].setText(
            "One-Euro filter: Active" if self._filter_active
            else "One-Euro filter: Waiting for reconstructed pose data"
        )
        osc_state = "Enabled" if self.osc_enabled.isChecked() else "Disabled"
        self.inspector_labels["osc"].setText(
            f"VRChat: {self.osc_host.text()}:{self.osc_port.value()} · {osc_state}"
        )
        if "slimevr" in self.inspector_labels:
            vmc_state = "Enabled" if self.slimevr_enabled.isChecked() else "Disabled"
            self.inspector_labels["slimevr"].setText(
                f"VMC: {self.slimevr_host.text()}:{self.slimevr_port.value()} · {vmc_state}"
            )

    def _on_camera_connection(self, source: int | str, state: str) -> None:
        self._camera_connection_states[source] = state
        self._refresh_inspector()

    def _on_tracking_status(self, message: str) -> None:
        if "pose model ready" in message.lower():
            self._pose_model_loaded = True
        elif "loading pose model" in message.lower():
            self._pose_model_loaded = False
        self._tracking_monitor_message(message)
        self._refresh_inspector()

    def _open_setup_dialog(self) -> None:
        from vectra.ui.setup_dialog import SetupDialog

        dialog = SetupDialog(self)
        if dialog.exec():
            self.statusBar().showMessage("Storage locations saved · restart Vectra to reload model selection")

    def _project_panel(self) -> QFrame:
        panel, layout = make_panel("Project Explorer")
        layout.addWidget(muted("PROJECT"))
        layout.addWidget(QLabel("Untitled Session"))
        self.project_camera_list = QListWidget()
        self.project_camera_list.setObjectName("ProjectCameraList")
        self.project_camera_list.addItem("Cameras · none connected")
        self.project_camera_list.itemDoubleClicked.connect(self._project_camera_activated)
        layout.addWidget(self.project_camera_list, 1)
        export_cameras_button = QPushButton("Export Cameras · JSON")
        export_cameras_button.clicked.connect(self._export_camera_setup)
        layout.addWidget(export_cameras_button)
        import_cameras_button = QPushButton("Import Cameras · JSON")
        import_cameras_button.clicked.connect(self._import_camera_setup)
        layout.addWidget(import_cameras_button)
        configure_button = QPushButton("Configure Storage Paths…")
        configure_button.clicked.connect(self._open_setup_dialog)
        layout.addWidget(configure_button)
        export_button = QPushButton("Open Exports Folder")
        export_button.clicked.connect(self._open_exports_folder)
        layout.addWidget(export_button)
        return panel

    def _camera_panel(self) -> QFrame:
        panel, layout = make_panel("Camera Feeds")
        layout.addWidget(muted("LOCAL DEVICES · USB / UVC"))
        camera_scroll = QScrollArea()
        camera_scroll.setWidgetResizable(True)
        camera_scroll.setFrameShape(QFrame.Shape.NoFrame)
        camera_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        camera_content = QWidget()
        self._camera_layout = QVBoxLayout(camera_content)
        self._camera_layout.setContentsMargins(0, 0, 0, 0)
        self._camera_layout.setSpacing(10)
        self._camera_empty = muted(
            "No cameras discovered yet. Connect a camera, then scan for devices."
        )
        self._camera_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._camera_layout.addWidget(self._camera_empty)
        self._camera_layout.addStretch(1)
        camera_scroll.setWidget(camera_content)
        layout.addWidget(camera_scroll, 1)
        scan_button = QPushButton("Scan for Cameras")
        scan_button.setObjectName("Primary")
        scan_button.clicked.connect(self._scan_cameras)
        layout.addWidget(scan_button)
        network_button = QPushButton("Add Network Camera")
        network_button.clicked.connect(self._add_network_camera)
        layout.addWidget(network_button)
        clip_button = QPushButton("Open Recorded Clip")
        clip_button.clicked.connect(self._open_recorded_clip)
        layout.addWidget(clip_button)
        layout.addWidget(
            muted("Supports RTSP / RTSP-over-TLS and HTTP(S) camera stream URLs.")
        )
        return panel

    def _viewport_panel(self) -> QFrame:
        panel, layout = make_panel("3D Viewport")
        toolbar = QHBoxLayout()
        toolbar.addWidget(muted("WORLD SPACE  ·  METERS"))
        toolbar.addStretch(1)
        toolbar.addWidget(QLabel("Perspective"))
        layout.addLayout(toolbar)

        self.viewport_status = muted("Waiting for reconstructed 3D joints…")
        self.viewport_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.viewport_status)
        self.viewport_widget = create_viewport()
        layout.addWidget(self.viewport_widget, 1)

        timeline, timeline_layout = make_panel("Timeline · Take")
        self.timeline_slider = QSlider(Qt.Orientation.Horizontal)
        self.timeline_slider.setRange(0,0)
        self.timeline_slider.valueChanged.connect(self._seek_playback)
        timeline_layout.addWidget(self.timeline_slider)
        controls = QHBoxLayout()
        rewind = QPushButton("⏮")
        rewind.clicked.connect(self._rewind_playback)
        controls.addWidget(rewind)
        self.play_button = QPushButton("▶")
        self.play_button.clicked.connect(self._toggle_playback)
        controls.addWidget(self.play_button)
        forward = QPushButton("⏭")
        forward.clicked.connect(self._step_playback)
        controls.addWidget(forward)
        controls.addStretch(1)
        self.loop_playback = QCheckBox("Loop")
        controls.addWidget(self.loop_playback)
        controls.addWidget(muted("Recorded takes · JSONL / CSV"))
        timeline_layout.addLayout(controls)
        layout.addWidget(timeline)
        return panel

    def _inspector_panel(self) -> QFrame:
        panel, layout = make_panel("Inspector")
        self.inspector_labels: dict[str, QLabel] = {}
        sections = [
            ("SESSION", "session", "State: Idle"),
            ("CALIBRATION", "calibration", "No calibration profile loaded"),
            ("TRACKING", "tracking", "Pose model: Not loaded"),
            ("FILTER", "filter", "One-Euro filter: Waiting for pose data"),
            ("VRCHAT OSC", "osc", "Target: 127.0.0.1:9000 · Disabled"),
            ("SLIMEVR VMC", "slimevr", "VMC: 127.0.0.1:39540 · Disabled"),
        ]
        for heading, key, initial in sections:
            group, group_layout = make_panel(heading)
            detail = muted(initial)
            self.inspector_labels[key] = detail
            group_layout.addWidget(detail)
            layout.addWidget(group)
        layout.addStretch(1)
        calibration_button = QPushButton("ArUco Calibration Wizard")
        calibration_button.clicked.connect(self._open_calibration_wizard)
        layout.addWidget(calibration_button)
        extrinsics_button = QPushButton("Multi-Camera Extrinsics Wizard")
        extrinsics_button.clicked.connect(self._open_extrinsics_wizard)
        layout.addWidget(extrinsics_button)
        model_button = QPushButton("Pose Model Manager · Download YOLO")
        model_button.clicked.connect(self._open_pose_model_manager)
        layout.addWidget(model_button)
        joycon_button = QPushButton("Joy-Con IMU Setup")
        joycon_button.clicked.connect(self._open_joycon_dialog)
        layout.addWidget(joycon_button)
        layout.addWidget(muted("TRACKING MODE"))
        self.tracking_mode = QComboBox()
        self.tracking_mode.addItem("Multi-camera · calibrated 3D", "multi")
        self.tracking_mode.addItem("Single-camera · monocular", "single")
        self.tracking_mode.currentIndexChanged.connect(lambda _index: self._refresh_inspector())
        layout.addWidget(self.tracking_mode)
        self.start_button = QPushButton("Start Real Tracking")
        self.start_button.setObjectName("Primary")
        self.start_button.setToolTip(
            "Run calibrated multi-camera 3D reconstruction or single-camera monocular pose estimation."
        )
        self.start_button.clicked.connect(self._toggle_live_pose)
        self.live_pose_button = self.start_button
        layout.addWidget(self.start_button)
        self.record_button = QPushButton("●  Record Take")
        self.record_button.setCheckable(True)
        self.record_button.toggled.connect(self._toggle_recording)
        layout.addWidget(self.record_button)
        self.osc_enabled = QCheckBox("Enable VRChat OSC output")
        self.osc_enabled.toggled.connect(self._configure_osc)
        layout.addWidget(self.osc_enabled)
        self.osc_host = QLineEdit("127.0.0.1")
        self.osc_host.setPlaceholderText("OSC host / headset IP")
        layout.addWidget(self.osc_host)
        self.osc_port = QSpinBox()
        self.osc_port.setRange(1,65535)
        self.osc_port.setValue(9000)
        layout.addWidget(self.osc_port)
        self.slimevr_enabled = QCheckBox("Enable SlimeVR VMC output")
        self.slimevr_enabled.toggled.connect(self._configure_slimevr)
        layout.addWidget(self.slimevr_enabled)
        self.slimevr_host = QLineEdit("127.0.0.1")
        self.slimevr_host.setPlaceholderText("SlimeVR Server IP")
        layout.addWidget(self.slimevr_host)
        self.slimevr_port = QSpinBox()
        self.slimevr_port.setRange(1, 65535)
        self.slimevr_port.setValue(39540)
        layout.addWidget(self.slimevr_port)
        self.relay_enabled = QCheckBox("Enable Roblox / HTTP JSON relay")
        self.relay_enabled.toggled.connect(self._configure_relay)
        layout.addWidget(self.relay_enabled)
        self.relay_port = QSpinBox()
        self.relay_port.setRange(1,65535)
        self.relay_port.setValue(8765)
        layout.addWidget(self.relay_port)
        self.relay_url_label = muted("Relay: stopped")
        layout.addWidget(self.relay_url_label)
        zero_button = QPushButton("Send Zero / Reset Pose")
        zero_button.setObjectName("Danger")
        zero_button.clicked.connect(self._send_zero)
        layout.addWidget(zero_button)
        return panel

    def _open_joycon_dialog(self) -> None:
        dialog = JoyConDialog(self)
        dialog.exec()

    def _open_calibration_wizard(self) -> None:
        if not self._camera_cards:
            QMessageBox.information(self, "No camera", "Scan for a camera or add a network camera first.")
            return
        choices=[]
        for key in self._camera_cards:
            source=key if isinstance(key,int) else str(key).removeprefix("network:")
            profile=self._network_by_url.get(source) if isinstance(source,str) else None
            label=profile.name if profile else (f"USB Camera {source+1}" if isinstance(source,int) else str(source))
            choices.append((label,source,profile.sha256_fingerprint if profile else None))
        selected,ok=QInputDialog.getItem(self,"Choose calibration camera","Camera", [item[0] for item in choices],0,False)
        if not ok:
            return
        _label,source,fingerprint=next(item for item in choices if item[0]==selected)
        preview_worker = self._preview_workers.get(source)
        dialog=CalibrationWizardDialog(
            source, selected, config.calibrations_dir, self, fingerprint,
            preview_worker=preview_worker,
        )
        dialog.exec()

    def _open_extrinsics_wizard(self) -> None:
        cameras=[]
        for key in self._camera_cards:
            if isinstance(key,int):
                source=key
                camera_id=f"usb:{key}"
                name=f"USB Camera {key+1}"
                fingerprint=None
            else:
                source=str(key).removeprefix("network:")
                if "://" not in source:
                    continue
                profile=self._network_by_url.get(source)
                camera_id=f"network:{source}"
                name=profile.name if profile else "Network Camera"
                fingerprint=profile.sha256_fingerprint if profile else None
            cameras.append((camera_id,source,name,fingerprint))
        if len(cameras)<2:
            QMessageBox.information(self,"Need two cameras","Add or connect at least two cameras before solving extrinsics.")
            return
        active=[source for _camera_id,source,_name,_fingerprint in cameras if source in self._preview_workers]
        for source in active:
            self._stop_preview(source)
        try:
            dialog=ExtrinsicsWizardDialog(cameras,config.calibrations_dir,self)
        except (FileNotFoundError,ValueError) as error:
            QMessageBox.warning(self,"Intrinsic calibration required",str(error))
            for source in active:
                self._toggle_preview(source)
            return
        dialog.exec()
        for source in active:
            self._toggle_preview(source)

    def _show_tracking_monitor(self) -> None:
        """Open a readable diagnostics window for live tracking."""
        if self._tracking_monitor is None:
            dialog = QDialog(self)
            dialog.setWindowTitle("Vectra · Live Tracking Monitor")
            dialog.resize(620, 420)
            layout = QVBoxLayout(dialog)
            heading = QLabel("REAL-TIME TRACKING STATUS")
            heading.setStyleSheet("font-size: 14pt; font-weight: 800;")
            layout.addWidget(heading)
            self._tracking_monitor_status = QLabel("Starting tracking worker…")
            self._tracking_monitor_status.setWordWrap(True)
            self._tracking_monitor_status.setStyleSheet(
                "font-size: 12pt; padding: 10px; background: #20242b; border-radius: 6px;"
            )
            layout.addWidget(self._tracking_monitor_status)
            self._tracking_monitor_details = QTextEdit()
            self._tracking_monitor_details.setReadOnly(True)
            self._tracking_monitor_details.setPlaceholderText(
                "Camera, detection, reconstructed-joint and error details appear here."
            )
            layout.addWidget(self._tracking_monitor_details, 1)
            close_button = QPushButton("Close")
            close_button.clicked.connect(dialog.hide)
            layout.addWidget(close_button)
            self._tracking_monitor = dialog
        self._tracking_monitor.show()
        self._tracking_monitor.raise_()
        self._tracking_monitor.activateWindow()

    def _tracking_monitor_message(self, message: str) -> None:
        if self._tracking_monitor_status is not None:
            self._tracking_monitor_status.setText(message)
        if self._tracking_monitor_details is not None:
            self._tracking_monitor_details.setPlainText(message)

    def _start_single_camera_pose(self) -> None:
        available = {}
        labels = []
        for key in self._camera_cards:
            if isinstance(key, int):
                source = key
                label = f"USB Camera {key + 1}"
            else:
                source = str(key).removeprefix("network:")
                profile = self._network_by_url.get(source)
                label = profile.name if profile else str(source)
            available[label] = source
            labels.append(label)
        if not labels:
            QMessageBox.information(self, "No camera available", "Add or scan for one live camera first.")
            return
        selected, ok = QInputDialog.getItem(
            self, "Choose tracking camera", "Single camera source", labels, 0, False
        )
        if not ok:
            return
        source = available[selected]
        try:
            engine = SingleCameraPoseEngine(estimator=self._build_pose_estimator())
            self.runtime.osc = OSCStreamer(
                self.osc_host.text().strip() or "127.0.0.1", self.osc_port.value()
            )
            self.runtime.osc.enabled = self.osc_enabled.isChecked()
            self.slimevr = SlimeVRVMCStreamer(
                self.slimevr_host.text().strip() or "127.0.0.1", self.slimevr_port.value()
            )
            self.slimevr.enabled = self.slimevr_enabled.isChecked()
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "Tracking output configuration", str(error))
            return
        worker = PoseTrackingWorker(engine, self)
        if source not in self._preview_workers:
            self._toggle_preview(source)
        preview_worker = self._preview_workers.get(source)
        if preview_worker is None:
            QMessageBox.warning(self, "Camera unavailable", "Could not start the selected camera.")
            return
        preview_worker.raw_frame_ready.connect(
            lambda frame, cid=f"single:{selected}", target=worker: target.submit_frame(cid, frame),
            Qt.ConnectionType.DirectConnection,
        )
        self._show_tracking_monitor()
        self._tracking_monitor_message(
            f"Single-camera mode · {selected}. True depth is unavailable from one RGB camera; "
            "MediaPipe world landmarks are preferred, otherwise a 2.5D approximation is used."
        )
        worker.pose_ready.connect(self._on_live_pose)
        worker.status_changed.connect(self._on_tracking_status)
        worker.error_occurred.connect(self._live_pose_error)
        worker.finished.connect(self._live_pose_finished)
        self._pose_worker = worker
        self._live_pose_sources = [source]
        self._live_camera_ids = {source: f"single:{selected}"}
        self._tracking_state = "Starting · single camera"
        self._pose_model_loaded = False
        self._filter_active = False
        self._last_live_trackers = {}
        self._refresh_inspector()
        self.live_pose_button.setText("Stop Real Tracking")
        self.session_label.setText("●  TRACKING · SINGLE CAMERA")
        worker.start()

    def _toggle_live_pose(self) -> None:
        if self._pose_worker is not None:
            worker=self._pose_worker
            self._pose_worker=None
            worker.stop()
            self.live_pose_button.setText("Start Real Tracking")
            self.statusBar().showMessage("Live pose tracking stopped")
            self._tracking_state = "Idle"
            self._pose_model_loaded = False
            self._filter_active = False
            self._last_live_trackers = {}
            self._refresh_inspector()
            self._tracking_monitor_message("Tracking stopped by user.")
            return
        if self.tracking_mode.currentData() == "single":
            self._start_single_camera_pose()
            return
        if len(self._camera_cards) < 2:
            QMessageBox.information(
                self,
                "Two live cameras required",
                "Scan for cameras or add at least two live USB/network cameras before starting 3D tracking.",
            )
            return
        selected,_=QFileDialog.getOpenFileName(
            self,"Load completed multi-camera calibration",str(config.calibrations_dir),
            "Vectra calibration (*.json)"
        )
        if not selected:
            return
        try:
            profile=load_profile(selected)
            engine=MultiCameraPoseEngine(profile, estimator=self._build_pose_estimator())
            self._active_calibration_profile = profile
        except (OSError,ValueError,KeyError,RuntimeError,TypeError) as error:
            QMessageBox.warning(
                self,
                "Calibration could not be loaded",
                f"{error}\\n\\nSelect the completed studio_multicamera.json created by the extrinsics wizard. Do not select the .template.json file or an individual camera intrinsics JSON.",
            )
            return
        available={}
        for key in self._camera_cards:
            if isinstance(key,int):
                available[f"usb:{key}"]=key
            else:
                source=str(key).removeprefix("network:")
                if "://" in source:
                    available[f"network:{source}"]=source
        missing=[camera_id for camera_id in engine.projections if camera_id not in available]
        if missing:
            QMessageBox.warning(
                self,"Calibrated cameras missing",
                "Connect or add these calibrated camera sources first:\n"+ "\n".join(missing)
            )
            return
        if len(engine.projections)<2:
            QMessageBox.warning(self,"Not enough cameras","At least two calibrated cameras are required.")
            return
        try:
            from vectra.osc.streamer import OSCStreamer
            self.runtime.osc=OSCStreamer(self.osc_host.text().strip() or "127.0.0.1",self.osc_port.value())
            self.runtime.osc.enabled=self.osc_enabled.isChecked()
            self.slimevr = SlimeVRVMCStreamer(
                self.slimevr_host.text().strip() or "127.0.0.1", self.slimevr_port.value()
            )
            self.slimevr.enabled = self.slimevr_enabled.isChecked()
        except (ValueError,OSError) as error:
            QMessageBox.warning(self,"OSC configuration",str(error))
            return
        worker=PoseTrackingWorker(engine,self)
        sources=[]
        for camera_id in engine.projections:
            source=available[camera_id]
            if source not in self._preview_workers:
                self._toggle_preview(source)
            preview_worker=self._preview_workers.get(source)
            if preview_worker is None:
                QMessageBox.warning(self,"Camera unavailable",f"Could not start camera {camera_id}.")
                return
            # Feed the inference mailbox directly from the capture thread.
            # submit_frame is lock-protected and does no image processing; queuing
            # every 30 FPS frame through the GUI thread can otherwise build latency.
            preview_worker.raw_frame_ready.connect(
                lambda frame,cid=camera_id,target=worker: target.submit_frame(cid,frame),
                Qt.ConnectionType.DirectConnection,
            )
            sources.append(source)
        self._live_camera_ids = dict(zip(sources, engine.projections.keys()))
        self._show_tracking_monitor()
        self._tracking_monitor_message(
            "Calibration loaded. Starting YOLO and waiting for frames from: "
            + ", ".join(engine.projections.keys())
        )
        worker.pose_ready.connect(self._on_live_pose)
        worker.status_changed.connect(self._on_tracking_status)
        worker.error_occurred.connect(self._live_pose_error)
        worker.finished.connect(self._live_pose_finished)
        self._pose_worker=worker
        self._live_pose_sources=sources
        self._tracking_state = "Starting"
        self._pose_model_loaded = False
        self._filter_active = False
        self._last_live_trackers = {}
        self._refresh_inspector()
        self.live_pose_button.setText("Stop Real Tracking")
        self.session_label.setText("●  TRACKING · LIVE")
        worker.start()

    def _on_live_pose(self, result: dict) -> None:
        joints = result.get("fbt", {})
        selected = result.get("selected_people", {})
        self._last_live_trackers = joints
        self._tracking_state = "Tracking" if joints else "Detecting / reconstructing"
        self._refresh_inspector()
        reconstructed = result.get("joints_3d", {})
        residuals = result.get("reprojection_error_px", {})
        camera_details = result.get("camera_diagnostics", {})
        joint_details = result.get("joint_diagnostics", {})
        rejection_counts = result.get("rejection_counts", {})
        thresholds = result.get("tracking_thresholds", {})
        lines = [
            f"TRACKING QUALITY: {result.get('tracking_quality', 'Calibrated multi-camera reconstruction')}",
            f"CAMERAS: {len(selected)} detected / {1 if self.tracking_mode.currentData() == 'single' else 2} required",
            f"Selected detector IDs: {selected or 'none'}",
            f"3D COCO joints: {len(reconstructed)} / 17",
            f"Usable FBT trackers: {len(joints)}",
            f"Thresholds: confidence >= {thresholds.get('min_confidence', 0.2):.2f} · "
            f"reprojection <= {thresholds.get('max_reprojection_error_px', 12.0):.1f}px",
        ]
        for camera_id, detail in camera_details.items():
            lines.append(
                f"\n{camera_id}: person {detail.get('person_id')} "
                f"(detector confidence {detail.get('person_confidence')}) · "
                f"frame {detail.get('frame_size')}"
            )
        if residuals:
            mean_error = sum(float(value) for value in residuals.values()) / len(residuals)
            lines.append(f"\nAccepted-joint mean reprojection error: {mean_error:.2f}px")
        else:
            lines.append(
                "\nNo pose landmarks were accepted." if self.tracking_mode.currentData() == "single"
                else "\nNo joints passed triangulation."
            )
        if rejection_counts:
            lines.append("Reconstruction outcomes: " + " · ".join(
                f"{reason}={count}" for reason, count in sorted(rejection_counts.items())
            ))
        rejected = [
            (name, detail) for name, detail in joint_details.items()
            if detail.get("reason") != "accepted"
        ]
        if rejected:
            lines.append("\nREJECTED JOINT DETAILS (first 8):")
            for name, detail in rejected[:8]:
                lines.append(
                    f"{name}: {detail.get('reason')} · "
                    f"views={detail.get('usable_views')}/2"
                )
                for view in detail.get("views", []):
                    lines.append(
                        f"  {view.get('camera')}: xy={view.get('xy')} "
                        f"confidence={view.get('confidence')}"
                    )
                errors = detail.get("reprojection_error_px")
                if errors:
                    lines.append(f"  per-camera error: {errors}")
                if detail.get("behind_cameras"):
                    lines.append(f"  behind camera: {detail['behind_cameras']}")
        self._tracking_monitor_message("\n".join(lines))
        if not joints:
            self._filter_active = False
            self._refresh_inspector()
            self.viewport_status.setText(
                f"No usable skeleton yet · {len(selected)} camera(s) detected · "
                f"{len(reconstructed)} / 17 joints available. "
                "See Live Tracking Monitor for detection details."
            )
            self.statusBar().showMessage(
                f"No skeleton · {len(selected)} camera detections · "
                f"{len(reconstructed)} reconstructed joints"
            )
            return
        timestamp = float(result.get("timestamp", time.monotonic()))
        filtered = self.runtime.filters.update(joints, timestamp)
        self._filter_active = bool(filtered)
        self._refresh_inspector()
        self.viewport_widget.set_skeleton(filtered)
        keypoints_by_camera = result.get("keypoints_2d", {})
        frame_sizes = result.get("frame_sizes", {})
        for source, popout in tuple(self._camera_popouts.items()):
            popout.set_skeleton(filtered)
            camera_id = self._live_camera_ids.get(source)
            if camera_id and camera_id in keypoints_by_camera:
                popout.set_pose_overlay(
                    keypoints_by_camera[camera_id], frame_sizes.get(camera_id)
                )
        self.viewport_status.setText(
            f"Live skeleton · {len(filtered)} visible trackers · "
            f"{len(reconstructed)} reconstructed COCO joints"
        )
        self.runtime.recorder.write(filtered, timestamp)
        self.runtime.osc.send_skeleton(filtered, result.get("rotations", {}))
        self.slimevr.send_skeleton(filtered, result.get("rotations", {}))
        self.runtime.frames += 1
        self.statusBar().showMessage(
            f"Live {self.tracking_mode.currentText()} · {len(filtered)} trackers · {len(selected)} camera(s)"
        )

    def _live_pose_error(self,message: str) -> None:
        self.statusBar().showMessage(message)
        self._tracking_state = "Error"
        self._pose_model_loaded = False
        self._refresh_inspector()
        self._tracking_monitor_message("ERROR: " + message)
        logger.error(message)

    def _live_pose_finished(self) -> None:
        if self._pose_worker is not None and not self._pose_worker.isRunning():
            self._pose_worker=None
            self._tracking_state = "Idle"
            self._pose_model_loaded = False
            self._refresh_inspector()
            self.live_pose_button.setText("Start Real Tracking")
            self.session_label.setText("●  IDLE")

    def _toggle_recording(self, recording: bool) -> None:
        if recording:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self._record_path = config.recordings_dir / f"take_{stamp}.jsonl"
            try:
                self.runtime.recorder.start(self._record_path)
            except OSError as error:
                self.record_button.setChecked(False)
                QMessageBox.critical(self, "Recording failed", str(error))
                return
            self.record_button.setText("■  Stop Recording")
            self.statusBar().showMessage(f"Recording to {self._record_path}")
        else:
            path = self.runtime.recorder.stop()
            self.record_button.setText("●  Record Take")
            if path:
                try:
                    self.runtime.recorder.export_csv(path.with_suffix(".csv"))
                except (OSError, ValueError) as error:
                    QMessageBox.warning(self, "CSV export failed", str(error))
                self.statusBar().showMessage(f"Take saved · {path}")
                from vectra.recording.recorder import load_take
                self._playback_frames = load_take(path)
                self._playback_index = 0
                self.timeline_slider.setRange(0, max(0, len(self._playback_frames)-1))
                self.timeline_slider.setValue(0)

    def _toggle_playback(self) -> None:
        if self._playback_timer.isActive():
            self._playback_timer.stop()
            self.play_button.setText("▶")
            return
        if not self._playback_frames:
            selected,_=QFileDialog.getOpenFileName(self,"Open recorded take",str(config.recordings_dir),"Vectra takes (*.jsonl)")
            if not selected:
                return
            from vectra.recording.recorder import load_take
            try:
                self._playback_frames=load_take(selected)
            except (OSError,ValueError) as error:
                QMessageBox.warning(self,"Could not load take",str(error))
                return
            self._playback_index=0
            self.timeline_slider.setRange(0,max(0,len(self._playback_frames)-1))
        if not self._playback_frames:
            QMessageBox.information(self,"Empty take","This file contains no recorded motion frames.")
            return
        self._playback_timer.start()
        self.play_button.setText("Ⅱ")

    def _playback_tick(self) -> None:
        if self._playback_index >= len(self._playback_frames):
            if self.loop_playback.isChecked():
                self._playback_index=0
            else:
                self._playback_timer.stop()
                self.play_button.setText("▶")
                return
        frame=self._playback_frames[self._playback_index]
        self.viewport_widget.set_skeleton(frame["joints"])
        self.timeline_slider.blockSignals(True)
        self.timeline_slider.setValue(self._playback_index)
        self.timeline_slider.blockSignals(False)
        self._playback_index += 1

    def _seek_playback(self, index: int) -> None:
        if 0 <= index < len(self._playback_frames):
            self._playback_index=index
            self.viewport_widget.set_skeleton(self._playback_frames[index]["joints"])

    def _rewind_playback(self) -> None:
        self._playback_timer.stop()
        self.play_button.setText("▶")
        self._playback_index=0
        self._seek_playback(0)

    def _step_playback(self) -> None:
        if self._playback_frames:
            self._seek_playback(min(self._playback_index+1,len(self._playback_frames)-1))

    def _configure_osc(self, enabled: bool) -> None:
        if self._pose_worker is not None:
            self.runtime.osc.enabled = enabled
        elif enabled:
            self.statusBar().showMessage("OSC will be enabled when live tracking starts")
        self.osc_host.setEnabled(not enabled)
        self.osc_port.setEnabled(not enabled)

    def _configure_slimevr(self, enabled: bool) -> None:
        self.slimevr.enabled = bool(enabled)
        self.slimevr_host.setEnabled(not enabled)
        self.slimevr_port.setEnabled(not enabled)
        if enabled:
            self.statusBar().showMessage(
                "SlimeVR VMC output enabled · ensure SlimeVR Server Settings → VMC → Enable is on"
            )
        self._refresh_inspector()

    def _configure_relay(self, enabled: bool) -> None:
        try:
            if enabled:
                self.runtime.relay.port = self.relay_port.value()
                host,port=self.runtime.relay.start()
                self.relay_url_label.setText(f"GET http://{host}:{port}/skeleton")
                self.relay_port.setEnabled(False)
            else:
                self.runtime.relay.close()
                self.relay_url_label.setText("Relay: stopped")
                self.relay_port.setEnabled(True)
        except OSError as error:
            self.relay_enabled.blockSignals(True)
            self.relay_enabled.setChecked(False)
            self.relay_enabled.blockSignals(False)
            QMessageBox.warning(self,"HTTP relay could not start",str(error))

    def _send_zero(self) -> None:
        try:
            self.runtime.osc.send_zero()
            self.slimevr.send_zero()
            self.runtime.filters.reset()
            self.statusBar().showMessage("Zero / reset pose packets sent")
        except OSError as error:
            QMessageBox.warning(self, "OSC send failed", str(error))

    def _export_camera_setup(self) -> None:
        """Export the current camera workspace as a portable JSON setup."""
        selected, _ = QFileDialog.getSaveFileName(
            self, "Export camera setup", str(config.exports_dir / "vectra_cameras.json"),
            "Vectra camera setup (*.json)",
        )
        if not selected:
            return
        cameras: list[dict] = []
        for key in self._camera_cards:
            if isinstance(key, int):
                cameras.append({
                    "type": "usb", "index": key, "name": f"USB Camera {key + 1}",
                })
            else:
                source = str(key).removeprefix("network:")
                profile = self._network_by_url.get(source)
                if profile is not None:
                    cameras.append({
                        "type": "network", "name": profile.name, "url": profile.url,
                        "sha256_fingerprint": profile.sha256_fingerprint,
                    })
                elif source in self._recorded_clips:
                    cameras.append({
                        "type": "clip", "name": self._recorded_clips[source], "path": source,
                    })
        payload = {
            "format": "vectra-camera-setup",
            "schema_version": 1,
            "cameras": cameras,
        }
        try:
            Path(selected).write_text(
                json.dumps(payload, indent=2) + "\n", encoding="utf-8"
            )
        except OSError as error:
            QMessageBox.critical(self, "Camera export failed", str(error))
            return
        self.statusBar().showMessage(f"Exported {len(cameras)} camera source(s) · {selected}")

    def _import_camera_setup(self) -> None:
        """Import network, USB, and recorded-clip entries from a Vectra JSON setup."""
        selected, _ = QFileDialog.getOpenFileName(
            self, "Import camera setup", str(config.exports_dir),
            "JSON camera setup (*.json);;All files (*.*)",
        )
        if not selected:
            return
        try:
            payload = json.loads(Path(selected).read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("The camera setup must be a JSON object.")
            if payload.get("format") not in (None, "vectra-camera-setup"):
                raise ValueError("This JSON file is not a Vectra camera setup.")
            version = payload.get("schema_version", 2 if "format" not in payload else None)
            if version not in (1, 2):
                raise ValueError("Unsupported camera setup schema version.")
            entries = payload.get("cameras")
            if not isinstance(entries, list):
                raise ValueError("The camera setup must contain a cameras list.")

            imported_network: list[NetworkCameraProfile] = []
            imported_usb: list[tuple[int, str]] = []
            imported_clips: list[tuple[str, str]] = []
            for item in entries:
                if not isinstance(item, dict):
                    raise ValueError("Each camera entry must be a JSON object.")
                kind = item.get("type")
                if kind is None and "url" in item:
                    kind = "network"  # Support the existing network_cameras.json format.
                if kind == "network":
                    profile = NetworkCameraProfile.create(
                        str(item.get("name", "")),
                        str(item.get("url", "")),
                        item.get("sha256_fingerprint"),
                    )
                    if profile.url not in self._network_by_url and all(
                        existing.url != profile.url for existing in imported_network
                    ):
                        imported_network.append(profile)
                elif kind == "usb":
                    index = item.get("index")
                    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                        raise ValueError("USB camera index must be a non-negative integer.")
                    if index not in self._camera_cards and all(
                        existing[0] != index for existing in imported_usb
                    ):
                        imported_usb.append((index, str(item.get("name") or f"USB Camera {index + 1}")))
                elif kind == "clip":
                    clip_path = str(Path(str(item.get("path", ""))).expanduser().resolve())
                    if not Path(clip_path).is_file():
                        continue
                    if clip_path not in self._recorded_clips and all(
                        existing[0] != clip_path for existing in imported_clips
                    ):
                        imported_clips.append((clip_path, str(item.get("name") or Path(clip_path).name)))
                else:
                    raise ValueError(f"Unsupported camera entry type: {kind!r}")
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            QMessageBox.warning(self, "Could not import cameras", str(error))
            return

        self._network_profiles.extend(imported_network)
        self._network_by_url.update({profile.url: profile for profile in imported_network})
        try:
            self.network_store.save(self._network_profiles)
        except OSError as error:
            for profile in imported_network:
                self._network_by_url.pop(profile.url, None)
            self._network_profiles = [
                profile for profile in self._network_profiles
                if profile.url not in {item.url for item in imported_network}
            ]
            QMessageBox.warning(self, "Could not save network cameras", str(error))
            return

        for index, name in imported_usb:
            self._add_camera_card(index, index, name, f"Device {index}")
        for profile in imported_network:
            self._add_camera_card(
                f"network:{profile.url}", profile.url, profile.name, "Imported network camera"
            )
        for clip_path, name in imported_clips:
            self._recorded_clips[clip_path] = name
            self._add_camera_card(clip_path, clip_path, name, "Recorded video clip")
        count = len(imported_usb) + len(imported_network) + len(imported_clips)
        self.statusBar().showMessage(f"Imported {count} camera source(s) · previews remain stopped")

    def _open_exports_folder(self) -> None:
        config.exports_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(config.exports_dir)))

    def _clear_camera_cards(self) -> None:
        assert self._camera_layout is not None
        while self._camera_layout.count():
            item = self._camera_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._camera_cards.clear()
        self._camera_empty = None
        self._refresh_project_camera_list()

    def _add_network_camera(self) -> None:
        """Collect a camera name and URL, discovering HTTPS certificate pins automatically."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Add Network Camera")
        dialog.setMinimumWidth(520)
        form = QFormLayout(dialog)
        name_edit = QLineEdit()
        name_edit.setPlaceholderText("e.g. Front camera")
        url_edit = QLineEdit()
        url_edit.setPlaceholderText("https://camera.local/mjpeg")
        form.addRow("Camera name", name_edit)
        form.addRow("Stream URL", url_edit)
        form.addRow(
            muted("For HTTPS MJPEG streams, Vectra automatically discovers and saves the "
                  "server certificate SHA-256 when you add the camera.")
        )
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            clean_url = validate_stream_url(url_edit.text())
            fingerprint = None
            if clean_url.lower().startswith("https://"):
                self.statusBar().showMessage("Discovering HTTPS camera certificate…")
                fingerprint = discover_https_certificate_sha256(clean_url)
            profile = NetworkCameraProfile.create(
                name_edit.text(), clean_url, fingerprint
            )
        except (ValueError, OSError, RuntimeError, ssl.SSLError) as error:
            QMessageBox.warning(self, "Could not add camera", str(error))
            self.statusBar().showMessage("Network camera was not added")
            return
        if any(item.url == profile.url for item in self._network_profiles):
            self.statusBar().showMessage("That network camera is already saved")
            return
        self._network_profiles.append(profile)
        try:
            self.network_store.save(self._network_profiles)
        except OSError as error:
            self._network_profiles.pop()
            QMessageBox.critical(self, "Could not save camera", str(error))
            return
        self._network_by_url[profile.url] = profile
        self._add_camera_card(
            f"network:{profile.url}", profile.url, profile.name, "Saved network camera"
        )
        self.statusBar().showMessage(f"Saved network camera · {profile.name}")

    def _open_pose_model_manager(self) -> None:
        dialog = PoseModelManagerDialog(
            config.models_dir, self._selected_pose_model, self._selected_pose_engine, self
        )
        dialog.engine_selected.connect(self._select_pose_engine)
        dialog.model_selected.connect(self._select_pose_model)
        dialog.exec()

    def _select_pose_engine(self, engine: str) -> None:
        self._selected_pose_engine = engine
        self._pose_model_loaded = False
        self._refresh_inspector()
        if engine != "yolo":
            self.statusBar().showMessage(f"Pose engine selected · {engine}")

    def _select_pose_model(self, path: str) -> None:
        self._selected_pose_model = path
        self._pose_model_loaded = False
        self._refresh_inspector()
        self.statusBar().showMessage(f"Pose model selected · {Path(path).name}")

    def _build_pose_estimator(self):
        """Construct the pose estimator for the engine currently selected in
        the model manager. YOLO and MediaPipe both satisfy the same PoseModel
        protocol, so MultiCameraPoseEngine does not need to know which one it got.
        """
        if self._selected_pose_engine == "mediapipe":
            return MediaPipePoseEstimator()
        return PoseEstimator(model=self._selected_pose_model)

    def _remove_camera(self, source: int | str) -> None:
        """Remove a camera/clip from this workspace and persisted network list."""
        card_key = source if isinstance(source, int) else (
            source if source in self._recorded_clips else f"network:{source}"
        )
        if card_key not in self._camera_cards:
            return
        card, _preview, _toggle = self._camera_cards[card_key]
        title = card.findChild(QLabel)
        name = title.text() if title is not None else str(source)
        answer = QMessageBox.question(
            self, "Remove device", f"Remove '{name}' from this project?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        if self._pose_worker is not None and source in self._live_pose_sources:
            self._toggle_live_pose()
        self._stop_preview(source)
        popout = self._camera_popouts.pop(source, None)
        if popout is not None:
            popout.close()
        if isinstance(source, int):
            self.camera_manager.close_device(source)
        elif source in self._recorded_clips:
            self._recorded_clips.pop(source, None)
        else:
            self._network_profiles = [item for item in self._network_profiles if item.url != source]
            self._network_by_url.pop(source, None)
            try:
                self.network_store.save(self._network_profiles)
            except OSError as error:
                QMessageBox.warning(self, "Camera list could not be saved", str(error))
        self._camera_cards.pop(card_key, None)
        self._camera_layout.removeWidget(card)
        card.deleteLater()
        if not self._camera_cards:
            self._camera_empty = muted("No cameras in this project. Scan for devices or add a network camera.")
            self._camera_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._camera_layout.insertWidget(0, self._camera_empty)
        self._refresh_project_camera_list()
        self._camera_connection_states.pop(source, None)
        self._refresh_inspector()
        self.statusBar().showMessage(f"Removed device · {name}")

    def _open_recorded_clip(self) -> None:
        selected,_=QFileDialog.getOpenFileName(
            self,"Open recorded camera clip",str(config.recordings_dir),
            "Video files (*.mp4 *.mkv *.avi *.mov *.m4v *.webm);;All files (*.*)"
        )
        if not selected:
            return
        path=str(Path(selected).resolve())
        if path in self._recorded_clips:
            self.statusBar().showMessage("That clip is already in the camera list")
            return
        name=Path(path).name
        self._recorded_clips[path]=name
        self._add_camera_card(path,path,name,"Recorded video clip")
        self.statusBar().showMessage(f"Added recorded clip · {name}")

    def _project_camera_activated(self, item) -> None:
        source = item.data(Qt.ItemDataRole.UserRole)
        if source is not None:
            self._toggle_preview(source)

    def _remove_selected_project_camera(self) -> None:
        """Remove the camera or clip currently selected in Project Explorer."""
        if self.project_camera_list is None:
            return
        item = self.project_camera_list.currentItem()
        if item is None:
            QMessageBox.information(
                self, "Select a camera", "Choose a camera or recorded clip in Project Explorer first."
            )
            return
        source = item.data(Qt.ItemDataRole.UserRole)
        if source is None:
            return
        self._remove_camera(source)

    def _refresh_project_camera_list(self) -> None:
        if self.project_camera_list is None:
            return
        self.project_camera_list.clear()
        if not self._camera_cards:
            self.project_camera_list.addItem("No cameras · scan or add one")
            return
        from PySide6.QtWidgets import QListWidgetItem
        for key in self._camera_cards:
            if isinstance(key, int):
                title = f"USB Camera {key + 1}"
                source = key
            else:
                source = str(key).removeprefix("network:")
                profile = self._network_by_url.get(source)
                title = profile.name if profile else (
                    f"Recorded Clip · {Path(source).name}" if "://" not in source else "Network Camera"
                )
            item = QListWidgetItem(title)
            item.setData(Qt.ItemDataRole.UserRole, source)
            item.setToolTip("Double-click to start or stop its preview")
            self.project_camera_list.addItem(item)

    def _add_camera_card(
        self, key: int | str, source: int | str, name_text: str, device_text: str
    ) -> None:
        card = QFrame()
        card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        card.setMaximumHeight(205)
        card.setStyleSheet(
            "background-color: #11151b; border: 1px solid #303744; border-radius: 6px;"
        )
        card_layout = QVBoxLayout(card)
        card_layout.addWidget(QLabel(name_text))
        preview = QLabel("Preview stopped")
        preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        preview.setFixedHeight(112)
        preview.setStyleSheet(
            "background: #090b0e; color: #737d8d; border: 1px solid #252b35;"
        )
        card_layout.addWidget(preview)
        actions = QHBoxLayout()
        toggle = QPushButton("Start Preview")
        toggle.clicked.connect(
            lambda _checked=False, selected=source: self._toggle_preview(selected)
        )
        actions.addWidget(toggle)
        popout = QPushButton("Pop Out")
        popout.clicked.connect(lambda _checked=False, selected=source, title=name_text: self._popout_camera(selected, title))
        actions.addWidget(popout)
        remove = QPushButton("Remove")
        remove.setObjectName("Danger")
        remove.setToolTip("Remove this camera or clip from the project")
        remove.clicked.connect(lambda _checked=False, selected=source: self._remove_camera(selected))
        actions.addWidget(remove)
        actions.addWidget(muted(device_text))
        card_layout.addLayout(actions)
        assert self._camera_layout is not None
        assert self._camera_layout is not None
        if self._camera_layout.count():
            last_item = self._camera_layout.itemAt(self._camera_layout.count() - 1)
            if last_item is not None and last_item.spacerItem() is not None:
                self._camera_layout.takeAt(self._camera_layout.count() - 1)
        if self._camera_empty is not None:
            self._camera_layout.removeWidget(self._camera_empty)
            self._camera_empty.deleteLater()
            self._camera_empty = None
        self._camera_layout.addWidget(card)
        self._camera_cards[key] = (card, preview, toggle)
        self._camera_layout.addStretch(1)
        self._refresh_project_camera_list()
        self._refresh_inspector()

    def _scan_cameras(self) -> None:
        for index in tuple(self._preview_workers):
            self._stop_preview(index)
        self.statusBar().showMessage("Scanning local camera devices…")
        try:
            devices = self.camera_manager.discover_devices()
        except Exception as error:
            logger.exception("Camera discovery failed")
            QMessageBox.warning(self, "Camera scan failed", str(error))
            self.statusBar().showMessage("Camera scan failed")
            return

        self._clear_camera_cards()
        if not devices and not self._network_profiles:
            assert self._camera_layout is not None
            self._camera_empty = muted(
                "No cameras found. Connect a local camera or add a network stream."
            )
            self._camera_layout.addWidget(self._camera_empty)
        for device in devices:
            self._add_camera_card(
                device.index, device.index, device.name, f"Device {device.index}"
            )
        for profile in self._network_profiles:
            self._add_camera_card(
                f"network:{profile.url}", profile.url, profile.name, "Saved network camera"
            )
        for clip_path, clip_name in self._recorded_clips.items():
            self._add_camera_card(clip_path, clip_path, clip_name, "Recorded video clip")
        self._refresh_inspector()
        self.statusBar().showMessage(
            f"Camera scan complete · {len(devices)} local device(s) · "
            f"{len(self._network_profiles)} saved network camera(s)"
        )

    def _toggle_preview(self, source: int | str) -> None:
        if source in self._preview_workers:
            self._stop_preview(source)
            return

        card_key = source if isinstance(source, int) else (
            source if source in self._recorded_clips else f"network:{source}"
        )
        card_data = self._camera_cards.get(card_key)
        if card_data is None:
            return
        _card, preview, toggle = card_data
        profile = self._network_by_url.get(source) if isinstance(source, str) else None
        is_clip = isinstance(source, str) and "://" not in source
        worker = CameraPreviewWorker(
            source, self,
            sha256_fingerprint=profile.sha256_fingerprint if profile else None,
            reconnect=not is_clip,
        )
        worker.connection_changed.connect(
            lambda state, selected=source: self._on_camera_connection(selected, state)
        )
        worker.frame_ready.connect(
            lambda image, target=preview, selected=source: self._show_frame(target, image, selected)
        )
        worker.frame_timestamped.connect(self._on_camera_timestamp)
        worker.error_occurred.connect(
            lambda message, target=preview: self._preview_error(target, message)
        )
        worker.finished.connect(
            lambda selected=source: self._preview_finished(selected)
        )
        self._preview_workers[source] = worker
        preview.setText("Connecting…")
        toggle.setText("Stop Preview")
        worker.start()
        self.statusBar().showMessage(
            f"Starting preview · {'network camera' if isinstance(source, str) else f'camera {source + 1}'}"
        )

    def _show_frame(self, target: QLabel, image, source: int | str | None = None) -> None:
        target.setPixmap(
            QPixmap.fromImage(image).scaled(
                target.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        if source in self._camera_popouts:
            self._camera_popouts[source].set_frame(image)

    def _popout_camera(self, source: int | str, title: str) -> None:
        if source not in self._preview_workers:
            self._toggle_preview(source)
        window = self._camera_popouts.get(source)
        if window is None:
            window = CameraPopoutWindow(title, self)
            self._camera_popouts[source] = window
            window.finished.connect(lambda _result, key=source: self._camera_popouts.pop(key, None))
        if self._last_live_trackers:
            window.set_skeleton(self._last_live_trackers)
        camera_id = self._live_camera_ids.get(source)
        if camera_id:
            # Overlay is refreshed on every incoming inference result.
            pass
        window.show()
        window.raise_()
        window.activateWindow()

    @staticmethod
    def _preview_error(target: QLabel, message: str) -> None:
        target.setPixmap(QPixmap())
        target.setText(message)

    def _on_camera_timestamp(self, camera_id: str, timestamp_ns: int) -> None:
        snapshot = self.synchronizer.update(camera_id, timestamp_ns)
        if snapshot.camera_count >= 2 and snapshot.skew_ms is not None:
            self.statusBar().showMessage(
                f"Camera sync monitor · {snapshot.camera_count} feeds · "
                f"{snapshot.skew_ms:.1f} ms inter-frame skew"
            )

    def _preview_finished(self, source: int | str) -> None:
        self._preview_workers.pop(source, None)
        self.synchronizer.remove(str(source))
        self._camera_connection_states[source] = "Stopped"
        self._refresh_inspector()
        card_key = source if isinstance(source, int) else (
            source if source in self._recorded_clips else f"network:{source}"
        )
        card_data = self._camera_cards.get(card_key)
        if card_data is not None:
            _card, _preview, toggle = card_data
            toggle.setText("Start Preview")

    def _stop_preview(self, source: int | str) -> None:
        worker = self._preview_workers.get(source)
        if worker is not None:
            worker.stop()
            self._preview_workers.pop(source, None)
        self.synchronizer.remove(str(source))
        card_key = source if isinstance(source, int) else (
            source if source in self._recorded_clips else f"network:{source}"
        )
        card_data = self._camera_cards.get(card_key)
        if card_data is not None:
            _card, preview, toggle = card_data
            preview.setPixmap(QPixmap())
            preview.setText("Preview stopped")
            toggle.setText("Start Preview")

    def closeEvent(self, event) -> None:
        # Stop inference before its camera-frame producers, then wait for every
        # QThread to finish before Qt destroys the owning window.
        if self._pose_worker is not None:
            worker = self._pose_worker
            worker.stop()
            worker.wait()
            self._pose_worker = None
        for index in tuple(self._preview_workers):
            self._stop_preview(index)
        self._playback_timer.stop()
        for window in tuple(self._camera_popouts.values()):
            window.close()
        self._camera_popouts.clear()
        self.runtime.close()
        self.camera_manager.close_all()
        super().closeEvent(event)
