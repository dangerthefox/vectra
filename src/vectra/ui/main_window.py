"""Main Vectra motion-capture studio workspace."""

import json
import os
import ssl
import time
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QTimer, Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from loguru import logger

from vectra.calibration.profile import load_profile
from vectra.calibration.room_map import load_room_map
from vectra.ui.room_marker_dialog import RoomMarkerMapDialog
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
from vectra.imu import SlimeVRVMCReceiver
from vectra.pose.multicam import MultiCameraPoseEngine
from vectra.pose.registry import POSE_ENGINES, create_pose_estimator
from vectra.pose.uncalibrated_worker import UncalibratedCameraPoseWorker
from vectra.pose.worker import PoseTrackingWorker
from vectra.runtime import DemoTrackingRuntime
from vectra.ui.calibration_dialog import CalibrationWizardDialog
from vectra.ui.extrinsics_dialog import ExtrinsicsWizardDialog
from vectra.ui.popout import CameraPopoutWindow
from vectra.ui.viewport3d import create_viewport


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
        self.resize(1500, 900)
        self.setMinimumSize(960, 600)
        self.camera_manager = CameraManager()
        self._preview_workers: dict[int | str, CameraPreviewWorker] = {}
        self._camera_cards: dict[int | str, tuple[QFrame, QLabel, QPushButton]] = {}
        self._camera_raw_pixmaps: dict[int | str, QPixmap] = {}
        self._tracking_camera_sources: dict[str, int | str] = {}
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
        self._slimevr_receiver: SlimeVRVMCReceiver | None = None
        self._imu_only_mode = False
        self._uncalibrated_worker = None
        self._uncalibrated_sources: list[int | str] = []
        self._uncalibrated_packet_slots: dict[int | str, object] = {}
        self._uncalibrated_keypoints: dict[str, object] = {}
        self._uncalibrated_bboxes: dict[str, object] = {}
        self._uncalibrated_diagnostics: dict[str, object] = {}
        self._slimevr_calibration_path = config.config_dir / "slimevr_vmc_calibration.json"
        self._slimevr_port_settings = config.config_dir / "slimevr_vmc_port.txt"
        self._imu_status_timer = QTimer(self)
        self._imu_status_timer.setInterval(250)
        self._imu_status_timer.timeout.connect(self._refresh_imu_status)
        self._record_path = None
        self._pose_worker: PoseTrackingWorker | None = None
        self._tracking_monitor: QDialog | None = None
        self._tracking_monitor_status: QLabel | None = None
        self._tracking_monitor_details: QTextEdit | None = None
        self._live_pose_sources: list[int | str] = []
        self._tracking_packet_slots: dict[int | str, object] = {}
        self._active_calibration_profile = None
        self._tracking_state = "Idle"
        self._pose_model_loaded = False
        self._filter_active = False
        self._camera_connection_states: dict[int | str, str] = {}
        self._last_live_trackers = {}
        self._last_pose_update_time: float | None = None
        self._live_pose_fps = 0.0
        self._last_osc_log_time = 0.0
        saved_openpose_root = config.config_dir / "openpose_root.txt"
        configured_openpose_root = os.environ.get("OPENPOSE_ROOT")
        if configured_openpose_root:
            self._openpose_root = Path(configured_openpose_root).expanduser()
        elif saved_openpose_root.is_file():
            self._openpose_root = Path(saved_openpose_root.read_text(encoding="utf-8").strip())
        else:
            self._openpose_root = config.models_dir / "openpose"
        self._mediapipe_model_path = config.models_dir / "pose_landmarker_full.task"
        self._yolo_model_path = config.models_dir / "yolo11n-pose.pt"
        self._directml_model_path = config.models_dir / "yolo11n-pose.onnx"
        self._directml_device_id = 0
        self._pose_engine_settings = config.config_dir / "pose_engine.txt"
        saved_engine = self._pose_engine_settings.read_text(encoding="utf-8").strip() if self._pose_engine_settings.is_file() else "openpose"
        self._selected_pose_engine = saved_engine if saved_engine in POSE_ENGINES else "openpose"
        saved_mp_model = config.config_dir / "mediapipe_model.txt"
        if saved_mp_model.is_file():
            self._mediapipe_model_path = Path(saved_mp_model.read_text(encoding="utf-8").strip())
        saved_directml_model = config.config_dir / "directml_model.txt"
        if saved_directml_model.is_file():
            self._directml_model_path = Path(saved_directml_model.read_text(encoding="utf-8").strip())
        saved_directml_device = config.config_dir / "directml_device_id.txt"
        if saved_directml_device.is_file():
            try:
                self._directml_device_id = max(0, int(saved_directml_device.read_text(encoding="utf-8").strip()))
            except ValueError:
                self._directml_device_id = 0
        saved_yolo_model = config.config_dir / "yolo_model.txt"
        if saved_yolo_model.is_file():
            self._yolo_model_path = Path(saved_yolo_model.read_text(encoding="utf-8").strip())
        self._playback_frames = []
        self._playback_index = 0
        self._playback_timer = QTimer(self)
        self._playback_timer.setInterval(33)
        self._playback_timer.timeout.connect(self._playback_tick)
        self._inspector_refresh_timer = QTimer(self)
        self._inspector_refresh_timer.setSingleShot(True)
        self._inspector_refresh_timer.setInterval(200)
        self._inspector_refresh_timer.timeout.connect(self._update_inspector_labels)
        self._pending_tracker_readouts: dict = {}
        self._tracker_readout_timer = QTimer(self)
        self._tracker_readout_timer.setSingleShot(True)
        self._tracker_readout_timer.setInterval(200)
        self._tracker_readout_timer.timeout.connect(self._apply_tracker_readouts)
        self._build_workspace()
        self._refresh_inspector()
        self._start_imu_receiver()
        self._imu_status_timer.start()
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
        splitter.setChildrenCollapsible(True)
        splitter.setHandleWidth(5)
        splitter.setObjectName("StudioWorkspaceSplitter")
        splitter.addWidget(self._project_panel())
        splitter.addWidget(self._camera_panel())
        viewport_panel = self._viewport_panel()
        viewport_panel.setMinimumWidth(380)
        viewport_panel.setMinimumHeight(320)
        splitter.addWidget(viewport_panel)
        splitter.addWidget(self._inspector_panel())
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        splitter.setStretchFactor(2, 5)
        splitter.setStretchFactor(3, 2)
        # The viewport is the primary workspace: users may collapse side panels,
        # but must never be able to drag the 3D panel to zero width.
        splitter.setCollapsible(2, False)
        self.workspace_splitter = splitter
        splitter.setSizes([180, 270, 720, 270])
        root_layout.addWidget(splitter, 1)
        self.setCentralWidget(root)
        QTimer.singleShot(0, self._restore_workspace_layout)

        self.osc_debug_dock = QDockWidget("OSC Debug Logger", self)
        self.osc_debug_dock.setObjectName("OscDebugLoggerDock")
        self.osc_debug_dock.setAllowedAreas(
            Qt.DockWidgetArea.BottomDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.osc_debug_log = QPlainTextEdit()
        self.osc_debug_log.setReadOnly(True)
        self.osc_debug_log.setMaximumBlockCount(500)
        self.osc_debug_log.setPlaceholderText(
            "OSC transmit events, reset commands and relay state appear here."
        )
        self.osc_debug_dock.setWidget(self.osc_debug_log)
        self.osc_debug_dock.setMinimumHeight(110)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.osc_debug_dock)
        view_menu = self.menuBar().addMenu("View")
        view_menu.addAction(self.osc_debug_dock.toggleViewAction())
        restore_layout_action = view_menu.addAction("Restore Workspace Layout")
        restore_layout_action.triggered.connect(self._restore_workspace_layout)
        self._append_osc_debug("Vectra session ready · OSC output disabled")

    def _restore_workspace_layout(self) -> None:
        """Restore useful panel widths and guarantee the 3D viewport stays visible."""
        splitter = getattr(self, "workspace_splitter", None)
        if splitter is None:
            return
        width = max(splitter.width(), self.width() - 24)
        splitter.setSizes([
            max(120, int(width * 0.12)),
            max(150, int(width * 0.17)),
            max(380, int(width * 0.50)),
            max(170, int(width * 0.21)),
        ])
        splitter.setCollapsible(2, False)

    def _append_osc_debug(self, message: str) -> None:
        if hasattr(self, "osc_debug_log"):
            stamp = datetime.now().strftime("%H:%M:%S")
            self.osc_debug_log.appendPlainText(f"[{stamp}] {message}")

    def _refresh_inspector(self) -> None:
        """Coalesce frequent state changes into a calm, 5 Hz Inspector refresh."""
        if not self._inspector_refresh_timer.isActive():
            self._inspector_refresh_timer.start()

    def _update_inspector_labels(self) -> None:
        """Reflect the latest application state in the Inspector labels."""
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
        model_name = POSE_ENGINES[self._selected_pose_engine]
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
        osc_state = "Running" if self.runtime.osc.enabled else "Stopped"
        values = {
            "session": f"State: {self._tracking_state} · Cameras streaming: {connected}/{camera_total}",
            "calibration": f"Cameras calibrated: {calibrated} · Profile: {profile_name}",
            "tracking": f"Pose model: {model_state} · {model_name} · Tracked persons: {tracked}",
            "filter": (
                "One-Euro filter: Active" if self._filter_active
                else "One-Euro filter: Waiting for reconstructed pose data"
            ),
            "osc": f"Target: {self.osc_host.text()}:{self.osc_port.value()} · {osc_state}",
        }
        for key, value in values.items():
            label = self.inspector_labels[key]
            if label.text() != value:
                label.setText(value)

    def _on_camera_connection(self, source: int | str, state: str) -> None:
        self._camera_connection_states[source] = state
        self._refresh_inspector()

    def _on_tracking_status(self, message: str) -> None:
        if "Pose engine ready" in message:
            self._pose_model_loaded = True
        elif "Loading pose engine" in message:
            self._pose_model_loaded = False
        if "Waiting for synchronized frames" in message:
            self._tracking_state = "Waiting for cameras"
        elif "Tracking active" in message:
            self._tracking_state = "Tracking"
        elif "Pose processing unhealthy" in message:
            self._tracking_state = "Error"
        # Keep the detailed per-frame diagnostics visible while the compact
        # status header reports worker health and synchronization state.
        if self._tracking_monitor_status is not None:
            self._tracking_monitor_status.setText(message)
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
        self.tracking_metrics_label = muted("FPS: — · inference: — ms · camera skew: — ms")
        toolbar.addWidget(self.tracking_metrics_label)
        self.frame_view_button = QPushButton("Frame Skeleton")
        self.frame_view_button.clicked.connect(self._frame_view)
        toolbar.addWidget(self.frame_view_button)
        toolbar.addWidget(QLabel("Perspective"))
        layout.addLayout(toolbar)

        self.viewport_status = muted("Waiting for reconstructed 3D joints…")
        self.viewport_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.viewport_status)
        self.viewport_widget = create_viewport()
        self.viewport_widget.setObjectName("Vectra3DViewport")
        self.viewport_widget.setMinimumSize(320, 240)
        if not callable(getattr(self.viewport_widget, "frame_skeleton", None)):
            self.viewport_status.setText(
                "OpenGL 3D renderer unavailable · showing 2D fallback. "
                "Install the graphics dependencies and update the GPU driver."
            )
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
        panel, panel_layout = make_panel("Inspector")
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(8)

        self.inspector_labels: dict[str, QLabel] = {}
        sections = [
            ("SESSION", "session", "State: Idle"),
            ("CALIBRATION", "calibration", "No calibration profile loaded"),
            ("TRACKING", "tracking", "Pose model: Not loaded"),
            ("FILTER", "filter", "One-Euro filter: Waiting for pose data"),
            ("OSC OUTPUT", "osc", "Target: 127.0.0.1:9000 · Disabled"),
        ]
        for heading, key, initial in sections:
            group, group_layout = make_panel(heading)
            detail = muted(initial)
            detail.setMinimumWidth(0)
            self.inspector_labels[key] = detail
            group_layout.addWidget(detail)
            layout.addWidget(group)

        imu_group, imu_layout = make_panel("IMU TRACKER · SLIMEVR")
        imu_status = QLabel("●  STARTING VMC LISTENER")
        imu_status.setObjectName("Muted")
        imu_status.setStyleSheet("color: #e5a84b; font-weight: 700;")
        self.imu_status_label = imu_status
        imu_layout.addWidget(imu_status)
        imu_form = QFormLayout()
        self.imu_device_label = muted("SlimeVR Server · ESP32 / LSM6DS3")
        imu_form.addRow("Source", self.imu_device_label)
        self.imu_transport_label = muted(
            "VMC OSC · enable Settings → OSC → VMC in SlimeVR; "
            "send to 127.0.0.1 on port 39539."
        )
        imu_form.addRow("Transport", self.imu_transport_label)
        self.imu_port_spin = QSpinBox()
        self.imu_port_spin.setRange(1, 65535)
        self.imu_port_spin.setValue(39539)
        if self._slimevr_port_settings.is_file():
            try:
                self.imu_port_spin.setValue(
                    int(self._slimevr_port_settings.read_text(encoding="utf-8").strip())
                )
            except (OSError, ValueError):
                logger.warning("Ignoring invalid saved SlimeVR VMC listen port")
        self.imu_port_spin.setToolTip("Must match SlimeVR Server → Settings → OSC → VMC → Port Out.")
        imu_form.addRow("Listen port", self.imu_port_spin)
        self.imu_yaw_label = muted("—")
        self.imu_pitch_label = muted("—")
        self.imu_roll_label = muted("—")
        imu_form.addRow("Yaw", self.imu_yaw_label)
        imu_form.addRow("Pitch", self.imu_pitch_label)
        imu_form.addRow("Roll", self.imu_roll_label)
        self.imu_rate_label = muted("Waiting for VMC packets")
        imu_form.addRow("Packet rate", self.imu_rate_label)
        imu_layout.addLayout(imu_form)
        self.imu_connect_button = QPushButton("Stop Receiver")
        self.imu_connect_button.clicked.connect(self._toggle_imu_receiver)
        imu_layout.addWidget(self.imu_connect_button)
        imu_actions = QHBoxLayout()
        self.imu_calibrate_button = QPushButton("Calibrate Neutral Pose")
        self.imu_calibrate_button.setEnabled(False)
        self.imu_calibrate_button.setToolTip(
            "Hold a neutral stance, then capture the current SlimeVR tracker orientations."
        )
        self.imu_calibrate_button.clicked.connect(self._calibrate_imu_orientation)
        imu_actions.addWidget(self.imu_calibrate_button)
        self.imu_reset_button = QPushButton("Reset Calibration")
        self.imu_reset_button.setEnabled(False)
        self.imu_reset_button.setToolTip(
            "Clear the saved neutral orientation offsets."
        )
        self.imu_reset_button.clicked.connect(self._reset_imu_orientation)
        imu_actions.addWidget(self.imu_reset_button)
        imu_layout.addLayout(imu_actions)
        self.imu_fusion_checkbox = QCheckBox("Use IMU orientation in skeleton fusion")
        self.imu_fusion_checkbox.setEnabled(False)
        self.imu_fusion_checkbox.setToolTip(
            "Use SlimeVR rotations for matching FBT trackers while retaining camera-derived positions."
        )
        imu_layout.addWidget(self.imu_fusion_checkbox)
        layout.addWidget(imu_group)

        filter_group, filter_layout = make_panel("ONE-EURO PARAMETERS")
        filter_form = QFormLayout()
        self.filter_min_cutoff = QDoubleSpinBox()
        self.filter_min_cutoff.setRange(0.1, 20.0)
        self.filter_min_cutoff.setDecimals(2)
        self.filter_min_cutoff.setSingleStep(0.1)
        self.filter_min_cutoff.setValue(self.runtime.filters.min_cutoff)
        self.filter_min_cutoff.setSuffix(" Hz")
        self.filter_min_cutoff.valueChanged.connect(self._set_filter_min_cutoff)
        filter_form.addRow("Min cutoff", self.filter_min_cutoff)
        self.filter_beta = QDoubleSpinBox()
        self.filter_beta.setRange(0.0, 5.0)
        self.filter_beta.setDecimals(3)
        self.filter_beta.setSingleStep(0.01)
        self.filter_beta.setValue(self.runtime.filters.beta)
        self.filter_beta.valueChanged.connect(self._set_filter_beta)
        filter_form.addRow("Beta", self.filter_beta)
        filter_layout.addLayout(filter_form)
        layout.addWidget(filter_group)

        tracker_group, tracker_layout = make_panel("FBT TRACKERS")
        self.tracker_checks: dict[str, QCheckBox] = {}
        self.tracker_readouts: dict[str, QLabel] = {}
        for tracker_name in (
            "head", "hip", "chest", "left_elbow", "right_elbow",
            "left_knee", "right_knee", "left_foot", "right_foot",
        ):
            row = QHBoxLayout()
            check = QCheckBox(tracker_name.replace("_", " ").title())
            check.setChecked(True)
            self.tracker_checks[tracker_name] = check
            readout = muted("—")
            readout.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.tracker_readouts[tracker_name] = readout
            row.addWidget(check)
            row.addStretch(1)
            row.addWidget(readout)
            tracker_layout.addLayout(row)
        origin_form = QFormLayout()
        self.skeleton_offset_spins = []
        for axis in ("X", "Y", "Z"):
            spin = QDoubleSpinBox()
            spin.setRange(-20.0, 20.0)
            spin.setDecimals(3)
            spin.setSingleStep(0.05)
            spin.setValue(0.0)
            spin.setSuffix(" m")
            spin.setToolTip(f"Translate the entire tracked skeleton along {axis}. Default is zero.")
            self.skeleton_offset_spins.append(spin)
            origin_form.addRow(f"{axis} offset", spin)
        tracker_layout.addLayout(origin_form)
        reset_origin_button = QPushButton("Reset Skeleton Origin · 0, 0, 0")
        reset_origin_button.clicked.connect(
            lambda: [spin.setValue(0.0) for spin in self.skeleton_offset_spins]
        )
        tracker_layout.addWidget(reset_origin_button)
        layout.addWidget(tracker_group)

        room_map_button = QPushButton("Room Markers · Auto-Localization Setup")
        room_map_button.setToolTip(
            "Create or edit a fixed room-wide map of uniquely numbered ArUco markers. "
            "The map is used by the room-localization backend; camera lens intrinsics "
            "are still required for accurate metric 3D reconstruction."
        )
        room_map_button.clicked.connect(self._open_room_marker_map)
        layout.addWidget(room_map_button)
        self.room_mapped_tracking_button = QPushButton("Start Room-Mapped 3D Tracking · Multi-Camera")
        self.room_mapped_tracking_button.setToolTip(
            "Localize two or more fixed cameras against the saved shared ArUco room map, "
            "then triangulate pose joints from available camera views. Initial lens intrinsics are approximate."
        )
        self.room_mapped_tracking_button.clicked.connect(self._toggle_room_mapped_tracking)
        layout.addWidget(self.room_mapped_tracking_button)
        calibration_button = QPushButton("ArUco Calibration Wizard")
        calibration_button.clicked.connect(self._open_calibration_wizard)
        layout.addWidget(calibration_button)
        extrinsics_button = QPushButton("Multi-Camera Extrinsics Wizard")
        extrinsics_button.clicked.connect(self._open_extrinsics_wizard)
        layout.addWidget(extrinsics_button)
        layout.addWidget(muted("POSE ENGINE"))
        self.pose_engine_combo = QComboBox()
        for engine_id, engine_label in POSE_ENGINES.items():
            self.pose_engine_combo.addItem(engine_label, engine_id)
        current_index = self.pose_engine_combo.findData(self._selected_pose_engine)
        self.pose_engine_combo.setCurrentIndex(max(0, current_index))
        self.pose_engine_combo.currentIndexChanged.connect(self._on_pose_engine_changed)
        layout.addWidget(self.pose_engine_combo)
        model_button = QPushButton("Configure Selected Pose Engine")
        model_button.clicked.connect(self._configure_selected_pose_engine)
        layout.addWidget(model_button)
        downloads_button = QPushButton("Manage / Download Pose Models…")
        downloads_button.clicked.connect(self._open_pose_model_manager)
        layout.addWidget(downloads_button)
        self.start_button = QPushButton("Start Real Tracking")
        self.start_button.setObjectName("Primary")
        self.start_button.setToolTip(
            "Run the selected pose engine on calibrated live cameras and reconstruct a 3D skeleton."
        )
        self.start_button.clicked.connect(self._toggle_live_pose)
        self.live_pose_button = self.start_button
        layout.addWidget(self.start_button)
        self.camera_uncalibrated_button = QPushButton(
            "Start Uncalibrated Camera Tracking · 2D"
        )
        self.camera_uncalibrated_button.setToolTip(
            "Run independent 2D pose detection on every connected live camera without "
            "intrinsics or extrinsics. Shows skeleton overlays in each camera preview. "
            "It does not produce depth, calibrated FBT positions, or 3D fusion."
        )
        self.camera_uncalibrated_button.clicked.connect(
            self._toggle_uncalibrated_camera_tracking
        )
        layout.addWidget(self.camera_uncalibrated_button)
        self.imu_only_button = QPushButton("Start IMU-Only Mode · No Camera Calibration")
        self.imu_only_button.setToolTip(
            "Run a waist-orientation monitor using SlimeVR without loading camera calibration. "
            "A single IMU does not provide full-body position or a 3D skeleton."
        )
        self.imu_only_button.clicked.connect(self._toggle_imu_only_mode)
        layout.addWidget(self.imu_only_button)
        monitor_button = QPushButton("Open Live Tracking Monitor")
        monitor_button.clicked.connect(self._show_tracking_monitor)
        layout.addWidget(monitor_button)
        self.record_button = QPushButton("●  Record Take")
        self.record_button.setCheckable(True)
        self.record_button.toggled.connect(self._toggle_recording)
        layout.addWidget(self.record_button)
        self.osc_enabled = QCheckBox("Enable VRChat OSC output")
        self.osc_enabled.toggled.connect(self._configure_osc)
        layout.addWidget(self.osc_enabled)
        self.osc_start_button = QPushButton("Start OSC Output")
        self.osc_start_button.setToolTip(
            "Open the UDP OSC sender now; tracking can begin later. "
            "Default VRChat target is 127.0.0.1:9000."
        )
        self.osc_start_button.clicked.connect(self._start_osc_output)
        layout.addWidget(self.osc_start_button)
        self.osc_host = QLineEdit("127.0.0.1")
        self.osc_host.setPlaceholderText("OSC host / headset IP")
        layout.addWidget(self.osc_host)
        self.osc_port = QSpinBox()
        self.osc_port.setRange(1, 65535)
        self.osc_port.setValue(9000)
        layout.addWidget(self.osc_port)
        self.relay_enabled = QCheckBox("Enable Roblox / HTTP JSON relay")
        self.relay_enabled.toggled.connect(self._configure_relay)
        layout.addWidget(self.relay_enabled)
        self.relay_port = QSpinBox()
        self.relay_port.setRange(1, 65535)
        self.relay_port.setValue(8765)
        layout.addWidget(self.relay_port)
        self.relay_url_label = muted("Relay: stopped")
        layout.addWidget(self.relay_url_label)
        zero_button = QPushButton("Send Zero / Reset Pose")
        zero_button.setObjectName("Danger")
        zero_button.clicked.connect(self._send_zero)
        layout.addWidget(zero_button)
        layout.addStretch(1)
        scroll.setWidget(content)
        panel_layout.addWidget(scroll, 1)
        return panel

    def _open_pose_model_manager(self) -> None:
        from vectra.ui.pose_model_manager import PoseModelManagerDialog

        dialog = PoseModelManagerDialog(
            openpose_root=self._openpose_root,
            mediapipe_model=self._mediapipe_model_path,
            yolo_model=self._yolo_model_path,
            directml_model=self._directml_model_path,
            parent=self,
        )
        dialog.exec()

    def _open_room_marker_map(self) -> None:
        """Open the room map editor and offer a live reference-camera auto-map."""
        cameras = []
        for key in self._camera_cards:
            if isinstance(key, int):
                source = key
                label = f"USB Camera {key + 1}"
            elif isinstance(key, str) and key.startswith("network:") and "://" in key:
                source = key.removeprefix("network:")
                profile = self._network_by_url.get(source)
                label = profile.name if profile else "Network Camera"
            else:
                continue
            cameras.append((label, source))
        preview = None
        camera_name = ""
        if cameras:
            selected, accepted = QInputDialog.getItem(
                self, "Room map reference camera",
                "Choose the camera that can see the most room markers:",
                [item[0] for item in cameras], 0, False,
            )
            if accepted:
                camera_name, source = next(item for item in cameras if item[0] == selected)
                preview = self._preview_workers.get(source)
                if preview is None:
                    self._toggle_preview(source)
                    preview = self._preview_workers.get(source)
        dialog = RoomMarkerMapDialog(
            config.calibrations_dir / "room_map.json", self,
            preview_worker=preview, camera_name=camera_name,
        )
        if dialog.exec():
            self.statusBar().showMessage(
                "Room marker map saved · fixed marker layout is ready for camera localization"
            )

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

    def _toggle_live_pose(self) -> None:
        if self._pose_worker is not None:
            self._disconnect_tracking_packet_sources()
            self._pose_worker.stop()
            self._draw_camera_pose_overlays({})
            self._tracking_camera_sources.clear()
            self.live_pose_button.setText("Stopping tracking…")
            self.live_pose_button.setEnabled(False)
            self.statusBar().showMessage("Stopping after the current inference frame…")
            self._tracking_state = "Stopping"
            self._refresh_inspector()
            self.tracking_metrics_label.setText("FPS: — · inference: — ms · camera skew: — ms")
            self._tracking_monitor_message("Stop requested · waiting for inference to finish safely.")
            return
        live_source_count = sum(
            isinstance(key, int) or (
                isinstance(key, str) and key.startswith("network:")
            )
            for key in self._camera_cards
        )
        if live_source_count < 2:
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
            estimator = create_pose_estimator(
                self._selected_pose_engine,
                models_dir=config.models_dir,
                openpose_root=self._openpose_root,
                mediapipe_model=self._mediapipe_model_path,
                yolo_model=self._yolo_model_path,
                directml_model=self._directml_model_path,
                directml_device_id=self._directml_device_id,
            )
            engine=MultiCameraPoseEngine(profile, estimator=estimator)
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
        except (ValueError,OSError) as error:
            QMessageBox.warning(self,"OSC configuration",str(error))
            return
        worker = PoseTrackingWorker(engine, self)
        sources = []
        started_sources = []
        for camera_id in engine.projections:
            source = available[camera_id]
            if source not in self._preview_workers:
                self._toggle_preview(source)
                if source in self._preview_workers:
                    started_sources.append(source)
            preview_worker = self._preview_workers.get(source)
            if preview_worker is None:
                self._disconnect_tracking_packet_sources()
                for started_source in started_sources:
                    self._stop_preview(started_source)
                QMessageBox.warning(
                    self, "Camera unavailable",
                    f"Could not start camera {camera_id}. Check its connection and try again.",
                )
                return
            # Feed the inference mailbox directly from the capture thread.
            # submit_frame is lock-protected and does no image processing; queuing
            # every 30 FPS frame through the GUI thread can otherwise build latency.
            packet_slot = (
                lambda packet, cid=camera_id, target=worker: target.submit_packet(packet, cid)
            )
            preview_worker.frame_packet_ready.connect(
                packet_slot, Qt.ConnectionType.DirectConnection
            )
            self._tracking_packet_slots[source] = packet_slot
            sources.append(source)
        self._tracking_camera_sources = {
            camera_id: available[camera_id] for camera_id in engine.projections
        }
        self._show_tracking_monitor()
        self._tracking_monitor_message(
            f"Calibration loaded. Starting {POSE_ENGINES[self._selected_pose_engine]} and waiting for frames from: "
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
        self.pose_engine_combo.setEnabled(False)
        self.session_label.setText("●  TRACKING · LIVE")
        worker.start()

    def _toggle_room_mapped_tracking(self) -> None:
        """Start multi-view 3D tracking using a fixed shared ArUco room map."""
        if self._pose_worker is not None:
            self._toggle_live_pose()
            return
        if self._uncalibrated_worker is not None or self._imu_only_mode:
            QMessageBox.information(
                self, "Another tracking mode is active",
                "Stop the current tracking mode before starting room-mapped 3D tracking.",
            )
            return
        available = {}
        for key in self._camera_cards:
            if isinstance(key, int):
                available[f"usb:{key}"] = key
            elif isinstance(key, str) and key.startswith("network:"):
                source = key.removeprefix("network:")
                if "://" in source:
                    available[f"network:{source}"] = source
        if len(available) < 2:
            QMessageBox.information(
                self, "Cameras required",
                "Connect at least two live cameras. Three cameras are recommended for your setup.",
            )
            return
        room_path = config.calibrations_dir / "room_map.json"
        try:
            room_map = load_room_map(room_path)
            estimator = create_pose_estimator(
                self._selected_pose_engine,
                models_dir=config.models_dir,
                openpose_root=self._openpose_root,
                mediapipe_model=self._mediapipe_model_path,
                yolo_model=self._yolo_model_path,
                directml_model=self._directml_model_path,
                directml_device_id=self._directml_device_id,
            )
            engine = MultiCameraPoseEngine(
                None, estimator=estimator, room_map=room_map,
                camera_ids=list(available), approximate_fov_deg=70.0,
            )
        except (OSError, ValueError, KeyError, RuntimeError, TypeError) as error:
            QMessageBox.warning(
                self, "Room map unavailable",
                f"{error}\\n\\nOpen Room Markers · Auto-Localization Setup and save room_map.json first.",
            )
            return
        try:
            from vectra.osc.streamer import OSCStreamer
            self.runtime.osc = OSCStreamer(
                self.osc_host.text().strip() or "127.0.0.1", self.osc_port.value()
            )
            self.runtime.osc.enabled = self.osc_enabled.isChecked()
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "OSC configuration", str(error))
            return
        worker = PoseTrackingWorker(engine, self)
        sources = []
        started_sources = []
        for camera_id, source in available.items():
            if source not in self._preview_workers:
                self._toggle_preview(source)
                if source in self._preview_workers:
                    started_sources.append(source)
            preview_worker = self._preview_workers.get(source)
            if preview_worker is None:
                for started_source in started_sources:
                    self._stop_preview(started_source)
                QMessageBox.warning(
                    self, "Camera unavailable",
                    f"Could not start {camera_id}. Check its connection and try again.",
                )
                return
            packet_slot = (
                lambda packet, cid=camera_id, target=worker: target.submit_packet(packet, cid)
            )
            preview_worker.frame_packet_ready.connect(
                packet_slot, Qt.ConnectionType.DirectConnection
            )
            self._tracking_packet_slots[source] = packet_slot
            sources.append(source)
        self._tracking_camera_sources = {
            camera_id: source for camera_id, source in available.items()
        }
        self._active_calibration_profile = None
        self._show_tracking_monitor()
        self._tracking_monitor_message(
            f"Room map loaded: {room_map.name}. Localizing {len(available)} fixed cameras "
            "from shared ArUco markers; estimated 70° horizontal FOV. "
            "Each camera must see at least 3 mapped markers on its first localization."
        )
        worker.pose_ready.connect(self._on_live_pose)
        worker.status_changed.connect(self._on_tracking_status)
        worker.error_occurred.connect(self._live_pose_error)
        worker.finished.connect(self._live_pose_finished)
        self._pose_worker = worker
        self._live_pose_sources = sources
        self._tracking_state = "Starting room-map tracking"
        self._pose_model_loaded = False
        self._filter_active = False
        self._last_live_trackers = {}
        self._refresh_inspector()
        self.live_pose_button.setText("Stop Real Tracking")
        self.room_mapped_tracking_button.setText("Stop Room-Mapped 3D Tracking")
        self.pose_engine_combo.setEnabled(False)
        self.session_label.setText("●  TRACKING · ROOM MAP")
        worker.start()

    def _frame_view(self) -> None:
        frame = getattr(self.viewport_widget, "frame_skeleton", None)
        if callable(frame):
            frame()

    def _toggle_uncalibrated_camera_tracking(self) -> None:
        """Run independent 2D pose detection on every connected camera without calibration."""
        if self._uncalibrated_worker is not None:
            worker = self._uncalibrated_worker
            if worker.isRunning():
                for source, slot in tuple(self._uncalibrated_packet_slots.items()):
                    preview = self._preview_workers.get(source)
                    if preview is not None:
                        try:
                            preview.frame_packet_ready.disconnect(slot)
                        except (RuntimeError, TypeError):
                            pass
                self._uncalibrated_packet_slots.clear()
                worker.stop()
                self.camera_uncalibrated_button.setText("Stopping camera pose…")
                self.camera_uncalibrated_button.setEnabled(False)
                self.statusBar().showMessage("Stopping uncalibrated multi-camera pose detector…")
                return
            self._uncalibrated_worker = None

        if self._pose_worker is not None or self._imu_only_mode:
            QMessageBox.information(
                self, "Another tracking mode is active",
                "Stop the current tracking mode before starting uncalibrated camera tracking.",
            )
            return

        sources = [
            key if isinstance(key, int) else str(key).removeprefix("network:")
            for key in self._camera_cards
            if isinstance(key, int) or (
                isinstance(key, str) and key.startswith("network:")
                and "://" in str(key).removeprefix("network:")
            )
        ]
        if not sources:
            QMessageBox.information(
                self, "No live cameras",
                "Connect or add at least one live USB or network camera first.",
            )
            return

        try:
            estimator = create_pose_estimator(
                self._selected_pose_engine,
                models_dir=config.models_dir,
                openpose_root=self._openpose_root,
                mediapipe_model=self._mediapipe_model_path,
                yolo_model=self._yolo_model_path,
                directml_model=self._directml_model_path,
                directml_device_id=self._directml_device_id,
            )
            worker = UncalibratedCameraPoseWorker(estimator, self)
        except (OSError, ValueError, RuntimeError, TypeError) as error:
            QMessageBox.warning(self, "Could not start pose detector", str(error))
            return

        started_sources: list[int | str] = []
        preview_workers = {}
        for source in sources:
            preview = self._preview_workers.get(source)
            if preview is None:
                self._toggle_preview(source)
                preview = self._preview_workers.get(source)
                if preview is not None:
                    started_sources.append(source)
            if preview is None:
                for started_source in started_sources:
                    self._stop_preview(started_source)
                QMessageBox.warning(
                    self, "Camera unavailable",
                    f"Could not start camera {source}. Check its connection and try again.",
                )
                return
            preview_workers[source] = preview

        self._uncalibrated_sources = list(sources)
        self._uncalibrated_keypoints.clear()
        self._uncalibrated_bboxes.clear()
        self._uncalibrated_diagnostics.clear()
        self._tracking_camera_sources = {
            str(source): source for source in sources
        }
        for source, preview in preview_workers.items():
            camera_id = str(source)
            slot = (
                lambda packet, cid=camera_id, target=worker:
                target.submit_frame(cid, packet.frame)
            )
            preview.frame_packet_ready.connect(
                slot, Qt.ConnectionType.DirectConnection
            )
            self._uncalibrated_packet_slots[source] = slot

        worker.pose_ready.connect(self._on_uncalibrated_camera_pose)
        worker.status_changed.connect(self._on_uncalibrated_camera_status)
        worker.error_occurred.connect(self._live_pose_error)
        worker.finished.connect(self._uncalibrated_camera_finished)
        self._uncalibrated_worker = worker
        self._tracking_state = "Uncalibrated Camera · 2D"
        self._pose_model_loaded = False
        self._last_live_trackers = {}
        self.start_button.setEnabled(False)
        self.imu_only_button.setEnabled(False)
        self.pose_engine_combo.setEnabled(False)
        self.camera_uncalibrated_button.setText("Stop Uncalibrated Camera Tracking")
        self.session_label.setText("●  CAMERA · 2D · UNCALIBRATED")
        self.viewport_widget.set_skeleton({})
        self.viewport_status.setText(
            "UNCALIBRATED MULTI-CAMERA MODE · INDEPENDENT 2D VIEWS\n"
            f"Running pose detection on {len(sources)} camera(s). No calibration file required.\n"
            "Each view is processed separately; no depth or 3D fusion is performed."
        )
        self.tracking_metrics_label.setText("2D inference: waiting for camera frames")
        self._tracking_monitor_message(
            "UNCALIBRATED MULTI-CAMERA MODE · 2D ONLY\n"
            + "\n".join(f"Camera: {source}" for source in sources)
            + "\nEach camera runs independent 2D pose detection. No intrinsics/extrinsics, "
            "cross-camera identity matching, depth, world-space positions, or 3D triangulation."
        )
        self._refresh_inspector()
        worker.start()

    def _on_uncalibrated_camera_status(self, message: str) -> None:
        self._pose_model_loaded = "ready" in message.casefold()
        self._tracking_monitor_message(
            "UNCALIBRATED MULTI-CAMERA MODE · 2D ONLY\n" + message
        )
        self.statusBar().showMessage(message)
        self._refresh_inspector()

    def _on_uncalibrated_camera_pose(self, result: dict) -> None:
        camera_id = str(result.get("camera_id", ""))
        if camera_id not in self._tracking_camera_sources:
            return
        keypoints = result.get("keypoints")
        if keypoints is None:
            self._uncalibrated_keypoints.pop(camera_id, None)
            self._uncalibrated_bboxes.pop(camera_id, None)
        else:
            self._uncalibrated_keypoints[camera_id] = keypoints.tolist()
            bbox = result.get("bbox")
            if bbox is not None:
                self._uncalibrated_bboxes[camera_id] = bbox
            else:
                self._uncalibrated_bboxes.pop(camera_id, None)
        self._uncalibrated_diagnostics[camera_id] = {
            "frame_size": result.get("frame_size") or (1280, 720)
        }
        self._draw_camera_pose_overlays(
            self._uncalibrated_keypoints,
            self._uncalibrated_bboxes,
            self._uncalibrated_diagnostics,
        )
        total_keypoints = sum(
            sum(float(point[2]) >= 0.2 for point in points)
            for points in self._uncalibrated_keypoints.values()
        )
        self.viewport_widget.set_skeleton({})
        if keypoints is None:
            status = f"{camera_id}: no person detected"
        else:
            status = (
                f"{camera_id}: {sum(float(point[2]) >= 0.2 for point in keypoints)} "
                f"visible keypoints · confidence {result.get('confidence', 0.0):.2f}"
            )
        self.viewport_status.setText(
            "UNCALIBRATED MULTI-CAMERA MODE · 2D IMAGE-SPACE POSES\n"
            f"Active camera views: {len(self._uncalibrated_keypoints)} / "
            f"{len(self._uncalibrated_sources)} · visible keypoints: {total_keypoints}\n"
            + status + "\n"
            "Camera previews show 2D skeleton overlays. This is not calibrated 3D tracking."
        )
        self.tracking_metrics_label.setText(
            f"{camera_id} inference: {result.get('inference_ms', 0.0):.1f} ms · "
            f"confidence: {result.get('confidence', 0.0):.2f}"
        )
        self._tracking_monitor_message(
            "UNCALIBRATED MULTI-CAMERA MODE · 2D ONLY\n"
            f"Camera: {camera_id}\n"
            f"Visible keypoints: {0 if keypoints is None else sum(float(point[2]) >= 0.2 for point in keypoints)} / 17\n"
            f"Person confidence: {result.get('confidence', 0.0):.2f}\n"
            f"Inference: {result.get('inference_ms', 0.0):.1f} ms\n"
            "Independent per-camera detection only. No calibration, depth, metric positions, "
            "or 3D reconstruction."
        )

    def _uncalibrated_camera_finished(self) -> None:
        worker = self._uncalibrated_worker
        if worker is not None:
            worker.wait()
        for source, slot in tuple(self._uncalibrated_packet_slots.items()):
            preview = self._preview_workers.get(source)
            if preview is not None:
                try:
                    preview.frame_packet_ready.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        self._uncalibrated_packet_slots.clear()
        self._draw_camera_pose_overlays({})
        self._uncalibrated_worker = None
        self._uncalibrated_sources.clear()
        self._uncalibrated_keypoints.clear()
        self._uncalibrated_bboxes.clear()
        self._uncalibrated_diagnostics.clear()
        self._tracking_camera_sources.clear()
        self.viewport_widget.set_skeleton({})
        self.viewport_status.setText("Waiting for reconstructed 3D joints…")
        self.tracking_metrics_label.setText(
            "FPS: — · inference: — ms · camera skew: — ms"
        )
        self._tracking_state = "Idle"
        self._pose_model_loaded = False
        self.start_button.setEnabled(True)
        self.imu_only_button.setEnabled(True)
        self.pose_engine_combo.setEnabled(True)
        self.camera_uncalibrated_button.setEnabled(True)
        self.camera_uncalibrated_button.setText(
            "Start Uncalibrated Camera Tracking · 2D"
        )
        self.session_label.setText("●  IDLE")
        self._refresh_inspector()
        self.statusBar().showMessage("Uncalibrated camera tracking stopped")

    def _toggle_imu_only_mode(self) -> None:
        """Start a calibration-free IMU orientation session (not camera FBT)."""
        if self._imu_only_mode:
            self._imu_only_mode = False
            self.imu_only_button.setText("Start IMU-Only Mode · No Camera Calibration")
            self.start_button.setEnabled(True)
            self.viewport_status.setText("IMU-only session stopped · waiting for reconstructed 3D joints…")
            self.session_label.setText("●  IDLE")
            self._tracking_state = "Idle"
            self.statusBar().showMessage("IMU-only mode stopped")
            self._refresh_inspector()
            return

        receiver = self._slimevr_receiver
        if receiver is None or not receiver.running:
            QMessageBox.information(
                self, "SlimeVR receiver is not running",
                "Start the SlimeVR VMC receiver and confirm that live tracker packets are arriving first.",
            )
            return
        snapshot = receiver.snapshot()
        rotations = receiver.fused_tracker_rotations()
        if not snapshot["connected"] or "hip" not in rotations:
            QMessageBox.information(
                self, "Waist tracker not ready",
                "Vectra needs a live, recognized, neutrally calibrated waist/hip tracker. "
                "Put on the tracker, wait for VMC packets, then click Calibrate Neutral Pose.",
            )
            return

        self._imu_only_mode = True
        self.imu_only_button.setText("Stop IMU-Only Mode")
        self.start_button.setEnabled(False)
        self._tracking_state = "IMU Only · Hip Orientation"
        self.session_label.setText("●  IMU ONLY · LIVE")
        self.viewport_status.setText(
            "IMU-ONLY MODE · LIVE HIP ORIENTATION\n"
            "No camera calibration required. One IMU provides orientation only — "
            "no 3D body position or full-body skeleton."
        )
        self.statusBar().showMessage(
            "IMU-only mode active · SlimeVR hip orientation is live; camera tracking is not running"
        )
        self._refresh_inspector()

    def _start_imu_receiver(self) -> None:
        """Listen for SlimeVR's VMC OSC output on the configured UDP port."""
        if self._slimevr_receiver is not None and self._slimevr_receiver.running:
            return
        receiver = SlimeVRVMCReceiver(port=self.imu_port_spin.value())
        try:
            host, port = receiver.start()
        except OSError as error:
            self._slimevr_receiver = None
            self.imu_calibrate_button.setEnabled(False)
            self.imu_reset_button.setEnabled(False)
            self.imu_fusion_checkbox.setEnabled(False)
            self.imu_status_label.setText("●  VMC LISTENER FAILED")
            self.imu_status_label.setStyleSheet("color: #f87171; font-weight: 700;")
            self.imu_transport_label.setText(
                f"Could not bind UDP {self.imu_port_spin.value()}: {error}. "
                "Close any other app using this port, then retry."
            )
            self.imu_connect_button.setText("Retry Receiver")
            self.statusBar().showMessage("SlimeVR VMC listener failed · check UDP port")
            logger.exception("Could not start SlimeVR VMC receiver")
            return
        self._slimevr_receiver = receiver
        try:
            self._slimevr_port_settings.write_text(str(port), encoding="utf-8")
        except OSError:
            logger.warning("Could not save SlimeVR VMC listen port", exc_info=True)
        if self._slimevr_calibration_path.is_file():
            try:
                saved = json.loads(
                    self._slimevr_calibration_path.read_text(encoding="utf-8")
                )
                if isinstance(saved, dict):
                    receiver.load_calibration(saved)
            except (OSError, ValueError, TypeError):
                logger.warning("Could not load saved SlimeVR orientation calibration", exc_info=True)
        self.imu_port_spin.setEnabled(False)
        self.imu_connect_button.setText("Stop Receiver")
        self.imu_status_label.setText("●  LISTENING · WAITING FOR SLIMEVR")
        self.imu_status_label.setStyleSheet("color: #e5a84b; font-weight: 700;")
        self.imu_transport_label.setText(
            f"VMC OSC UDP · listening on {host}:{port}. In SlimeVR set VMC Enable, "
            f"Network Address 127.0.0.1 and Port Out {port}."
        )
        self.statusBar().showMessage(f"SlimeVR VMC receiver listening · UDP {host}:{port}")

    def _stop_imu_receiver(self) -> None:
        if self._imu_only_mode:
            self._imu_only_mode = False
            self.imu_only_button.setText("Start IMU-Only Mode · No Camera Calibration")
            self.start_button.setEnabled(True)
            self.session_label.setText("●  IDLE")
            self._tracking_state = "Idle"
            self.viewport_status.setText("Waiting for reconstructed 3D joints…")
        receiver = self._slimevr_receiver
        self._slimevr_receiver = None
        if receiver is not None:
            receiver.close()
        self.imu_port_spin.setEnabled(True)
        self.imu_connect_button.setText("Start Receiver")
        self.imu_status_label.setText("●  VMC LISTENER STOPPED")
        self.imu_status_label.setStyleSheet("color: #a1a1aa; font-weight: 700;")
        self.imu_transport_label.setText("Start the receiver, then enable VMC output in SlimeVR Server.")
        self.imu_rate_label.setText("—")
        self.imu_calibrate_button.setEnabled(False)
        self.imu_reset_button.setEnabled(False)
        self.imu_fusion_checkbox.setChecked(False)
        self.imu_fusion_checkbox.setEnabled(False)
        self.imu_yaw_label.setText("—")
        self.imu_pitch_label.setText("—")
        self.imu_roll_label.setText("—")

    def _toggle_imu_receiver(self) -> None:
        if self._slimevr_receiver is not None and self._slimevr_receiver.running:
            self._stop_imu_receiver()
        else:
            self._start_imu_receiver()

    def _calibrate_imu_orientation(self) -> None:
        receiver = self._slimevr_receiver
        if receiver is None or not receiver.running:
            return
        count = receiver.calibrate_orientation()
        if count == 0:
            self.statusBar().showMessage("No SlimeVR tracker orientations available to calibrate")
            return
        self.imu_fusion_checkbox.setChecked(True)
        try:
            self._slimevr_calibration_path.write_text(
                json.dumps(receiver.export_calibration(), indent=2),
                encoding="utf-8",
            )
        except OSError:
            logger.exception("Could not save SlimeVR orientation calibration")
            self.statusBar().showMessage("Calibration captured but could not be saved to disk")
            return
        self.statusBar().showMessage(
            f"SlimeVR neutral orientation captured · {count} tracker(s) · saved"
        )
        self._refresh_imu_status()

    def _reset_imu_orientation(self) -> None:
        receiver = self._slimevr_receiver
        if receiver is None:
            return
        receiver.reset_orientation()
        self.imu_fusion_checkbox.setChecked(False)
        try:
            self._slimevr_calibration_path.unlink(missing_ok=True)
        except OSError:
            logger.exception("Could not delete saved SlimeVR orientation calibration")
        self.statusBar().showMessage("SlimeVR neutral offsets cleared · recalibrate before fusion")
        self._refresh_imu_status()

    def _refresh_imu_status(self) -> None:
        """Refresh the VMC status/readouts from a thread-safe receiver snapshot."""
        receiver = self._slimevr_receiver
        if receiver is None or not receiver.running:
            return
        snapshot = receiver.snapshot()
        trackers = snapshot["trackers"]
        bones = snapshot["bones"]
        age = snapshot["last_packet_age_s"]
        if not snapshot["ever_received"]:
            self.imu_calibrate_button.setEnabled(False)
            self.imu_reset_button.setEnabled(False)
            self.imu_fusion_checkbox.setEnabled(False)
            self.imu_status_label.setText("●  LISTENING · NO VMC DATA")
            self.imu_status_label.setStyleSheet("color: #e5a84b; font-weight: 700;")
            self.imu_rate_label.setText("0 packets/s")
            self.imu_transport_label.setText(
                f"UDP {receiver.address[0]}:{receiver.address[1]} · waiting for SlimeVR VMC heartbeat. "
                "Check SlimeVR VMC Enable, Network Address and Port Out."
            )
            return
        if not snapshot["connected"]:
            self.imu_status_label.setText("●  VMC SIGNAL LOST")
            self.imu_status_label.setStyleSheet("color: #f87171; font-weight: 700;")
        else:
            self.imu_status_label.setText(
                f"●  CONNECTED · {len(trackers)} TRACKER(S) · {len(bones)} BONES"
            )
            self.imu_status_label.setStyleSheet("color: #4ade80; font-weight: 700;")
        mapped_trackers = {
            name for name in trackers
            if receiver.map_tracker_name(name) is not None
        }
        has_live_orientation = bool(snapshot["connected"] and mapped_trackers)
        self.imu_calibrate_button.setEnabled(has_live_orientation)
        calibrated_count = receiver.calibrated_tracker_count
        self.imu_reset_button.setEnabled(calibrated_count > 0)
        self.imu_fusion_checkbox.setEnabled(
            has_live_orientation and calibrated_count > 0
        )
        self.imu_rate_label.setText(
            f"{snapshot['packet_rate_hz']:.0f} packets/s · {snapshot['packets_received']} total"
        )
        if not mapped_trackers:
            received_names = ", ".join(list(trackers)[:6]) or "none"
            self.imu_transport_label.setText(
                f"VMC OSC UDP {receiver.address[0]}:{receiver.address[1]} · "
                f"connected, but no supported FBT tracker labels found. "
                f"Received: {received_names}"
            )
        elif calibrated_count == 0:
            self.imu_transport_label.setText(
                f"VMC OSC UDP {receiver.address[0]}:{receiver.address[1]} · "
                f"{len(mapped_trackers)} supported tracker(s) · press Calibrate Neutral Pose"
            )
        else:
            self.imu_transport_label.setText(
                f"VMC OSC UDP {receiver.address[0]}:{receiver.address[1]} · "
                f"{calibrated_count} calibrated tracker(s) · last packet {age:.1f}s ago"
            )
        preferred_names = ("waist", "hip", "hips", "pelvis", "chest")
        pose = None
        for preferred in preferred_names:
            pose = next(
                (value for name, value in trackers.items() if preferred in name.casefold()),
                None,
            )
            if pose is not None:
                break
        if pose is None and trackers:
            pose = next(iter(trackers.values()))
        if pose is None:
            for preferred in ("hips", "chest", "spine"):
                pose = next(
                    (value for name, value in bones.items() if preferred in name.casefold()),
                    None,
                )
                if pose is not None:
                    break
        if pose is not None:
            yaw, pitch, roll = pose["euler_ypr_deg"]
            self.imu_yaw_label.setText(f"{yaw:+.1f}°")
            self.imu_pitch_label.setText(f"{pitch:+.1f}°")
            self.imu_roll_label.setText(f"{roll:+.1f}°")
        if self._imu_only_mode:
            rotations = receiver.fused_tracker_rotations()
            hip_rotation = rotations.get("hip")
            if hip_rotation is None or not snapshot["connected"]:
                self.viewport_status.setText(
                    "IMU-ONLY MODE · WAITING FOR LIVE CALIBRATED HIP ORIENTATION"
                )
            else:
                self.viewport_status.setText(
                    "IMU-ONLY MODE · LIVE HIP ORIENTATION\n"
                    f"Roll {hip_rotation[0]:+.1f}° · Pitch {hip_rotation[1]:+.1f}° · "
                    f"Yaw {hip_rotation[2]:+.1f}°\n"
                    "No camera calibration required · no full-body skeleton or position data"
                )

    def _set_filter_min_cutoff(self, value: float) -> None:
        self.runtime.filters.set_parameters(min_cutoff=value)
        self.inspector_labels["filter"].setText(
            f"One-Euro filter: {self.runtime.filters.min_cutoff:.2f} Hz min cutoff · "
            f"beta {self.runtime.filters.beta:.3f}"
        )

    def _set_filter_beta(self, value: float) -> None:
        self.runtime.filters.set_parameters(beta=value)
        self.inspector_labels["filter"].setText(
            f"One-Euro filter: {self.runtime.filters.min_cutoff:.2f} Hz min cutoff · "
            f"beta {self.runtime.filters.beta:.3f}"
        )

    def _update_tracker_readouts(self, joints: dict) -> None:
        """Keep only the newest tracker values and repaint them at 5 Hz."""
        self._pending_tracker_readouts = dict(joints)
        if not self._tracker_readout_timer.isActive():
            self._tracker_readout_timer.start()

    def _apply_tracker_readouts(self) -> None:
        for name, label in self.tracker_readouts.items():
            point = self._pending_tracker_readouts.get(name)
            value = (
                "—" if point is None or len(point) != 3
                else f"{point[0]:+.2f}, {point[1]:+.2f}, {point[2]:+.2f} m"
            )
            if label.text() != value:
                label.setText(value)

    def _on_live_pose(self, result: dict) -> None:
        joints = result.get("fbt", {})
        selected = result.get("selected_people", {})
        now = time.monotonic()
        if self._last_pose_update_time is not None:
            delta = now - self._last_pose_update_time
            if delta > 0:
                instantaneous_fps = 1.0 / delta
                self._live_pose_fps = (
                    instantaneous_fps if self._live_pose_fps <= 0
                    else self._live_pose_fps * 0.8 + instantaneous_fps * 0.2
                )
        self._last_pose_update_time = now
        self._tracking_state = "Tracking" if joints else "Detecting / reconstructing"
        reconstructed = result.get("joints_3d", {})
        residuals = result.get("reprojection_error_px", {})
        camera_details = result.get("camera_diagnostics", {})
        self._draw_camera_pose_overlays(
            result.get("camera_keypoints", {}),
            result.get("camera_bboxes", {}),
            camera_details,
        )
        joint_details = result.get("joint_diagnostics", {})
        rejection_counts = result.get("rejection_counts", {})
        thresholds = result.get("tracking_thresholds", {})
        sync = result.get("synchronization_diagnostics", {})
        inference_ms = result.get("worker_inference_ms", result.get("inference_ms", 0.0))
        skew_ms = result.get("camera_frame_skew_ms", 0.0)
        self.tracking_metrics_label.setText(
            f"FPS: {self._live_pose_fps:.1f} · inference: {inference_ms:.1f} ms · "
            f"camera skew: {skew_ms:.1f} ms"
        )
        lines = [
            f"POSE ENGINE: {result.get('pose_engine', POSE_ENGINES[self._selected_pose_engine])} · "
            f"{result.get('inference_provider', 'provider unknown')} · "
            f"{result.get('inference_ms', 0.0):.1f} ms inference",
            f"CAMERAS WITH PERSON DETECTIONS: {len(selected)} / {len(camera_details)}",
            f"Selected detector IDs: {selected or 'none'}",
            f"PC receive-time skew: {skew_ms:.2f} ms · processed sets: {result.get('processed_sets', 0)}",
            "NOTE: read-return timing is not phone sensor capture-time synchronization.",
            f"Selected frame queue age: {result.get('camera_frame_queue_age_ms', {})}",
            f"Synchronizer: pairs={sync.get('paired_sets', 0)} · skew drops={sync.get('dropped_skew', 0)}",
            f"Frame drops: overflow={sum(sync.get('dropped_overflow', {}).values())} · "
            f"stale={sum(sync.get('dropped_stale', {}).values())} · "
            f"out-of-order={sum(sync.get('ignored_out_of_order', {}).values())}",
            f"3D COCO joints: {len(reconstructed)} / 17",
            f"Usable FBT trackers: {len(joints)}",
            f"Thresholds: confidence >= {thresholds.get('min_confidence', 0.2):.2f} · "
            f"reprojection <= {thresholds.get('max_reprojection_error_px', 12.0):.1f}px",
        ]
        room_localization = result.get("room_localization", {})
        if room_localization:
            lines.append("\\nROOM-MAP CAMERA LOCALIZATION:")
            for camera_id, detail in room_localization.items():
                lines.append(
                    f"{camera_id}: {detail.get('status')} · markers={detail.get('markers_used', detail.get('visible_markers', 0))} · "
                    f"reprojection={detail.get('reprojection_error_px', '—')}px · "
                    f"position={detail.get('camera_position_m', '—')}"
                )
        for camera_id, timing in sync.get("arrival_intervals", {}).items():
            lines.append(
                f"\\n{camera_id} timing: median interval={timing.get('interval_median_ms')} ms · "
                f"jitter={timing.get('interval_jitter_ms')} ms · max={timing.get('interval_max_ms')} ms"
            )
        for camera_id, detail in camera_details.items():
            lines.append(
                f"\n{camera_id}: {detail.get('status', 'unknown')} · "
                f"detections={detail.get('detection_count', 0)} · "
                f"person={detail.get('person_id', 'none')} "
                f"(confidence {detail.get('person_confidence', '—')}) · "
                f"frame={detail.get('frame_size', 'unknown')} · "
                f"epipolar={detail.get('association_epipolar_error_px', '—')}px"
            )
        if residuals:
            mean_error = sum(float(value) for value in residuals.values()) / len(residuals)
            lines.append(f"\nAccepted-joint mean reprojection error: {mean_error:.2f}px")
        else:
            lines.append("\nNo joints passed triangulation.")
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
                    f"views={detail.get('usable_views')}/{len(camera_details)}"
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
            self._last_live_trackers = {}
            self._update_tracker_readouts({})
            self._filter_active = False
            self._refresh_inspector()
            self.viewport_status.setText(
                f"No 3D skeleton yet · {len(selected)} cameras detected · "
                f"{len(reconstructed)} / 17 joints reconstructed. "
                "See Live Tracking Monitor for rejection reasons."
            )
            self.statusBar().showMessage(
                f"No skeleton · {len(selected)} camera detections · "
                f"{len(reconstructed)} reconstructed joints"
            )
            return
        timestamp = float(result.get("timestamp", time.monotonic()))
        filtered = self.runtime.filters.update(joints, timestamp)
        # Keep the user's global skeleton translation explicit and zero by default.
        offset = [spin.value() for spin in self.skeleton_offset_spins]
        enabled = {
            name: [float(point[i]) + offset[i] for i in range(3)]
            for name, point in filtered.items()
            if name in self.tracker_checks and self.tracker_checks[name].isChecked()
        }
        rotations = {
            name: value for name, value in result.get("rotations", {}).items()
            if name in enabled
        }
        if self.imu_fusion_checkbox.isChecked() and self._slimevr_receiver is not None:
            imu_rotations = self._slimevr_receiver.fused_tracker_rotations()
            rotations.update({
                name: value for name, value in imu_rotations.items()
                if name in enabled
            })
        self._last_live_trackers = enabled
        self._update_tracker_readouts(enabled)
        self._filter_active = bool(enabled)
        self._refresh_inspector()
        self.viewport_widget.set_skeleton(enabled)
        self.viewport_status.setText(
            f"Live skeleton · {len(enabled)} enabled trackers · "
            f"{len(reconstructed)} reconstructed COCO joints"
        )
        self.runtime.recorder.write(enabled, timestamp, rotations)
        self.runtime.osc.send_skeleton(enabled, rotations)
        if self.runtime.relay.running:
            self.runtime.relay.publish(enabled, timestamp, rotations)
        if time.monotonic() - self._last_osc_log_time >= 1.0:
            if self.osc_enabled.isChecked():
                self._append_osc_debug(
                    f"OSC TX · {len(enabled)} trackers · "
                    f"{self.osc_host.text()}:{self.osc_port.value()} · "
                    f"{self._live_pose_fps:.1f} frames/s"
                )
            if self.runtime.relay.running:
                self._append_osc_debug(
                    f"HTTP relay published skeleton · {len(enabled)} trackers"
                )
            self._last_osc_log_time = time.monotonic()
        self.runtime.frames += 1
        self.statusBar().showMessage(
            f"Live {POSE_ENGINES[self._selected_pose_engine]} tracking · "
            f"{len(filtered)} trackers · {len(selected)} cameras"
        )

    def _live_pose_error(self,message: str) -> None:
        self.statusBar().showMessage(message)
        self._tracking_state = "Error"
        self._pose_model_loaded = False
        self._refresh_inspector()
        self._tracking_monitor_message("ERROR: " + message)
        logger.error(message)

    def _disconnect_tracking_packet_sources(self) -> None:
        """Detach capture-thread callbacks before a tracking worker is stopped."""
        for source, slot in tuple(self._tracking_packet_slots.items()):
            preview_worker = self._preview_workers.get(source)
            if preview_worker is not None:
                try:
                    preview_worker.frame_packet_ready.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        self._tracking_packet_slots.clear()

    def _live_pose_finished(self) -> None:
        self._disconnect_tracking_packet_sources()
        if self._pose_worker is not None:
            # finished is emitted from the worker thread; wait briefly for Qt's
            # final thread cleanup before releasing the QThread wrapper.
            self._pose_worker.wait()
            self._pose_worker = None
            self._draw_camera_pose_overlays({})
            self._tracking_camera_sources.clear()
            self._tracking_state = "Idle"
            self._pose_model_loaded = False
            self._filter_active = False
            self._last_live_trackers = {}
            self._last_pose_update_time = None
            self._live_pose_fps = 0.0
            self._live_pose_sources = []
            self.viewport_status.setText("Waiting for reconstructed 3D joints…")
            self.tracking_metrics_label.setText(
                "FPS: — · inference: — ms · camera skew: — ms"
            )
            self._refresh_inspector()
            self.live_pose_button.setText("Start Real Tracking")
        if hasattr(self, "room_mapped_tracking_button"):
            self.room_mapped_tracking_button.setText("Start Room-Mapped 3D Tracking · Multi-Camera")
            self.live_pose_button.setEnabled(True)
            self.pose_engine_combo.setEnabled(True)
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

    def _start_osc_output(self) -> None:
        """Create and enable the OSC sender independently of the tracking worker."""
        try:
            from vectra.osc.streamer import OSCStreamer

            host = self.osc_host.text().strip() or "127.0.0.1"
            port = self.osc_port.value()
            current = self.runtime.osc
            if current.host != host or current.port != port:
                current.enabled = False
                self.runtime.osc = OSCStreamer(host, port)
            self.runtime.osc.enabled = True
            self.osc_enabled.blockSignals(True)
            self.osc_enabled.setChecked(True)
            self.osc_enabled.blockSignals(False)
            self._configure_osc(True)
            self.statusBar().showMessage(f"OSC output ready · {host}:{port}")
        except (ValueError, OSError) as error:
            self.osc_enabled.blockSignals(True)
            self.osc_enabled.setChecked(False)
            self.osc_enabled.blockSignals(False)
            QMessageBox.warning(self, "OSC could not start", str(error))

    def _configure_osc(self, enabled: bool) -> None:
        if enabled:
            try:
                from vectra.osc.streamer import OSCStreamer

                host = self.osc_host.text().strip() or "127.0.0.1"
                port = self.osc_port.value()
                current = self.runtime.osc
                if current.host != host or current.port != port:
                    current.enabled = False
                    self.runtime.osc = OSCStreamer(host, port)
                self.runtime.osc.enabled = True
            except (ValueError, OSError) as error:
                self.osc_enabled.blockSignals(True)
                self.osc_enabled.setChecked(False)
                self.osc_enabled.blockSignals(False)
                QMessageBox.warning(self, "OSC could not start", str(error))
                enabled = False
        else:
            self.runtime.osc.enabled = False
        self.osc_start_button.setText("OSC Output Running" if enabled else "Start OSC Output")
        self.osc_start_button.setEnabled(not enabled)
        self.osc_host.setEnabled(not enabled)
        self.osc_port.setEnabled(not enabled)
        self._append_osc_debug(
            f"OSC {'enabled' if enabled else 'disabled'} · "
            f"{self.osc_host.text()}:{self.osc_port.value()}"
        )
        self._refresh_inspector()

    def _configure_relay(self, enabled: bool) -> None:
        try:
            if enabled:
                self.runtime.relay.port = self.relay_port.value()
                host,port=self.runtime.relay.start()
                self.relay_url_label.setText(f"GET http://{host}:{port}/skeleton")
                self.relay_port.setEnabled(False)
                self._append_osc_debug(f"HTTP relay started · {host}:{port}")
            else:
                self.runtime.relay.close()
                self.relay_url_label.setText("Relay: stopped")
                self.relay_port.setEnabled(True)
                self._append_osc_debug("HTTP relay stopped")
        except OSError as error:
            self.relay_enabled.blockSignals(True)
            self.relay_enabled.setChecked(False)
            self.relay_enabled.blockSignals(False)
            QMessageBox.warning(self,"HTTP relay could not start",str(error))

    def _send_zero(self) -> None:
        try:
            self.runtime.osc.send_zero()
            self.runtime.filters.reset()
            self._append_osc_debug("OSC zero / reset pose packets sent")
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

    def _on_pose_engine_changed(self, _index: int) -> None:
        if self._pose_worker is not None:
            return
        engine_id = self.pose_engine_combo.currentData()
        if engine_id not in POSE_ENGINES:
            return
        self._selected_pose_engine = engine_id
        try:
            config.config_dir.mkdir(parents=True, exist_ok=True)
            self._pose_engine_settings.write_text(engine_id, encoding="utf-8")
        except OSError as error:
            QMessageBox.warning(self, "Could not save pose engine", str(error))
        self._pose_model_loaded = False
        self._refresh_inspector()
        self.statusBar().showMessage(f"Pose engine selected · {POSE_ENGINES[engine_id]}")

    def _configure_selected_pose_engine(self) -> None:
        engine_id = self._selected_pose_engine
        if engine_id == "openpose":
            selected = QFileDialog.getExistingDirectory(
                self, "Select OpenPose installation folder", str(self._openpose_root)
            )
            if not selected:
                return
            self._openpose_root = Path(selected).expanduser().resolve()
            target = config.config_dir / "openpose_root.txt"
            value = str(self._openpose_root)
        elif engine_id == "mediapipe":
            selected, _ = QFileDialog.getOpenFileName(
                self, "Select MediaPipe Pose Landmarker model", str(self._mediapipe_model_path),
                "MediaPipe task model (*.task)"
            )
            if not selected:
                return
            self._mediapipe_model_path = Path(selected).expanduser().resolve()
            target = config.config_dir / "mediapipe_model.txt"
            value = str(self._mediapipe_model_path)
        elif engine_id == "yolo":
            selected, _ = QFileDialog.getOpenFileName(
                self, "Select YOLO Pose model", str(self._yolo_model_path),
                "PyTorch model (*.pt)"
            )
            if not selected:
                return
            self._yolo_model_path = Path(selected).expanduser().resolve()
            target = config.config_dir / "yolo_model.txt"
            value = str(self._yolo_model_path)
        elif engine_id == "directml":
            selected, _ = QFileDialog.getOpenFileName(
                self, "Select exported YOLO Pose ONNX model", str(self._directml_model_path),
                "ONNX model (*.onnx)"
            )
            if not selected:
                return
            self._directml_model_path = Path(selected).expanduser().resolve()
            device_id, accepted = QInputDialog.getInt(
                self, "DirectML adapter", "DXGI adapter index:",
                self._directml_device_id, 0, 16, 1
            )
            if not accepted:
                return
            self._directml_device_id = device_id
            target = config.config_dir / "directml_model.txt"
            value = str(self._directml_model_path)
        else:
            QMessageBox.information(self, "Pose engine", "Select a supported pose engine.")
            return
        try:
            config.config_dir.mkdir(parents=True, exist_ok=True)
            if engine_id == "directml":
                (config.config_dir / "directml_device_id.txt").write_text(
                    str(self._directml_device_id), encoding="utf-8"
                )
            target.write_text(value, encoding="utf-8")
        except OSError as error:
            QMessageBox.warning(self, "Could not save model path", str(error))
            return
        self._pose_model_loaded = False
        self._refresh_inspector()
        self.statusBar().showMessage(f"Saved {POSE_ENGINES[engine_id]} configuration")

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
        raw_pixmap = QPixmap.fromImage(image)
        if source is not None:
            self._camera_raw_pixmaps[source] = raw_pixmap
        target.setPixmap(
            raw_pixmap.scaled(
                target.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        if source in self._camera_popouts:
            self._camera_popouts[source].set_frame(image)
        if source in self._uncalibrated_sources:
            self._draw_camera_pose_overlays(
                self._uncalibrated_keypoints,
                self._uncalibrated_bboxes,
                self._uncalibrated_diagnostics,
            )

    def _draw_camera_pose_overlays(
        self,
        camera_keypoints: dict | None,
        camera_bboxes: dict | None = None,
        camera_diagnostics: dict | None = None,
    ) -> None:
        """Draw the latest selected COCO-17 pose over each camera preview."""
        camera_keypoints = camera_keypoints or {}
        camera_bboxes = camera_bboxes or {}
        camera_diagnostics = camera_diagnostics or {}
        bones = (
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
            (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4),
        )
        for camera_id, source in self._tracking_camera_sources.items():
            card = self._camera_cards.get(source if isinstance(source, int) else (
                source if source in self._recorded_clips else f"network:{source}"
            ))
            if card is None:
                continue
            _frame, preview, _toggle = card
            raw = self._camera_raw_pixmaps.get(source)
            if raw is None or raw.isNull():
                continue
            pixmap = raw.scaled(
                preview.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            points = camera_keypoints.get(camera_id)
            if points:
                detail = camera_diagnostics.get(camera_id, {})
                frame_size = detail.get("frame_size") or [raw.width(), raw.height()]
                frame_width = max(1.0, float(frame_size[0]))
                frame_height = max(1.0, float(frame_size[1]))
                scale_x = pixmap.width() / frame_width
                scale_y = pixmap.height() / frame_height
                painter = QPainter(pixmap)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                skeleton_pen = QPen(QColor("#54d6ff"), 2.2)
                skeleton_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                painter.setPen(skeleton_pen)
                pixel_points = []
                for point in points:
                    x, y, confidence = (float(point[0]), float(point[1]), float(point[2]))
                    pixel_points.append((
                        int(round(x * scale_x)),
                        int(round(y * scale_y)),
                        confidence,
                    ))
                for first, second in bones:
                    a, b = pixel_points[first], pixel_points[second]
                    if a[2] >= 0.2 and b[2] >= 0.2:
                        painter.drawLine(a[0], a[1], b[0], b[1])
                painter.setPen(QPen(QColor("#0b1118"), 1.0))
                painter.setBrush(QColor("#7ce7ff"))
                for x, y, confidence in pixel_points:
                    if confidence >= 0.2:
                        painter.drawEllipse(x - 3, y - 3, 6, 6)
                bbox = camera_bboxes.get(camera_id)
                if bbox and len(bbox) == 4:
                    x1, y1, x2, y2 = bbox
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(QPen(QColor("#a78bfa"), 1.6))
                    painter.drawRect(
                        int(x1 * scale_x), int(y1 * scale_y),
                        int((x2 - x1) * scale_x), int((y2 - y1) * scale_y),
                    )
                painter.end()
            preview.setPixmap(pixmap)

    def _popout_camera(self, source: int | str, title: str) -> None:
        window = self._camera_popouts.get(source)
        if window is None:
            window = CameraPopoutWindow(title, self)
            self._camera_popouts[source] = window
            window.finished.connect(lambda _result, key=source: self._camera_popouts.pop(key, None))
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
        self._camera_raw_pixmaps.pop(source, None)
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
            self._disconnect_tracking_packet_sources()
            worker.stop()
            worker.wait()
            self._pose_worker = None
        if self._uncalibrated_worker is not None:
            worker = self._uncalibrated_worker
            for source, slot in tuple(self._uncalibrated_packet_slots.items()):
                preview = self._preview_workers.get(source)
                if preview is not None:
                    try:
                        preview.frame_packet_ready.disconnect(slot)
                    except (RuntimeError, TypeError):
                        pass
            self._uncalibrated_packet_slots.clear()
            worker.stop()
            worker.wait()
            self._uncalibrated_worker = None
        for index in tuple(self._preview_workers):
            self._stop_preview(index)
        self._playback_timer.stop()
        self._imu_status_timer.stop()
        if self._slimevr_receiver is not None:
            self._slimevr_receiver.close()
            self._slimevr_receiver = None
        for window in tuple(self._camera_popouts.values()):
            window.close()
        self._camera_popouts.clear()
        self.runtime.close()
        self.camera_manager.close_all()
        super().closeEvent(event)
