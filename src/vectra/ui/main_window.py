"""Main Vectra motion-capture studio workspace."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QListWidget, QMainWindow, QMessageBox,
    QPushButton, QSplitter, QVBoxLayout, QWidget,
)
from loguru import logger

from vectra.cameras.manager import CameraManager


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
        self._build_workspace()
        self.statusBar().showMessage("Ready · No tracking session active")

    def _build_workspace(self) -> None:
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(12, 10, 12, 8)
        root_layout.setSpacing(10)

        header = QHBoxLayout()
        brand = QLabel("VECTRA")
        brand.setStyleSheet("font-size: 19pt; font-weight: 800; letter-spacing: 3px; color: #f3f4f6;")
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
        splitter.setSizes([190, 250, 780, 280])
        root_layout.addWidget(splitter, 1)
        self.setCentralWidget(root)

    def _project_panel(self) -> QFrame:
        panel, layout = make_panel("Project Explorer")
        layout.addWidget(muted("PROJECT"))
        layout.addWidget(QLabel("Untitled Session"))
        tree = QListWidget()
        tree.addItems(["▾  Cameras", "    Camera 1", "    Camera 2", "▾  Calibration", "    Room Profile", "▾  Recordings", "    Takes", "▾  Presets", "    Default FBT"])
        layout.addWidget(tree, 1)
        export_button = QPushButton("Open Exports Folder")
        export_button.setEnabled(False)
        export_button.setToolTip("Export folder integration will be added with the recording subsystem.")
        layout.addWidget(export_button)
        return panel

    def _camera_panel(self) -> QFrame:
        panel, layout = make_panel("Camera Feeds")
        layout.addWidget(muted("LOCAL DEVICES · USB / UVC"))
        self.camera_list = QVBoxLayout()
        self.camera_empty = muted("No cameras discovered yet. Connect a camera, then scan for devices.")
        self.camera_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.camera_list.addWidget(self.camera_empty)
        layout.addLayout(self.camera_list, 1)
        scan_button = QPushButton("Scan for Cameras")
        scan_button.setObjectName("Primary")
        scan_button.clicked.connect(self._scan_cameras)
        layout.addWidget(scan_button)
        layout.addWidget(muted("Network streams and detachable camera windows are planned for the camera subsystem milestone."))
        return panel

    def _viewport_panel(self) -> QFrame:
        panel, layout = make_panel("3D Viewport")
        toolbar = QHBoxLayout()
        toolbar.addWidget(muted("WORLD SPACE  ·  METERS"))
        toolbar.addStretch(1)
        toolbar.addWidget(QLabel("Perspective"))
        layout.addLayout(toolbar)

        viewport = QFrame()
        viewport.setStyleSheet("background-color: #0b0e12; border: 1px solid #252b35; border-radius: 8px;")
        viewport_layout = QVBoxLayout(viewport)
        viewport_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        viewport_layout.addWidget(QLabel("◈"), alignment=Qt.AlignmentFlag.AlignCenter)
        title = QLabel("3D SCENE VIEWPORT")
        title.setStyleSheet("font-size: 15pt; font-weight: 700; color: #aeb6c4; border: none;")
        viewport_layout.addWidget(title, alignment=Qt.AlignmentFlag.AlignCenter)
        viewport_layout.addWidget(muted("The interactive 3D renderer and live fused skeleton will be connected in a later milestone."), alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(viewport, 1)

        timeline, timeline_layout = make_panel("Timeline · Take 001")
        timeline_layout.addWidget(muted("00:00:00.000     ───────────────────────────────────────────────     00:00:10.000"))
        controls = QHBoxLayout()
        for text in ("⏮", "▶", "⏭", "● Record", "Loop"):
            button = QPushButton(text)
            button.setEnabled(False)
            controls.addWidget(button)
        controls.addStretch(1)
        controls.addWidget(muted("FPS: —   LATENCY: —"))
        timeline_layout.addLayout(controls)
        layout.addWidget(timeline)
        return panel

    def _inspector_panel(self) -> QFrame:
        panel, layout = make_panel("Inspector")
        sections = [
            ("SESSION", "State: Idle\nMode: Not calibrated"),
            ("CALIBRATION", "Cameras calibrated: 0\nRoom profile: None"),
            ("TRACKING", "Pose model: Not loaded\nTracked persons: 0"),
            ("FILTER", "One-Euro filter: Not active\nMin cutoff: 1.0 · Beta: 0.0"),
            ("OSC OUTPUT", "Target: 127.0.0.1:9000\nTransport: Disconnected"),
        ]
        for heading, body in sections:
            group, group_layout = make_panel(heading)
            group_layout.addWidget(muted(body))
            layout.addWidget(group)
        layout.addStretch(1)
        self.start_button = QPushButton("Start Live Session")
        self.start_button.setObjectName("Primary")
        self.start_button.setEnabled(False)
        self.start_button.setToolTip("Live streaming stays disabled until calibration and tracking are implemented and validated.")
        layout.addWidget(self.start_button)
        zero_button = QPushButton("Send Zero / Reset Pose")
        zero_button.setObjectName("Danger")
        zero_button.setEnabled(False)
        zero_button.setToolTip("OSC output is not active in this foundation build.")
        layout.addWidget(zero_button)
        return panel

    def _scan_cameras(self) -> None:
        self.statusBar().showMessage("Scanning local camera devices…")
        try:
            devices = self.camera_manager.discover_devices()
        except Exception as error:
            logger.exception("Camera discovery failed")
            QMessageBox.warning(self, "Camera scan failed", str(error))
            self.statusBar().showMessage("Camera scan failed")
            return

        while self.camera_list.count():
            item = self.camera_list.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        if not devices:
            self.camera_list.addWidget(muted("No usable local cameras found. Check permissions and connections, then scan again."))
        for device in devices:
            card = QFrame()
            card.setStyleSheet("background-color: #11151b; border: 1px solid #303744; border-radius: 6px;")
            card_layout = QVBoxLayout(card)
            card_layout.addWidget(QLabel(device.name))
            card_layout.addWidget(muted(f"Device index {device.index} · {device.identifier}"))
            card_layout.addWidget(muted("Discovered · Preview capture is the next camera milestone"))
            self.camera_list.addWidget(card)
        self.camera_list.addStretch(1)
        self.statusBar().showMessage(f"Camera scan complete · {len(devices)} usable device(s) found")

    def closeEvent(self, event) -> None:
        self.camera_manager.close_all()
        super().closeEvent(event)
