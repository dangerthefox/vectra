"""Main Vectra motion-capture studio workspace."""

from urllib.parse import urlparse

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QInputDialog,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from loguru import logger

from vectra.cameras.manager import CameraManager
from vectra.cameras.preview import CameraPreviewWorker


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
        self._camera_layout: QVBoxLayout | None = None
        self._camera_empty: QLabel | None = None
        self._build_workspace()
        self.statusBar().showMessage("Ready · No tracking session active")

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

    def _project_panel(self) -> QFrame:
        panel, layout = make_panel("Project Explorer")
        layout.addWidget(muted("PROJECT"))
        layout.addWidget(QLabel("Untitled Session"))
        tree = QListWidget()
        tree.addItems(
            [
                "▾  Cameras",
                "    Camera 1",
                "    Camera 2",
                "▾  Calibration",
                "    Room Profile",
                "▾  Recordings",
                "    Takes",
                "▾  Presets",
                "    Default FBT",
            ]
        )
        layout.addWidget(tree, 1)
        export_button = QPushButton("Open Exports Folder")
        export_button.setEnabled(False)
        export_button.setToolTip(
            "Export folder integration will be added with the recording subsystem."
        )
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

        viewport = QFrame()
        viewport.setStyleSheet(
            "background-color: #0b0e12; border: 1px solid #252b35; border-radius: 8px;"
        )
        viewport_layout = QVBoxLayout(viewport)
        viewport_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        glyph = QLabel("◈")
        glyph.setStyleSheet("font-size: 36pt; color: #6d5dfc; border: none;")
        viewport_layout.addWidget(glyph, alignment=Qt.AlignmentFlag.AlignCenter)
        title = QLabel("3D SCENE VIEWPORT")
        title.setStyleSheet(
            "font-size: 15pt; font-weight: 700; color: #aeb6c4; border: none;"
        )
        viewport_layout.addWidget(title, alignment=Qt.AlignmentFlag.AlignCenter)
        viewport_layout.addWidget(
            muted(
                "The interactive 3D renderer and live fused skeleton will be "
                "connected in a later milestone."
            ),
            alignment=Qt.AlignmentFlag.AlignCenter,
        )
        layout.addWidget(viewport, 1)

        timeline, timeline_layout = make_panel("Timeline · Take 001")
        timeline_layout.addWidget(
            muted(
                "00:00:00.000     ─────────────────────────────────────"
                "     00:00:10.000"
            )
        )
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
        self.start_button.setToolTip(
            "Live streaming stays disabled until calibration and tracking are implemented."
        )
        layout.addWidget(self.start_button)
        zero_button = QPushButton("Send Zero / Reset Pose")
        zero_button.setObjectName("Danger")
        zero_button.setEnabled(False)
        zero_button.setToolTip("OSC output is not active in this foundation build.")
        layout.addWidget(zero_button)
        return panel

    def _clear_camera_cards(self) -> None:
        assert self._camera_layout is not None
        while self._camera_layout.count():
            item = self._camera_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._camera_cards.clear()
        self._camera_empty = None

    def _add_network_camera(self) -> None:
        """Add an RTSP or HTTP(S) camera stream by URL."""
        url, accepted = QInputDialog.getText(
            self,
            "Add Network Camera",
            "Camera stream URL (RTSP / HTTP / HTTPS):",
        )
        if not accepted:
            return
        url = url.strip()
        parsed = urlparse(url)
        supported_schemes = {"rtsp", "rtsps", "http", "https"}
        if parsed.scheme.lower() not in supported_schemes or not parsed.netloc:
            QMessageBox.warning(
                self, "Invalid stream URL",
                "Enter a complete RTSP, RTSP-over-TLS, HTTP, or HTTPS URL.",
            )
            return
        source_id = f"network:{url}"
        if source_id in self._camera_cards:
            self.statusBar().showMessage("That network camera is already in the list")
            return
        self._add_camera_card(
            source_id,
            url,
            f"Network Camera · {parsed.hostname or 'Stream'}",
            "Network",
        )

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

    def _scan_cameras(self) -> None:
        saved_network_sources = [
            key.removeprefix("network:")
            for key in self._camera_cards
            if isinstance(key, str) and key.startswith("network:")
        ]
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
        if not devices and not saved_network_sources:
            assert self._camera_layout is not None
            self._camera_empty = muted(
                "No cameras found. Connect a local camera or add a network stream."
            )
            self._camera_layout.addWidget(self._camera_empty)
        for device in devices:
            self._add_camera_card(
                device.index, device.index, device.name, f"Device {device.index}"
            )
        for url in saved_network_sources:
            parsed = urlparse(url)
            self._add_camera_card(
                f"network:{url}",
                url,
                f"Network Camera · {parsed.hostname or 'Stream'}",
                "Network",
            )
        self.statusBar().showMessage(
            f"Camera scan complete · {len(devices)} usable device(s) found"
        )

    def _toggle_preview(self, source: int | str) -> None:
        if source in self._preview_workers:
            self._stop_preview(source)
            return

        card_key = source if isinstance(source, int) else f"network:{source}"
        card_data = self._camera_cards.get(card_key)
        if card_data is None:
            return
        _card, preview, toggle = card_data
        worker = CameraPreviewWorker(source, self)
        worker.frame_ready.connect(
            lambda image, target=preview: self._show_frame(target, image)
        )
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
        self.statusBar().showMessage(f"Starting preview · {source}")

    @staticmethod
    def _show_frame(target: QLabel, image) -> None:
        target.setPixmap(
            QPixmap.fromImage(image).scaled(
                target.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    @staticmethod
    def _preview_error(target: QLabel, message: str) -> None:
        target.setPixmap(QPixmap())
        target.setText(message)

    def _preview_finished(self, source: int | str) -> None:
        self._preview_workers.pop(source, None)
        card_key = source if isinstance(source, int) else f"network:{source}"
        card_data = self._camera_cards.get(card_key)
        if card_data is not None:
            _card, _preview, toggle = card_data
            toggle.setText("Start Preview")

    def _stop_preview(self, source: int | str) -> None:
        worker = self._preview_workers.get(source)
        if worker is not None:
            worker.stop()
            self._preview_workers.pop(source, None)
        card_key = source if isinstance(source, int) else f"network:{source}"
        card_data = self._camera_cards.get(card_key)
        if card_data is not None:
            _card, preview, toggle = card_data
            preview.setPixmap(QPixmap())
            preview.setText("Preview stopped")
            toggle.setText("Start Preview")

    def closeEvent(self, event) -> None:
        for index in tuple(self._preview_workers):
            self._stop_preview(index)
        self.camera_manager.close_all()
        super().closeEvent(event)
