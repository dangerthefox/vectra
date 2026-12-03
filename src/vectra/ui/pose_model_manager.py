"""Pose model download manager dialog."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QMessageBox, QProgressBar, QPushButton,
    QScrollArea, QVBoxLayout, QWidget,
)

from vectra.config import config
from vectra.pose.model_assets import (
    ensure_mediapipe_full, ensure_openpose_body25, ensure_rtmpose_m,
    ensure_yolo11n_pose,
)


class _DownloadWorker(QThread):
    succeeded = Signal(str)
    failed = Signal(str)

    def __init__(self, label: str, action: Callable[[], object], parent=None):
        super().__init__(parent)
        self.label = label
        self.action = action

    def run(self) -> None:
        try:
            result = self.action()
            self.succeeded.emit(f"{self.label} ready: {result}")
        except Exception as error:
            self.failed.emit(f"{self.label} failed: {error}")


class PoseModelManagerDialog(QDialog):
    """Download/cache pose weights on demand, outside the GUI thread."""

    def __init__(
        self, *, openpose_root: Path, mediapipe_model: Path,
        yolo_model: Path, directml_model: Path, parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Vectra · Pose Model Downloads")
        self.setMinimumWidth(520)
        self.openpose_root = Path(openpose_root)
        self.mediapipe_model = Path(mediapipe_model)
        self.yolo_model = Path(yolo_model)
        self.directml_model = Path(directml_model)
        self._worker: _DownloadWorker | None = None
        self._worker_active = False
        self._active_key: str | None = None
        self._rows: dict[str, tuple[QLabel, QPushButton]] = {}

        # Keep the dialog inside the usable desktop area, including taskbars
        # and multi-monitor setups. The model list scrolls instead of forcing
        # the window to grow taller than the monitor.
        screen = self.screen() or QGuiApplication.primaryScreen()
        available = screen.availableGeometry() if screen else None
        if available is not None:
            height = max(360, min(720, available.height() - 64))
            width = min(680, max(520, available.width() - 64))
            self.setMaximumSize(width, height)
            self.resize(width, height)
        else:
            self.resize(640, 680)
        self.setMinimumHeight(320)

        outer = QVBoxLayout(self)
        intro = QLabel(
            "Download model weights before tracking. Files are saved in Vectra's "
            "model folder and reused on later launches. Downloads run in the background."
        )
        intro.setWordWrap(True)
        outer.addWidget(intro)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        outer.addWidget(self.progress)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        rows_widget = QWidget()
        self.rows_layout = QVBoxLayout(rows_widget)
        self.rows_layout.setContentsMargins(4, 4, 4, 4)
        self.rows_layout.setSpacing(8)
        self._add_row(
            self.rows_layout, "OpenPose BODY_25", "openpose",
            "Weights only. The OpenPose native C++/Python runtime must be installed separately.",
        )
        self._add_row(
            self.rows_layout, "MediaPipe Pose (Full)", "mediapipe",
            "Downloads the official .task model. Install the mediapipe optional dependency to run it.",
        )
        self._add_row(
            self.rows_layout, "RTMPose-M COCO", "rtmpose",
            "Checkpoint only. Compatible PyTorch, MMCV and MMPose packages are separate prerequisites.",
        )
        self._add_row(
            self.rows_layout, "Ultralytics YOLO11n Pose", "yolo",
            "Downloads the .pt weights. Install Vectra's pose optional dependencies to run it.",
        )
        self._add_row(
            self.rows_layout, "YOLO11n Pose ONNX / DirectML", "directml",
            "Downloads YOLO weights and exports an ONNX model. Requires the directml optional dependencies.",
        )
        self.rows_layout.addStretch(1)
        scroll.setWidget(rows_widget)
        outer.addWidget(scroll, 1)

        buttons = QHBoxLayout()
        self.download_all_button = QPushButton("Download All Models")
        self.download_all_button.clicked.connect(self._download_all)
        buttons.addWidget(self.download_all_button)
        buttons.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        buttons.addWidget(close)
        outer.addLayout(buttons)
        self._refresh_status()

    def _add_row(self, layout: QVBoxLayout, title: str, key: str, note: str) -> None:
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 6, 0, 6)
        text_layout = QVBoxLayout()
        heading = QLabel(title)
        heading.setStyleSheet("font-weight: 700;")
        status = QLabel(note)
        status.setWordWrap(True)
        status.setStyleSheet("color: #a1a1aa;")
        text_layout.addWidget(heading)
        text_layout.addWidget(status)
        row_layout.addLayout(text_layout, 1)
        button = QPushButton("Download")
        button.clicked.connect(lambda _checked=False, item=key: self._start(item))
        row_layout.addWidget(button)
        layout.addWidget(row)
        self._rows[key] = (status, button)

    def _path_for(self, key: str) -> Path:
        if key == "openpose":
            return self.openpose_root / "models/pose/body_25/pose_iter_584000.caffemodel"
        if key == "mediapipe":
            return self.mediapipe_model
        if key == "rtmpose":
            return config.models_dir / "rtmpose-m_coco-256x192.pth"
        if key == "yolo":
            return self.yolo_model
        return self.directml_model

    def _refresh_status(self) -> None:
        for key, (label, _button) in self._rows.items():
            path = self._path_for(key)
            if path.is_file() and path.stat().st_size > 1024:
                label.setText(f"Downloaded · {path}")
                label.setStyleSheet("color: #86efac;")
            else:
                label.setText(f"Not downloaded · {path}")
                label.setStyleSheet("color: #a1a1aa;")

    def _action(self, key: str):
        if key == "openpose":
            return lambda: ensure_openpose_body25(self.openpose_root / "models")
        if key == "mediapipe":
            return lambda: ensure_mediapipe_full(self.mediapipe_model)
        if key == "rtmpose":
            return lambda: ensure_rtmpose_m(config.models_dir)
        if key == "yolo":
            return lambda: ensure_yolo11n_pose(self.yolo_model)

        def prepare_directml():
            weights = ensure_yolo11n_pose(self.yolo_model)
            try:
                from ultralytics import YOLO
            except ImportError as error:
                raise RuntimeError(
                    "Install DirectML support first: python -m pip install -e '.[directml]'"
                ) from error
            exported = YOLO(str(weights)).export(
                format="onnx", imgsz=640, opset=17, simplify=False, dynamic=False
            )
            output = Path(exported) if exported else weights.with_suffix(".onnx")
            if not output.is_file():
                output = weights.with_suffix(".onnx")
            if not output.is_file():
                raise RuntimeError("Ultralytics did not produce an ONNX file.")
            if output.resolve() != self.directml_model.resolve():
                import shutil
                self.directml_model.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(output, self.directml_model)
            return self.directml_model

        return prepare_directml

    def _download_all(self, _checked: bool = False) -> None:
        self._start("openpose", sequence=["openpose", "mediapipe", "rtmpose", "yolo", "directml"])

    def _start(self, key: str, sequence: list[str] | None = None) -> None:
        if self._worker_active:
            return
        self._sequence = list(sequence or [key])
        self._start_next()

    def _start_next(self) -> None:
        if not self._sequence:
            self.progress.hide()
            self.download_all_button.setEnabled(True)
            for _status, button in self._rows.values():
                button.setEnabled(True)
            return

        key = self._sequence.pop(0)
        self._active_key = key
        label, _button = self._rows[key]
        label.setText("Downloading / preparing… this may take several minutes.")
        label.setStyleSheet("color: #facc15;")
        self.progress.show()
        self.download_all_button.setEnabled(False)
        for _status, button in self._rows.values():
            button.setEnabled(False)

        self._worker = _DownloadWorker(key, self._action(key), self)
        self._worker_active = True
        self._worker.succeeded.connect(self._on_success)
        self._worker.failed.connect(self._on_failure)
        self._worker.finished.connect(self._on_worker_finished)
        self._worker.start()

    def _on_success(self, message: str) -> None:
        key = self._active_key
        if key is None:
            return
        label, _button = self._rows[key]
        label.setText(message)
        label.setStyleSheet("color: #86efac;")

    def _on_failure(self, message: str) -> None:
        key = self._active_key
        if key is None:
            return
        label, _button = self._rows[key]
        label.setText(message)
        label.setStyleSheet("color: #fca5a5;")

    def _on_worker_finished(self) -> None:
        worker = self._worker
        self._worker = None
        self._worker_active = False
        self._active_key = None
        if worker is not None:
            worker.deleteLater()
        self._continue_or_finish()

    def _continue_or_finish(self) -> None:
        if self._sequence:
            self._start_next()
        else:
            self.progress.hide()
            self.download_all_button.setEnabled(True)
            for _status, button in self._rows.values():
                button.setEnabled(True)

    def closeEvent(self, event) -> None:
        if self._worker_active:
            QMessageBox.information(
                self, "Download in progress",
                "Please wait for the current model download to finish before closing this window.",
            )
            event.ignore()
            return
        super().closeEvent(event)
