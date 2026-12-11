"""YOLO-Pose model download and selection dialog."""
from __future__ import annotations

import urllib.request
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from vectra.pose.estimator import missing_rtmpose_dependencies
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

MODEL_RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.3.0"
POSE_MODELS = {
    "YOLO11 Nano · fastest": "yolo11n-pose.pt",
    "YOLO11 Small · balanced": "yolo11s-pose.pt",
    "YOLO11 Medium · higher accuracy": "yolo11m-pose.pt",
    "YOLO11 Large · high accuracy": "yolo11l-pose.pt",
    "YOLO11 XLarge · highest accuracy": "yolo11x-pose.pt",
}


class ModelDownloadWorker(QThread):
    """Download a model to a temporary file and atomically install it."""
    progress = Signal(int, int)
    completed = Signal(str)
    failed = Signal(str)

    def __init__(self, url: str, destination: Path, parent=None):
        super().__init__(parent)
        self.url = url
        self.destination = destination
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        temporary = self.destination.with_suffix(self.destination.suffix + ".part")
        try:
            self.destination.parent.mkdir(parents=True, exist_ok=True)
            request = urllib.request.Request(
                self.url, headers={"User-Agent": "Vectra-Pose-Model-Manager"}
            )
            with urllib.request.urlopen(request, timeout=5) as response, temporary.open("wb") as stream:
                total = int(response.headers.get("Content-Length", "0"))
                received = 0
                while True:
                    if self._cancelled:
                        raise InterruptedError("Model download cancelled")
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    stream.write(chunk)
                    received += len(chunk)
                    self.progress.emit(received, total)
            if received < 1024 * 1024:
                raise OSError("Downloaded model is unexpectedly small; the download may be an error page.")
            temporary.replace(self.destination)
            self.completed.emit(str(self.destination))
        except InterruptedError:
            temporary.unlink(missing_ok=True)
            self.failed.emit("Download cancelled")
        except Exception as error:
            temporary.unlink(missing_ok=True)
            self.failed.emit(str(error))


ENGINES = {
    "YOLO11-Pose · multi-person, GPU-friendly": "yolo",
    "MediaPipe Lite · fastest, single-person": "mediapipe-lite",
    "MediaPipe Full · balanced, single-person": "mediapipe-full",
    "MediaPipe Heavy · highest accuracy, single-person": "mediapipe-heavy",
    "RTMPose · efficient multi-person (MMPose)": "rtmpose",
    "OpenPose · BODY_25 multi-person (external install)": "openpose",
    "RF-DETR Keypoint · experimental preview": "rfdetr",
}


class PoseModelManagerDialog(QDialog):
    """Choose a pose detection engine, and download/inspect YOLO-Pose weights.

    MediaPipe Pose has no weights to download here: it fetches its own model
    the first time it runs, so the download controls only apply to YOLO.
    """
    model_selected = Signal(str)
    engine_selected = Signal(str)

    def __init__(self, models_dir: Path, current_model: str | None = None,
                 current_engine: str = "yolo", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Pose Tracker · Model Manager")
        self.setMinimumWidth(480)
        self.models_dir = Path(models_dir)
        self.worker: ModelDownloadWorker | None = None
        self.selected_path: str | None = None
        layout = QVBoxLayout(self)

        layout.addWidget(QLabel("Pose detection engine"))
        self.engine_combo = QComboBox()
        missing_rtmpose = missing_rtmpose_dependencies()
        for label, key in ENGINES.items():
            if key == "rtmpose" and missing_rtmpose:
                label = "RTMPose · Unavailable (OpenMMLab stack missing)"
            self.engine_combo.addItem(label, key)
            if key == "rtmpose" and missing_rtmpose:
                item = self.engine_combo.model().item(self.engine_combo.count() - 1)
                item.setEnabled(False)
                item.setToolTip("Missing: " + ", ".join(missing_rtmpose))
        index = self.engine_combo.findData(current_engine)
        if index >= 0 and self.engine_combo.model().item(index).isEnabled():
            self.engine_combo.setCurrentIndex(index)
        else:
            self.engine_combo.setCurrentIndex(self.engine_combo.findData("yolo"))
        self.engine_combo.currentIndexChanged.connect(self._on_engine_changed)
        layout.addWidget(self.engine_combo)

        self.yolo_label = QLabel("Choose a YOLO11-Pose model")
        layout.addWidget(self.yolo_label)
        self.model_combo = QComboBox()
        for label, filename in POSE_MODELS.items():
            self.model_combo.addItem(label, filename)
        layout.addWidget(self.model_combo)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        layout.addWidget(self.progress)
        self.use_button = QPushButton("Use selected model")
        self.use_button.clicked.connect(self._use_selected)
        layout.addWidget(self.use_button)
        self.download_button = QPushButton("Download selected model")
        self.download_button.clicked.connect(self._download)
        layout.addWidget(self.download_button)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        if current_model:
            current_name = Path(current_model).name
            model_index = self.model_combo.findData(current_name)
            if model_index >= 0:
                self.model_combo.setCurrentIndex(model_index)
        self.model_combo.currentIndexChanged.connect(self._refresh_status)
        self._on_engine_changed()

    def _destination(self) -> Path:
        return self.models_dir / self.model_combo.currentData()

    def _on_engine_changed(self) -> None:
        is_yolo = self.engine_combo.currentData() == "yolo"
        for widget in (self.yolo_label, self.model_combo, self.status, self.progress, self.download_button):
            widget.setVisible(is_yolo)
        if is_yolo:
            self._refresh_status()
        else:
            self.use_button.setEnabled(True)
            engine = self.engine_combo.currentData()
            labels = {
                "mediapipe-lite": "Use MediaPipe Lite",
                "mediapipe-full": "Use MediaPipe Full",
                "mediapipe-heavy": "Use MediaPipe Heavy",
                "rtmpose": "Use RTMPose",
                "openpose": "Use OpenPose",
                "rfdetr": "Use RF-DETR Keypoint",
            }
            self.use_button.setText(labels.get(engine, "Use selected engine"))

    def _refresh_status(self) -> None:
        self.use_button.setText("Use selected model")
        path = self._destination()
        if path.is_file() and path.stat().st_size > 1024 * 1024:
            self.status.setText(f"Installed · {path.name} · {path.stat().st_size / (1024**2):.1f} MB")
            self.download_button.setText("Download again")
            self.use_button.setEnabled(True)
            self.selected_path = str(path)
        else:
            self.status.setText(f"Not installed · {path.name}")
            self.download_button.setText("Download selected model")
            self.selected_path = None
        self.use_button.setEnabled(self.selected_path is not None)

    def _use_selected(self) -> None:
        engine = self.engine_combo.currentData()
        if engine == "yolo":
            if self.selected_path and Path(self.selected_path).is_file():
                self.engine_selected.emit("yolo")
                self.model_selected.emit(self.selected_path)
                self.accept()
        else:
            self.engine_selected.emit(engine)
            self.accept()

    def _download(self) -> None:
        filename = str(self.model_combo.currentData())
        url = f"{MODEL_RELEASE}/{filename}"
        self.download_button.setEnabled(False)
        self.model_combo.setEnabled(False)
        self.progress.setValue(0)
        self.status.setText(f"Downloading {filename}…")
        self.worker = ModelDownloadWorker(url, self._destination(), self)
        self.worker.progress.connect(self._on_progress)
        self.worker.completed.connect(self._download_complete)
        self.worker.failed.connect(self._download_failed)
        self.worker.start()

    def _on_progress(self, received: int, total: int) -> None:
        if total > 0:
            self.progress.setValue(min(100, int(received * 100 / total)))
            self.status.setText(
                f"Downloading · {received / (1024**2):.1f} / {total / (1024**2):.1f} MB"
            )
        else:
            self.status.setText(f"Downloading · {received / (1024**2):.1f} MB")

    def _download_complete(self, path: str) -> None:
        self.selected_path = path
        self.status.setText(f"Installed · {Path(path).name}")
        self.progress.setValue(100)
        self.download_button.setEnabled(True)
        self.model_combo.setEnabled(True)
        self.download_button.setText("Download again")
        self.use_button.setEnabled(True)
        self.model_selected.emit(path)

    def _download_failed(self, message: str) -> None:
        self.status.setText(message)
        self.download_button.setEnabled(True)
        self.model_combo.setEnabled(True)
        self._refresh_status()
        if message != "Download cancelled":
            QMessageBox.warning(self, "Model download failed", message)

    def closeEvent(self, event) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait(6000)
        super().closeEvent(event)
