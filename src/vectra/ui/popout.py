"""Detachable camera and live skeleton monitor for multi-monitor layouts."""
from __future__ import annotations

from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor
from PySide6.QtWidgets import QDialog, QLabel, QVBoxLayout, QHBoxLayout, QWidget

from vectra.ui.viewport3d import create_viewport


class CameraPopoutWindow(QDialog):
    """Camera feed with a 2D pose overlay and synchronized orbitable 3D skeleton."""

    # COCO-17 limb connections, indexed in the estimator's keypoint order.
    BONES = (
        (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
        (5, 11), (6, 12), (11, 12),
        (11, 13), (13, 15), (12, 14), (14, 16),
    )

    def __init__(self, camera_name: str, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle(f"Vectra · {camera_name} · Live Skeleton")
        self.resize(1500, 760)
        self._frame: QImage | None = None
        self._keypoints = None
        self._frame_size = None

        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        camera_panel = QWidget(self)
        camera_layout = QVBoxLayout(camera_panel)
        camera_layout.setContentsMargins(0, 0, 0, 0)
        camera_layout.addWidget(QLabel("CAMERA · 2D POSE OVERLAY"))
        self.preview = QLabel("Waiting for camera frames…")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(480, 300)
        self.preview.setStyleSheet("background:#090b0e;color:#8993a4;")
        camera_layout.addWidget(self.preview, 1)

        skeleton_panel = QWidget(self)
        skeleton_layout = QVBoxLayout(skeleton_panel)
        skeleton_layout.setContentsMargins(0, 0, 0, 0)
        skeleton_layout.addWidget(QLabel("LIVE 3D SKELETON · DRAG TO ORBIT"))
        self.viewport = create_viewport()
        skeleton_layout.addWidget(self.viewport, 1)

        root.addWidget(camera_panel, 1)
        root.addWidget(skeleton_panel, 1)

    def set_frame(self, image: QImage) -> None:
        self._frame = image.copy()
        self._render_camera()

    def set_pose_overlay(self, keypoints, frame_size=None) -> None:
        self._keypoints = keypoints
        self._frame_size = frame_size
        self._render_camera()

    def set_skeleton(self, joints: dict[str, list[float]]) -> None:
        self.viewport.set_skeleton(joints)

    def _render_camera(self) -> None:
        if self._frame is None or self._frame.isNull():
            return
        image = self._frame.copy()
        if self._keypoints is not None:
            painter = QPainter(image)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            line_pen = QPen(QColor(255, 55, 75, 235), max(3, image.width() // 500))
            point_pen = QPen(QColor(255, 255, 255, 240), max(2, image.width() // 700))
            painter.setPen(line_pen)
            points = self._keypoints
            valid = {}
            for index, point in enumerate(points):
                if len(point) >= 3 and float(point[2]) >= 0.20:
                    valid[index] = QPointF(float(point[0]), float(point[1]))
            for first, second in self.BONES:
                if first in valid and second in valid:
                    painter.drawLine(valid[first], valid[second])
            painter.setPen(point_pen)
            painter.setBrush(QColor(255, 55, 75, 245))
            for point in valid.values():
                painter.drawEllipse(point, max(3, image.width() / 180), max(3, image.width() / 180))
            painter.end()
        self.preview.setPixmap(QPixmap.fromImage(image).scaled(
            self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        ))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._render_camera()
