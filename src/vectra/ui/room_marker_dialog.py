"""Editor for a fixed, room-wide ArUco marker layout."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
import cv2
import numpy as np
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHBoxLayout,
    QComboBox, QLabel, QLineEdit, QMessageBox, QPushButton, QSpinBox, QTableWidget,
    QTableWidgetItem, QVBoxLayout,
)

from vectra.calibration.room_map import (
    RoomMap, RoomMarker, build_room_map_from_reference_view,
    load_room_map, save_room_map,
)


_ARUCO_DICTIONARIES = [
    ("4x4_50", cv2.aruco.DICT_4X4_50), ("4x4_100", cv2.aruco.DICT_4X4_100),
    ("4x4_250", cv2.aruco.DICT_4X4_250), ("4x4_1000", cv2.aruco.DICT_4X4_1000),
    ("5x5_50", cv2.aruco.DICT_5X5_50), ("5x5_100", cv2.aruco.DICT_5X5_100),
    ("5x5_250", cv2.aruco.DICT_5X5_250), ("5x5_1000", cv2.aruco.DICT_5X5_1000),
    ("6x6_50", cv2.aruco.DICT_6X6_50), ("6x6_100", cv2.aruco.DICT_6X6_100),
    ("6x6_250", cv2.aruco.DICT_6X6_250), ("6x6_1000", cv2.aruco.DICT_6X6_1000),
    ("7x7_50", cv2.aruco.DICT_7X7_50), ("7x7_100", cv2.aruco.DICT_7X7_100),
    ("7x7_250", cv2.aruco.DICT_7X7_250), ("7x7_1000", cv2.aruco.DICT_7X7_1000),
    ("original", cv2.aruco.DICT_ARUCO_ORIGINAL),
]


class RoomMarkerMapDialog(QDialog):
    """Edit marker IDs and measured room-space poses."""

    def __init__(self, path: str | Path, parent=None, *, preview_worker=None, camera_name="") -> None:
        super().__init__(parent)
        self.path = Path(path)
        self.preview_worker = preview_worker
        self.camera_name = camera_name or "Reference camera"
        self._latest_frame = None
        self.setWindowTitle("Vectra · Room Marker Map")
        self.resize(820, 520)
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Define fixed ArUco markers around your wall corner. Measure each marker's "
            "centre from one room origin in metres. X/Y/Z are the centre position; "
            "Roll/Pitch/Yaw describe the marker plane. Keep markers fixed after saving."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        form = QFormLayout()
        self.name_edit = QLineEdit("Tracking Room")
        form.addRow("Room name", self.name_edit)
        self.dictionary_combo = QComboBox()
        for label, dictionary_id in _ARUCO_DICTIONARIES:
            self.dictionary_combo.addItem(label, dictionary_id)
        self.dictionary_combo.setCurrentIndex(self.dictionary_combo.findData(cv2.aruco.DICT_6X6_250))
        self.dictionary_combo.currentIndexChanged.connect(self._refresh_marker_id_range)
        form.addRow("ArUco dictionary", self.dictionary_combo)
        layout.addLayout(form)
        capture_row = QHBoxLayout()
        self.marker_size = QDoubleSpinBox()
        self.marker_size.setRange(0.02, 2.0)
        self.marker_size.setDecimals(3)
        self.marker_size.setSingleStep(0.01)
        self.marker_size.setValue(0.20)
        self.anchor_id = QSpinBox()
        self.anchor_id.setRange(0, 249)
        capture_row.addWidget(QLabel("Printed marker side"))
        capture_row.addWidget(self.marker_size)
        capture_row.addWidget(QLabel("Anchor ID"))
        capture_row.addWidget(self.anchor_id)
        self.capture_status = QLabel("No live reference frame yet")
        capture_row.addWidget(self.capture_status, 1)
        self.capture_button = QPushButton("Auto-map from Live Camera")
        self.capture_button.setEnabled(preview_worker is not None)
        self.capture_button.clicked.connect(self._capture_auto_map)
        capture_row.addWidget(self.capture_button)
        layout.addLayout(capture_row)
        if self.preview_worker is not None:
            self.preview_worker.frame_packet_ready.connect(self._on_frame_packet)
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(
            ["ID", "Size (m)", "X (m)", "Y (m)", "Z (m)", "Roll°", "Pitch°", "Yaw°"]
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        layout.addWidget(self.table, 1)
        actions = QHBoxLayout()
        add_button = QPushButton("Add Marker")
        add_button.clicked.connect(self._add_marker)
        actions.addWidget(add_button)
        remove_button = QPushButton("Remove Selected")
        remove_button.clicked.connect(self._remove_marker)
        actions.addWidget(remove_button)
        actions.addStretch(1)
        layout.addLayout(actions)
        note = QLabel(
            "Use unique IDs from the selected ArUco dictionary. Markers on the two walls should "
            "have measured positions and orientations. At least 3 markers must be visible "
            "to each camera. Lens intrinsics are still needed for accurate 3D localization."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #a1a1aa;")
        layout.addWidget(note)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        if self.path.is_file():
            try:
                self._load()
            except (OSError, ValueError, KeyError, TypeError) as error:
                QMessageBox.warning(self, "Room map could not be loaded", str(error))
        else:
            self.capture_status.setText(
                "Capture at least 3 visible markers, or add measured marker poses manually"
            )

    def _on_frame_packet(self, packet):
        self._latest_frame = getattr(packet, "frame", None)
        if self._latest_frame is not None:
            gray = cv2.cvtColor(self._latest_frame, cv2.COLOR_BGR2GRAY)
            dictionary = cv2.aruco.getPredefinedDictionary(self._selected_dictionary_id())
            detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
            _corners, ids, _rejected = detector.detectMarkers(gray)
            found = [] if ids is None else sorted(int(value) for value in ids.reshape(-1))
            self.capture_status.setText(
                f"{self.camera_name}: visible marker IDs " + (", ".join(map(str, found)) or "none")
            )

    def _capture_auto_map(self):
        if self._latest_frame is None:
            QMessageBox.information(self, "Waiting for camera", "Start the camera preview and wait for a frame.")
            return
        frame = self._latest_frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        dictionary = cv2.aruco.getPredefinedDictionary(self._selected_dictionary_id())
        detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
        corners, ids, _rejected = detector.detectMarkers(gray)
        if ids is None:
            QMessageBox.warning(self, "No markers detected", f"Show at least three uniquely numbered {self.dictionary_combo.currentText()} markers in this camera view.")
            return
        width = frame.shape[1]
        height = frame.shape[0]
        focal = width / (2.0 * np.tan(np.deg2rad(70.0) / 2.0))
        matrix = np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]])
        try:
            room = build_room_map_from_reference_view(
                ids.reshape(-1), corners, self.marker_size.value(), self.anchor_id.value(),
                matrix, np.zeros(5), dictionary_id=self._selected_dictionary_id(),
                name=self.name_edit.text().strip() or "Auto-mapped room",
            )
            save_room_map(room, self.path)
        except (ValueError, RuntimeError, OSError) as error:
            QMessageBox.warning(self, "Could not build room map", str(error))
            return
        self.name_edit.setText(room.name)
        dictionary_index = self.dictionary_combo.findData(room.dictionary_id)
        if dictionary_index < 0:
            raise ValueError(f"Unsupported ArUco dictionary ID: {room.dictionary_id}")
        self.dictionary_combo.setCurrentIndex(dictionary_index)
        self._refresh_marker_id_range()
        self.table.setRowCount(0)
        for marker in room.markers:
            self._append_row(marker.marker_id, marker.size_m, *marker.position_m, *marker.rotation_deg)
        QMessageBox.information(
            self, "Room map created",
            f"Mapped {len(room.markers)} markers from {self.camera_name}. "
            "This first map uses an estimated 70-degree camera field of view; "
            "camera localization and 3D accuracy will be approximate until lens intrinsics are calibrated.",
        )

    def closeEvent(self, event):
        if self.preview_worker is not None:
            try:
                self.preview_worker.frame_packet_ready.disconnect(self._on_frame_packet)
            except (RuntimeError, TypeError):
                pass
        super().closeEvent(event)

    def _selected_dictionary_id(self) -> int:
        return int(self.dictionary_combo.currentData())

    def _refresh_marker_id_range(self) -> None:
        count = int(cv2.aruco.getPredefinedDictionary(self._selected_dictionary_id()).bytesList.shape[0])
        self.anchor_id.setMaximum(count - 1)
        self.anchor_id.setValue(min(self.anchor_id.value(), count - 1))

    def _append_row(self, marker_id=0, size=0.20, x=0.0, y=0.0, z=1.2,
                    roll=0.0, pitch=0.0, yaw=0.0):
        row = self.table.rowCount()
        self.table.insertRow(row)
        values = [marker_id, size, x, y, z, roll, pitch, yaw]
        for column, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            if column == 0:
                item.setData(Qt.ItemDataRole.EditRole, int(value))
            self.table.setItem(row, column, item)

    def _add_marker(self):
        used = {
            self.table.item(row, 0).text()
            for row in range(self.table.rowCount()) if self.table.item(row, 0)
        }
        count = int(cv2.aruco.getPredefinedDictionary(self._selected_dictionary_id()).bytesList.shape[0])
        marker_id = next((value for value in range(count) if str(value) not in used), 0)
        self._append_row(marker_id)

    def _remove_marker(self):
        rows = sorted({index.row() for index in self.table.selectionModel().selectedRows()}, reverse=True)
        for row in rows:
            self.table.removeRow(row)

    def _load(self):
        room = load_room_map(self.path)
        self.name_edit.setText(room.name)
        dictionary_index = self.dictionary_combo.findData(room.dictionary_id)
        if dictionary_index < 0:
            raise ValueError(f"Unsupported ArUco dictionary ID: {room.dictionary_id}")
        self.dictionary_combo.setCurrentIndex(dictionary_index)
        self._refresh_marker_id_range()
        self.table.setRowCount(0)
        for marker in room.markers:
            self._append_row(
                marker.marker_id, marker.size_m, *marker.position_m, *marker.rotation_deg
            )

    def _save(self):
        try:
            markers = []
            for row in range(self.table.rowCount()):
                values = [self.table.item(row, col).text() for col in range(8)]
                markers.append(RoomMarker(
                    marker_id=int(values[0]),
                    size_m=float(values[1]),
                    position_m=tuple(float(value) for value in values[2:5]),
                    rotation_deg=tuple(float(value) for value in values[5:8]),
                ))
            room = RoomMap(self.name_edit.text().strip(), tuple(markers), dictionary_id=self._selected_dictionary_id())
            save_room_map(room, self.path)
        except (ValueError, TypeError, OSError, AttributeError) as error:
            QMessageBox.warning(self, "Invalid room marker map", str(error))
            return
        self.accept()
