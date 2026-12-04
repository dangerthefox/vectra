"""Editor for a fixed, room-wide ArUco marker layout."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QPushButton, QSpinBox, QTableWidget,
    QTableWidgetItem, QVBoxLayout,
)

from vectra.calibration.room_map import RoomMap, RoomMarker, load_room_map, save_room_map


class RoomMarkerMapDialog(QDialog):
    """Edit marker IDs and measured room-space poses."""

    def __init__(self, path: str | Path, parent=None) -> None:
        super().__init__(parent)
        self.path = Path(path)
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
        layout.addLayout(form)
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
            "Use unique IDs from the 4x4_50 dictionary. Markers on the two walls should "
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
            for marker_id in range(6):
                self._append_row(marker_id)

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
        marker_id = next((value for value in range(50) if str(value) not in used), 0)
        self._append_row(marker_id)

    def _remove_marker(self):
        rows = sorted({index.row() for index in self.table.selectionModel().selectedRows()}, reverse=True)
        for row in rows:
            self.table.removeRow(row)

    def _load(self):
        room = load_room_map(self.path)
        self.name_edit.setText(room.name)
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
            room = RoomMap(self.name_edit.text().strip(), tuple(markers))
            save_room_map(room, self.path)
        except (ValueError, TypeError, OSError, AttributeError) as error:
            QMessageBox.warning(self, "Invalid room marker map", str(error))
            return
        self.accept()
