"""First-run and settings page for Vectra storage locations."""

from pathlib import Path

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from vectra.config import config


class SetupDialog(QDialog):
    """Let users choose where Vectra stores takes, exports, calibration and models."""

    PATH_FIELDS = (
        ("recordings", "Recordings folder", "recordings_dir"),
        ("exports", "Exports folder", "exports_dir"),
        ("calibrations", "Calibration profiles folder", "calibrations_dir"),
        ("models", "YOLO models folder", "models_dir"),
    )

    def __init__(self, parent=None, *, first_run: bool = False) -> None:
        super().__init__(parent)
        self.setWindowTitle("Welcome to Vectra · Configure")
        self.setMinimumWidth(650)
        layout = QVBoxLayout(self)
        heading = QLabel("Configure Vectra")
        heading.setObjectName("SectionTitle")
        layout.addWidget(heading)
        intro = QLabel(
            "Choose where Vectra keeps your recordings, exports, calibration profiles "
            "and downloaded pose models. The suggested folders are ready to use."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        form = QFormLayout()
        self.path_inputs: dict[str, QLineEdit] = {}
        for key, label, attribute in self.PATH_FIELDS:
            line = QLineEdit(str(getattr(config, attribute)))
            line.setMinimumWidth(420)
            browse = QPushButton("Browse…")
            browse.clicked.connect(lambda _checked=False, field=line, title=label: self._browse(field, title))
            row = QHBoxLayout()
            row.addWidget(line, 1)
            row.addWidget(browse)
            form.addRow(label, row)
            self.path_inputs[attribute] = line
        layout.addLayout(form)
        if first_run:
            note = QLabel("This setup page appears on your first launch. You can change these paths later from Project Explorer.")
            note.setWordWrap(True)
            note.setObjectName("Muted")
            layout.addWidget(note)
        buttons = QDialogButtonBox()
        save = buttons.addButton("Save and Continue", QDialogButtonBox.ButtonRole.AcceptRole)
        save.setObjectName("Primary")
        cancel = buttons.addButton("Cancel", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @staticmethod
    def _browse(field: QLineEdit, title: str) -> None:
        current = field.text().strip() or str(Path.home())
        selected = QFileDialog.getExistingDirectory(None, title, current)
        if selected:
            field.setText(selected)

    def accept(self) -> None:
        for attribute, field in self.path_inputs.items():
            value = field.text().strip()
            if not value:
                field.setFocus()
                return
            setattr(config, attribute, Path(value).expanduser())
        try:
            config.save_settings(setup_complete=True)
        except OSError as error:
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.critical(self, "Could not save settings", str(error))
            return
        super().accept()
