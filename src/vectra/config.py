"""Application paths and persistent settings."""

import json
from pathlib import Path

from platformdirs import user_config_dir, user_data_dir

APP_NAME = "Vectra"
APP_AUTHOR = "Vectra"


class AppConfig:
    """Resolve and persist user-writable application locations."""

    def __init__(self) -> None:
        self.config_dir = Path(user_config_dir(APP_NAME, APP_AUTHOR))
        self.data_dir = Path(user_data_dir(APP_NAME, APP_AUTHOR))
        self.settings_file = self.config_dir / "settings.json"
        self.recordings_dir = self.data_dir / "recordings"
        self.exports_dir = self.data_dir / "exports"
        self.calibrations_dir = self.data_dir / "calibrations"
        self.models_dir = self.data_dir / "models"
        self._load_settings()
        self.ensure_directories()

    def _load_settings(self) -> None:
        if not self.settings_file.is_file():
            return
        try:
            data = json.loads(self.settings_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        for key in ("recordings_dir", "exports_dir", "calibrations_dir", "models_dir"):
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                setattr(self, key, Path(value).expanduser())

    @property
    def setup_complete(self) -> bool:
        if not self.settings_file.is_file():
            return False
        try:
            data = json.loads(self.settings_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return data.get("setup_complete") is True

    def save_settings(self, *, setup_complete: bool = True) -> None:
        self.config_dir.mkdir(parents=True, exist_ok=True)
        data = {
            "recordings_dir": str(self.recordings_dir),
            "exports_dir": str(self.exports_dir),
            "calibrations_dir": str(self.calibrations_dir),
            "models_dir": str(self.models_dir),
            "setup_complete": setup_complete,
        }
        temporary = self.settings_file.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temporary.replace(self.settings_file)
        self.ensure_directories()

    def ensure_directories(self) -> None:
        for directory in (
            self.config_dir,
            self.recordings_dir,
            self.exports_dir,
            self.calibrations_dir,
            self.models_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


config = AppConfig()
