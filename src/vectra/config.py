"""Application paths and persistent settings."""

from pathlib import Path

from platformdirs import user_config_dir, user_data_dir

APP_NAME = "Vectra"
APP_AUTHOR = "Vectra"


class AppConfig:
    """Resolve user-writable application locations."""

    def __init__(self) -> None:
        self.config_dir = Path(user_config_dir(APP_NAME, APP_AUTHOR))
        self.data_dir = Path(user_data_dir(APP_NAME, APP_AUTHOR))
        self.recordings_dir = self.data_dir / "recordings"
        self.exports_dir = self.data_dir / "exports"
        self.calibrations_dir = self.data_dir / "calibrations"
        self.models_dir = self.data_dir / "models"
        self.settings_file = self.config_dir / "settings.json"
        for directory in (self.config_dir, self.recordings_dir, self.exports_dir, self.calibrations_dir, self.models_dir):
            directory.mkdir(parents=True, exist_ok=True)


config = AppConfig()
