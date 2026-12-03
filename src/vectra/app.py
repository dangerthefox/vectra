"""Vectra desktop application entry point."""

import sys
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication, QLabel, QSplashScreen, QVBoxLayout, QWidget

from vectra import __version__
from vectra.config import config
from vectra.logging_setup import configure_logging
from vectra.ui.main_window import MainWindow
from vectra.ui.setup_dialog import SetupDialog
from vectra.ui.theme import DARK_THEME

SPLASH_DURATION_MS = 10_000


def _show_startup(application: QApplication) -> int:
    """Show the branded 10-second startup screen, then first-run setup or workspace."""
    asset = Path(__file__).resolve().parent.parent.parent / "assets" / "branding" / "vectra-logo.webp"
    pixmap = QPixmap(str(asset))
    if pixmap.isNull():
        pixmap = QPixmap(720, 300)
        pixmap.fill()
    splash = QSplashScreen(pixmap.scaled(
        720, 300, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
    ))
    splash.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint)
    splash.show()
    splash.showMessage(
        "VECTRA  ·  INITIALIZING MOTION CAPTURE STUDIO",
        Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom,
        Qt.GlobalColor.white,
    )
    application.processEvents()

    def finish_startup() -> None:
        splash.close()
        if not config.setup_complete:
            setup = SetupDialog(first_run=True)
            if setup.exec() != SetupDialog.DialogCode.Accepted:
                application.quit()
                return
        window = MainWindow()
        application._vectra_main_window = window
        window.show()

    QTimer.singleShot(SPLASH_DURATION_MS, finish_startup)
    return application.exec()


def main() -> int:
    """Create and run the Vectra desktop workspace."""
    configure_logging()
    application = QApplication(sys.argv)
    application.setApplicationName("Vectra")
    application.setApplicationVersion(__version__)
    application.setOrganizationName("Vectra")
    application.setStyle("Fusion")
    application.setStyleSheet(DARK_THEME)
    return _show_startup(application)
