"""Vectra desktop application entry point."""

import sys

from PySide6.QtWidgets import QApplication

from vectra import __version__
from vectra.logging_setup import configure_logging
from vectra.ui.main_window import MainWindow
from vectra.ui.theme import DARK_THEME


def main() -> int:
    """Create and run the Vectra desktop workspace."""
    configure_logging()
    application = QApplication(sys.argv)
    application.setApplicationName("Vectra")
    application.setApplicationVersion(__version__)
    application.setOrganizationName("Vectra")
    application.setStyle("Fusion")
    application.setStyleSheet(DARK_THEME)
    window = MainWindow()
    window.show()
    return application.exec()
