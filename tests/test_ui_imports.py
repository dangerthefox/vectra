"""Import smoke tests for the complete Qt workspace."""
def test_studio_dialogs_and_viewports_import():
    from vectra.ui.calibration_dialog import CalibrationWizardDialog
    from vectra.ui.extrinsics_dialog import ExtrinsicsWizardDialog
    from vectra.ui.main_window import MainWindow
    from vectra.ui.model_manager import PoseModelManagerDialog, ModelDownloadWorker
    from vectra.ui.popout import CameraPopoutWindow
    from vectra.ui.viewport3d import GLSkeletonViewport

    assert all((CalibrationWizardDialog, ExtrinsicsWizardDialog, MainWindow,
                CameraPopoutWindow, GLSkeletonViewport, PoseModelManagerDialog,
                ModelDownloadWorker))
