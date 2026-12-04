"""Qt lifecycle tests for the pose model download manager."""
from __future__ import annotations

from pathlib import Path

from vectra.ui.pose_model_manager import PoseModelManagerDialog


def make_dialog(qtbot, tmp_path: Path) -> PoseModelManagerDialog:
    dialog = PoseModelManagerDialog(
        openpose_root=tmp_path / "openpose",
        mediapipe_model=tmp_path / "pose.task",
        yolo_model=tmp_path / "yolo.pt",
        directml_model=tmp_path / "yolo.onnx",
    )
    qtbot.addWidget(dialog)
    return dialog


def test_download_worker_can_be_started_again_after_completion(qtbot, tmp_path, monkeypatch):
    dialog = make_dialog(qtbot, tmp_path)
    monkeypatch.setattr(dialog, "_action", lambda key: lambda: f"{key}-cached")

    dialog._start("yolo")
    qtbot.waitUntil(lambda: not dialog._worker_active, timeout=5000)
    assert dialog._rows["yolo"][0].text() == "yolo ready: yolo-cached"

    # Starting again used to call isRunning() on a Shiboken wrapper whose
    # underlying QThread had already been deleted.
    dialog._start("yolo")
    qtbot.waitUntil(lambda: not dialog._worker_active, timeout=5000)
    assert dialog._rows["yolo"][0].text() == "yolo ready: yolo-cached"
    assert dialog._worker is None


def test_download_all_continues_after_one_model_fails(qtbot, tmp_path, monkeypatch):
    dialog = make_dialog(qtbot, tmp_path)

    def action_for(key):
        if key == "openpose":
            def fail():
                raise RuntimeError("simulated download failure")
            return fail
        return lambda: f"{key}-cached"

    monkeypatch.setattr(dialog, "_action", action_for)
    dialog._download_all()
    qtbot.waitUntil(lambda: not dialog._worker_active and not dialog._sequence, timeout=10000)

    assert "failed: simulated download failure" in dialog._rows["openpose"][0].text()
    assert dialog._rows["mediapipe"][0].text() == "mediapipe ready: mediapipe-cached"
    assert dialog.download_all_button.isEnabled()
