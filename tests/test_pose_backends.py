import numpy as np

from vectra.pose import estimator as estimator_module
from vectra.pose.estimator import OpenPoseEstimator, PoseResult, missing_rtmpose_dependencies


def test_openpose_body25_mapping_is_coco17_left_right_order():
    assert OpenPoseEstimator.BODY25_TO_COCO17 == (
        0, 16, 15, 18, 17, 5, 2, 6, 3, 7, 4, 12, 9, 13, 10, 14, 11
    )


def test_openpose_adapter_emits_coco17_pose_result():
    body = np.zeros((25, 3), dtype=float)
    body[:, 0] = np.arange(25)
    body[:, 1] = np.arange(25) + 100
    body[:, 2] = 0.9

    points = body[list(OpenPoseEstimator.BODY25_TO_COCO17), :3]
    result = PoseResult(points, float(np.mean(points[:, 2])), 0)

    assert result.keypoints.shape == (17, 3)
    assert result.keypoints[1, 0] == 16  # COCO left eye <- BODY_25 left eye
    assert result.keypoints[2, 0] == 15  # COCO right eye <- BODY_25 right eye
    assert result.keypoints[5, 0] == 5   # COCO left shoulder <- BODY_25 left shoulder
    assert result.keypoints[6, 0] == 2   # COCO right shoulder <- BODY_25 right shoulder


def test_rtmpose_missing_dependencies_are_reported(monkeypatch):
    monkeypatch.setattr(
        "importlib.util.find_spec",
        lambda name: None if name in {"mmpose", "mmcv"} else object(),
    )
    assert missing_rtmpose_dependencies() == ["MMPose", "MMCV"]


def test_rtmpose_reports_missing_stack_before_import(monkeypatch):
    monkeypatch.setattr(estimator_module, "missing_rtmpose_dependencies", lambda: ["MMPose"])
    model = estimator_module.RTMPoseEstimator()
    try:
        model.load()
    except RuntimeError as error:
        assert "missing MMPose" in str(error)
    else:
        raise AssertionError("RTMPose should fail with a clear missing-dependency message")
