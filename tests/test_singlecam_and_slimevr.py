"""Tests for monocular pose mode and SlimeVR VMC output."""
import numpy as np
import pytest

from vectra.pose.estimator import PoseResult
from vectra.pose.singlecam import SingleCameraPoseEngine
from vectra.osc.slimevr import SlimeVRVMCStreamer


class FakePoseEstimator:
    def __init__(self, world_keypoints=None):
        self.world_keypoints = world_keypoints

    def infer(self, frame):
        xy = np.array([
            [50, 10], [45, 12], [55, 12], [40, 15], [60, 15],
            [35, 30], [65, 30], [25, 45], [75, 45], [20, 60],
            [80, 60], [42, 55], [58, 55], [40, 75], [60, 75],
            [38, 95], [62, 95],
        ], dtype=float)
        points = np.column_stack((xy, np.full(17, 0.95)))
        return [PoseResult(points, 0.95, 3, world_keypoints=self.world_keypoints)]


def test_single_camera_fallback_produces_labeled_2_5d_pose():
    engine = SingleCameraPoseEngine(FakePoseEstimator())
    result = engine.process_frames({"front": np.zeros((100, 100, 3), dtype=np.uint8)})
    assert result["tracking_quality"].startswith("2.5D fallback")
    assert result["selected_people"] == {"front": 3}
    assert "hip" in result["fbt"]
    assert len(result["fbt"]["hip"]) == 3


def test_single_camera_uses_world_landmarks_when_available():
    world = np.zeros((17, 3), dtype=float)
    world[:, 0] = np.linspace(-0.2, 0.2, 17)
    world[:, 1] = np.linspace(-0.8, 0.8, 17)
    engine = SingleCameraPoseEngine(FakePoseEstimator(world))
    result = engine.process_frames({"front": np.zeros((100, 100, 3), dtype=np.uint8)})
    assert result["tracking_quality"].startswith("MediaPipe world-landmark")
    assert len(result["joints_3d"]) == 17


def test_single_camera_requires_exactly_one_frame():
    engine = SingleCameraPoseEngine(FakePoseEstimator())
    with pytest.raises(ValueError, match="exactly one"):
        engine.process_frames({
            "front": np.zeros((100, 100, 3)),
            "side": np.zeros((100, 100, 3)),
        })


def test_slimevr_vmc_emits_assignable_trackers_and_bone_rotations(monkeypatch):
    sent = []

    class FakeClient:
        def __init__(self, host, port):
            assert host == "127.0.0.1"
            assert port == 39540

        def send_message(self, address, values):
            sent.append((address, values))

    monkeypatch.setattr("vectra.osc.slimevr.SimpleUDPClient", FakeClient)
    streamer = SlimeVRVMCStreamer()
    streamer.enabled = True
    count = streamer.send_skeleton({
        "hip": [0.0, 1.0, 2.0],
        "chest": [0.0, 1.5, 2.0],
        "head": [0.0, 1.8, 2.0],
        "left_knee": [-0.1, 0.5, 2.0],
        "left_foot": [-0.1, 0.1, 2.0],
    })
    assert count == 12  # root + 5 trackers + 4 bones + timestamp/status
    assert sent[0][0] == "/VMC/Ext/Root/Pos"
    tracker_messages = [values for address, values in sent if address == "/VMC/Ext/Tra/Pos"]
    assert {values[0] for values in tracker_messages} == {
        "VECTRA Hip", "VECTRA Chest", "VECTRA Head",
        "VECTRA Left Knee", "VECTRA Left Foot",
    }
    hip = next(values for values in tracker_messages if values[0] == "VECTRA Hip")
    assert hip[1:4] == [0.0, 1.0, -2.0]
    assert hip[4:8] == [0.0, 0.0, -0.0, -1.0]
    chest = next(values for address, values in sent
                 if address == "/VMC/Ext/Bone/Pos" and values[0] == "Chest")
    assert chest[1:4] == [0.0, 0.5, 0.0]
    assert chest[4:8] == [0.0, 0.0, -0.0, -1.0]
    assert streamer.packet_count == count


def test_slimevr_disabled_sends_nothing(monkeypatch):
    sent = []

    class FakeClient:
        def __init__(self, *_args):
            pass

        def send_message(self, address, values):
            sent.append((address, values))

    monkeypatch.setattr("vectra.osc.slimevr.SimpleUDPClient", FakeClient)
    streamer = SlimeVRVMCStreamer()
    assert streamer.send_skeleton({"hip": [0, 0, 0]}) == 0
    assert sent == []


def test_vmc_quaternion_is_normalized_and_identity_at_zero():
    identity = SlimeVRVMCStreamer._quaternion_from_euler([0.0, 0.0, 0.0])
    assert identity == [0.0, 0.0, 0.0, 1.0]
    wire_identity = SlimeVRVMCStreamer._vmc_quaternion(identity)
    assert wire_identity == [0.0, 0.0, -0.0, -1.0]
    quaternion = SlimeVRVMCStreamer._quaternion_from_euler([15.0, 25.0, -10.0])
    assert np.isclose(np.linalg.norm(quaternion), 1.0)
