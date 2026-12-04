"""Tests for SlimeVR's VMC OSC receiver."""
from vectra.imu.slimevr_vmc import SlimeVRVMCReceiver


def test_vmc_tracker_packet_is_normalized_and_exposed():
    receiver = SlimeVRVMCReceiver(port=39540)
    assert receiver.handle_message(
        "/VMC/Ext/Tra/Pos",
        "Waist",
        1.0, 2.0, 3.0,
        0.0, 0.0, 0.0, 2.0,
    )
    snapshot = receiver.snapshot()
    waist = snapshot["trackers"]["Waist"]
    assert waist["position"] == (1.0, 2.0, 3.0)
    assert waist["quaternion_xyzw"] == (0.0, 0.0, 0.0, 1.0)
    assert waist["euler_ypr_deg"] == (0.0, 0.0, 0.0)
    assert snapshot["connected"]
    assert snapshot["packets_received"] == 1


def test_vmc_bone_packet_is_stored_separately():
    receiver = SlimeVRVMCReceiver(port=39540)
    assert receiver.handle_message(
        "/VMC/Ext/Bone/Pos",
        "Hips",
        0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    )
    snapshot = receiver.snapshot()
    assert "Hips" in snapshot["bones"]
    assert not snapshot["trackers"]


def test_vmc_heartbeat_marks_server_connected_without_tracker_pose():
    receiver = SlimeVRVMCReceiver(port=39540)
    assert receiver.handle_message("/VMC/Ext/T", 1.25)
    snapshot = receiver.snapshot()
    assert snapshot["connected"]
    assert snapshot["server_time_s"] == 1.25
    assert snapshot["packets_received"] == 1


def test_invalid_vmc_packets_are_ignored():
    receiver = SlimeVRVMCReceiver(port=39540)
    assert not receiver.handle_message("/VMC/Ext/Tra/Pos", "Waist", 1.0, 2.0)
    assert not receiver.handle_message(
        "/VMC/Ext/Tra/Pos",
        "Waist",
        1.0, 2.0, 3.0,
        0.0, 0.0, 0.0, 0.0,
    )
    assert not receiver.handle_message("/VMC/Ext/OK", "not-a-flag")
    assert receiver.snapshot()["packets_received"] == 0


def test_vmc_receiver_rejects_invalid_port():
    try:
        SlimeVRVMCReceiver(port=0)
    except ValueError as error:
        assert "port" in str(error).lower()
    else:
        raise AssertionError("Invalid port should be rejected")
