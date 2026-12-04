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



def test_calibration_zeros_neutral_tracker_orientation():
    receiver = SlimeVRVMCReceiver(port=39540)
    assert receiver.handle_message(
        "/VMC/Ext/Tra/Pos",
        "Waist",
        0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    )
    assert receiver.calibrate_orientation() == 1
    assert receiver.fused_tracker_rotations()["hip"] == [0.0, 0.0, 0.0]
    assert receiver.calibrated_tracker_count == 1


def test_calibrated_orientation_maps_to_vectra_axis_order():
    receiver = SlimeVRVMCReceiver(port=39540)
    receiver.handle_message(
        "/VMC/Ext/Tra/Pos", "Waist",
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    )
    receiver.calibrate_orientation()
    half = 2 ** -0.5
    receiver.handle_message(
        "/VMC/Ext/Tra/Pos", "Waist",
        0.0, 0.0, 0.0, 0.0, half, 0.0, half,
    )
    rotation = receiver.fused_tracker_rotations()["hip"]
    assert abs(rotation[0]) < 1e-6
    assert abs(rotation[1]) < 1e-6
    assert abs(rotation[2] - 90.0) < 1e-6


def test_reset_orientation_clears_neutral_reference():
    receiver = SlimeVRVMCReceiver(port=39540)
    receiver.handle_message(
        "/VMC/Ext/Tra/Pos", "Waist",
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    )
    assert receiver.calibrate_orientation() == 1
    receiver.reset_orientation()
    assert receiver.calibrated_tracker_count == 0


def test_tracker_aliases_map_to_existing_vectra_fbt_names():
    assert SlimeVRVMCReceiver.map_tracker_name("Waist") == "hip"
    assert SlimeVRVMCReceiver.map_tracker_name("Left Knee") == "left_knee"
    assert SlimeVRVMCReceiver.map_tracker_name("RightFoot") == "right_foot"
    assert SlimeVRVMCReceiver.map_tracker_name("Left Upper Leg Tracker") == "left_knee"
    assert SlimeVRVMCReceiver.map_tracker_name("Unknown Tracker") is None


def test_slimevr_human_namespace_tracker_labels_map_to_fbt():
    assert SlimeVRVMCReceiver.map_tracker_name("human://HEAD") is None
    assert SlimeVRVMCReceiver.map_tracker_name("human://CHEST") == "chest"
    assert SlimeVRVMCReceiver.map_tracker_name("human://WAIST") == "hip"
    assert SlimeVRVMCReceiver.map_tracker_name("human://LEFT_KNEE") == "left_knee"
    assert SlimeVRVMCReceiver.map_tracker_name("human://RIGHT_KNEE") == "right_knee"
    assert SlimeVRVMCReceiver.map_tracker_name("human://LEFT_FOOT") == "left_foot"


def test_vmc_bone_quaternions_are_normalized():
    receiver = SlimeVRVMCReceiver(port=39540)
    assert receiver.handle_message(
        "/VMC/Ext/Bone/Pos", "Hips",
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0,
    )
    assert receiver.snapshot()["bones"]["Hips"]["quaternion_xyzw"] == (
        0.0, 0.0, 0.0, 1.0
    )



def test_new_tracker_after_calibration_is_not_fused_without_neutral_offset():
    receiver = SlimeVRVMCReceiver(port=39540)
    receiver.handle_message(
        "/VMC/Ext/Tra/Pos", "Waist",
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    )
    receiver.calibrate_orientation()
    receiver.handle_message(
        "/VMC/Ext/Tra/Pos", "Left Foot",
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    )
    assert set(receiver.fused_tracker_rotations()) == {"hip"}



def test_calibration_round_trips_and_rejects_invalid_entries():
    receiver = SlimeVRVMCReceiver(port=39540)
    assert receiver.load_calibration({
        "Waist": [0.0, 0.0, 0.0, 2.0],
        "Unknown": [0.0, 0.0, 0.0, 1.0],
        "Chest": [float("nan"), 0.0, 0.0, 1.0],
        "Left Foot": [0.0, 0.0, 0.0, 0.0],
    }) == 1
    saved = receiver.export_calibration()
    assert saved == {"Waist": [0.0, 0.0, 0.0, 1.0]}
