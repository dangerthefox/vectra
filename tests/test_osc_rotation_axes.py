from vectra.skeleton.solver import estimate_tracker_rotations


def test_tracker_rotations_use_vrchat_xyz_euler_order():
    joints = {
        "hip": [0.0, 1.0, 0.0],
        "chest": [0.0, 2.0, 0.0],
        "head": [0.0, 2.5, 0.0],
    }

    rotations = estimate_tracker_rotations(joints)

    # An upright bone points upward: negative X pitch means pitch-up in VRChat.
    assert rotations["hip"] == [-90.0, 0.0, 0.0]
    assert rotations["chest"] == [-90.0, 0.0, 0.0]


def test_tracker_yaw_is_sent_on_vrchat_y_axis():
    joints = {
        "hip": [0.0, 0.0, 0.0],
        "chest": [1.0, 0.0, 1.0],
    }

    rotations = estimate_tracker_rotations(joints)

    assert rotations["chest"][0] == 0.0
    assert rotations["chest"][1] == 45.0
    assert rotations["chest"][2] == 0.0
