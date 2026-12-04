"""Coordinate-convention regression tests for FBT mapping."""
import numpy as np

from vectra.skeleton.solver import map_coco_to_fbt, opencv_to_unity


def test_opencv_camera_coordinates_flip_downward_y_for_unity():
    assert np.allclose(opencv_to_unity([0.0, 1.0, 2.0]), [0.0, -1.0, 2.0])


def test_room_map_coordinates_keep_y_up():
    joints = {"left_hip": [0.0, 1.0, 2.0], "right_hip": [0.0, 1.0, 2.0]}
    fbt = map_coco_to_fbt(joints, flip_y=False)
    assert np.allclose(fbt["hip"], [0.0, 1.0, 2.0])


def test_room_map_y_up_is_applied_consistently_to_head_and_hip():
    joints = {
        "nose": [0.0, 1.7, 2.0],
        "left_hip": [0.0, 0.9, 2.0],
        "right_hip": [0.0, 0.9, 2.0],
    }
    fbt = map_coco_to_fbt(joints, flip_y=False)
    assert fbt["head"][1] > fbt["hip"][1]
