"""Tests for room-fixed ArUco maps and multi-camera localization."""
import cv2
import numpy as np
import pytest

from vectra.calibration.room_map import (
    RoomMap, RoomMarker, build_room_map_from_reference_view, localize_camera, room_object_points,
)


def sample_room():
    return RoomMap("corner", (
        RoomMarker(0, 0.20, (-0.5, 0.0, 1.0)),
        RoomMarker(1, 0.20, (0.0, 0.0, 1.0)),
        RoomMarker(2, 0.20, (0.5, 0.0, 1.0)),
        RoomMarker(3, 0.20, (0.0, 0.5, 1.5), (90.0, 0.0, 0.0)),
    ))


def test_room_map_validates_unique_ids_and_minimum_markers():
    with pytest.raises(ValueError, match="unique"):
        RoomMap("bad", (RoomMarker(1, .2, (0, 0, 1)),) * 3)
    with pytest.raises(ValueError, match="at least three"):
        RoomMap("small", (RoomMarker(1, .2, (0, 0, 1)),))


def test_room_object_points_ignores_unknown_ids():
    room = sample_room()
    corners = [np.zeros((1, 4, 2), dtype=np.float32)]
    objects, images = room_object_points(room, np.array([99]), corners)
    assert objects.shape == (0, 3)
    assert images.shape == (0, 2)


def test_localize_camera_recovers_camera_position_from_four_markers():
    room = sample_room()
    matrix = np.array([[900., 0., 640.], [0., 900., 360.], [0., 0., 1.]])
    rotation_vector = np.array([0.08, -0.12, 0.03])
    translation = np.array([0.02, -0.03, 3.0])
    ids, corners = [], []
    for marker in room.markers:
        local = np.asarray([
            [-marker.size_m/2, marker.size_m/2, 0],
            [marker.size_m/2, marker.size_m/2, 0],
            [marker.size_m/2, -marker.size_m/2, 0],
            [-marker.size_m/2, -marker.size_m/2, 0],
        ], dtype=float)
        rx, ry, rz = np.deg2rad(marker.rotation_deg)
        sx,cx=np.sin(rx),np.cos(rx); sy,cy=np.sin(ry),np.cos(ry); sz,cz=np.sin(rz),np.cos(rz)
        r = np.array([[cz*cy, cz*sy*sx-sz*cx, cz*sy*cx+sz*sx],
                      [sz*cy, sz*sy*sx+cz*cx, sz*sy*cx-cz*sx],
                      [-sy, cy*sx, cy*cx]])
        world = local @ r.T + np.asarray(marker.position_m)
        pixels, _ = cv2.projectPoints(world, rotation_vector, translation, matrix, np.zeros(5))
        ids.append(marker.marker_id)
        corners.append(pixels.reshape(1, 4, 2).astype(np.float32))
    result = localize_camera(room, np.asarray(ids), corners, matrix, np.zeros(5))
    expected = -cv2.Rodrigues(rotation_vector)[0].T @ translation
    assert np.allclose(result.camera_position_world, expected, atol=1e-3)
    assert result.markers_used == 4
    assert result.reprojection_error_px < 1e-3


def test_room_map_round_trip(tmp_path):
    from vectra.calibration.room_map import save_room_map, load_room_map
    room = sample_room()
    path = save_room_map(room, tmp_path / "room.json")
    loaded = load_room_map(path)
    assert loaded == room



def test_auto_map_uses_anchor_marker_as_room_origin():
    source = sample_room()
    matrix = np.array([[1000., 0., 640.], [0., 1000., 360.], [0., 0., 1.]])
    rotation_vector = np.array([0.03, -0.08, 0.02])
    translation = np.array([0.0, 0.0, 2.8])
    ids, corners = [], []
    for marker in source.markers:
        local = np.asarray([
            [-marker.size_m/2, marker.size_m/2, 0],
            [marker.size_m/2, marker.size_m/2, 0],
            [marker.size_m/2, -marker.size_m/2, 0],
            [-marker.size_m/2, -marker.size_m/2, 0],
        ], dtype=float)
        rx, ry, rz = np.deg2rad(marker.rotation_deg)
        sx,cx=np.sin(rx),np.cos(rx); sy,cy=np.sin(ry),np.cos(ry); sz,cz=np.sin(rz),np.cos(rz)
        r = np.array([[cz*cy, cz*sy*sx-sz*cx, cz*sy*cx+sz*sx],
                      [sz*cy, sz*sy*sx+cz*cx, sz*sy*cx-cz*sx],
                      [-sy, cy*sx, cy*cx]])
        world = local @ r.T + np.asarray(marker.position_m)
        pixels, _ = cv2.projectPoints(world, rotation_vector, translation, matrix, np.zeros(5))
        ids.append(marker.marker_id)
        corners.append(pixels.reshape(1, 4, 2).astype(np.float32))
    room = build_room_map_from_reference_view(
        np.asarray(ids), corners, 0.20, anchor_marker_id=1,
        camera_matrix=matrix, distortion=np.zeros(5),
    )
    anchor = next(marker for marker in room.markers if marker.marker_id == 1)
    assert np.allclose(anchor.position_m, (0, 0, 0))
    assert np.allclose(anchor.rotation_deg, (0, 0, 0))
    assert len(room.markers) == 4


def test_room_map_engine_registers_three_camera_streams():
    from vectra.pose.multicam import MultiCameraPoseEngine

    class StubEstimator:
        name = "stub"

    engine = MultiCameraPoseEngine(
        None, estimator=StubEstimator(), room_map=sample_room(),
        camera_ids=["front", "left", "right"],
    )
    assert set(engine.projections) == {"front", "left", "right"}
    assert engine.room_map is not None

def test_room_map_persists_selectable_6x6_dictionary():
    room = RoomMap(
        "six by six", (
            RoomMarker(0, 0.20, (0.0, 0.0, 1.0)),
            RoomMarker(1, 0.20, (0.5, 0.0, 1.0)),
            RoomMarker(2, 0.20, (0.0, 0.5, 1.5)),
        ),
        dictionary_id=cv2.aruco.DICT_6X6_250,
    )
    restored = RoomMap.from_dict(room.to_dict())
    assert restored.dictionary_id == cv2.aruco.DICT_6X6_250
