"""Numerical and end-to-end tests for the Vectra tracking pipeline."""
import json
import pytest
import numpy as np

from vectra.filters.one_euro import OneEuroFilter, FilteredSkeleton
from vectra.fusion.triangulation import CameraObservation, triangulate_joint
from vectra.recording.recorder import MotionRecorder, load_take
from vectra.runtime import DemoTrackingRuntime
from vectra.skeleton.solver import map_coco_to_fbt, opencv_to_unity


def test_one_euro_filter_reduces_step_response():
    filt=OneEuroFilter(min_cutoff=1.0,beta=0.0)
    assert np.allclose(filt([0,0,0],0.0),[0,0,0])
    result=filt([1,0,0],0.01)
    assert 0 < result[0] < 1


def test_filtered_skeleton_keeps_joint_names():
    filt=FilteredSkeleton()
    result=filt.update({"hip":[0,1,2],"head":[0,2,2]},1.0)
    assert set(result)=={"hip","head"}
    assert result["hip"]==[0.0,1.0,2.0]


def test_weighted_dlt_recovers_known_point():
    point=np.array([0.2,0.1,3.0])
    p1=np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0]],dtype=float)
    p2=np.array([[1,0,0,-1],[0,1,0,0],[0,0,1,0]],dtype=float)
    def project(p):
        q=p@np.r_[point,1.0]
        return tuple(q[:2]/q[2])
    result=triangulate_joint([
        CameraObservation("front",project(p1),.99,p1),
        CameraObservation("side",project(p2),.95,p2),
    ])
    assert result is not None
    xyz,confidence,error=result
    assert np.allclose(xyz,point,atol=1e-6)
    assert confidence>.9 and error<1e-6


def test_triangulation_requires_two_distinct_cameras():
    p=np.eye(3,4)
    obs=CameraObservation("front",(0,0),.9,p)
    assert triangulate_joint([obs,obs]) is None


def test_coordinate_conversion_and_fbt_mapping():
    assert opencv_to_unity([1,2,3])==[1.0,-2.0,3.0]
    mapped=map_coco_to_fbt({"left_hip":[0,1,2],"right_hip":[2,1,2],"nose":[1,0,2]})
    assert mapped["hip"]==[1.0,-1.0,2.0]
    assert mapped["head"]==[1.0,0.0,2.0]


def test_demo_runtime_records_end_to_end(tmp_path):
    runtime=DemoTrackingRuntime()
    path=tmp_path/"take.jsonl"
    runtime.recorder.start(path)
    joints=runtime.update()
    runtime.recorder.stop()
    assert {"hip","chest","head","left_knee","right_knee"} <= set(joints)
    frames=load_take(path)
    assert len(frames)==1 and frames[0]["joints"]["hip"]
    runtime.close()


def test_recording_csv_export(tmp_path):
    recorder=MotionRecorder()
    path=recorder.start(tmp_path/"take.jsonl")
    recorder.write({"hip":[0,1,2]},10.0)
    recorder.stop()
    csv_path=recorder.export_csv(tmp_path/"take.csv")
    assert csv_path.exists()
    assert "hip_x" in csv_path.read_text(encoding="utf-8")


def test_coco17_from_blazepose_reorders_landmarks():
    from vectra.pose.estimator import coco17_from_blazepose
    landmarks = np.zeros((33, 3))
    landmarks[:, 0] = np.arange(33)  # use x to identify each landmark by index
    landmarks[7, 2] = 0.9  # left_ear
    landmarks[24, 2] = 0.8  # right_hip
    coco = coco17_from_blazepose(landmarks)
    assert coco.shape == (17, 3)
    assert coco[3, 0] == 7  # left_ear is COCO index 3
    assert coco[3, 2] == 0.9
    assert coco[12, 0] == 24  # right_hip is COCO index 12
    assert coco[12, 2] == 0.8


def test_coco17_from_blazepose_rejects_wrong_shape():
    from vectra.pose.estimator import coco17_from_blazepose
    with pytest.raises(ValueError):
        coco17_from_blazepose(np.zeros((17, 3)))


def test_callable_pose_estimator_accepts_xy_and_fills_confidence():
    from vectra.pose.estimator import CallablePoseEstimator
    keypoints_xy = np.zeros((17, 2))
    estimator = CallablePoseEstimator(lambda frame: [(keypoints_xy, 0.75)])
    results = estimator.infer(np.zeros((4, 4, 3)))
    assert len(results) == 1
    assert results[0].keypoints.shape == (17, 3)
    assert np.allclose(results[0].keypoints[:, 2], 0.75)
    assert results[0].confidence == 0.75


def test_callable_pose_estimator_rejects_wrong_keypoint_count():
    from vectra.pose.estimator import CallablePoseEstimator
    estimator = CallablePoseEstimator(lambda frame: [(np.zeros((10, 3)), 0.5)])
    with pytest.raises(ValueError):
        estimator.infer(np.zeros((4, 4, 3)))


def test_callable_pose_estimator_rejects_non_finite_keypoints():
    from vectra.pose.estimator import CallablePoseEstimator
    bad = np.zeros((17, 3))
    bad[0, 0] = float("nan")
    estimator = CallablePoseEstimator(lambda frame: [(bad, 0.5)])
    with pytest.raises(ValueError):
        estimator.infer(np.zeros((4, 4, 3)))
