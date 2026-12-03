from vectra.cameras.sync import MultiCameraSynchronizer


def test_sync_reports_skew_between_two_cameras() -> None:
    synchronizer = MultiCameraSynchronizer()
    synchronizer.update("cam-a", 1_000_000_000)
    snapshot = synchronizer.update("cam-b", 1_012_500_000)
    assert snapshot.camera_count == 2
    assert snapshot.skew_ms == 12.5


def test_sync_removes_stopped_camera() -> None:
    synchronizer = MultiCameraSynchronizer()
    synchronizer.update("cam-a", 1_000_000_000)
    synchronizer.update("cam-b", 1_005_000_000)
    synchronizer.remove("cam-b")
    snapshot = synchronizer.snapshot()
    assert snapshot.camera_count <= 1
    assert snapshot.skew_ms is None
