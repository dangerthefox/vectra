from vectra.cameras.manager import CameraDevice, CameraManager


def test_camera_manager_rejects_invalid_probe_limit() -> None:
    try:
        CameraManager(probe_limit=0)
    except ValueError as error:
        assert "at least 1" in str(error)
    else:
        raise AssertionError("Expected ValueError for probe_limit=0")


def test_camera_device_identifier() -> None:
    device = CameraDevice(index=2, name="Side Camera")
    assert device.identifier == "opencv:2"
