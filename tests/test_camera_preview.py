from vectra.cameras.preview import CameraPreviewWorker


def test_preview_worker_starts_in_running_state() -> None:
    worker = CameraPreviewWorker(device_index=0)
    assert worker._running.is_set()


def test_preview_worker_stop_is_safe_before_thread_start() -> None:
    worker = CameraPreviewWorker(device_index=0)
    worker.stop()
    assert not worker._running.is_set()
