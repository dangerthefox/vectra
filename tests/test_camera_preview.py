from vectra.cameras.preview import CameraPreviewWorker


def test_preview_worker_starts_in_running_state() -> None:
    worker = CameraPreviewWorker(source=0)
    assert worker._running.is_set()


def test_preview_worker_stop_is_safe_before_thread_start() -> None:
    worker = CameraPreviewWorker(source=0)
    worker.stop()
    assert not worker._running.is_set()



def test_preview_worker_accepts_network_stream_url() -> None:
    worker = CameraPreviewWorker(source="rtsp://192.168.1.20:554/stream1")
    assert worker.source == "rtsp://192.168.1.20:554/stream1"
    worker.stop()
    assert not worker._running.is_set()
