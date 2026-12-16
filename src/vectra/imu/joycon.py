"""Nintendo Switch Joy-Con Bluetooth IMU input.

Reads raw accelerometer and gyroscope samples from Joy-Con HID report 0x30.
Raw sensor counts are not world-space positions; factory calibration, bias
estimation, and sensor fusion are required before stable tracker orientations
can be produced.
"""
from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Any

NINTENDO_VENDOR_ID = 0x057E
JOYCON_PRODUCTS = {0x2006: "Left Joy-Con", 0x2007: "Right Joy-Con"}
_REPORT_STANDARD_FULL = 0x30
_REPORT_ENABLE_IMU = 0x40
_IMU_OFFSET = 13
_IMU_SAMPLE_BYTES = 12


@dataclass(frozen=True, slots=True)
class JoyConDeviceInfo:
    """A Joy-Con discovered through the HID Bluetooth interface."""

    path: bytes
    product_id: int
    serial_number: str
    name: str

    @property
    def side(self) -> str:
        return "left" if self.product_id == 0x2006 else "right"


@dataclass(frozen=True, slots=True)
class JoyConSample:
    """Newest raw sensor sample, in controller-native integer units."""

    timestamp: float
    accelerometer: tuple[int, int, int]
    gyroscope: tuple[int, int, int]
    side: str


def discover_joycons(hid_module: Any | None = None) -> list[JoyConDeviceInfo]:
    """Return connected Joy-Cons; import the optional hidapi package lazily."""
    if hid_module is None:
        try:
            import hid as hid_module
        except ImportError as error:
            raise RuntimeError(
                'Joy-Con support needs HIDAPI. Install with '
                'python -m pip install -e ".[joycon]".'
            ) from error

    devices = []
    for item in hid_module.enumerate(NINTENDO_VENDOR_ID, 0):
        product_id = int(item.get("product_id", 0))
        if product_id not in JOYCON_PRODUCTS or not item.get("path"):
            continue
        serial = item.get("serial_number") or ""
        if isinstance(serial, bytes):
            serial = serial.decode("utf-8", errors="replace")
        devices.append(JoyConDeviceInfo(
            path=item["path"],
            product_id=product_id,
            serial_number=str(serial),
            name=JOYCON_PRODUCTS[product_id],
        ))
    return devices


def _signed16(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 2], "little", signed=True)


def parse_imu_report(report: bytes, side: str = "left",
                     timestamp: float | None = None) -> JoyConSample | None:
    """Decode the newest of three IMU samples in a full-mode 0x30 report.

    Sensor words are returned as raw signed counts; factory calibration and
    model-specific scaling are deliberately not guessed.
    """
    if len(report) < _IMU_OFFSET + 3 * _IMU_SAMPLE_BYTES or report[0] != _REPORT_STANDARD_FULL:
        return None
    sample_offset = _IMU_OFFSET + 2 * _IMU_SAMPLE_BYTES
    values = tuple(_signed16(report, sample_offset + index * 2) for index in range(6))
    return JoyConSample(
        timestamp=time.monotonic() if timestamp is None else timestamp,
        accelerometer=values[:3],
        gyroscope=values[3:],
        side=side,
    )


class JoyConIMUReader:
    """Background HID reader for one Joy-Con; latest_sample is thread-safe."""

    def __init__(self, device: JoyConDeviceInfo, hid_module: Any | None = None) -> None:
        self.device_info = device
        self._hid_module = hid_module
        self._device = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest_sample: JoyConSample | None = None
        self.error: str | None = None
        self.connected = False

    @property
    def latest_sample(self) -> JoyConSample | None:
        with self._lock:
            return self._latest_sample

    def start(self) -> None:
        if self.connected:
            return
        if self._hid_module is None:
            try:
                import hid as hid_module
            except ImportError as error:
                raise RuntimeError(
                    'Install Joy-Con support with python -m pip install -e ".[joycon]".'
                ) from error
            self._hid_module = hid_module
        self._device = self._hid_module.device()
        self._device.open_path(self.device_info.path)
        self._device.set_nonblocking(1)
        self._send_subcommand(_REPORT_ENABLE_IMU, b"\x01")
        self._stop.clear()
        self.connected = True
        self._thread = threading.Thread(
            target=self._read_loop, name=f"Vectra-{self.device_info.side}-JoyCon", daemon=True
        )
        self._thread.start()

    def _send_subcommand(self, command: int, payload: bytes = b"") -> None:
        # 0x01 output report: report id, counter, neutral rumble, subcommand, data.
        rumble = bytes((0x00, 0x01, 0x40, 0x40)) * 2
        self._device.write(bytes((0x01, 0x00)) + rumble + bytes((command,)) + payload)

    def _read_loop(self) -> None:
        try:
            while not self._stop.is_set():
                report = self._device.read(64, 100)
                if not report:
                    continue
                sample = parse_imu_report(bytes(report), self.device_info.side)
                if sample is not None:
                    with self._lock:
                        self._latest_sample = sample
        except Exception as error:
            self.error = str(error)
        finally:
            self.connected = False

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._device is not None:
            try:
                self._device.close()
            finally:
                self._device = None
        self.connected = False
