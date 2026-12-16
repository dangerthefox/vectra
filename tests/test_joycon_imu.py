"""Tests for Joy-Con HID discovery and IMU report decoding."""

from vectra.imu.joycon import JoyConDeviceInfo, discover_joycons, parse_imu_report


class FakeHID:
    @staticmethod
    def enumerate(vendor_id, product_id):
        assert vendor_id == 0x057E
        assert product_id == 0
        return [
            {"path": b"left", "product_id": 0x2006, "serial_number": "L"},
            {"path": b"right", "product_id": 0x2007, "serial_number": "R"},
            {"path": b"other", "product_id": 0x2009},
        ]


def test_discovery_filters_left_and_right_joycons():
    devices = discover_joycons(FakeHID)
    assert [device.side for device in devices] == ["left", "right"]
    assert devices[0].name == "Left Joy-Con"


def test_decode_latest_imu_sample_from_report():
    report = bytearray(49)
    report[0] = 0x30
    offset = 13 + 2 * 12
    expected = (-100, 200, -300, 400, -500, 600)
    for index, value in enumerate(expected):
        report[offset + index * 2:offset + index * 2 + 2] = int(value).to_bytes(
            2, "little", signed=True
        )
    sample = parse_imu_report(bytes(report), side="right", timestamp=12.5)
    assert sample is not None
    assert sample.side == "right"
    assert sample.timestamp == 12.5
    assert sample.accelerometer == expected[:3]
    assert sample.gyroscope == expected[3:]


def test_reject_unexpected_report():
    assert parse_imu_report(bytes(49)) is None
    assert parse_imu_report(bytes([0x3F]) + bytes(48)) is None


def test_device_info_side_mapping():
    left = JoyConDeviceInfo(b"left", 0x2006, "", "Left Joy-Con")
    right = JoyConDeviceInfo(b"right", 0x2007, "", "Right Joy-Con")
    assert left.side == "left"
    assert right.side == "right"
