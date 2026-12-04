"""HTTP relay integration tests."""
import json
from urllib.request import urlopen

from vectra.osc.relay import SkeletonRelay


def test_http_relay_serves_latest_skeleton():
    relay=SkeletonRelay("127.0.0.1",0)
    host,port=relay.start()
    try:
        relay.publish({"hip":[1.0,2.0,3.0]},12.5,{"hip":[10.0,20.0,30.0]})
        with urlopen(f"http://{host}:{port}/skeleton",timeout=2) as response:
            payload=json.loads(response.read())
        assert payload == {
            "joints": {"hip": [1.0, 2.0, 3.0]},
            "rotations": {"hip": [10.0, 20.0, 30.0]},
            "timestamp": 12.5,
        }
        with urlopen(f"http://{host}:{port}/health",timeout=2) as response:
            assert json.loads(response.read())["status"]=="ok"
    finally:
        relay.close()
