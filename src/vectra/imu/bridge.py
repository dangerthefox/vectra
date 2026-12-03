"""Simple UDP JSON/SlimeVR-style orientation bridge."""
from __future__ import annotations
import json
import socket
import threading

class IMUFusionBridge:
    """Receive named quaternion sensors as newline-delimited JSON UDP datagrams."""
    def __init__(self, host: str = "0.0.0.0", port: int = 6969) -> None:
        self.host,self.port=host,int(port); self._socket=None; self._thread=None
        self._stop=threading.Event(); self.latest: dict[str,tuple[float,float,float,float]]={}

    def start(self) -> None:
        if self._thread and self._thread.is_alive(): return
        self._socket=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); self._socket.settimeout(.25)
        self._socket.bind((self.host,self.port)); self._stop.clear()
        self._thread=threading.Thread(target=self._receive,name="Vectra-IMU",daemon=True); self._thread.start()

    def _receive(self) -> None:
        while not self._stop.is_set():
            try: data,_=self._socket.recvfrom(65535)
            except socket.timeout: continue
            except OSError: break
            try:
                payload=json.loads(data.decode("utf-8"))
                name=str(payload["sensor"]); q=tuple(float(v) for v in payload["quaternion"])
                if len(q)==4 and all(abs(v)<2 for v in q): self.latest[name]=q
            except (ValueError,KeyError,TypeError,UnicodeDecodeError): continue

    def close(self) -> None:
        self._stop.set()
        if self._socket:
            self._socket.close(); self._socket=None
        if self._thread:
            self._thread.join(timeout=1.0); self._thread=None
