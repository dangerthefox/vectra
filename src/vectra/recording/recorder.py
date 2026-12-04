"""JSONL motion take recording and CSV/BVH export."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import time

class MotionRecorder:
    """Append timestamped skeleton frames to a crash-tolerant JSON Lines take."""
    def __init__(self) -> None:
        self.path: Path | None = None
        self._stream = None
        self.frames = 0
        self.started_at: float | None = None

    @property
    def recording(self) -> bool:
        return self._stream is not None

    def start(self, path: str | Path) -> Path:
        if self.recording:
            raise RuntimeError("A take is already being recorded.")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self.path.open("w", encoding="utf-8", buffering=1)
        self.frames, self.started_at = 0, time.monotonic()
        self._stream.write(json.dumps({"type":"vectra_take","version":1,"started_unix":time.time()})+"\n")
        return self.path

    def write(
        self,
        joints: dict[str, list[float]],
        timestamp: float | None = None,
        rotations: dict[str, list[float]] | None = None,
    ) -> None:
        if not self.recording:
            return
        row = {
            "type": "frame",
            "time": float(timestamp if timestamp is not None else time.monotonic()),
            "joints": joints,
        }
        if rotations:
            row["rotations"] = rotations
        self._stream.write(json.dumps(row,separators=(",",":"))+"\n")
        self.frames += 1

    def stop(self) -> Path | None:
        if self._stream is None:
            return self.path
        self._stream.flush(); self._stream.close(); self._stream = None
        return self.path

    def export_csv(self, path: str | Path) -> Path:
        if self.recording:
            self._stream.flush()
        frames = load_take(self.path) if self.path else []
        destination = Path(path); destination.parent.mkdir(parents=True,exist_ok=True)
        names = sorted({name for frame in frames for name in frame["joints"]})
        has_rotations = any(frame.get("rotations") for frame in frames)
        with destination.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            header = ["time"] + [f"{name}_{axis}" for name in names for axis in "xyz"]
            if has_rotations:
                header += [
                    f"{name}_rotation_{axis}"
                    for name in names for axis in ("z", "x", "y")
                ]
            writer.writerow(header)
            for frame in frames:
                row = [frame["time"]]
                row += [
                    coordinate
                    for name in names
                    for coordinate in frame["joints"].get(name, [None, None, None])
                ]
                if has_rotations:
                    row += [
                        coordinate
                        for name in names
                        for coordinate in frame.get("rotations", {}).get(name, [None, None, None])
                    ]
                writer.writerow(row)
        return destination

    def export_bvh(self, path: str | Path) -> Path:
        frames = load_take(self.path) if self.path else []
        names = ["hip","chest","head","left_knee","left_foot","right_knee","right_foot","left_elbow","right_elbow"]
        if not frames:
            raise RuntimeError("The take contains no motion frames.")
        destination=Path(path); destination.parent.mkdir(parents=True,exist_ok=True)
        duration = (frames[-1]["time"]-frames[0]["time"])/(len(frames)-1) if len(frames)>1 else 1/30
        lines=["HIERARCHY","ROOT hip","{"," OFFSET 0 0 0"," CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation"]
        for name in names[1:]:
            lines += [f" JOINT {name}"," {","  OFFSET 0 0 0","  CHANNELS 3 Zrotation Xrotation Yrotation","  End Site","  {","   OFFSET 0 0 0","  }"," }"]
        lines += ["}","MOTION",f"Frames: {len(frames)}",f"Frame Time: {duration:.8f}"]
        for frame in frames:
            row=[]
            for name in names:
                pos = frame["joints"].get(name, [0, 0, 0])
                rotation = frame.get("rotations", {}).get(name, [0, 0, 0])
                row += (
                    [str(float(value)) for value in pos]
                    + [str(float(value)) for value in rotation]
                    if name == "hip"
                    else [str(float(value)) for value in rotation]
                )
            lines.append(" ".join(row))
        destination.write_text("\n".join(lines)+"\n",encoding="utf-8")
        return destination


def load_take(path: str | Path | None) -> list[dict]:
    if path is None:
        return []
    frames=[]
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                item=json.loads(line)
                if item.get("type")=="frame": frames.append(item)
    return frames
