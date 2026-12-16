"""Hybrid tracker assignments for owoTrack, SlimeVR Wrangler, and VECTRA.

This module stores the user's intended body-part ownership. It deliberately does
not impersonate the SlimeVR or Wrangler protocols: those applications remain
responsible for transporting their own trackers into SlimeVR Server.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True, slots=True)
class TrackerAssignment:
    """A configured physical or virtual tracker and its body-part role."""

    tracker_id: str
    label: str
    body_part: str
    provider: str
    enabled: bool = True


DEFAULT_ASSIGNMENTS: tuple[TrackerAssignment, ...] = (
    TrackerAssignment("owo_phone_1", "Phone 1", "left_thigh", "owoTrack"),
    TrackerAssignment("owo_phone_2", "Phone 2", "right_thigh", "owoTrack"),
    TrackerAssignment("owo_phone_3", "Phone 3", "chest", "owoTrack"),
    TrackerAssignment("wrangler_joycon_1", "Joy-Con 1", "left_ankle", "SlimeVR Wrangler"),
    TrackerAssignment("wrangler_joycon_2", "Joy-Con 2", "right_ankle", "SlimeVR Wrangler"),
)

BODY_PART_LABELS: dict[str, str] = {
    "chest": "Chest",
    "waist": "Waist",
    "left_thigh": "Left thigh",
    "right_thigh": "Right thigh",
    "left_ankle": "Left ankle",
    "right_ankle": "Right ankle",
    "left_foot": "Left foot",
    "right_foot": "Right foot",
    "left_upper_arm": "Left upper arm",
    "right_upper_arm": "Right upper arm",
    "left_forearm": "Left forearm",
    "right_forearm": "Right forearm",
}


class HybridAssignmentError(ValueError):
    """Raised when assignments would create ambiguous tracker ownership."""


class HybridTrackerProfile:
    """Validated, JSON-persistable hybrid tracker assignment profile."""

    def __init__(self, assignments: Iterable[TrackerAssignment] = DEFAULT_ASSIGNMENTS):
        self.assignments = list(assignments)
        self.validate()

    def validate(self) -> None:
        ids: set[str] = set()
        owners: dict[str, str] = {}
        for item in self.assignments:
            if not item.tracker_id.strip():
                raise HybridAssignmentError("Tracker IDs cannot be empty.")
            if item.tracker_id in ids:
                raise HybridAssignmentError(f"Duplicate tracker ID: {item.tracker_id}")
            ids.add(item.tracker_id)
            if item.body_part not in BODY_PART_LABELS:
                raise HybridAssignmentError(f"Unknown body part: {item.body_part}")
            if not item.provider.strip():
                raise HybridAssignmentError(f"Provider is missing for {item.label}.")
            if item.enabled:
                previous = owners.get(item.body_part)
                if previous is not None:
                    raise HybridAssignmentError(
                        f"{BODY_PART_LABELS[item.body_part]} is assigned to both "
                        f"{previous} and {item.label}. Disable or reassign one tracker."
                    )
                owners[item.body_part] = item.label

    def set_assignment(self, tracker_id: str, body_part: str) -> None:
        """Move one tracker to a body part, rolling back if the result conflicts."""
        old = self.assignments
        self.assignments = [
            TrackerAssignment(
                item.tracker_id, item.label,
                body_part if item.tracker_id == tracker_id else item.body_part,
                item.provider, item.enabled,
            )
            for item in old
        ]
        try:
            self.validate()
        except Exception:
            self.assignments = old
            raise

    def set_enabled(self, tracker_id: str, enabled: bool) -> None:
        old = self.assignments
        self.assignments = [
            TrackerAssignment(
                item.tracker_id, item.label, item.body_part, item.provider,
                enabled if item.tracker_id == tracker_id else item.enabled,
            )
            for item in old
        ]
        try:
            self.validate()
        except Exception:
            self.assignments = old
            raise

    def save(self, path: str | Path) -> None:
        self.validate()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "assignments": [asdict(item) for item in self.assignments]}
        target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "HybridTrackerProfile":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("version") != 1:
            raise HybridAssignmentError("Unsupported hybrid tracker profile version.")
        return cls(TrackerAssignment(**item) for item in payload["assignments"])
