from vectra.tracking.hybrid import (
    DEFAULT_ASSIGNMENTS,
    HybridAssignmentError,
    HybridTrackerProfile,
)


def test_default_hybrid_layout_matches_user_setup():
    profile = HybridTrackerProfile()
    assert [(x.provider, x.body_part) for x in profile.assignments] == [
        ("owoTrack", "left_thigh"),
        ("owoTrack", "right_thigh"),
        ("owoTrack", "chest"),
        ("SlimeVR Wrangler", "left_ankle"),
        ("SlimeVR Wrangler", "right_ankle"),
    ]


def test_duplicate_enabled_body_part_is_rejected():
    profile = HybridTrackerProfile()
    try:
        profile.set_assignment("owo_phone_1", "right_thigh")
    except HybridAssignmentError as error:
        assert "assigned to both" in str(error)
    else:
        raise AssertionError("Expected conflicting body-part assignment to fail")


def test_disabling_tracker_allows_shared_assignment():
    profile = HybridTrackerProfile()
    profile.set_enabled("owo_phone_1", False)
    profile.set_assignment("owo_phone_2", "left_thigh")
    assert profile.assignments[0].enabled is False
    assert profile.assignments[1].body_part == "left_thigh"


def test_profile_round_trip(tmp_path):
    profile = HybridTrackerProfile(DEFAULT_ASSIGNMENTS)
    path = tmp_path / "profiles" / "hybrid_trackers.json"
    profile.save(path)
    loaded = HybridTrackerProfile.load(path)
    assert loaded.assignments == profile.assignments
