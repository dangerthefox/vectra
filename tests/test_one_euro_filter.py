import pytest

from vectra.filters.one_euro import FilteredSkeleton, OneEuroFilter


def test_live_parameter_changes_update_existing_and_future_joint_filters():
    filters = FilteredSkeleton()
    filters.update({"hip": [0.0, 0.0, 0.0]}, 1.0)
    existing = filters._filters["hip"]
    filters.set_parameters(min_cutoff=2.5, beta=0.2)
    filters.update({"hip": [0.1, 0.0, 0.0], "chest": [0.0, 1.0, 0.0]}, 1.1)
    assert filters.min_cutoff == 2.5
    assert filters.beta == 0.2
    assert existing.min_cutoff == 2.5
    assert existing.beta == 0.2
    assert filters._filters["chest"].min_cutoff == 2.5


@pytest.mark.parametrize(
    "kwargs",
    [{"min_cutoff": 0}, {"beta": -0.1}],
)
def test_live_filter_parameter_changes_reject_invalid_values(kwargs):
    filters = FilteredSkeleton()
    with pytest.raises(ValueError):
        filters.set_parameters(**kwargs)
