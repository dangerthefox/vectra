import pytest

from vectra.calibration.board import generate_board_image


def test_generated_board_has_requested_dimensions() -> None:
    image = generate_board_image(width=800, height=600)
    assert image.shape == (600, 800)


def test_board_generation_rejects_invalid_dimensions() -> None:
    with pytest.raises(ValueError, match="at least 100"):
        generate_board_image(width=80, height=600)
