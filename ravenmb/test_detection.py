from pathlib import Path

from astropy.coordinates import SkyCoord
import numpy as np
import pytest

from roman_pipeline.detection import find_candidates
from roman_pipeline.prepare import PreparedProduct


def image_with_track():
    dq = np.zeros((80, 100), dtype=np.uint32)
    points = []
    for group in range(4):
        for x in range(10 + group * 12, 26 + group * 12):
            dq[30, x] = 4
            points.append((group, 30, x))
    center = SkyCoord(0, 0, unit="deg")
    return PreparedProduct(
        Path("test.asdf"),
        np.zeros(dq.shape),
        dq,
        np.array(points, dtype=np.int16),
        4,
        center,
        center,
    )


@pytest.mark.parametrize("mode", ["hough", "cluster", "overlap"])
def test_finds_track_in_each_mode(mode):
    candidates = find_candidates(image_with_track(), mode)
    assert candidates
    for candidate in candidates:
        assert np.unique(candidate.jump_indices[:, 0]).size >= 4


@pytest.mark.parametrize("mode", ["hough", "cluster", "overlap"])
def test_no_jumps_returns_no_candidates(mode):
    prepared = image_with_track()
    prepared.dq[:] = 0
    prepared.jump_indices[:] = 0
    assert find_candidates(prepared, mode) == []


def test_do_not_use_removes_jump_from_clustering():
    prepared = image_with_track()
    prepared.dq[:] |= 1
    assert find_candidates(prepared, "cluster") == []


def test_invalid_mode_fails():
    with pytest.raises(ValueError, match="Unknown detection mode"):
        find_candidates(image_with_track(), "wrong")
