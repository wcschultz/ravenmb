from pathlib import Path

from astropy.coordinates import SkyCoord
import numpy as np
import pytest

from ravenmb.detection import find_candidates
from ravenmb.prepare import PreparedProduct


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


def product_from_points(points, nresultants=5):
    points = np.array(points, dtype=np.int16)
    dq = np.zeros((40, 40), dtype=np.uint32)
    dq[points[:, 1], points[:, 2]] = 4
    center = SkyCoord(0, 0, unit="deg")
    return PreparedProduct(
        "test.asdf", np.zeros(dq.shape), dq, points, nresultants, center, center
    )


# Each product is missed with the default thresholds (4 science resultants: a cluster needs
# at least 3 resultants and 6 jumps) and found once the named threshold is relaxed.
@pytest.mark.parametrize(
    ("points", "relaxed"),
    [
        ([(t, 10, 10 + 2 * i) for t in range(1, 5) for i in range(3)], {"pixel_gap": 2}),
        ([(t, 10, 10 + i) for t in (0, 2, 4) for i in range(3)], {"resultant_gap": 2}),
        ([(t, 10, 10 + i) for t in (1, 2) for i in range(4)], {"min_coverage_fraction": 0.25}),
        ([(t, 10, 10) for t in range(1, 5)], {"min_jumps_per_resultant": 1}),
    ],
)
def test_cluster_thresholds(points, relaxed):
    prepared = product_from_points(points)
    assert find_candidates(prepared, "cluster") == []
    assert len(find_candidates(prepared, "cluster", **relaxed)) == 1


@pytest.mark.parametrize("name", ["pixel_gap", "resultant_gap"])
def test_nonpositive_gap_fails(name):
    with pytest.raises(ValueError, match="must be positive"):
        find_candidates(image_with_track(), "cluster", **{name: 0})
