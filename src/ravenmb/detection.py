"""Find candidate tracks in Roman image and resultant-level DQ data."""

from dataclasses import dataclass
import warnings

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize

from ravenmb.prepare import PreparedProduct


@dataclass(frozen=True)
class Candidate:
    index: int
    filename: str
    endpoints: tuple[float, float, float, float]
    jump_indices: np.ndarray


def _hough_lines(dq: np.ndarray) -> list[tuple[float, float, float, float]]:
    jumps = ((dq & 4) != 0) & ((dq & 1) == 0)
    skeleton = skeletonize(jumps)
    cleaned = np.zeros(dq.shape, dtype=np.uint8)
    for region in regionprops(label(skeleton, connectivity=2)):
        if region.area >= 15 and region.eccentricity > 0.9:
            cleaned[tuple(region.coords.T)] = 255
    raw = cv2.HoughLinesP(
        cleaned, rho=1, theta=np.pi / 180, threshold=10, minLineLength=15, maxLineGap=5
    )
    if raw is None:
        return []

    lines = []
    for x1, y1, x2, y2 in raw.reshape(-1, 4):
        length = max(2, int(np.hypot(x2 - x1, y2 - y1)))
        distances = []
        for x, y in zip(
            np.linspace(x1, x2, length).astype(int),
            np.linspace(y1, y2, length).astype(int),
        ):
            x0, y0 = max(0, x - 2), max(0, y - 2)
            yy, xx = np.nonzero(skeleton[y0 : y + 3, x0 : x + 3])
            distances.append(np.min(np.hypot(xx + x0 - x, yy + y0 - y)) if len(xx) else 5.0)
        if np.sqrt(np.mean(np.square(distances))) <= 1.1:
            lines.append((float(x1), float(y1), float(x2), float(y2)))
    return lines


def _clusters(
    jump_indices: np.ndarray,
    dq: np.ndarray,
    num_sci_resultants: int,
    *,
    pixel_gap: float,
    resultant_gap: float,
    min_coverage_fraction: float,
    min_jumps_per_resultant: float,
    min_resultants: int | None,
    min_pixels: int,
) -> list[np.ndarray]:
    """
    Cluster jump indices based on spatial proximity and resultant coverage.
    Parameters
    ----------
    jump_indices : np.ndarray
        Array of jump indices with shape (N, 3), where each row is (resultant, y, x).
    dq : np.ndarray
        Data quality array corresponding to the image.
    num_sci_resultants : int
        Number of science resultants in the exposure.

    The keyword-only linking distances and minimum sizes are described in `find_candidates`.

    Returns
    -------
    list[np.ndarray]
        List of arrays, each containing the jump indices belonging to a cluster.
    """
    if pixel_gap <= 0 or resultant_gap <= 0:
        raise ValueError("pixel_gap and resultant_gap must be positive")
    if min_resultants is not None and min_resultants < 1:
        raise ValueError("min_resultants must be at least 1")
    if not len(jump_indices):
        return []
    valid = (dq[jump_indices[:, 1], jump_indices[:, 2]] & 1) == 0
    points = np.unique(jump_indices[valid], axis=0)
    if not len(points):
        return []
    # Link points that are within resultant_gap in time and pixel_gap in both x and y by scaling each
    # axis by its gap and using a Chebyshev distance of 1. This includes diagonally adjacent points.
    # The small tolerance keeps points exactly one gap apart linked despite rounding.
    scaled = points / np.array([resultant_gap, pixel_gap, pixel_gap])
    pairs = cKDTree(scaled).query_pairs(1 + 1e-9, p=np.inf, output_type="ndarray")
    graph = coo_matrix(
        (np.ones(len(pairs), dtype=np.uint8), (pairs[:, 0], pairs[:, 1])),
        shape=(len(points), len(points)),
    ).tocsr()
    _, labels = connected_components(graph, directed=False)
    order = np.argsort(labels)
    groups = np.split(order, np.flatnonzero(np.diff(labels[order])) + 1)
    # Unless given directly, the minimum length is 1 more than the required fraction of the science resultants.
    if min_resultants is None:
        min_resultants = int(num_sci_resultants * min_coverage_fraction) + 1
    # The minimum cluster size assumes the average number of jumps per resultant in a cluster of minimum length.
    min_cluster_size = int(min_resultants * min_jumps_per_resultant)
    # min_pixels counts distinct (y, x) pixels, ignoring time.
    return [
        points[indices]
        for indices in groups
        if len(indices) >= min_cluster_size
        and np.unique(points[indices, 0]).size >= min_resultants
        and len(np.unique(points[indices, 1:], axis=0)) >= min_pixels
    ]


def _within_extent(cluster: np.ndarray, min_extent: float, max_extent: float) -> bool:
    """Check the longer side of a cluster on the detector, in x or in y, against limits in pixels."""
    extent = np.ptp(cluster[:, 1:], axis=0).max() + 1
    return min_extent <= extent <= max_extent


def _cluster_line(points: np.ndarray) -> tuple[float, float, float, float]:
    xy = points[:, [2, 1]].astype(float)
    center = xy.mean(axis=0)
    _, _, vectors = np.linalg.svd(xy - center, full_matrices=False)
    direction = vectors[0]
    projection = (xy - center) @ direction
    start = center + direction * projection.min()
    end = center + direction * projection.max()
    return (start[0], start[1], end[0], end[1])


def _points_near_line(points: np.ndarray, line: tuple[float, ...]) -> np.ndarray:
    x1, y1, x2, y2 = line
    vector = np.array([x2 - x1, y2 - y1])
    length_squared = vector @ vector
    if length_squared == 0 or not len(points):
        return points[:0]
    xy = points[:, [2, 1]].astype(float)
    t = np.clip(((xy - [x1, y1]) @ vector) / length_squared, 0, 1)
    distance = np.linalg.norm(xy - ([x1, y1] + t[:, None] * vector), axis=1)
    return points[distance <= 2]


def find_candidates(
    prepared: PreparedProduct,
    mode: str = "overlap",
    *,
    pixel_gap: float = 1,
    resultant_gap: float = 1,
    min_coverage_fraction: float = 0.5,
    min_jumps_per_resultant: float = 2,
    min_resultants: int | None = None,
    min_pixels: int = 1,
    check_extent: bool = False,
    min_extent: float = 1,
    max_extent: float = np.inf,
) -> list[Candidate]:
    """
    Detect tracks using 2D Hough lines, 3D clusters, or their overlap.

    A jump is one pixel (y, x) flagged in one resultant (time step). Clustering links neighboring
    jumps into groups, then keeps the groups that are large enough and last long enough in time. A
    cluster must pass every limit. The keyword-only settings control the clustering step, so they
    have no effect in "hough" mode. See `ravenmb-detection-guide.ipynb` for what each one does and
    `ravenmb-explore-detections.ipynb` to try them on an image.

    Parameters
    ----------
    prepared : PreparedProduct
        Prepared image, DQ, and jump data.
    mode : str, optional
        "hough", "cluster", or "overlap", by default "overlap".
    pixel_gap : float, optional
        Linking, on the detector: the farthest apart two jumps can be in x and in y, in pixels, and
        still be linked. By default 1, so they must touch, including diagonally.
    resultant_gap : float, optional
        Linking, in time: the farthest apart two jumps can be, in resultants, and still be linked.
        By default 1, so an object with no jumps in a resultant is split in two. Use 2 to bridge
        one empty resultant.
    min_coverage_fraction : float, optional
        Duration, relative to the exposure: a cluster must contain jumps in at least
        int(fraction * N) + 1 distinct resultants, where N is the number of science resultants
        (one less than the exposure's total). By default 0.5. Ignored if `min_resultants` is given.
    min_jumps_per_resultant : float, optional
        Total jumps: a cluster must contain at least this many jumps times the required number of
        resultants, by default 2. A pixel flagged in 3 resultants counts as 3 jumps.
    min_resultants : int, optional
        Duration, as a fixed number: a cluster must contain jumps in at least this many distinct
        resultants. By default None, which uses `min_coverage_fraction` instead.
    min_pixels : int, optional
        Area on the detector: the 2D (y, x) representation of the minimum number of connected
        pixels found by the nearest-neighbor clustering. Jumps are linked to their neighbors in x, y,
        and time, then the cluster is flattened along time and each pixel is counted once, however
        many resultants it is flagged in. With `pixel_gap=1` the pixels are adjacent, including
        diagonally; a larger gap can also connect pixels that do not touch. By default 1, no limit.
    check_extent : bool, optional
        Whether to filter clusters by length on the detector. By default False, and `min_extent` and
        `max_extent` are not used.
    min_extent, max_extent : float, optional
        Shortest and longest length to keep, in pixels, when `check_extent` is True. The length is
        the longer side of the cluster, in x or in y. By default 1 and infinity, which keep
        everything.

    Notes
    -----
    To choose an extent, add the distance moved to the width of the source::

        extent = speed (mas/s) * exposure time (s) / 110 (mas per pixel) + width of the source

    The width grows with brightness, because more of the PSF is detected, and with exposure time.
    Simulated F146 sources moving at 10 mas/s (36 arcsec per hour) had these median extents, in pixels:

    ======================  ==========  ========  ======  ======
    Survey exposure         MA table    Moved     mag 23  mag 13
    ======================  ==========  ========  ======  ======
    GBTDS, 66 s             IM_66_6_V2  6         7       36
    HLWAS deep tier, 294 s  IM_294_16   27        28      82
    ======================  ==========  ========  ======  ======

    These are a guide only: the simulated PSF has no diffraction spikes, so real bright sources can
    be longer. Leave room in `max_extent`.

    Examples
    --------
    Keep the default candidates, with no limit on length:

    >>> candidates = find_candidates(prepared, "cluster")

    Objects that cover at least 10 connected pixels and have jumps in at least 3 resultants:

    >>> candidates = find_candidates(prepared, "cluster", min_pixels=10, min_resultants=3)

    GBTDS (66 s): objects moving at about 10 mas/s, up to mag 13 (36 pixels). There is no minimum,
    because some mag 23 objects are only 2 pixels long:

    >>> candidates = find_candidates(prepared, "cluster", check_extent=True, max_extent=45)

    HLWAS deep tier (294 s): the same objects are 28 to 82 pixels long:

    >>> candidates = find_candidates(
    ...     prepared, "cluster", check_extent=True, min_extent=20, max_extent=100
    ... )
    """
    if mode not in {"hough", "cluster", "overlap"}:
        raise ValueError(f"Unknown detection mode: {mode}")
    lines = _hough_lines(prepared.dq) if mode != "cluster" else []
    clusters = _clusters(
        prepared.jump_indices,
        prepared.dq,
        prepared.nresultants - 1,
        pixel_gap=pixel_gap,
        resultant_gap=resultant_gap,
        min_coverage_fraction=min_coverage_fraction,
        min_jumps_per_resultant=min_jumps_per_resultant,
        min_resultants=min_resultants,
        min_pixels=min_pixels,
    ) if mode != "hough" else []
    if check_extent:
        if max_extent < min_extent:
            raise ValueError(f"max_extent ({max_extent}) must not be smaller than min_extent ({min_extent})")
        clusters = [cluster for cluster in clusters if _within_extent(cluster, min_extent, max_extent)]
    elif min_extent != 1 or max_extent != np.inf:
        warnings.warn("min_extent and max_extent are not used unless check_extent=True", stacklevel=2)
    if mode == "hough":
        points = prepared.jump_indices
        valid = (prepared.dq[points[:, 1], points[:, 2]] & 1) == 0
        return [
            Candidate(index=i, filename=prepared.filename, endpoints=line, jump_indices=_points_near_line(points[valid], line))
            for i, line in enumerate(lines)
        ]
    if mode == "cluster":
        return [Candidate(index=i, filename=prepared.filename, endpoints=_cluster_line(cluster), jump_indices=cluster) for i, cluster in enumerate(clusters)]
    results = []
    for cluster in clusters:
        ymin, xmin = cluster[:, 1:].min(axis=0)
        ymax, xmax = cluster[:, 1:].max(axis=0)
        for line in lines:
            xmid, ymid = (line[0] + line[2]) / 2, (line[1] + line[3]) / 2
            if xmin <= xmid <= xmax and ymin <= ymid <= ymax:
                results.append(Candidate(index=len(results), filename=prepared.filename, endpoints=line, jump_indices=cluster))
    return results


# Methods to help filter candidates

def fit_cdf_to_sigmoid(jump_cdf: np.ndarray) -> tuple[np.ndarray, float, float, float, float]:
    """Fit a sigmoid to the cumulative distribution function of jumps."""
    from scipy.special import expit
    from scipy.optimize import curve_fit

    def sigmoid(x, midpoint, scale):
        return expit((x - midpoint) / scale)

    x = np.arange(len(jump_cdf))
    params, covariance = curve_fit(
        sigmoid, x, jump_cdf,
        p0=[np.median(x), np.ptp(x) / 4],
        bounds=([-np.inf, 1e-12], [np.inf, np.inf]),
    )
    midpoint, scale = params
    fitted_cdf = sigmoid(x, *params)
    residuals = jump_cdf - fitted_cdf
    rmse = np.sqrt(np.mean(residuals**2))
    r_squared = 1 - np.sum(residuals**2) / np.sum((jump_cdf - np.mean(jump_cdf))**2)
    return fitted_cdf, midpoint, scale, rmse, r_squared

def mask_major_minor(mask):
    """Return the major and minor axis lengths for a 2D boolean mask."""
    if np.ndim(mask) != 2:
        raise ValueError("mask must be 2D")

    points = np.argwhere(mask)  # (row, column) of each True pixel
    if len(points) < 2:
        raise ValueError("mask must contain at least two pixels")

    centered = points - points.mean(axis=0)
    moments = centered.T @ centered / len(points)
    eigenvalues = np.linalg.eigvalsh(moments)

    minor, major = np.maximum(eigenvalues, 0)
    return np.sqrt(major), np.sqrt(minor)
