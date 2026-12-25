"""Find candidate tracks in Roman image and resultant-level DQ data."""

from dataclasses import dataclass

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
    pixel_gap, resultant_gap, min_coverage_fraction, min_jumps_per_resultant : float
        Clustering thresholds; see `find_candidates`.

    Returns
    -------
    list[np.ndarray]
        List of arrays, each containing the jump indices belonging to a cluster.
    """
    if pixel_gap <= 0 or resultant_gap <= 0:
        raise ValueError("pixel_gap and resultant_gap must be positive")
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
    # The minimum length is 1 more than the required fraction of the science resultants.
    min_resultant_length = int(num_sci_resultants * min_coverage_fraction) + 1
    # The minimum cluster size assumes the average number of jumps per resultant in a cluster of minimum length.
    min_cluster_size = int(min_resultant_length * min_jumps_per_resultant)
    return [
        points[indices]
        for indices in groups
        if len(indices) >= min_cluster_size and np.unique(points[indices, 0]).size >= min_resultant_length
    ]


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
) -> list[Candidate]:
    """
    Detect tracks using 2D Hough lines, 3D clusters, or their overlap.

    The keyword-only thresholds control the clustering step, so they have no effect in "hough" mode.

    Parameters
    ----------
    prepared : PreparedProduct
        Prepared image, DQ, and jump data.
    mode : str, optional
        "hough", "cluster", or "overlap", by default "overlap".
    pixel_gap : float, optional
        Maximum separation in x and in y, in pixels, for linking two jumps, by default 1.
    resultant_gap : float, optional
        Maximum separation in resultants for linking two jumps, by default 1.
    min_coverage_fraction : float, optional
        A cluster must contain jumps in at least int(fraction * N) + 1 distinct resultants, where N
        is the number of science resultants, by default 0.5.
    min_jumps_per_resultant : float, optional
        Minimum cluster size, as an average number of jumps per required resultant, by default 2.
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
    ) if mode != "hough" else []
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
