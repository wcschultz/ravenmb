"""Load calibrated Roman products and compute their detector-center coordinates."""

import argparse
from dataclasses import dataclass
from datetime import date
import logging
import os
from pathlib import Path

from astropy.coordinates import BarycentricTrueEcliptic, SkyCoord
from astroquery.mast import MastMissions
import numpy as np
import roman_datamodels as rdm

from ravenmb.discovery import discover_products, previous_utc_day


LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class PreparedProduct:
    filename: str
    data: np.ndarray
    dq: np.ndarray
    jump_indices: np.ndarray
    nresultants: int
    center_icrs: SkyCoord
    center_ecliptic: SkyCoord


def prepare_model(model, *, copy_arrays: bool = False) -> PreparedProduct:
    """Prepare an open L2 model; array views require the model to remain open."""
    filename = model.meta.filename
    data = np.array(model.data, copy=True) if copy_arrays else np.asarray(model.data)
    dq = np.array(model.dq, copy=True) if copy_arrays else np.asarray(model.dq)
    if data.ndim != 2 or not all(data.shape) or dq.shape != data.shape:
        raise ValueError(f"{filename}: expected matching, nonempty 2D data and DQ arrays")
    if not np.issubdtype(dq.dtype, np.integer):
        raise ValueError(f"{filename}: DQ array must contain integer flags")

    try:
        jump_indices = (
            np.array(model.jump_indices, copy=True)
            if copy_arrays
            else np.asarray(model.jump_indices)
        )
    except AttributeError as exc:
        raise ValueError(f"{filename}: product does not contain jump_indices") from exc
    if jump_indices.ndim != 2 or jump_indices.shape[1] != 3:
        raise ValueError(f"{filename}: jump_indices must have shape (N, 3)")
    if not np.issubdtype(jump_indices.dtype, np.integer):
        raise ValueError(f"{filename}: jump_indices must contain integers")

    nresultants = model.meta.exposure.nresultants
    if not isinstance(nresultants, (int, np.integer)) or nresultants <= 0:
        raise ValueError(f"{filename}: invalid exposure nresultants")
    if len(jump_indices):
        limits = np.array((nresultants, *data.shape))
        if np.any(jump_indices < 0) or np.any(jump_indices >= limits):
            raise ValueError(f"{filename}: jump_indices contain out-of-bounds coordinates")

    wcs = model.meta.wcs
    if wcs is None:
        raise ValueError(f"{filename}: calibrated image has no WCS")
    ny, nx = data.shape
    center = wcs.pixel_to_world((nx - 1) / 2, (ny - 1) / 2)
    if not isinstance(center, SkyCoord) or not center.isscalar:
        raise ValueError(f"{filename}: WCS did not return a scalar sky coordinate")
    center_icrs = center.icrs
    if not np.isfinite([center_icrs.ra.deg, center_icrs.dec.deg]).all():
        raise ValueError(f"{filename}: WCS returned a non-finite center coordinate")
    center_ecliptic = center_icrs.transform_to(BarycentricTrueEcliptic())

    return PreparedProduct(
        filename=filename,
        data=data,
        dq=dq,
        jump_indices=jump_indices,
        nresultants=int(nresultants),
        center_icrs=center_icrs,
        center_ecliptic=center_ecliptic,
    )


def prepare_file(path: str | Path) -> PreparedProduct:
    """Read an L2 image and return arrays independent of its closed model."""
    with rdm.open(path) as model:
        return prepare_model(model, copy_arrays=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--date",
        type=date.fromisoformat,
        help="UTC creation date (YYYY-MM-DD); defaults to the previous UTC day",
    )
    parser.add_argument(
        "--download-dir", type=Path, required=True, help="directory for downloaded MAST files"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    token = os.environ.get("MAST_API_TOKEN")
    if not token:
        raise RuntimeError("Set MAST_API_TOKEN to a valid MAST API token")
    mission = MastMissions(mission="roman")
    mission.login(token=token)
    for product in discover_products(mission, args.date or previous_utc_day()):
        prepared = prepare_discovered_product(mission, product, args.download_dir)
        LOG.info(
            "%s: center ICRS (%.8f, %.8f) deg; ecliptic (%.8f, %.8f) deg; %d jumps",
            product.filename,
            prepared.center_icrs.ra.deg,
            prepared.center_icrs.dec.deg,
            prepared.center_ecliptic.lon.deg,
            prepared.center_ecliptic.lat.deg,
            len(prepared.jump_indices),
        )


if __name__ == "__main__":
    main()
