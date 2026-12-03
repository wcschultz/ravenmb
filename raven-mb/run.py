"""Discover and process each Roman exposure through moving-source fitting."""

import argparse
from dataclasses import dataclass
from datetime import date
import logging
import os
from pathlib import Path

from astroquery.mast import MastMissions
import roman_datamodels as rdm

from roman_pipeline.detection import find_candidates
from roman_pipeline.discovery import DiscoveredProduct, discover_products, previous_utc_day
from roman_pipeline.fitting import TrackFit, fit_candidates
from roman_pipeline.prepare import download_product, prepare_model


LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExposureResult:
    product: DiscoveredProduct
    center_ra_deg: float
    center_dec_deg: float
    center_ecliptic_lon_deg: float
    center_ecliptic_lat_deg: float
    fits: list[TrackFit]


def use_latest_crds_context() -> str:
    """Resolve and select the latest Roman CRDS context for this process."""
    os.environ.setdefault("CRDS_SERVER_URL", "https://roman-crds.stsci.edu")
    from crds.client import api

    context = api.get_default_context("roman", state="latest")
    if not context:
        raise RuntimeError("Could not resolve the latest Roman CRDS context")
    os.environ["CRDS_CONTEXT"] = context
    LOG.info("Using CRDS context %s", context)
    return context


def process_product(
    mission, product: DiscoveredProduct, download_dir: str | Path, mode: str = "overlap"
) -> ExposureResult:
    """Prepare, detect, and fit an exposure while its L2 model remains open."""
    cal_path = download_product(mission, product.dataset, product.filename, download_dir)
    with rdm.open(cal_path, memmap=True) as image_model:
        prepared = prepare_model(image_model, cal_path)
        candidates = find_candidates(prepared, mode)
        if candidates:
            if not product.filename.endswith("_cal.asdf"):
                raise ValueError(f"Not a Roman calibrated image filename: {product.filename}")
            ramp_filename = product.filename.removesuffix("_cal.asdf") + "_uncal.asdf"
            ramp_path = download_product(mission, product.dataset, ramp_filename, download_dir)
            fits = fit_candidates(image_model, prepared, candidates, ramp_path)
        else:
            LOG.info("%s: no candidate sources", product.filename)
            fits = []
        return ExposureResult(
            product=product,
            center_ra_deg=float(prepared.center_icrs.ra.deg),
            center_dec_deg=float(prepared.center_icrs.dec.deg),
            center_ecliptic_lon_deg=float(prepared.center_ecliptic.lon.deg),
            center_ecliptic_lat_deg=float(prepared.center_ecliptic.lat.deg),
            fits=fits,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", type=date.fromisoformat, help="UTC creation date (YYYY-MM-DD)")
    parser.add_argument("--download-dir", type=Path, required=True)
    parser.add_argument(
        "--detection", choices=("hough", "cluster", "overlap"), default="overlap"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    token = os.environ.get("MAST_API_TOKEN")
    if not token:
        raise RuntimeError("Set MAST_API_TOKEN to a valid MAST API token")
    use_latest_crds_context()
    mission = MastMissions(mission="roman")
    mission.login(token=token)
    for product in discover_products(mission, args.date or previous_utc_day()):
        result = process_product(mission, product, args.download_dir, args.detection)
        for fit in result.fits:
            LOG.info(
                "%s: bounds=%s parameters=%s flux=%.6g +/- %.6g e-/s",
                product.filename, fit.bounds, fit.parameters,
                fit.flux_electrons_per_second, fit.flux_error_electrons_per_second,
            )


if __name__ == "__main__":
    main()
