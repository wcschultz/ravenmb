# RavenMB

RavenMB (Roman Astrometry and Velocity Estimation Nexus for Moving Bodies) is
a Python package for discovering Roman WFI observations, preparing calibrated
images, finding moving-source candidates, and fitting candidates in the paired
uncalibrated ramps.

The import package is `ravenmb`. Its source is in `src/ravenmb/`; install the
project from the repository root so Python uses the installed package rather
than importing from the checkout by accident.

## Installation

Python 3.13 or newer is required. From the repository root, install the
project and its dependencies:

```shell
python -m pip install .
```

For development, use an editable install so changes under `src/ravenmb/` are
available without reinstalling:

```shell
python -m pip install -e .
```

The package and its dependencies are declared in `pyproject.toml`. To verify
the editable install, run:

```shell
python -c "import ravenmb; print(ravenmb.__file__)"
```

The printed path should point to `src/ravenmb/__init__.py`.

## Discover products

The discovery command queries MAST for Roman WFI Level 2 products on a UTC
date. Set `MAST_API_TOKEN` before running it; if `--date` is omitted, it uses
the previous UTC day.

```shell
python -m ravenmb.discovery --date 2026-12-01
```

The command prints the matching `_cal.asdf` filenames. In Python,
`discover_products(mission, day)` accepts a `datetime.date`; passing a visit ID
string instead searches for that visit. `previous_utc_day()` returns the
default date.

## Pipeline modules

- `ravenmb.discovery` queries MAST and returns `DiscoveredProduct` records.
- `ravenmb.prepare` provides `prepare_model(model)` for an open calibrated
  image and `prepare_file(path)` for an on-disk image. The result includes the
  science and DQ arrays, jump indices, and detector-center ICRS and ecliptic
  coordinates.
- `ravenmb.detection` provides `find_candidates(prepared, mode)`. The modes
  are `hough`, `cluster`, and `overlap` (the default).
- `ravenmb.fitting` provides `fit_candidates(image_model, prepared,
  candidates, ramp_model)`, returning `TrackFit` records for accepted fits.
  Diagnostic plots are written to `candidate_fit_plots/`.
- `ravenmb.output.save_tracks_to_json(fits, image_model)` can write derived
  fit properties and exposure metadata to `candidate_fit_files/`.

The fitting step uses Roman calibration reference files. Configure
`CRDS_PATH` for the local reference cache and `CRDS_SERVER_URL` for the Roman
CRDS server as needed by your environment.

## Tests

Tests live in the repository-level `tests/` directory, separate from the
installable package. The test modules and `ravenmb.run` still import the
former `roman_pipeline` package name, so they need to be updated before the
test suite or end-to-end runner can be used with the `ravenmb` package.

