# RavenMB

**R**oman **A**strometry and **V**elocity **E**stimation **N**exus for **M**oving **B**odies

RavenMB is a Python pipeline that finds solar system objects (and other
moving sources) in Roman Space Telescope WFI exposures and extracts their
astrometry, photometry, and on-sky velocities. It works directly on data
served by MAST: calibrated Level 2 images are used to locate candidate
tracks, and the paired Level 1 ramps are then refit with a moving-source
model to measure each candidate.

## How the pipeline works

The package lives in [`ravenmb/`](ravenmb) and is organised as four stages,
each in its own module. A full end-to-end example is in
[`ravenmb-demo.ipynb`](ravenmb-demo.ipynb).

```
discovery  ->  prepare  ->  detection  ->  fitting
 (MAST)        (L2 cal)     (DQ + jumps)   (L1 ramp + ePSF)
```

### 1. Discovery — `ravenmb.discovery`

Queries MAST (`astroquery.mast.MastMissions`, mission `roman`) for WFI
imaging (`WFI_IMAGE`) Level 2 products and returns a list of
`DiscoveredProduct` records with the `_cal.asdf` filename, dataset name,
exposure start time, file creation time, detector, and optical element.

`discover_products(mission, input)` accepts either

- a `datetime.date` (UTC) — returns all products whose exposure started on
  that day (`previous_utc_day()` gives the default "yesterday" value), or
- a visit-ID string — returns all products whose `fileSetName` matches
  `r<visit_id>*`.

Results are paged through MAST 1000 rows at a time. Nothing is downloaded at
this stage.

### 2. Prepare — `ravenmb.prepare`

`prepare_model(model)` takes an open Level 2 `roman_datamodels` image and
returns a `PreparedProduct` containing:

- the science `data` and `dq` arrays,
- the `jump_indices` array of shape `(N, 3)` holding `(resultant, y, x)` for
  every jump flagged during ramp fitting,
- the number of resultants, and
- the detector-centre coordinate in ICRS and barycentric true ecliptic
  frames (computed from the product WCS).

Products missing `jump_indices`, a usable WCS, or consistent array shapes
raise a `ValueError` so that bad inputs fail loudly. `prepare_file(path)`
does the same for an on-disk file and copies the arrays so the model can be
closed.

### 3. Detection — `ravenmb.detection`

`find_candidates(prepared, mode)` searches for linear tracks and returns a
list of `Candidate` objects (track endpoints plus the jump indices that
belong to it). Three modes are available:

| mode      | method |
|-----------|--------|
| `hough`   | Skeletonise the L2 `JUMP_DET` mask (excluding `DO_NOT_USE`), keep long/eccentric segments, and run a probabilistic Hough transform to find straight lines. |
| `cluster` | Build a 3D (resultant, y, x) connected-components graph from `jump_indices` and keep clusters with ≥50 points spanning ≥4 resultants; fit a line via SVD. |
| `overlap` | *(default)* Run both and keep Hough lines whose midpoint falls inside the bounding box of a 3D cluster. |

The `overlap` mode is the most conservative and is what the demo notebook
uses.

### 4. Fitting — `ravenmb.fitting`

`fit_candidates(image_model, prepared, candidates, ramp_model)` measures each
candidate on the paired Level 1 `_uncal.asdf` ramp:

1. Runs the `romancal` `ExposurePipeline` steps that precede ramp fitting
   (`dq_init`, `saturation`, `refpix`, `dark_decay`, `wfi18_transient`) on the
   ramp.
2. Pulls the `gain`, `readnoise`, `flat`, and `epsf` reference files from
   CRDS and selects the in-focus, solar-type (G2V) ePSF nearest each
   candidate.
3. Cuts a padded window (±20 px) around each candidate and linearises just
   that cutout (`ravenmb._cutout_linearity`).
4. Builds a `MovingTrack` model from the
   [`moving_source`](https://github.com/wcschultz/moving_source) package,
   seeds it with a velocity estimated from the per-resultant jump positions,
   and fits the track. A crude 5σ jump mask is derived from the residual
   static scene and the track is refit.
5. Rejects fits with non-finite or negative flux, or whose
   χ² is not substantially better than a static-scene model
   (χ²_best / χ²_static must be < 0.8).
6. Saves a diagnostic figure for each surviving candidate to
   `candidate_fit_plots/` and returns `TrackFit` records with flux
   (DN/s, µJy, AB mag), speed, pixel/sky/ecliptic start–end positions, times,
   and exposure metadata.

### Running it

The demo notebook shows the intended usage loop:

```python
from astroquery.mast import MastMissions
import roman_datamodels as rdm

from ravenmb.discovery import discover_products, previous_utc_day
from ravenmb.prepare import prepare_model
from ravenmb.detection import find_candidates
from ravenmb.fitting import fit_candidates

missions = MastMissions(mission="roman")
for product in discover_products(missions, previous_utc_day()):
    with missions.get_product(product.filename) as af:
        dm = rdm.open(af)
        prepared = prepare_model(dm)
        candidates = find_candidates(prepared, "overlap")
        if not candidates:
            continue
        ramp_filename = product.filename.removesuffix("_cal.asdf") + "_uncal.asdf"
        with missions.get_product(ramp_filename) as rf:
            fits = fit_candidates(dm, prepared, candidates, rdm.open(rf))
```

Discovery can also be run from the command line to list a day's products:

```shell
export MAST_API_TOKEN=...        # required for the CLI entry points
python -m ravenmb.discovery --date 2026-12-01
```

Environment notes:

- `CRDS_PATH` should point at a writable reference-file cache;
  `CRDS_SERVER_URL` defaults to `https://roman-crds.stsci.edu`.
- Fits run on the latest Roman CRDS context unless `CRDS_CONTEXT` is set.
- Parquet/catalog output is not yet implemented; results are returned as
  `TrackFit` objects and diagnostic plots.

## Installation on the Roman Research Nexus (RRN)

1. Log onto the RRN ([https://roman.science.stsci.edu/hub/](https://roman.science.stsci.edu/hub/)).
2. Select a personal, small server using the default image.
3. Open a terminal: Press the blue + button in the upper left and scroll down and press the Terminal icon. 
4. Navigate to your home directory:
   ```shell
   cd ~
   ```
5. Create a Python 3.13 kernel for RavenMB and activate it:
   ```shell
   kernel-create ravenmb 3.13 "RavenMB"
   source kernel-activate ravenmb
   ```
   *NOTE* Kernel creation can take upwards of 10-15 minutes on a small server. Please be patient...
6. If you have not already created an SSH key on the nexus, make one now (press Enter to accept the defaults):
   ```shell
   ssh-keygen -t ed25519 -C "your_email@example.com"
   ```
7. Print the new ssh key in the terminal:
   ```shell
   cat ~/.ssh/id_ed25519.pub
   ```
9. Add the public key printed above to your GitHub account
   (**Settings → SSH and GPG keys → New SSH key**).
10. Clone the repository and install it:
   ```shell
   git clone git@github.com:wcschultz/roman-solarsys.git
   cd roman-solarsys
   pip install .
   ```
   Use `pip install -e .` instead if you want to make edits or debug the
   pipeline in place.
   *NOTE* The pip installation might also take upwards of 10-15 minutes.

After installation, open the [`ravenmb-demo.ipynb`](ravenmb-demo.ipynb) notebook and 
select the **RavenMB** kernel in the notebook to get started.

### Dependencies

Installed automatically by `pip install .` (see
[`pyproject.toml`](pyproject.toml)): `romancal`, a Roman-enabled fork of
`astroquery`, the `moving_source` fitting package, `opencv-python`,
`scikit-image`, `matplotlib`, and supporting libraries. Python ≥ 3.13 is
required.
