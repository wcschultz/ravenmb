# RavenMB

**R**oman **A**strometry and **V**elocity **E**stimation **N**exus for
**M**oving **B**odies

RavenMB is a Python pipeline for finding moving sources in Roman Space
Telescope Wide Field Instrument (WFI) observations. It uses calibrated Level 2
(`_cal.asdf`) images to find candidate tracks, then fits those tracks against
the corresponding Level 1 (`_uncal.asdf`) ramps. The pipeline measures source
flux and motion and can save derived properties and diagnostic plots.

The installable package is in [`src/ravenmb/`](src/ravenmb/). The
[`ravenmb-demo.ipynb`](ravenmb-demo.ipynb) notebook demonstrates the
recommended workflow, including processing one exposure and iterating over
products discovered through MAST.

## Installation on the Roman Research Nexus (RRN)

1. Log onto the RRN and open a terminal.
2. Go to your home directory and create and activate a Python 3.13 kernel:
   ```shell
   cd ~
   kernel-create ravenmb 3.13 "RavenMB"
   source kernel-activate ravenmb
   ```
3. If you have not already added an SSH key to GitHub, create one and copy
   its public key:
   ```shell
   ssh-keygen -t ed25519 -C "your_email@example.com"
   cat ~/.ssh/id_ed25519.pub
   ```
   Add the displayed key to your GitHub account under **Settings → SSH and
   GPG keys → New SSH key**.
4. Clone RavenMB and install it in the active kernel environment:
   ```shell
   git clone git@github.com:wcschultz/ravenmb.git
   cd ravenmb
   pip install .
   ```
   For development, use `pip install -e .` instead so changes in the checkout
   are available without reinstalling.
5. In JupyterLab, open
   [`ravenmb-demo.ipynb`](ravenmb-demo.ipynb) and make sure the **RavenMB** kernel is selected.


## Run the demo

The notebook imports the pipeline functions and connects to MAST:

```python
from astroquery.mast import MastMissions
import roman_datamodels as rdm

from ravenmb.discovery import discover_products, previous_utc_day
from ravenmb.prepare import prepare_model
from ravenmb.detection import find_candidates
from ravenmb.fitting import fit_candidates
from ravenmb.output import save_tracks_to_json

missions = MastMissions(mission="roman")
```

### Process one exposure

Set `filename` to a Roman WFI calibrated image available through MAST. The
notebook includes an example filename. First prepare the Level 2 image and
search for candidate tracks:

```python
filename = "r0108301001001001001_0014_wfi12_f146_cal.asdf"

with missions.get_product(filename) as image_file:
    image_model = rdm.open(image_file)
    prepared = prepare_model(image_model)
    candidates = find_candidates(prepared, "overlap")
```

If candidates are found, construct the matching Level 1 filename by replacing
`_cal.asdf` with `_uncal.asdf`, then fit and save the accepted fits:

```python
if candidates:
    ramp_filename = filename.removesuffix("_cal.asdf") + "_uncal.asdf"
    with missions.get_product(ramp_filename) as ramp_file:
        ramp_model = rdm.open(ramp_file)
        fits = fit_candidates(image_model, prepared, candidates, ramp_model)
    if fits:
        save_tracks_to_json(fits, image_model)
```

Keep the Level 2 image model open while fitting and saving. The `prepared`
image arrays may refer to that model's data.

### Process a visit or date

Use `discover_products` to search by visit ID or by UTC exposure-start date.
`previous_utc_day()` supplies the previous UTC date:

```python
products = discover_products(missions, "0108301001001001001")
# Or:
# products = discover_products(missions, previous_utc_day())
```

The notebook recommends checking the number of returned products before
starting a batch: processing can take about two minutes per exposure. For
each product, use the same prepare → detect → fit → save sequence as above.
The notebook also shows how to report exposures with no candidates or no
accepted fits. Detection modes are `"hough"`, `"cluster"`, and `"overlap"`;
`"overlap"` is the default and is used in the demo.

The discovery module also has a command-line entry point for listing products
on a date:

```shell
python -m ravenmb.discovery --date 2026-12-01
```

## Pipeline modules and outputs

- [`discovery.py`](src/ravenmb/discovery.py) queries MAST for calibrated WFI
  products by UTC exposure-start date or visit ID. It returns
  `DiscoveredProduct` records; discovery does not download the data.
- [`prepare.py`](src/ravenmb/prepare.py) provides `prepare_model(model)` for
  an open Level 2 image and `prepare_file(path)` for an on-disk image. The
  result includes science and DQ arrays, jump indices, and detector-center
  ICRS and barycentric true ecliptic coordinates.
- [`detection.py`](src/ravenmb/detection.py) provides
  `find_candidates(prepared, mode="overlap")` to identify track candidates
  from DQ flags and jump indices. Optional keyword arguments tune the search:
  how many connected pixels an object covers (`min_pixels`), how many
  resultants it has jumps in (`min_resultants` or `min_coverage_fraction`), how
  many jumps it needs (`min_jumps_per_resultant`), how jumps are linked
  (`pixel_gap`, `resultant_gap`), and its length on the detector
  (`min_extent`, `max_extent`, used only with `check_extent=True`).
  [`ravenmb-detection-guide.ipynb`](ravenmb-detection-guide.ipynb) explains
  each setting, and
  [`ravenmb-explore-detections.ipynb`](ravenmb-explore-detections.ipynb) shows
  how the number of candidates changes with them for a chosen image.
- [`fitting.py`](src/ravenmb/fitting.py) provides
  `fit_candidates(image_model, prepared, candidates, ramp_model)`. It
  calibrates the paired Level 1 ramp, fits each candidate, and returns
  `TrackFit` records for fits that pass its quality checks. A diagnostic
  image is saved for each accepted fit.
- [`output.py`](src/ravenmb/output.py) provides
  `save_tracks_to_json(fits, image_model)`. It creates a JSON array of
  `TrackOutput` records containing fit statistics, flux and uncertainty
  (DN/s), flux density (µJy), AB magnitude, pixel velocity (pixels/s),
  angular/ecliptic velocity (mas/s), start/end pixel, RA/Dec and ecliptic
  positions, ISO and MJD times, and exposure metadata. The file is named
  `candidate_fit_files/<filename-without-_cal.asdf>_msc.json`. Fitting saves
  diagnostic plots separately to `candidate_fit_plots/`. Both directories
  are created in the current working directory as needed. JSON is only
  written when the notebook calls `save_tracks_to_json` with non-empty fits.

Dependencies and the Python requirement are declared in
[`pyproject.toml`](pyproject.toml).
