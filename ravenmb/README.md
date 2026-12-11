# Roman moving-source pipeline

## Step 1: Product discovery

This first component searches MAST for Roman WFI Level 2 imaging datasets
created on the previous UTC calendar day, then constructs their `_cal.asdf`
filenames from the dataset identifiers. It excludes dark, prism, and grism
observations. The query uses MAST's `filedate` field, not the observation
start time, and pages through all results.

Install the existing repository requirements in your Python environment and
provide a MAST API token through `MAST_API_TOKEN`. From the repository root:

```shell
python -m roman_pipeline.discovery
```

For a specific UTC creation date, use:

```shell
python -m roman_pipeline.discovery --date 2026-12-01
```

The command prints one filename per line; it does not download the files.

## Steps 2–4: Prepare, detect, and fit

Discover and download the day's products, then prepare, detect and fit each
exposure while its Level 2 data model remains open:

```shell
python -m roman_pipeline.run --download-dir ./mast_data --detection overlap
```

Use `--date YYYY-MM-DD` to select a different UTC creation date. Detection
choices are `overlap` (default), `hough` and `cluster`. The exact discovered
filename must occur in the MAST product list. Files are cached in the download
directory. Products without `jump_indices`, a usable WCS, or valid array
dimensions and indices fail explicitly; some Roman data model schemas do not
include `jump_indices`.

The coordinate is evaluated at the center of the calibrated science image
using its WCS. Ecliptic coordinates use Astropy's barycentric true ecliptic
frame with its default J2000 equinox. This assumes the science image spans the
detector; subarray center handling has not been implemented.

When candidates are found, the pipeline retrieves the paired Level 1
`_uncal.asdf` product, runs the romancal steps preceding ramp fitting, and
uses the latest Roman CRDS context and associated gain, read-noise, and flat
reference files. Configure `CRDS_PATH` for the reference cache; the CRDS
server defaults to `https://roman-crds.stsci.edu`. The supplied example Roman
ePSF is used for every detector and filter. The moving-source extension must
be built using the instructions in `moving_source/README.md`, with
`moving_source` on `PYTHONPATH`.

The fitter uses jump positions to initialize motion, and reports flux in
electrons per second. It does not expose optimizer convergence status. Fits
have not yet been validated against actual Roman data. Results are logged;
Parquet output is not yet implemented. An authenticated MAST run is still
needed to validate discovery and downloads against live Roman products.

For an already downloaded product, `roman_pipeline.prepare.prepare_file(path)`
returns a `PreparedProduct` with copied arrays and ICRS and ecliptic centers.
