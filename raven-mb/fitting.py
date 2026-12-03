"""Fit candidate tracks to a calibrated Roman resultant ramp."""

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from astropy.io import fits
import numpy as np
import roman_datamodels as rdm
from roman_datamodels.dqflags import group, pixel

from roman_pipeline.detection import Candidate
from roman_pipeline.prepare import PreparedProduct


@dataclass(frozen=True)
class TrackFit:
    bounds: tuple[int, int, int, int]
    parameters: tuple[float, float, float, float]
    flux_electrons_per_second: float
    flux_error_electrons_per_second: float
    chi2_best: float
    chi2_static: float


def _initial_guess(candidate: Candidate, read_pattern, bounds) -> list[float]:
    points = candidate.jump_indices
    resultants = np.unique(points[:, 0])
    if len(resultants) < 2:
        raise ValueError("A track needs jump indices in at least two resultants for a fit")
    times = np.array([np.mean(read_pattern[int(i)]) for i in resultants])
    x = np.array([np.median(points[points[:, 0] == i, 2]) for i in resultants])
    y = np.array([np.median(points[points[:, 0] == i, 1]) for i in resultants])
    if np.ptp(times) == 0:
        raise ValueError("Track resultants have identical read times")
    vx, x0 = np.polyfit(times, x, 1)
    vy, y0 = np.polyfit(times, y, 1)
    speed = np.hypot(vx, vy)
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("Cannot estimate a nonzero candidate velocity")
    y1, _, x1, _ = bounds
    return [float(np.arctan2(vx, vy)), float(speed), float(x0 - x1), float(y0 - y1)]


def _bounds(candidate: Candidate, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = candidate.endpoints
    ny, nx = shape
    return (
        max(0, int(np.floor(min(y1, y2))) - 20),
        min(ny, int(np.ceil(max(y1, y2))) + 21),
        max(0, int(np.floor(min(x1, x2))) - 20),
        min(nx, int(np.ceil(max(x1, x2))) + 21),
    )


def _reference(step, model, name: str, stack: ExitStack):
    filename = step.get_reference_file(model, name)
    if not filename or filename == "N/A":
        raise RuntimeError(f"No {name} CRDS reference file for this exposure")
    return stack.enter_context(rdm.open(filename))


def fit_candidates(
    image_model,
    prepared: PreparedProduct,
    candidates: list[Candidate],
    ramp_path: str | Path,
) -> list[TrackFit]:
    """Calibrate the paired L1 ramp and fit candidates while L2 remains open."""
    from moving_source.movingsource import MovingTrack
    from romancal.pipeline import ExposurePipeline

    pipeline = ExposurePipeline()
    with ExitStack() as stack:
        ramp = stack.enter_context(rdm.open(ramp_path))
        for name in ("dq_init", "saturation", "refpix", "dark_decay", "wfi18_transient", "linearity"):
            result = getattr(pipeline, name).run(ramp)
            if result is not ramp:
                ramp.close()
                ramp = result
                stack.callback(ramp.close)
            status = ramp.meta.cal_step.get(name)
            allowed = {"COMPLETE"}
            if name == "wfi18_transient" and ramp.meta.instrument.detector != "WFI18":
                allowed.add("N/A")
            if status not in allowed:
                raise RuntimeError(f"Roman calibration step {name} did not complete: {status}")

        shape = prepared.data.shape
        if ramp.data.shape != (prepared.nresultants, shape[0] + 8, shape[1] + 8):
            raise ValueError("Calibrated ramp and L2 science image have incompatible shapes")
        frame_time = float(ramp.meta.exposure.frame_time)
        if not np.isfinite(frame_time) or frame_time <= 0:
            raise ValueError("Invalid detector frame time")
        read_pattern = [
            [int(read) - 1 for read in resultant]
            for resultant in ramp.meta.exposure.read_pattern
        ]
        if (
            len(read_pattern) != prepared.nresultants
            or any(not reads or min(reads) < 0 for reads in read_pattern)
        ):
            raise ValueError("Invalid read pattern for the calibrated ramp")

        gain = _reference(pipeline.rampfit, ramp, "gain", stack).data
        readnoise = _reference(pipeline.rampfit, ramp, "readnoise", stack).data
        flat = _reference(pipeline.flatfield, image_model, "flat", stack).data
        if gain.shape != ramp.data.shape[1:] or readnoise.shape != gain.shape:
            raise ValueError("GAIN or READNOISE reference shape does not match the ramp")
        if flat.shape != shape:
            raise ValueError("FLAT reference shape does not match the L2 science image")

        epsf_path = Path(__file__).resolve().parent.parent / "moving_source" / "roman_epsf_centered.fits"
        epsf = fits.getdata(epsf_path)
        fits_out = []
        for candidate in candidates:
            bounds = _bounds(candidate, shape)
            y1, y2, x1, x2 = bounds
            ramp_slice = (slice(y1 + 4, y2 + 4), slice(x1 + 4, x2 + 4))
            gain_cut = np.asarray(gain[ramp_slice], dtype=float)
            readnoise_cut = np.asarray(readnoise[ramp_slice], dtype=float)
            flat_cut = np.asarray(flat[y1:y2, x1:x2], dtype=float)
            if any(
                not np.isfinite(values).all() or np.any(values <= 0)
                for values in (gain_cut, readnoise_cut, flat_cut)
            ):
                raise ValueError(f"Invalid gain, read noise or flat in candidate region {bounds}")
            cube = np.array(ramp.data[:, ramp_slice[0], ramp_slice[1]], dtype=float, copy=True)
            cube *= gain_cut
            if not np.isfinite(cube).all():
                raise ValueError(f"Non-finite ramp values in candidate region {bounds}")
            groupdq = ramp.groupdq[:, ramp_slice[0], ramp_slice[1]]
            pixeldq = ramp.pixeldq[ramp_slice]
            valid = (groupdq & (group.DO_NOT_USE | group.SATURATED)) == 0
            diffs2use = valid[1:] & valid[:-1] & ((pixeldq & pixel.DO_NOT_USE) == 0)
            if not np.any(diffs2use):
                raise ValueError(f"No usable resultant differences in candidate region {bounds}")
            track = MovingTrack(read_pattern, epsf, 4, flat_cut.shape, frametime=frame_time)
            track.fit_track(
                _initial_guess(candidate, read_pattern, bounds),
                cube,
                diffs2use,
                readnoise_cut * gain_cut,
                flat=flat_cut,
            )
            values = [*track.params, track.flux, track.flux_err]
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite fit result in candidate region {bounds}")
            usable_pixels = np.any(diffs2use, axis=0)
            chi2_best = np.asarray(track.chisq_best)[usable_pixels]
            chi2_static = np.asarray(track.chisq_static)[usable_pixels]
            if not np.isfinite(chi2_best).all() or not np.isfinite(chi2_static).all():
                raise ValueError(f"Non-finite fit quality in candidate region {bounds}")
            params = list(track.params)
            params[2] += x1
            params[3] += y1
            fits_out.append(
                TrackFit(
                    bounds,
                    tuple(float(value) for value in params),
                    float(track.flux),
                    float(track.flux_err),
                    float(np.sum(chi2_best)),
                    float(np.sum(chi2_static)),
                )
            )
        return fits_out
