"""Fit candidate tracks to a calibrated Roman resultant ramp."""

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import roman_datamodels as rdm
from roman_datamodels.dqflags import group, pixel

from ravenmb.detection import Candidate
from ravenmb.prepare import PreparedProduct

# Reject a candidate when a fully masked pixel is this close to its track.
_TRACK_MASK_RADIUS = 2.0
# Read-noise inflation factor used to statistically neutralize masked pixels.
_MASK_NOISE_FACTOR = 1e6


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

def _mask_dead_pixels(cube, diffs2use, noise, candidate: Candidate, bounds):
    """Neutralize pixels that have no usable resultant differences.

    Such pixels make the per-pixel ramp fit singular (division by zero in
    fitramp_movingsource).  If one lies on the candidate track the candidate
    is rejected; otherwise the pixel is soft-masked by marking its
    differences usable, zeroing its ramp, and inflating its read noise so it
    carries negligible statistical weight.

    Returns (diffs2use, noise, usable_pixels), where usable_pixels flags the
    pixels that genuinely constrain the fit.
    """
    usable_pixels = np.any(diffs2use, axis=0)
    if not usable_pixels.any():
        print(f"No usable resultant differences in candidate region {bounds}")
        return None, None, None
    dead = ~usable_pixels
    if dead.any():
        y1, _, x1, _ = bounds
        dead_yx = np.argwhere(dead) + [y1, x1]
        track_yx = candidate.jump_indices[:, 1:]
        if len(track_yx):
            distance = np.linalg.norm(
                dead_yx[:, None] - track_yx[None], axis=-1
            ).min(axis=1)
            n_on_track = int(np.count_nonzero(distance <= _TRACK_MASK_RADIUS))
            if n_on_track:
                print(
                    f"{n_on_track} pixels with no usable differences lie on"
                    f" the candidate track in region {bounds}"
                )
        diffs2use = diffs2use | dead[None]
        cube[:, dead] = 0.0
        noise = noise.copy()
        noise[dead] = _MASK_NOISE_FACTOR * noise[usable_pixels].max()
    return diffs2use, noise, usable_pixels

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
    ramp_model):
    """Calibrate the paired L1 ramp and fit candidates while L2 remains open."""
    start_time = time.perf_counter()
    from moving_source.movingsource import MovingTrack
    from romancal.pipeline import ExposurePipeline

    import_time = time.perf_counter()
    print(f"imports took: {import_time - start_time}")
    
    pipeline = ExposurePipeline()
    with ExitStack() as stack:
        ramp = stack.enter_context(ramp_model)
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
        if ramp.data.shape != (prepared.nresultants-1, shape[0] + 8, shape[1] + 8):
            print(ramp.data.shape, (prepared.nresultants-1, shape[0] + 8, shape[1] + 8))
            raise ValueError("Calibrated ramp and L2 science image have incompatible shapes")
        frame_time = float(ramp.meta.exposure.frame_time)
        if not np.isfinite(frame_time) or frame_time <= 0:
            raise ValueError("Invalid detector frame time")
        read_pattern = [
            [int(read) - 1 for read in resultant]
            for resultant in ramp.meta.exposure.read_pattern
        ]
        if (
            len(read_pattern) != prepared.nresultants-1
            or any(not reads or min(reads) < 0 for reads in read_pattern)
        ):
            raise ValueError("Invalid read pattern for the calibrated ramp")

        pipe_time = time.perf_counter()
        print(f"pipeline took: {pipe_time - import_time}")

        gain = _reference(pipeline.rampfit, ramp, "gain", stack).data
        readnoise = _reference(pipeline.rampfit, ramp, "readnoise", stack).data
        flat = _reference(pipeline.flatfield, image_model, "flat", stack).data
        if gain.shape != ramp.data.shape[1:] or readnoise.shape != gain.shape:
            raise ValueError("GAIN or READNOISE reference shape does not match the ramp")
        if flat.shape != shape:
            raise ValueError("FLAT reference shape does not match the L2 science image")
        epsf_model = _reference(pipeline.source_catalog, image_model, "epsf", stack)
        epsf_oversample = int(epsf_model.meta.oversample)
        epsf_defocus = np.asarray(epsf_model.meta.defocus, dtype=float)
        epsf_spectral_type = np.asarray(epsf_model.meta.spectral_type)
        epsf_x = np.asarray(epsf_model.meta.pixel_x, dtype=float)
        epsf_y = np.asarray(epsf_model.meta.pixel_y, dtype=float)
        epsf_stamps = np.asarray(epsf_model.psf, dtype=float)
        if (
            epsf_stamps.ndim != 5
            or len(epsf_x) != len(epsf_y)
            or epsf_stamps.shape[:3] != (len(epsf_defocus), len(epsf_spectral_type), len(epsf_x))
        ):
            raise ValueError("Unexpected EPSF reference file layout")
        if epsf_oversample < 1 or not np.isfinite(epsf_stamps).all():
            raise ValueError("Invalid EPSF reference file")
        # In-focus ePSF for a solar spectrum (reflected sunlight).
        i_defocus = int(np.argmin(np.abs(epsf_defocus)))
        i_spectral_type = int(np.argmax(epsf_spectral_type == 'G2V'))
        
        ref_time = time.perf_counter()
        print(f"reference file import took: {ref_time - pipe_time}")
        
        fits_out = []
        prev_cand_time = time.perf_counter()
        for candidate in candidates:
            bounds = _bounds(candidate, shape)
            y1, y2, x1, x2 = bounds
            # ePSF computed nearest the center of the candidate region.
            i_position = int(
                np.argmin(np.hypot(epsf_x - (x1 + x2) / 2, epsf_y - (y1 + y2) / 2))
            )
            epsf = epsf_stamps[i_defocus, i_spectral_type, i_position]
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
            noise_cut = readnoise_cut * gain_cut
            diffs2use, noise_cut, usable_pixels = _mask_dead_pixels(
                cube, diffs2use, noise_cut, candidate, bounds
            )
            if diffs2use is None:
                continue
                
            usable_pixels = np.any(diffs2use, axis=0)
            if not usable_pixels.any():
                print(f"Ignoring Candidate: No usable resultant differences in candidate region {bounds}")
                continue
            
            unusable_coords = np.argwhere(~usable_pixels)
            if unusable_coords.size:
                print(
                    f"Ignoring Candidate: Candidate region {bounds} contains "
                    f"{len(unusable_coords)} pixels with no usable differences; "
                    f"cutout coordinates (y, x): {unusable_coords.tolist()}"
                )
                continue

            track = MovingTrack(read_pattern, epsf, epsf_oversample, flat_cut.shape, frametime=frame_time)
            track.fit_track(
                _initial_guess(candidate, read_pattern, bounds),
                cube,
                diffs2use,
                noise_cut,
                flat=flat_cut,
            )
            values = [*track.params, track.flux, track.flux_err]
            if not np.isfinite(values).all():
                print(f"Non-finite fit result in candidate region {bounds}")
                continue
            chi2_best = np.asarray(track.chisq_best)[usable_pixels]
            chi2_static = np.asarray(track.chisq_static)[usable_pixels]
            if not np.isfinite(chi2_best).all() or not np.isfinite(chi2_static).all():
                print(f"Non-finite fit quality in candidate region {bounds}")
                continue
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

            cand_time = time.perf_counter()
            print(f"candidate fit took: {cand_time - prev_cand_time}")
            prev_cand_time = cand_time
        return fits_out
