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


@dataclass(frozen=True)
class TrackFit:
    bounds: tuple[int, int, int, int]
    parameters: tuple[float, float, float, float]
    flux_electrons_per_second: float
    flux_error_electrons_per_second: float
    chi2_best: float
    chi2_static: float
    chi2_ratio: float
    candidate_index: int
    plot_filename: str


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
    ramp_model):
    """Calibrate the paired L1 ramp and fit candidates while L2 remains open."""
    start_time = time.perf_counter()
    from moving_source.movingsource import MovingTrack
    from romancal.pipeline import ExposurePipeline
    from ravenmb._cutout_linearity import linearize_cutouts

    import_time = time.perf_counter()
    print(f"imports took: {import_time - start_time}")
    
    pipeline = ExposurePipeline()
    with ExitStack() as stack:
        ramp = stack.enter_context(ramp_model)
        step_start_time = time.perf_counter()
        for name in ("dq_init", "saturation", "refpix", "dark_decay", "wfi18_transient"):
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
            step_stop_time = time.perf_counter()
            print(f'{name} step took: {step_stop_time - step_start_time}')
            step_start_time = step_stop_time
            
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
        epsf_stamps = epsf_stamps[:,:,:,148:-149, 148:-149] # Reduce the psf to 64x64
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

        # perform cutout linearization
        bounds_list = [_bounds(candidate, shape) for candidate in candidates]
        # bounds are L2 science-frame; linearize_cutouts expects full-frame
        # windows including the 4-pixel reference border.
        full_frame_windows = [
            (y1 + 4, y2 + 4, x1 + 4, x2 + 4) for y1, y2, x1, x2 in bounds_list
        ]
        cutout_ramps = linearize_cutouts(ramp, full_frame_windows)

        cutout_time = time.perf_counter()
        print(f"cutout linearization took: {cutout_time - ref_time}")
        
        fits_out = []
        prev_cand_time = time.perf_counter()
        for candidate_index, (cutout_ramp, candidate) in enumerate(zip(cutout_ramps, candidates)):
            cand_start_time = time.perf_counter()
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
            cube = np.array(cutout_ramp.data, dtype=float, copy=True)
            cube *= gain_cut
            noise_cut = readnoise_cut * gain_cut
            flat_cut *= gain_cut
            if not np.isfinite(cube).all():
                raise ValueError(f"Non-finite ramp values in candidate region {bounds}")

            # Iteritive approach to find diffs2use
            # Read differences to use: should be of the same shape as the cube albeit
            # with the number of differences being one less than the number of reads.
            diffs2use = np.ones(cube[1:].shape, dtype=bool)
            
            # The frametime keyword is a convenience feature to normalize count rates to per second rather than per read.
            track = MovingTrack(read_pattern, epsf, epsf_oversample, flat_cut.shape, frametime=frame_time)
        
            # Fit the moving object's track.  This is a mediocre initial guess.
            track.fit_track(
                _initial_guess(candidate, read_pattern, bounds),
                cube,
                diffs2use,
                noise_cut,
                flat=flat_cut,
            )

            first_fit_end_time = time.perf_counter()
            print(f"({candidate_index}) First fit took: {first_fit_end_time - cand_start_time}")
        
            # Crudely mask jumps.  Estimate photon noise using the median count rate for 
            # each pixel plus the initial estimate of the moving object.
            # First, remove the best-fit track of the moving object to define the measurements of the static scene
            static_cube = np.diff(cube - track.resultant_values, axis=0)
            medcts = np.median(static_cube, axis=0)
            counts_phnoise = np.diff(track.resultant_values, axis=0) + medcts
            noise_est = np.sqrt(noise_cut**2 + 2*counts_phnoise)
            
            # Mask 5 sigma outliers in the static cube, doubling photon noise given the 
            # nonuniform time addition of the photon noise and possible imperfect modeling
            # of the track.  This is meant to be a rough jump mask, cruder than that present
            # in the JWST pipeline.
            diffs2use = (np.abs(static_cube - medcts[None, :]) < 5*noise_est).astype(np.uint8)

            bad_pixel_mask = np.sum(diffs2use, axis=0) <= 1
            if bad_pixel_mask.any():
                print(f'{np.sum(bad_pixel_mask)} bad pixels in the cutout')

            # Refit the track with the new diffs2use
            track.fit_track(
                _initial_guess(candidate, read_pattern, bounds),
                cube,
                diffs2use,
                noise_cut,
                flat=flat_cut,
            )

            second_fit_end_time = time.perf_counter()
            print(f"({candidate_index}) Second fit took: {second_fit_end_time - first_fit_end_time}")

            values = [*track.params, track.flux, track.flux_err]
            if not np.isfinite(values).all():
                print(f"Non-finite fit result in candidate region {bounds}")
                continue
            if track.flux < 0:
                print(f"Negative flux fit result in candidate region {bounds}")
                continue

            chi2_best = np.asarray(track.chisq_best)
            chi2_static = np.asarray(track.chisq_static)
            if np.all(~np.isfinite(chi2_best)) or np.all(~np.isfinite(chi2_static)):
                print(f"Non-finite fit quality in candidate region {bounds}")
                continue
            elif np.nansum(chi2_static) <= np.nansum(chi2_best):
                print(f"Fitting moving source was no better than a static background for candidate region {bounds}")
                continue

            # Check to see if the best chi-squared is significantly better than the static chi-squared
            chi2_ratio = np.nansum(chi2_best) / np.nansum(chi2_static)
            if chi2_ratio >= .8:
                print(f"Best chi-squared is not significantly better than static chi-squared for candidate region {bounds}: {chi2_ratio >= .8}")
                continue

            save_plot_filename = save_candidate_plot(track, candidate, bounds, image_model, cutout_ramp.data, chi2_ratio)

            plot_time = time.perf_counter()
            print(f"({candidate_index}) Plotting took: {plot_time - second_fit_end_time}")

            params = list(track.params)
            params[2] += x1
            params[3] += y1
            fits_out.append(
                TrackFit(
                    bounds,
                    tuple(float(value) for value in params),
                    float(track.flux),
                    float(track.flux_err),
                    float(np.nansum(chi2_best)),
                    float(np.nansum(chi2_static)),
                    float(chi2_ratio),
                    int(candidate_index),
                    save_plot_filename,
                )
            )

            cand_time = time.perf_counter()
            print(f"candidate fit took: {cand_time - prev_cand_time}")
            prev_cand_time = cand_time
        return fits_out

def save_candidate_plot(track, candidate, bounds, l2_dm, cutout_ramp_data, chi2_ratio):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    mj_sr = track.flux * l2_dm.meta.photometry.conversion_megajanskys
    mj_sr_err = track.flux_err * l2_dm.meta.photometry.conversion_megajanskys
    ab_mag = -6.1 - 2.5*np.log10(mj_sr*l2_dm.meta.photometry.pixel_area)
    ujy = mj_sr*l2_dm.meta.photometry.pixel_area * 1e12
    ujy_err = mj_sr_err*l2_dm.meta.photometry.pixel_area * 1e12

    # calculating speed
    speed_pr = track.params[1] # pixel / read
    speed_mas = speed_pr / l2_dm.meta.exposure.frame_time * 110 #mas/pixel assumption # TODO: verify conversion from pixel/read to mas/s to not be hardcoded

    # jump_indices are (resultant, y, x) in L2 science-frame coordinates
    jump_shape = (int(candidate.jump_indices[:, 0].max()) + 1, *l2_dm.data.shape)
    jump_grid = np.zeros(jump_shape, dtype=int)
    jump_grid[tuple(candidate.jump_indices.T)] = 1

    i1, i2, j1, j2 = bounds

    fig, axs = plt.subplots(2, 4, figsize=(9.5, 4.75), constrained_layout=True)
    axs = axs.ravel()

    def show_image(ax, image, title, log=True):
        im = ax.imshow(
            image,
            origin='lower',
            norm=LogNorm() if log else None,
            interpolation='nearest',
        )
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.ax.tick_params(labelsize=7)

    # Candidate jump diagnostics
    axs[0].plot(np.sum(jump_grid, axis=(1, 2)), '.-')
    axs[0].set_title('Jumps per resultant', fontsize=9)
    axs[0].set_xlabel('Resultant number', fontsize=8)
    axs[0].set_ylabel('# jumps', fontsize=8)
    axs[0].tick_params(labelsize=7)
    axs[0].grid(alpha=0.3)
    show_image(
        axs[1],
        np.sum(jump_grid, axis=0)[i1:i2, j1:j2],
        'Jump indices',
        log=False,
    )

    # Fitted count-rate images
    show_image(axs[2], track.countrate_nomovingsource, 'All flux')
    show_image(axs[3], track.static_countrate, 'Static flux')

    # Calibrated image and its jump flags
    show_image(axs[4], l2_dm.data[i1:i2, j1:j2], 'L2 image')
    jumps = ((l2_dm.dq & pixel.JUMP_DET) != 0) & ((l2_dm.dq & pixel.DO_NOT_USE) == 0)
    show_image(axs[5], jumps[i1:i2, j1:j2], 'L2 jump flags', log=False)

    # Raw ramp snapshots
    show_image(axs[6], cutout_ramp_data[-1, :,:], 'L1 (last resultant)')
    show_image(axs[7], cutout_ramp_data[cutout_ramp_data.shape[0] // 2, :,:], 'L1 (middle resultant)')

    fig.suptitle(
        f"Candidate y[{i1}:{i2}], x[{j1}:{j2}]   |   "
        f"uJy = {ujy:.2f} +- {ujy_err:.2f}   |   "
        f"speed = {speed_mas:.1f} mas/s   |   "
        f"$\\chi^2$ best/static = {chi2_ratio:.3f}",
        fontsize=10,
    )

    plotting_dir = Path('candidate_fit_plots')
    if plotting_dir.exists() is False:
        plotting_dir.mkdir(parents=True)
    candidate_plot_filename = plotting_dir / f"{candidate.filename.removesuffix('_cal.asdf')}_candidate_y{i1}-{i2}_x{j1}-{j2}.jpg"
    fig.savefig(
        candidate_plot_filename,
        dpi=100,
        bbox_inches='tight',
        pil_kwargs={'quality': 80, 'optimize': True},
    )
    plt.close(fig)

    return candidate_plot_filename