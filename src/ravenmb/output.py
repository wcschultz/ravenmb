"""Output data models and candidate-fit diagnostic plots."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from roman_datamodels.dqflags import pixel
import astropy.units as u

from ravenmb.detection import fit_cdf_to_sigmoid, mask_major_minor

@dataclass(frozen=True)
class TrackOutput:
    """Derived properties and exposure metadata for one fitted track."""

    cutout_indices: tuple[int, int, int, int]
    candidate_name: str

    chi2_best: float
    chi2_static: float
    chi2_ratio: float

    flux_density: float  # microJy
    flux_density_uncertainty: float  # microJy
    magnitude: float  # AB mag
    magnitude_uncertainty: float  # AB mag
    flux: float  # dn/s
    flux_uncertainty: float  # dn/s

    speed_pixels: float  # pixels/s
    speed_angle: float  # angular units/s
    velocity_pixels: tuple[float, float]  # dx/dt, dy/dt
    velocity_ecliptic: tuple[float, float]  # d(lambda)/dt, d(beta)/dt

    start_pixel: tuple[float, float]
    end_pixel: tuple[float, float]
    start_ra_dec: tuple[float, float]
    end_ra_dec: tuple[float, float]
    start_ecliptic: tuple[float, float]
    end_ecliptic: tuple[float, float]
    start_time: str  # ISO datetime
    end_time: str  # ISO datetime
    start_mjd: float
    end_mjd: float

    filename: str
    detector: str
    optical_element: str
    exposure_time: float
    ma_table_id: str
    read_pattern: tuple[tuple[int, ...], ...]


# Unit conversions
def track_to_real_fluxes(track, image_model):
    dn_per_second = track.flux / image_model.meta.exposure.frame_time
    dn_per_second_err = track.flux_err / image_model.meta.exposure.frame_time
    
    mj_sr = dn_per_second * image_model.meta.photometry.conversion_megajanskys
    mj_sr_err = dn_per_second_err * image_model.meta.photometry.conversion_megajanskys
    ujy = mj_sr * image_model.meta.photometry.pixel_area * 1e12
    ujy_err = mj_sr_err * image_model.meta.photometry.pixel_area * 1e12

    ab_mag = 8.9 - 2.5 * np.log10(ujy * 1e-6)
    ab_mag_err = 2.5 / np.log(10) * (ujy_err / ujy) # High SNR approximation

    return dn_per_second, dn_per_second_err, ujy, ujy_err, ab_mag, ab_mag_err

def get_start_offset(start_pixel, detector, frame_time, num_gw_cycle_per_read=16):
    det_int = int(detector[-2:])
    if det_int % 3 == 0:
        det_start_pixel = np.array([
            4096 - (start_pixel[0]+4),
            start_pixel[1] + 4
        ])
    else:
        det_start_pixel = np.array([
            start_pixel[0] + 4,
            4096 - (start_pixel[1]+4)
        ])

    time_per_gw = frame_time / num_gw_cycle_per_read
    offset = int(det_start_pixel[1] / 256) * time_per_gw
    # TODO: This gets the correction to the correct amplifier read, but it could be improved to get the actual start time of the pixel reset. It just gets complicated with accounting for the guide window readout time and the time to read out specific pixels.

    return offset * u.s

def calculate_positions_and_velocities(track, image_model, bounds, short=False):
    start_pixel = np.array([track.params[2] + bounds[0], track.params[3] + bounds[2]])
    pixel_unit_vector = np.array([np.sin(track.params[0]), np.cos(track.params[0])])
    track_length = track.params[1] / image_model.meta.exposure.frame_time * image_model.meta.exposure.exposure_time
    end_pixel = start_pixel + track_length * pixel_unit_vector

    if short:
        return tuple(start_pixel), tuple(end_pixel)
    # Convert the start and stop positions to RA/Dec using gwcs object
    ra_dec_start_coord = image_model.meta.wcs.pixel_to_world(start_pixel[0], start_pixel[1])
    ra_dec_end_coord = image_model.meta.wcs.pixel_to_world(end_pixel[0], end_pixel[1])

    # Convert RA/Dec to ecliptic coordinates
    ecliptic_start_coord = ra_dec_start_coord.transform_to('barycentrictrueecliptic')
    ecliptic_end_coord = ra_dec_end_coord.transform_to('barycentrictrueecliptic')

    # Estimate timing for start and end positions (metadata times are astropy Time objects)
    start_time = image_model.meta.exposure.start_time

    start_time += get_start_offset(start_pixel, image_model.meta.instrument.detector, image_model.meta.exposure.frame_time)
    
    end_time = start_time + image_model.meta.exposure.exposure_time*u.s

    # Calculate velocities
    pixel_speed = track.params[1] / image_model.meta.exposure.frame_time
    pixel_velocity = pixel_speed * pixel_unit_vector

    angular_speed = (ecliptic_start_coord.separation(ecliptic_end_coord).arcsec*1000) / (end_time - start_time).to_value(u.s) # in mas/s
    delta_lon = ecliptic_end_coord.lon.arcsec - ecliptic_start_coord.lon.arcsec
    mean_lon = (ecliptic_start_coord.lon.deg + ecliptic_end_coord.lon.deg) / 2
    delta_lat = np.sin(mean_lon * np.pi / 180) * (ecliptic_end_coord.lat.arcsec - ecliptic_start_coord.lat.arcsec)
    
    ecliptic_velocity = np.array([delta_lon, delta_lat]) * 1000 / (end_time - start_time).to_value(u.s) # in mas/s

    return dict(
        start_pixel=tuple(start_pixel), 
        end_pixel=tuple(end_pixel),
        ra_dec_start=(ra_dec_start_coord.ra.deg, ra_dec_start_coord.dec.deg),
        ra_dec_end=(ra_dec_end_coord.ra.deg, ra_dec_end_coord.dec.deg),
        ecliptic_start=(ecliptic_start_coord.lon.deg, ecliptic_start_coord.lat.deg),
        ecliptic_end=(ecliptic_end_coord.lon.deg, ecliptic_end_coord.lat.deg),
        start_time=start_time,
        end_time=end_time,
        pixel_speed=float(pixel_speed),
        pixel_velocity=tuple(pixel_velocity),
        angular_speed=float(angular_speed),
        ecliptic_velocity=tuple(ecliptic_velocity),
    )

def save_tracks_to_json(track_class_list, image_model):
    """Save track information to a JSON file."""
    import json

    output_dict_list = []
    for track_class in track_class_list:
        dn_p_s, dn_p_s_err, ujy, ujy_err, ab_mag, ab_mag_err = track_to_real_fluxes(track_class.track, image_model)
        output = calculate_positions_and_velocities(track_class.track, image_model, track_class.bounds)
    
        chi2_best = np.nansum(track_class.track.chisq_best)
        chi2_static = np.nansum(track_class.track.chisq_static)
        chi2_ratio = chi2_best / chi2_static if chi2_static != 0 else np.nan
    
        output_dict_list.append(
            TrackOutput(
                cutout_indices=track_class.bounds,
                candidate_name=track_class.candidate_name,
        
                chi2_best=chi2_best,
                chi2_static=chi2_static,
                chi2_ratio=chi2_ratio,
        
                flux_density=ujy,
                flux_density_uncertainty=ujy_err,
                flux=dn_p_s,
                flux_uncertainty=dn_p_s_err,
                magnitude=ab_mag,
                magnitude_uncertainty=ab_mag_err,
        
                speed_pixels=output['pixel_speed'],
                velocity_pixels=output['pixel_velocity'],
                speed_angle=output['angular_speed'],
                velocity_ecliptic=output['ecliptic_velocity'],
        
                start_pixel=output['start_pixel'],
                end_pixel=output['end_pixel'],
                start_ra_dec=output['ra_dec_start'],
                end_ra_dec=output['ra_dec_end'],
                start_ecliptic=output['ecliptic_start'],
                end_ecliptic=output['ecliptic_end'],
                start_time=output['start_time'].isot,
                end_time=output['end_time'].isot,
                start_mjd=output['start_time'].mjd,
                end_mjd=output['end_time'].mjd,
        
                filename=image_model.meta.filename,
                detector=image_model.meta.instrument.detector,
                optical_element=image_model.meta.instrument.optical_element,
                exposure_time=image_model.meta.exposure.exposure_time,
                ma_table_id=image_model.meta.exposure.ma_table_id,
                read_pattern=tuple([tuple(res) for res in image_model.meta.exposure.read_pattern]),
            ).__dict__
        )

    json_dir = Path("candidate_fit_files")
    json_dir.mkdir(parents=True, exist_ok=True)
    output_path = json_dir / f"{image_model.meta.filename.removesuffix('_cal.asdf')}_msc.json"
    with open(output_path, 'w') as f:
        json.dump(output_dict_list, f)



def plot_candidates(candidates, image_model, save_figures=False, check_memory=False):
    """Save candidate diagnostic plots, optionally reporting memory after each one."""
    if not check_memory:
        _plot_candidates(candidates, image_model, save_figures)
        return

    import gc
    import logging
    import tracemalloc
    import matplotlib.pyplot as plt

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()

    initial_figures = set(plt.get_fignums())
    logger = logging.getLogger(__name__)

    def take_snapshot():
        return tracemalloc.take_snapshot()
    
    def report_memory(candidate, snap_before):
        collected = gc.collect()
        if candidate.index > 0:
            snap_after = take_snapshot()
            top_stats = snap_after.compare_to(snap_before, 'lineno')
            for stat in top_stats[:5]:
                if stat.size_diff > 0:
                    print(stat)
            current, peak = tracemalloc.get_traced_memory()
            open_figures = sorted(set(plt.get_fignums()) - initial_figures)
            print(f"Candidate {candidate.index}: traced memory {current / 1024**2:.1f} MiB (peak {peak / 1024**2:.1f} MiB)")
            print(f"collected {collected} objects, open figures {open_figures}")

    try:
        _plot_candidates(candidates, image_model, save_figures, report_memory)
    finally:
        if not was_tracing:
            tracemalloc.stop()


def _plot_candidates(candidates, image_model, save_figures, after_candidate=None):
    """Create diagnostic plots for candidates."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from contextlib import nullcontext

    def _bounds(candidate, shape: tuple[int, int]) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = candidate.endpoints
        ny, nx = shape
        return (
            max(0, int(np.floor(min(y1, y2))) - 20),
            min(ny, int(np.ceil(max(y1, y2))) + 21),
            max(0, int(np.floor(min(x1, x2))) - 20),
            min(nx, int(np.ceil(max(x1, x2))) + 21),
        )

    with plt.ioff() if save_figures else nullcontext():
        for candidate in candidates:
            if after_candidate is not None:
                import tracemalloc
                was_tracing = tracemalloc.is_tracing()
                if not was_tracing:
                    tracemalloc.start()
                snap_before = tracemalloc.take_snapshot()
            
            jump_shape = (len(image_model.meta.exposure.read_pattern), *image_model.data.shape)
            jump_grid = np.zeros(jump_shape, dtype=int)
            jump_grid[tuple(candidate.jump_indices.T)] = 1
            
            jump_grid_mask = np.sum(jump_grid, axis=(0)) > 0
            major, minor = mask_major_minor(jump_grid_mask)
            ellipticity = 1 - minor / major
            
            i1, i2, j1, j2 = _bounds(candidate, image_model.data.shape)

            mean_resultant_times = [np.mean([r*image_model.meta.exposure.frame_time for r in res]) for res in image_model.meta.exposure.read_pattern]
            resultant_durations = [res[-1]*image_model.meta.exposure.frame_time for res in image_model.meta.exposure.read_pattern]
            resultant_durations[1:] = [resultant_durations[i] - resultant_durations[i-1] for i in range(1, len(resultant_durations))]

            mean_x = np.mean(candidate.jump_indices[:,2])
            mean_y = np.mean(candidate.jump_indices[:,1])
            
            ji_shape = candidate.jump_indices.shape
            vectors = np.zeros((ji_shape[0], 2))
            vectors[:,0] = [mean_resultant_times[i] for i in candidate.jump_indices[:,0]]
            vectors[:,1] = np.sqrt((candidate.jump_indices[:,1]-mean_y)**2. + (candidate.jump_indices[:,2]-mean_x)**2.)

            j_inds = np.copy(candidate.jump_indices)
            j_inds[:,0] = [mean_resultant_times[i] for i in j_inds[:,0]]

            mean_time = j_inds[:,0].mean()
            t_centered = j_inds[:,0] - mean_time
            A = np.column_stack((np.ones_like(t_centered), t_centered))
            
            coefficients, *_ = np.linalg.lstsq(A, j_inds[:,1:], rcond=None)
            fitted_positions = A @ coefficients
            
            mean_position = coefficients[0]  # x, y at mean time
            velocity = coefficients[1]        # dx/dt, dy/dt
            speed = np.linalg.norm(velocity) * 110 # roughly estimate angular speed

            residuals = j_inds[:,1:] - fitted_positions
            sigma = np.sqrt(np.sum(residuals**2, axis=0) / (2 * len(t_centered) - 4))
            velocity_error = sigma / np.sqrt(np.sum(t_centered**2))

            # Regect very non-linear things
            #if sigma[0] > 2 and sigma[1] > 2:
            #    print("skipping from sigma check")
            #    continue

            min_y_inds = np.where(j_inds[:,1] == np.min(j_inds[:,1]))[0]
            max_y_inds = np.where(j_inds[:,1] == np.max(j_inds[:,1]))[0]
            min_y_times = j_inds[:,0][min_y_inds].astype(int)
            max_y_times = j_inds[:,0][max_y_inds].astype(int)

            min_x_inds = np.where(j_inds[:,2] == np.min(j_inds[:,2]))[0]
            max_x_inds = np.where(j_inds[:,2] == np.max(j_inds[:,2]))[0]
            min_x_times = j_inds[:,0][min_x_inds].astype(int)
            max_x_times = j_inds[:,0][max_x_inds].astype(int)
            
            # if both the minimum and maximum jump indices in both x and y are in the same resultant, it's likely a circle/psf
            #if np.sum(np.isin(min_x_times, max_x_times)) > 0 and np.sum(np.isin(min_y_times, max_y_times)) > 0:
            #    print("skipping due to min-max check")
            #    continue

            jump_cdf = np.cumsum(np.sum(jump_grid, axis=(1, 2)))
            jump_cdf = jump_cdf / float(np.max(jump_cdf))
            
            fitted_cdf, midpoint, scale, rmse, r_squared = fit_cdf_to_sigmoid(jump_cdf)

            #if rmse >= 0.03 or r_squared < 0.99:
            #    print(f'jump CDF not fit well enough (rmse {rmse:04f} >= 0.03) or (r^2 ({r_squared:04f}) < 0.99)')
            #    continue

            mid_res = len(jump_cdf)/2.0
            #if midpoint < mid_res-0.5 or midpoint > mid_res+0.5:
            #    print(f"midpoint is not close to middle of exposure {midpoint:02f} vs {mid_res-.5}-{mid_res+.5}")
            #    continue

            def show_image(ax, image, title, log=True):
                im = ax.imshow(
                    image,
                    origin="lower",
                    norm=LogNorm() if log else None,
                    interpolation="nearest",
                )
                ax.set_title(title, fontsize=9)
                ax.set_xticks([])
                ax.set_yticks([])
                colorbar = fig.colorbar(im, ax=ax, shrink=0.8)
                colorbar.ax.tick_params(labelsize=7)

            fig, axs = plt.subplots(2, 4, figsize=(9.5, 4.75), constrained_layout=True)

            #print(f"curve_fit: ({midpoint:04f}, {scale:04f}), rmse: {rmse:04f}, r^2: {r_squared:04f}")
            #print(f"sigma = ({sigma[0]:04f}, {sigma[1]:04f}), velocity = ({velocity[0]:04f}, {velocity[1]:04f}) +- ({velocity_error[0]:04f}, {velocity_error[1]:04f}) pixels/s")

            fig.suptitle(
                f"candidate index: {candidate.index} | "
                f"major, minor, ellipticity: {major:.4f}, {minor:.4f}, {ellipticity:.4f} | "
                f"speed: ~{speed:.4f} mas/s",
                fontsize=10,
            )

            show_image(axs[0,0], image_model.data[i1:i2, j1:j2], "L2 image")
            jumps = ((image_model.dq & pixel.JUMP_DET) != 0) & (
                (image_model.dq & pixel.DO_NOT_USE) == 0
            )
            show_image(axs[1,0], jumps[i1:i2, j1:j2], "L2 jump flags", log=False)
            show_image(axs[0,1], image_model.data[i1:i2, j1:j2]+image_model.dumo[i1:i2, j1:j2], "data+dumo image")
            show_image(
                axs[1,1],
                np.sum(jump_grid, axis=0)[i1:i2, j1:j2],
                "Jump indices",
                log=False,
            )

            min_time = j_inds[:,0].min() if len(j_inds) else 0
            max_time = j_inds[:,0].max() if len(j_inds) else 0

            min_y = mean_position[0] + (min_time-mean_time)*velocity[0]
            min_x = mean_position[1] + (min_time-mean_time)*velocity[1]
            max_y = mean_position[0] + (max_time-mean_time)*velocity[0]
            max_x = mean_position[1] + (max_time-mean_time)*velocity[1]

            axs[0,2].plot(j_inds[:,0], j_inds[:,1], '.')
            axs[0,2].plot([min_time, max_time], [min_y, max_y], '--')
            axs[0,2].set_title('jump y inds per time', fontsize=9)
            axs[0,2].set_xlabel('time')
            axs[0,2].set_xlim(0, max_time*1.05)
            
            axs[0,3].plot(j_inds[:,0], j_inds[:,2], '.')
            axs[0,3].plot([min_time, max_time], [min_x, max_x], '--')
            axs[0,3].set_title('jump x inds per time', fontsize=9)
            axs[0,3].set_xlabel('time')
            axs[0,3].set_xlim(0, max_time*1.05)

            axs[1,2].plot(np.sum(jump_grid, axis=(1, 2)), ".-")
            axs[1,2].set_title("Jumps per resultant", fontsize=9)
            axs[1,2].set_xlabel("Resultant number", fontsize=8)
            axs[1,2].set_ylabel("# jumps", fontsize=8)
            axs[1,2].tick_params(labelsize=7)
            axs[1,2].grid(alpha=0.3)

            axs[1,3].plot(jump_cdf, ".-")
            axs[1,3].plot(fitted_cdf, "--")
            axs[1,3].set_title("Norm. jumps per resultant CDF", fontsize=9)
            axs[1,3].set_xlabel("Resultant num", fontsize=8)
            axs[1,3].set_ylabel("# jumps / mam", fontsize=8)

            if save_figures:
                plot_dir = "_".join(candidate.filename.split('_', 2)[:2])
                plotting_dir = Path("candidate_plots") / plot_dir
                plotting_dir.mkdir(parents=True, exist_ok=True)
                plot_filename = plotting_dir / (
                    f"{candidate.filename.removesuffix('_cal.asdf')}_cand{candidate.index:03d}.jpg"
                )
                fig.savefig(
                    plot_filename,
                    dpi=100,
                    bbox_inches="tight",
                    pil_kwargs={"quality": 80, "optimize": True},
                )
                plt.close(fig)
            else:
                plt.show()

            if after_candidate is not None:
                after_candidate(candidate, snap_before)    

def save_track_plot(candidate_name, track, candidate, bounds, image_model, cutout_ramp_data, chi2_ratio):
    """Save a diagnostic plot for a fitted candidate and return its path."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    _, _, ujy, ujy_err, _, _ = track_to_real_fluxes(track, image_model)

    output = calculate_positions_and_velocities(track, image_model, bounds)
    start_pixel = output['start_pixel']
    end_pixel = output['end_pixel']
    speed_angle = output['angular_speed']

    jump_shape = (int(candidate.jump_indices[:, 0].max()) + 1, *image_model.data.shape)
    jump_grid = np.zeros(jump_shape, dtype=int)
    jump_grid[tuple(candidate.jump_indices.T)] = 1

    i1, i2, j1, j2 = bounds
    fig, axs = plt.subplots(2, 4, figsize=(9.5, 4.75), constrained_layout=True)
    axs = axs.ravel()

    def show_image(ax, image, title, log=True, add_start_stop=True):
        im = ax.imshow(
            image,
            origin="lower",
            norm=LogNorm() if log else None,
            interpolation="nearest",
        )
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        colorbar = fig.colorbar(im, ax=ax, shrink=0.8)
        colorbar.ax.tick_params(labelsize=7)
        if add_start_stop:
            ax.plot(start_pixel[0]-i1, start_pixel[1]-j1, color='m', marker='+', linestyle='None', markersize=14, markeredgewidth=0.8)
            ax.plot(end_pixel[0]-i1, end_pixel[1]-j1, color='r', marker='+', linestyle='None', markersize=14, markeredgewidth=0.8)

    axs[0].plot(np.sum(jump_grid, axis=(1, 2)), ".-")
    axs[0].set_title("Jumps per resultant", fontsize=9)
    axs[0].set_xlabel("Resultant number", fontsize=8)
    axs[0].set_ylabel("# jumps", fontsize=8)
    axs[0].tick_params(labelsize=7)
    axs[0].grid(alpha=0.3)
    show_image(
        axs[1],
        np.sum(jump_grid, axis=0)[i1:i2, j1:j2],
        "Jump indices",
        log=False,
        add_start_stop=True,
    )

    show_image(axs[2], track.countrate_nomovingsource, "All flux")
    show_image(axs[3], track.static_countrate, "Static flux")
    show_image(axs[4], image_model.data[i1:i2, j1:j2], "L2 image")
    jumps = ((image_model.dq & pixel.JUMP_DET) != 0) & (
        (image_model.dq & pixel.DO_NOT_USE) == 0
    )
    show_image(axs[5], jumps[i1:i2, j1:j2], "L2 jump flags", log=False)
    show_image(axs[6], cutout_ramp_data[-1, :, :], "L1 (last resultant)")
    show_image(
        axs[7],
        cutout_ramp_data[cutout_ramp_data.shape[0] // 2, :, :],
        "L1 (middle resultant)",
    )

    fig.suptitle(
        f"Candidate {candidate_name}   |   "
        f"uJy = {ujy:.2f} +/- {ujy_err:.2f}   |   "
        f"speed = {speed_angle:.1f} mas/s   |   "
        f"$\\chi^2$ best/static = {chi2_ratio:.3f}",
        fontsize=10,
    )

    plotting_dir = Path("track_fit_plots")
    plotting_dir.mkdir(parents=True, exist_ok=True)
    plot_filename = plotting_dir / (
        f"{candidate.filename.removesuffix('_cal.asdf')}_{candidate_name}_fit.jpg"
    )
    fig.savefig(
        plot_filename,
        dpi=100,
        bbox_inches="tight",
        pil_kwargs={"quality": 80, "optimize": True},
    )
    plt.close(fig)
    return plot_filename
