"""Output data models and candidate-fit diagnostic plots."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from roman_datamodels.dqflags import pixel


@dataclass(frozen=True)
class TrackOutput:
    """Derived properties and exposure metadata for one fitted track."""

    cutout_indices: tuple[int, int, int, int]
    candidate_list_index: int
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

def calculate_start_end_values(track, image_model):
    start_pixel = np.array([track.params[2], track.params[3]])

    pixel_unit_vector = np.array([np.sin(track.params[0]), np.cos(track.params[0])]) # TODO: Check if this is correct
    print(f'unit vector: {pixel_unit_vector}')
    track_length = track.params[1] / image_model.meta.exposure.frame_time * image_model.meta.exposure.exposure_time
    end_pixel = start_pixel + track_length * pixel_unit_vector

    # Convert the start and stop positions to RA/Dec using gwcs object

    # Convert RA/Dec to ecliptic coordinates

    # Estimate timing for start and end positions

    return start_pixel, end_pixel

def track_to_real_speeds(track, image_model):
    # Not yet implemented...
    speed_pixels = track.params[1] / image_model.meta.exposure.frame_time
    speed_angle = speed_pixels * 110 # TODO: replace this with real angular conversion factor

    return speed_pixels, speed_angle


def save_candidate_plot(track, candidate, bounds, image_model, cutout_ramp_data, chi2_ratio):
    """Save a diagnostic plot for a fitted candidate and return its path."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    _, _, ujy, ujy_err, _, _ = track_to_real_fluxes(track, image_model)

    speed_angle = (
        track.params[1] / image_model.meta.exposure.frame_time * 110
    )

    start_pixel, end_pixel = calculate_start_end_values(track, image_model)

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
            ax.plot(start_pixel[0], start_pixel[1], color='m', marker='+', linestyle='None', markersize=14, markeredgewidth=0.8)
            ax.plot(end_pixel[0], end_pixel[1], color='r', marker='+', linestyle='None', markersize=14, markeredgewidth=0.8)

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
        f"Candidate y[{i1}:{i2}], x[{j1}:{j2}]   |   "
        f"uJy = {ujy:.2f} +/- {ujy_err:.2f}   |   "
        f"speed = {speed_angle:.1f} mas/s   |   "
        f"$\\chi^2$ best/static = {chi2_ratio:.3f}",
        fontsize=10,
    )

    plotting_dir = Path("candidate_fit_plots")
    plotting_dir.mkdir(parents=True, exist_ok=True)
    plot_filename = plotting_dir / (
        f"{candidate.filename.removesuffix('_cal.asdf')}_candidate_"
        f"y{i1}-{i2}_x{j1}-{j2}.jpg"
    )
    fig.savefig(
        plot_filename,
        dpi=100,
        bbox_inches="tight",
        pil_kwargs={"quality": 80, "optimize": True},
    )
    plt.close(fig)
    return plot_filename
