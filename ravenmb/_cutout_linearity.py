"""Run the romancal linearity correction on cutouts of a full-frame ramp.

Windows are (y0, y1, x0, x1) in 0-based, full-frame (4096x4096, including
reference pixels) coordinates, with exclusive stops like Python slices.
The input model is not modified.
"""

import numpy as np
from dataclasses import dataclass
import roman_datamodels.datamodels as rdd
from roman_datamodels.dqflags import group, pixel
from stcal.linearity.linearity import linearity_correction

from romancal.linearity import LinearityStep

CHANNEL_WIDTH = 128


def _cutout_inl(lookup, tables, x0):
    """INL correction that knows the cutout starts at detector column x0."""

    def correct(data):
        result = np.zeros_like(data)
        channel = (x0 + np.arange(data.shape[-1])) // CHANNEL_WIDTH
        for ch in np.unique(channel):
            cols = np.flatnonzero(channel == ch)
            s = slice(cols[0], cols[-1] + 1)
            result[..., s] = np.interp(data[..., s], lookup, tables[ch])
        return result

    return correct

@dataclass(frozen=True)
class CutoutModel:
    data: np.ndarray
    groupdq: np.ndarray
    pixeldq: np.ndarray
    pixeldq2: np.ndarray
    window: tuple[int, int, int, int]

def linearize_cutouts(model, windows):
    """
    Parameters
    ----------
    model : RampModel
        Full-frame ramp that has been through the steps before linearity.
    windows : list of (y0, y1, x0, x1)

    Returns
    -------
    list of dict with keys data, groupdq, pixeldq, pixeldq2, window
    """
    step = LinearityStep()
    lin_name = step.get_reference_file(model, "linearity")
    ilin_name = step.get_reference_file(model, "inverselinearity")
    inl_name = step.get_reference_file(model, "integralnonlinearity")
    if "N/A" in (lin_name, ilin_name):
        raise RuntimeError("No linearity or inverselinearity reference file")

    lookup = tables = None
    if inl_name != "N/A":
        with rdd.open(inl_name) as inl:
            lookup = np.array(inl.value, dtype="f4")
            tables = [
                np.array(getattr(inl.inl_table, f"science_channel_{i:02d}").correction)
                for i in range(1, 33)
            ]

    results = []
    # Reference files are opened once and reused for every window
    with (
        rdd.LinearityRefModel(lin_name, memmap=False) as lin,
        rdd.InverselinearityRefModel(ilin_name, memmap=False) as ilin,
    ):
        for y0, y1, x0, x1 in windows:
            ny, nx = model.data.shape[-2:]
            if not (0 <= y0 < y1 <= ny and 0 <= x0 < x1 <= nx):
                raise ValueError(f"window {(y0, y1, x0, x1)} is outside {(ny, nx)}")
            yx = (slice(y0, y1), slice(x0, x1))
            ramp = (slice(None), *yx)

            # np.array makes copies: stcal edits data and coefficients in place
            data = np.array(model.data[ramp])
            groupdq = np.array(model.groupdq[ramp])
            lin_dq = np.array(lin.dq[yx])

            new_data, pixeldq, _ = linearity_correction(
                data[np.newaxis],
                groupdq[np.newaxis],
                np.array(model.pixeldq[yx]),
                np.array(lin.coeffs[(slice(None), *yx)]),
                lin_dq,
                pixel,
                ilin_coeffs=np.array(ilin.coeffs[(slice(None), *yx)]),
                additional_correction=(
                    None if lookup is None else _cutout_inl(lookup, tables, x0)
                ),
                read_pattern=model.meta.exposure.read_pattern,
            )
            data = new_data[0]

            pixeldq = (pixeldq | lin_dq).astype(model.pixeldq.dtype)
            pixeldq2 = (
                np.array(model.pixeldq2[yx])
                if "pixeldq2" in model
                else np.zeros_like(pixeldq)
            )
            if "dq2" in lin:
                pixeldq2 |= np.asarray(lin.dq2[yx]).astype(pixeldq2.dtype)

            # Same sanity clipping as LinearityStep
            bad = ~((data > 0) & (data < 1e6))
            data[bad] = np.nan_to_num(np.clip(data[bad], 0, 1e6))
            groupdq[bad] |= group.DO_NOT_USE

            results.append(
                CutoutModel(
                    data=data,
                    groupdq=groupdq,
                    pixeldq=pixeldq,
                    pixeldq2=pixeldq2,
                    window=(y0, y1, x0, x1),
                )
            )
    return results
