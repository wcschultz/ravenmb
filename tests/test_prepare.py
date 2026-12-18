from datetime import datetime, timezone
from pathlib import Path

from astropy.coordinates import BarycentricTrueEcliptic
from astropy.table import Table
import numpy as np
import pytest
from roman_datamodels import maker_utils
from roman_datamodels.datamodels import ImageModel

from roman_pipeline.discovery import DiscoveredProduct
from roman_pipeline.prepare import prepare_discovered_product, prepare_file, prepare_model


def create_image(path, jumps=None):
    node = maker_utils.mk_level2_image(shape=(8, 10), n_groups=3)
    with ImageModel(node) as model:
        model.meta.exposure.nresultants = 3
        model.data[3, 4] = 12.5
        model.dq[3, 4] = 4
        if jumps is not None:
            model["jump_indices"] = jumps
        expected_center = model.meta.wcs.pixel_to_world(4.5, 3.5)
        model.save(path)
    return expected_center


def test_prepare_real_asdf_and_center(tmp_path):
    path = tmp_path / "image.asdf"
    jumps = np.array([[0, 3, 4], [2, 7, 9]], dtype=np.uint32)
    expected = create_image(path, jumps)

    prepared = prepare_file(path)

    assert prepared.data[3, 4] == 12.5
    assert prepared.dq[3, 4] == 4
    np.testing.assert_array_equal(prepared.jump_indices, jumps)
    assert prepared.nresultants == 3
    assert prepared.center_icrs.separation(expected).arcsec < 1e-8
    expected_ecliptic = expected.transform_to(BarycentricTrueEcliptic())
    assert prepared.center_ecliptic.separation(expected_ecliptic).arcsec < 1e-8


def test_empty_jump_indices_are_valid(tmp_path):
    path = tmp_path / "image.asdf"
    create_image(path, np.empty((0, 3), dtype=np.uint32))
    assert prepare_file(path).jump_indices.shape == (0, 3)


def test_prepare_open_model_reuses_arrays():
    node = maker_utils.mk_level2_image(shape=(8, 10), n_groups=3)
    with ImageModel(node) as model:
        model.meta.exposure.nresultants = 3
        model["jump_indices"] = np.array([[0, 3, 4]], dtype=np.uint32)
        prepared = prepare_model(model, "image.asdf")
        assert np.shares_memory(prepared.data, model.data)
        assert np.shares_memory(prepared.dq, model.dq)
        assert np.shares_memory(prepared.jump_indices, model.jump_indices)


def test_missing_jump_indices_fails(tmp_path):
    path = tmp_path / "image.asdf"
    create_image(path)
    with pytest.raises(ValueError, match="does not contain jump_indices"):
        prepare_file(path)


def test_missing_wcs_fails(tmp_path):
    path = tmp_path / "image.asdf"
    node = maker_utils.mk_level2_image(shape=(8, 10), n_groups=3)
    with ImageModel(node) as model:
        model.meta.exposure.nresultants = 3
        model.meta.wcs = None
        model["jump_indices"] = np.empty((0, 3), dtype=np.uint32)
        model.save(path)
    with pytest.raises(ValueError, match="no WCS"):
        prepare_file(path)


@pytest.mark.parametrize(
    "jumps, message",
    [
        (np.array([[3, 0, 0]], dtype=np.int32), "out-of-bounds"),
        (np.array([[0, -1, 0]], dtype=np.int32), "out-of-bounds"),
        (np.array([[0, 0, 0.5]]), "must contain integers"),
        (np.array([[0, 0]]), "shape"),
    ],
)
def test_invalid_jump_indices_fail(tmp_path, jumps, message):
    path = tmp_path / "image.asdf"
    create_image(path, jumps)
    with pytest.raises(ValueError, match=message):
        prepare_file(path)


class FakeMission:
    def __init__(self, path, status="COMPLETE", names=None):
        self.path = path
        self.status = status
        self.names = names if names is not None else ["example_cal.asdf"]
        self.downloaded_names = []

    def get_unique_product_list(self, dataset):
        assert dataset == "example"
        return Table({"filename": self.names})

    def download_products(self, products, **kwargs):
        self.downloaded_names = list(products["filename"])
        return Table(
            rows=[(str(self.path), self.status, "download error")],
            names=["Local Path", "Status", "Message"],
        )


def discovered_product():
    return DiscoveredProduct(
        "example_cal.asdf", "example", datetime(2026, 12, 1, tzinfo=timezone.utc),
        "WFI01", "F106",
    )


def test_prepare_discovered_product(tmp_path):
    path = tmp_path / "image.asdf"
    create_image(path, np.array([[0, 3, 4]], dtype=np.uint32))
    mission = FakeMission(path, names=["other_cal.asdf", "example_cal.asdf"])

    result = prepare_discovered_product(mission, discovered_product(), tmp_path)

    assert result.path == path
    assert mission.downloaded_names == ["example_cal.asdf"]


def test_download_failures_are_reported(tmp_path):
    mission = FakeMission(Path(tmp_path) / "missing.asdf", status="ERROR")
    with pytest.raises(RuntimeError, match="download error"):
        prepare_discovered_product(mission, discovered_product(), tmp_path)


def test_missing_discovered_product_is_reported(tmp_path):
    mission = FakeMission(tmp_path, names=["other_cal.asdf"])
    with pytest.raises(ValueError, match="expected one MAST product"):
        prepare_discovered_product(mission, discovered_product(), tmp_path)
