from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from roman_pipeline.discovery import DiscoveredProduct
from roman_pipeline import run


def product():
    return DiscoveredProduct(
        "example_cal.asdf", "example", datetime(2026, 12, 1, tzinfo=timezone.utc),
        "WFI01", "F106",
    )


def test_exposure_stays_open_through_detection_and_fit(monkeypatch, tmp_path):
    class Model:
        closed = True

        def __enter__(self):
            self.closed = False
            return self

        def __exit__(self, *args):
            self.closed = True

    model = Model()
    filenames = []
    prepared = SimpleNamespace(
        center_icrs=SimpleNamespace(
            ra=SimpleNamespace(deg=1), dec=SimpleNamespace(deg=2)
        ),
        center_ecliptic=SimpleNamespace(
            lon=SimpleNamespace(deg=3), lat=SimpleNamespace(deg=4)
        ),
    )

    def download(mission, dataset, filename, download_dir):
        filenames.append(filename)
        return Path(tmp_path) / filename

    def prepare(open_model, path):
        assert open_model is model and not model.closed
        return prepared

    def detect(value, mode):
        assert value is prepared and not model.closed
        assert mode == "cluster"
        return ["candidate"]

    def fit(open_model, value, candidates, ramp_path):
        assert open_model is model and not model.closed
        assert value is prepared and candidates == ["candidate"]
        assert ramp_path.name == "example_uncal.asdf"
        return ["fit"]

    monkeypatch.setattr(run, "download_product", download)
    monkeypatch.setattr(run.rdm, "open", lambda *args, **kwargs: model)
    monkeypatch.setattr(run, "prepare_model", prepare)
    monkeypatch.setattr(run, "find_candidates", detect)
    monkeypatch.setattr(run, "fit_candidates", fit)

    result = run.process_product(None, product(), tmp_path, "cluster")

    assert model.closed
    assert filenames == ["example_cal.asdf", "example_uncal.asdf"]
    assert result.fits == ["fit"]
    assert result.center_ecliptic_lon_deg == 3


def test_no_candidate_does_not_download_ramp(monkeypatch, tmp_path):
    class Model:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    center = SimpleNamespace(deg=0)
    prepared = SimpleNamespace(
        center_icrs=SimpleNamespace(ra=center, dec=center),
        center_ecliptic=SimpleNamespace(lon=center, lat=center),
    )
    filenames = []
    monkeypatch.setattr(
        run, "download_product",
        lambda mission, dataset, filename, dest: filenames.append(filename) or tmp_path / filename,
    )
    monkeypatch.setattr(run.rdm, "open", lambda *args, **kwargs: Model())
    monkeypatch.setattr(run, "prepare_model", lambda *args: prepared)
    monkeypatch.setattr(run, "find_candidates", lambda *args: [])

    assert run.process_product(None, product(), tmp_path).fits == []
    assert filenames == ["example_cal.asdf"]
