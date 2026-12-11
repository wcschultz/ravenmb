from datetime import date, datetime, timezone

from astropy.table import Table
import pytest

from roman_pipeline import discovery


class FakeMission:
    def __init__(self, pages, products):
        self.pages = pages
        self.products = products
        self.queries = []

    def query_criteria(self, **kwargs):
        self.queries.append(kwargs)
        return self.pages[kwargs["offset"]]

    def get_unique_product_list(self, dataset):
        return Table({"filename": self.products[dataset]})


def row(dataset, created, detector="WFI01", element="F106"):
    return {
        "fileSetName": dataset,
        "filedate": created,
        "detector": detector,
        "optical_element": element,
    }


def test_previous_day_uses_utc():
    now = datetime.fromisoformat("2026-12-02T00:30:00+02:00")
    assert discovery.previous_utc_day(now) == date(2026, 11, 30)
    with pytest.raises(ValueError, match="timezone-aware"):
        discovery.previous_utc_day(datetime(2026, 12, 2))


def test_discovery_uses_creation_day_and_pages(monkeypatch):
    monkeypatch.setattr(discovery, "PAGE_SIZE", 2)
    mission = FakeMission(
        {
            0: [
                row("a", "2026-12-01T00:00:00"),
                row("b", "2026-12-01T23:59:59.999"),
            ],
            2: [row("c", "2026-12-02T00:00:00")],
        },
        {
            "a": ["a_wfi01_f106_uncal.asdf", "a_wfi01_f106_cal.asdf"],
            "b": ["b_wfi01_f106_cal.asdf"],
        },
    )

    found = discovery.discover_products(mission, date(2026, 12, 1))

    assert [item.filename for item in found] == [
        "a_wfi01_f106_cal.asdf",
        "b_wfi01_f106_cal.asdf",
    ]
    assert found[0].file_created == datetime(2026, 12, 1, tzinfo=timezone.utc)
    assert [query["offset"] for query in mission.queries] == [0, 2]
    query = mission.queries[0]
    assert query["filedate"] == "2026-12-01 00:00:00..2026-12-02 00:00:00"
    assert query["productLevel"] == 2
    assert query["exposure_type"] == "WFI_IMAGE"
    assert query["optical_element"] == ["!DARK", "!PRISM", "!GRISM"]


def test_no_results():
    mission = FakeMission({0: []}, {})
    assert discovery.discover_products(mission, date(2026, 12, 1)) == []


@pytest.mark.parametrize(
    "products",
    [[], ["a_wfi01_f106_cal.asdf", "other_wfi01_f106_cal.asdf"]],
)
def test_missing_or_ambiguous_product_is_an_error(products):
    mission = FakeMission({0: [row("a", "2026-12-01T12:00:00")]}, {"a": products})
    with pytest.raises(ValueError, match="Expected one calibrated product"):
        discovery.discover_products(mission, date(2026, 12, 1))


def test_missing_creation_time_is_an_error():
    mission = FakeMission({0: [row("a", "--")]}, {})
    with pytest.raises(ValueError, match="missing file creation time"):
        discovery.discover_products(mission, date(2026, 12, 1))
