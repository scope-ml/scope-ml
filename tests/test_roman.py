"""Tests for scope.surveys.roman (Roman WFI exports in the DP2 layout)."""

import numpy as np
import pandas as pd
import pytest

from scope.surveys.roman import (
    ROMAN_WFI_BAND_MAP,
    RomanLocalClient,
    make_roman_client,
)
from scope.surveys.rubin import DEFAULT_BAND_MAP, NANOJANSKY_ZP
from scope.surveys.wise import DEFAULT_BAND_MAP as WISE_BAND_MAP

PIXEL_FLAGS = {
    "pixelFlags_bad": False,
    "pixelFlags_cr": False,
    "pixelFlags_edge": False,
    "pixelFlags_saturated": False,
    "pixelFlags_suspect": False,
    "invalidPsfFlag": False,
}


def _roman_row(star, visit, band, flux, ra=80.6, dec=-69.4):
    """One row as written from the per-visit L3 skycell catalogs."""
    return {
        "diaObjectId": star,
        "visit": visit,
        "detector": 0,
        "band": band,
        "expMidptMJD": 61361.0 + visit / 720.0,
        "psfFlux": flux,
        "psfFluxErr": flux * 0.01,
        "psfFlux_flag": False,
        "ra": ra,
        "dec": dec,
        "romanVisit": f"0200200100{visit:04d}",
        "skycell": "082m68x59y34",
        **PIXEL_FLAGS,
    }


@pytest.fixture
def export(tmp_path):
    rows = [_roman_row(1, v, "f146", 1000.0 + v) for v in range(5)]
    rows += [_roman_row(2, v, "f146", 5000.0, ra=80.7) for v in range(5)]
    rows += [_roman_row(2, v, "f087", 4000.0, ra=80.7) for v in range(10, 13)]
    path = tmp_path / "roman.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def test_band_ids_are_distinct():
    """WFI IDs are unique and clear of the ZTF/Rubin and WISE IDs."""
    ids = set(ROMAN_WFI_BAND_MAP.values())
    assert len(ids) == len(ROMAN_WFI_BAND_MAP) == 8
    assert not ids & set(DEFAULT_BAND_MAP.values())
    assert not ids & set(WISE_BAND_MAP.values())


def test_reads_wfi_bands(export):
    client = RomanLocalClient(str(export))
    lcs = client.get_lightcurves([1, 2])
    by_key = {(lc["_id"], lc["filter"]): lc for lc in lcs}
    assert set(by_key) == {(1, 24), (2, 24), (2, 21)}
    assert len(by_key[(1, 24)]["data"]) == 5
    assert len(by_key[(2, 21)]["data"]) == 3


def test_flux_converts_to_ab_mag(export):
    lc = RomanLocalClient(str(export)).get_lightcurves([2], bands=["f146"])[0]
    mags = [p["mag"] for p in lc["data"]]
    assert np.allclose(mags, NANOJANSKY_ZP - 2.5 * np.log10(5000.0))


def test_every_object_is_listed(export):
    objects = RomanLocalClient(str(export)).get_all_objects()
    assert sorted(objects) == [1, 2]
    assert np.isclose(objects[2]["coord_ra"], 80.7)


def test_features_are_labelled_roman(export):
    assert RomanLocalClient(str(export)).survey == "roman"


def test_factory_reads_the_environment(export, monkeypatch):
    monkeypatch.setenv("ROMAN_DATA_PATH", str(export))
    client = make_roman_client({})
    assert isinstance(client, RomanLocalClient)
    assert client.band_map == ROMAN_WFI_BAND_MAP


def test_factory_needs_a_path(monkeypatch):
    monkeypatch.delenv("ROMAN_DATA_PATH", raising=False)
    with pytest.raises(ValueError, match="ROMAN_DATA_PATH"):
        make_roman_client({})
