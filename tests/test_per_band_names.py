"""Tests for the per-band column selection in tools/generate_features_rubin.py."""

import importlib.util
import pathlib

import numpy as np
import pytest

from scope.surveys.roman import ROMAN_WFI_BAND_MAP
from scope.surveys.rubin import DEFAULT_BAND_MAP

BAND_MAP = {**ROMAN_WFI_BAND_MAP, **DEFAULT_BAND_MAP}
RUBIN = {0: 'u', 1: 'g', 2: 'r', 3: 'i', 4: 'z', 5: 'y'}


@pytest.fixture(scope="module")
def gfr():
    path = pathlib.Path(__file__).parent.parent / "tools" / "generate_features_rubin.py"
    spec = importlib.util.spec_from_file_location("gfr", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rubin_run_keeps_the_rubin_schema(gfr):
    assert gfr.per_band_names(BAND_MAP, [np.array([1, 2, 2]), np.array([3])]) == RUBIN


def test_rubin_bands_are_kept_when_absent(gfr):
    assert gfr.per_band_names(BAND_MAP, [np.array([24, 24])]) == {**RUBIN, 24: 'f146'}


def test_only_roman_bands_present_get_columns(gfr):
    names = gfr.per_band_names(BAND_MAP, [np.array([21, 24]), np.array([27])])
    assert list(names) == [0, 1, 2, 3, 4, 5, 21, 24, 27]
    assert names[21] == 'f087' and names[27] == 'f213'


def test_unmapped_band_gets_no_columns(gfr):
    assert gfr.per_band_names(BAND_MAP, [np.array([-1, 1])]) == RUBIN


def test_no_lightcurves(gfr):
    assert gfr.per_band_names(BAND_MAP, []) == RUBIN
