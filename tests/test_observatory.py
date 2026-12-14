"""Input-validation and basic-property tests for ``Observatory``."""

import numpy as np
import pytest
from astropy.coordinates import EarthLocation
from astropy.time import Time, TimeDelta

from spacetimecorr import Observatory


def test_construction_with_valid_inputs():
    obs = Observatory(latitude=-35.15, longitude=-69.15, altitude=1425.0, area=3000.0)
    assert obs.latitude == pytest.approx(-35.15)


def test_construction_stores_longitude():
    obs = Observatory(latitude=0.0, longitude=10.0, altitude=0.0, area=3000.0)
    assert obs.longitude == pytest.approx(10.0)


def test_construction_stores_altitude():
    obs = Observatory(latitude=0.0, longitude=0.0, altitude=2500.0, area=3000.0)
    assert obs.altitude == pytest.approx(2500.0)


def test_construction_caches_earth_location():
    obs = Observatory(latitude=-35.15, longitude=-69.15, altitude=1425.0, area=3000.0)
    assert isinstance(obs.location, EarthLocation)


@pytest.mark.parametrize("bad_lat", [-90.5, 91.0, 180.0, -200.0])
def test_latitude_out_of_range_raises(bad_lat):
    with pytest.raises(ValueError):
        Observatory(latitude=bad_lat, longitude=0.0, altitude=0.0, area=3000.0)


@pytest.mark.parametrize("bad_lon", [-181.0, 181.0, 360.0])
def test_longitude_out_of_range_raises(bad_lon):
    with pytest.raises(ValueError):
        Observatory(latitude=0.0, longitude=bad_lon, altitude=0.0, area=3000.0)


def test_negative_altitude_allowed():
    # Below sea level.
    obs = Observatory(latitude=0.0, longitude=0.0, altitude=-400.0, area=3000.0)
    assert obs.altitude == -400.0


@pytest.mark.parametrize("bad_alt", [np.nan, np.inf])
def test_non_finite_altitude_raises(bad_alt):
    with pytest.raises(ValueError):
        Observatory(latitude=0.0, longitude=0.0, altitude=bad_alt, area=3000.0)


@pytest.mark.parametrize("bad_lat", [True, "0", None, np.array([0.0])])
def test_non_numeric_latitude_raises(bad_lat):
    with pytest.raises(TypeError):
        Observatory(latitude=bad_lat, longitude=0.0, altitude=0.0, area=3000.0)


@pytest.mark.parametrize("bad_alt", [True, "0", None])
def test_non_numeric_altitude_raises(bad_alt):
    with pytest.raises(TypeError):
        Observatory(latitude=0.0, longitude=0.0, altitude=bad_alt, area=3000.0)


def test_latitude_boundary_minus90_allowed():
    obs = Observatory(latitude=-90.0, longitude=0.0, altitude=0.0, area=3000.0)
    assert obs.latitude == -90.0


def test_latitude_boundary_plus90_allowed():
    obs = Observatory(latitude=90.0, longitude=0.0, altitude=0.0, area=3000.0)
    assert obs.latitude == 90.0


def test_zero_altitude_allowed():
    obs = Observatory(latitude=0.0, longitude=0.0, altitude=0.0, area=3000.0)
    assert obs.altitude == 0.0


# -------------------------------------------------------------------------
# Area: constant or A(t) steps
# -------------------------------------------------------------------------


def _steps(offsets_sec, values):
    starts = Time("2020-01-01T00:00:00") + TimeDelta(offsets_sec, format="sec")
    return starts, np.asarray(values, dtype=float)


def test_constant_area_max_area():
    obs = Observatory(latitude=0.0, longitude=0.0, altitude=0.0, area=3000.0)
    assert obs.max_area == 3000.0


def test_area_steps_max_area():
    obs = Observatory(latitude=0.0, longitude=0.0, altitude=0.0,
                      area=_steps([0.0, 60.0, 120.0], [1000.0, 2500.0, 0.0]))
    assert obs.max_area == 2500.0


@pytest.mark.parametrize(
    "offsets, values",
    [
        ([0.0, 120.0, 60.0], [1.0, 1.0, 1.0]),     # start times out of order
        ([0.0, 60.0], [1.0, -1.0]),                # negative area
        ([0.0, 60.0], [0.0, 0.0]),                 # area zero throughout
        ([0.0, 60.0, 120.0], [1.0, np.nan, 1.0]),  # NaN area
    ],
)
def test_invalid_area_steps_raise(offsets, values):
    with pytest.raises(ValueError):
        Observatory(latitude=0.0, longitude=0.0, altitude=0.0, area=_steps(offsets, values))


@pytest.mark.parametrize("bad_area", [np.nan, np.inf])
def test_non_finite_constant_area_raises(bad_area):
    with pytest.raises(ValueError):
        Observatory(latitude=0.0, longitude=0.0, altitude=0.0, area=bad_area)
