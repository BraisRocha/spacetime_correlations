"""Geometry, validation, and analytic-identity tests for ``SkyWindow``."""

import numpy as np
import pytest
from astropy.time import Time

from spacetimecorr import ExposureModel, SkyWindow, HealpixWindow, SkyGrid, HealpixGrid
from spacetimecorr._frames import precession_matrix, rotate


# -------------------------------------------------------------------------
# Construction / validation
# -------------------------------------------------------------------------


def test_construction_with_valid_inputs():
    win = SkyWindow(centre=[180.0, -30.0], radius=15.0)
    assert win.radius == pytest.approx(15.0)


def test_centre_is_stored_as_array():
    win = SkyWindow(centre=[180.0, -30.0], radius=15.0)
    np.testing.assert_array_almost_equal(np.asarray(win.centre), [180.0, -30.0])


@pytest.mark.parametrize("bad_ra", [-1.0, 360.0, 400.0])
def test_ra_out_of_range_raises(bad_ra):
    with pytest.raises(ValueError):
        SkyWindow(centre=[bad_ra, 0.0], radius=10.0)


@pytest.mark.parametrize("bad_dec", [-90.5, 91.0])
def test_dec_out_of_range_raises(bad_dec):
    with pytest.raises(ValueError):
        SkyWindow(centre=[0.0, bad_dec], radius=10.0)


@pytest.mark.parametrize("bad_radius", [0.0, -1.0, 180.5])
def test_radius_out_of_range_raises(bad_radius):
    with pytest.raises(ValueError):
        SkyWindow(centre=[0.0, 0.0], radius=bad_radius)


def test_centre_shape_mismatch_raises():
    with pytest.raises(TypeError):
        SkyWindow(centre=[0.0, 0.0, 0.0], radius=10.0)


# -------------------------------------------------------------------------
# Sky fraction
# -------------------------------------------------------------------------


@pytest.mark.parametrize("radius_deg", [0.5, 1.0, 10.0, 45.0, 90.0, 179.0])
def test_sky_fraction_matches_spherical_cap_formula(radius_deg):
    win = SkyWindow(centre=[0.0, 0.0], radius=radius_deg)
    expected = 0.5 * (1.0 - np.cos(np.deg2rad(radius_deg)))
    assert win.sky_fraction == pytest.approx(expected)


def test_full_sphere_sky_fraction_is_one():
    win = SkyWindow(centre=[0.0, 0.0], radius=180.0)
    assert win.sky_fraction == pytest.approx(1.0)


@pytest.mark.parametrize("radius_deg", [1.0, 30.0, 90.0])
def test_sky_fraction_in_unit_interval(radius_deg):
    win = SkyWindow(centre=[180.0, -30.0], radius=radius_deg)
    assert 0.0 < win.sky_fraction <= 1.0


# -------------------------------------------------------------------------
# Field of view
# -------------------------------------------------------------------------


def test_dec_range_is_centre_plus_minus_radius():
    assert SkyWindow(centre=[10.0, -20.0], radius=3.0).dec_range == pytest.approx((-23.0, -17.0))


def test_dec_range_is_clipped_at_the_pole():
    # The cap contains the south pole, so its lowest declination is -90.
    assert SkyWindow(centre=[10.0, -85.0], radius=10.0).dec_range == pytest.approx((-90.0, -75.0))


def test_in_fov_needs_the_whole_cap_inside(exposure_model):
    # The FoV ends at dec = 24.85: a cap at dec 22 fits with radius 2, not 4.
    assert SkyWindow(centre=[0.0, 22.0], radius=2.0).in_fov(exposure_model)
    assert not SkyWindow(centre=[0.0, 22.0], radius=4.0).in_fov(exposure_model)


def test_in_fov_takes_the_cap_in_the_epoch_frame(exposure_model):
    # Precession since 2000 raises the declination at RA 0 and lowers it at
    # RA 180, by about 0.11 deg at this epoch (2020.5). A cap reaching dec
    # 24.8 in ICRS therefore crosses the FoV edge (24.85) at RA 0 only.
    assert not SkyWindow(centre=[0.0, 22.8], radius=2.0).in_fov(exposure_model)
    assert SkyWindow(centre=[180.0, 22.8], radius=2.0).in_fov(exposure_model)


def test_sky_grid_restrict_to_fov_keeps_the_windows_in_fov(exposure_model):
    centres = np.array([
        [0.0, 22.0], [0.0, 22.0], [50.0, -85.0], [90.0, 40.0], [0.0, 22.8], [180.0, 22.8],
    ])
    grid = SkyGrid(centres=centres, radii=np.array([2.0, 4.0, 10.0, 1.0, 2.0, 2.0]))
    inside = [w.in_fov(exposure_model) for w in grid]
    assert inside == [True, False, True, False, False, True]
    kept = grid.restrict_to_fov(exposure_model)
    assert np.array_equal(kept.centres, centres[inside])
    assert np.array_equal(kept.radii, [2.0, 10.0, 2.0])


# -------------------------------------------------------------------------
# Contains
# -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "centre",
    [[0.0, 0.0], [180.0, -30.0], [359.9, 89.0], [10.0, -89.0]],
)
def test_centre_is_contained(centre):
    win = SkyWindow(centre=centre, radius=5.0)
    inside = win.contains(np.array([centre[0]]), np.array([centre[1]]))
    assert bool(inside[0])


def test_antipode_not_contained_for_small_radius():
    win = SkyWindow(centre=[0.0, 0.0], radius=10.0)
    inside = win.contains(np.array([180.0]), np.array([0.0]))
    assert not bool(inside[0])


def test_contains_returns_bool_array_of_same_shape():
    win = SkyWindow(centre=[0.0, 0.0], radius=10.0)
    ra = np.array([0.0, 5.0, 30.0])
    dec = np.array([0.0, 0.0, 0.0])
    mask = win.contains(ra, dec)
    assert mask.shape == ra.shape
    assert mask.dtype == bool


def test_contains_shape_mismatch_raises():
    win = SkyWindow(centre=[0.0, 0.0], radius=10.0)
    with pytest.raises(ValueError):
        win.contains(np.array([0.0, 1.0]), np.array([0.0]))


def _exact_contains(win, ra, dec):
    """Angular-distance test on every coordinate, with no box."""
    ra_rad, dec_rad = np.deg2rad(ra), np.deg2rad(dec)
    vec = np.stack(
        [np.cos(dec_rad) * np.cos(ra_rad), np.cos(dec_rad) * np.sin(ra_rad), np.sin(dec_rad)]
    )
    return win._center_vec @ vec >= np.cos(np.deg2rad(win.radius))


@pytest.mark.parametrize(
    "centre, radius",
    [
        ([180.0, -30.0], 1.05),
        ([0.3, 10.0], 1.05),      # box crosses RA = 0
        ([359.7, -50.0], 1.05),   # box crosses RA = 360
        ([45.0, -80.0], 1.05),    # RA half-width ~6 deg
        ([90.0, -88.9], 1.05),    # just short of the pole, RA half-width ~80 deg
        ([270.0, -89.5], 1.05),   # cap contains the south pole
        ([120.0, 20.0], 40.0),
    ],
)
@pytest.mark.parametrize("dec_sorted", [False, True])
def test_contains_matches_exact_test(rng, centre, radius, dec_sorted):
    win = SkyWindow(centre=centre, radius=radius)

    # Full sky plus a dense cloud around the window, so many coordinates
    # fall near the cap edge.
    ra_sky = rng.uniform(0.0, 360.0, 20000)
    dec_sky = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, 20000)))
    ra_near, dec_near = SkyWindow(centre=centre, radius=min(3.0 * radius, 180.0)).sample_uniform(20000, rng)
    ra = np.concatenate([ra_sky, ra_near])
    dec = np.concatenate([dec_sky, dec_near])

    if dec_sorted:
        order = np.argsort(dec)
        ra, dec = ra[order], dec[order]

    np.testing.assert_array_equal(
        win.contains(ra, dec, dec_sorted=dec_sorted), _exact_contains(win, ra, dec)
    )


# -------------------------------------------------------------------------
# sample_uniform
# -------------------------------------------------------------------------


def test_sample_uniform_returns_correct_count(rng):
    win = SkyWindow(centre=[180.0, -30.0], radius=15.0)
    ra, dec = win.sample_uniform(100, rng)
    assert ra.shape == (100,)


def test_sample_uniform_dec_shape_matches(rng):
    win = SkyWindow(centre=[180.0, -30.0], radius=15.0)
    ra, dec = win.sample_uniform(100, rng)
    assert dec.shape == ra.shape


def test_sample_uniform_zero_returns_empty(rng):
    win = SkyWindow(centre=[180.0, -30.0], radius=15.0)
    ra, dec = win.sample_uniform(0, rng)
    assert ra.size == 0


def test_sample_uniform_all_inside_window(rng):
    win = SkyWindow(centre=[180.0, -30.0], radius=15.0)
    ra, dec = win.sample_uniform(2000, rng)
    assert np.all(win.contains(ra, dec))


def test_sample_uniform_ra_in_valid_range(rng):
    win = SkyWindow(centre=[180.0, -30.0], radius=15.0)
    ra, _ = win.sample_uniform(1000, rng)
    assert np.all((ra >= 0.0) & (ra < 360.0))


def test_sample_uniform_dec_in_valid_range(rng):
    win = SkyWindow(centre=[180.0, -30.0], radius=15.0)
    _, dec = win.sample_uniform(1000, rng)
    assert np.all((dec >= -90.0) & (dec <= 90.0))


def test_sample_uniform_finite(rng):
    win = SkyWindow(centre=[180.0, -30.0], radius=15.0)
    ra, dec = win.sample_uniform(1000, rng)
    assert np.all(np.isfinite(ra)) and np.all(np.isfinite(dec))


# -------------------------------------------------------------------------
# expected_n_in_window
# -------------------------------------------------------------------------


def test_expected_n_in_window_unweighted_matches_formula():
    win = SkyWindow(centre=[180.0, -30.0], radius=15.0)
    result = win.expected_n_in_window(n_events=10_000)
    assert result == pytest.approx(10_000 * win.sky_fraction)


def test_expected_n_in_window_with_exposure_model_uses_exposure_share(exposure_model):
    win = SkyWindow(centre=[180.0, -30.0], radius=15.0)
    # The weight is the window's share of the observatory's total exposure.
    share = exposure_model.relative_window_exposure(win)
    result = win.expected_n_in_window(n_events=10_000, exposure_model=exposure_model)
    assert result == pytest.approx(10_000 * share)


def test_expected_n_in_window_matches_exposure_ratio(exposure_model):
    win = SkyWindow(centre=[180.0, -30.0], radius=15.0)
    ratio = (
        exposure_model.cumul_exposure(exposure_model.tf, win)
        / exposure_model.total_exposure()
    )
    result = win.expected_n_in_window(n_events=10_000, exposure_model=exposure_model)
    assert result == pytest.approx(10_000 * ratio, rel=1e-12)


def test_expected_n_in_window_scales_linearly_in_n_events():
    win = SkyWindow(centre=[0.0, 0.0], radius=15.0)
    a = win.expected_n_in_window(n_events=100)
    b = win.expected_n_in_window(n_events=300)
    assert b == pytest.approx(3.0 * a)


# -------------------------------------------------------------------------
# SkyGrid.expected_n_in_window
# -------------------------------------------------------------------------


GRID_CENTRES = np.array([[180.0, -30.0], [10.0, -60.0], [200.0, 50.0]])


def test_grid_expected_n_unweighted_matches_per_window():
    grid = SkyGrid(centres=GRID_CENTRES, radii=5.0)
    expected = [
        SkyWindow(centre=c, radius=5.0).expected_n_in_window(10_000)
        for c in GRID_CENTRES
    ]
    assert grid.expected_n_in_window(10_000) == pytest.approx(expected)


def test_grid_expected_n_weighted_matches_per_window(exposure_model):
    grid = SkyGrid(centres=GRID_CENTRES, radii=5.0)
    expected = [
        SkyWindow(centre=c, radius=5.0).expected_n_in_window(10_000, exposure_model)
        for c in GRID_CENTRES
    ]
    result = grid.expected_n_in_window(10_000, exposure_model)
    assert result == pytest.approx(expected)


def test_grid_expected_n_honours_per_window_radii(exposure_model):
    radii = np.array([1.0, 5.0, 10.0])
    grid = SkyGrid(centres=GRID_CENTRES, radii=radii)
    expected = [
        SkyWindow(centre=c, radius=r).expected_n_in_window(10_000, exposure_model)
        for c, r in zip(GRID_CENTRES, radii)
    ]
    assert grid.expected_n_in_window(10_000, exposure_model) == pytest.approx(expected)


def test_grid_expected_n_zero_for_never_visible_window(exposure_model):
    # dec = +50 never enters the field of view from Auger with theta_max = 60.
    grid = SkyGrid(centres=GRID_CENTRES, radii=5.0)
    result = grid.expected_n_in_window(10_000, exposure_model)
    assert result[2] == 0.0
    assert np.all(result[:2] > 0.0)


# -------------------------------------------------------------------------
# HealpixWindow
# -------------------------------------------------------------------------


@pytest.fixture
def other_epoch_model(observatory, rng):
    """An exposure model with another epoch (2010.5) than ``exposure_model``
    (2020.5)."""
    return ExposureModel(
        observatory=observatory, t0=Time("2010-01-01"), tf=Time("2011-01-01"),
        rng=rng, theta_max_deg=60.0,
    )


def to_icrs(ra_e, dec_e, model):
    """Directions in the epoch frame of ``model``, rotated to ICRS."""
    return rotate(ra_e, dec_e, precession_matrix(model.epoch_year).T)


def test_healpix_window_centre_and_solid_angle(exposure_model):
    # The healpy centre is in the epoch frame; the window gives it in ICRS.
    hp = pytest.importorskip("healpy")
    win = HealpixWindow(nside=32, ipix=5000, exposure_model=exposure_model)
    ra, dec = to_icrs(*hp.pix2ang(32, 5000, lonlat=True), exposure_model)
    assert win.centre == pytest.approx([float(ra), float(dec)], abs=1e-10)
    assert win.solid_angle == pytest.approx(4.0 * np.pi / (12 * 32**2))


@pytest.mark.parametrize("nside, ipix", [(0, 0), (32, -1), (32, 12 * 32**2)])
def test_healpix_window_invalid_inputs_raise(nside, ipix, exposure_model):
    with pytest.raises(ValueError):
        HealpixWindow(nside=nside, ipix=ipix, exposure_model=exposure_model)


def test_healpix_window_equality_by_nside_ipix_and_epoch(exposure_model, other_epoch_model):
    assert HealpixWindow(32, 7, exposure_model) == HealpixWindow(32, 7, exposure_model)
    assert HealpixWindow(32, 7, exposure_model) != HealpixWindow(32, 8, exposure_model)
    assert HealpixWindow(32, 7, exposure_model) != HealpixWindow(32, 7, other_epoch_model)


def test_healpix_window_contains_its_centre(exposure_model):
    win = HealpixWindow(nside=32, ipix=5000, exposure_model=exposure_model)
    assert win.contains(np.array([win.centre[0]]), np.array([win.centre[1]]))[0]


def test_healpix_windows_partition_the_sky(exposure_model, rng):
    """Every direction lies in exactly one pixel."""
    nside = 2
    ra = rng.uniform(0.0, 360.0, 5000)
    dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, 5000)))
    n_containing = sum(
        HealpixWindow(nside, i, exposure_model).contains(ra, dec).astype(int)
        for i in range(12 * nside**2)
    )
    assert np.all(n_containing == 1)


def test_healpix_window_contains_shape_mismatch_raises(exposure_model):
    with pytest.raises(ValueError):
        HealpixWindow(32, 0, exposure_model).contains(np.zeros(3), np.zeros(4))


def test_healpix_window_dec_range_matches_its_whole_boundary(exposure_model):
    # In the epoch frame, for every pixel, including those touching the
    # poles (0 and the last one).
    hp = pytest.importorskip("healpy")
    nside = 4
    for ipix in range(12 * nside**2):
        z = hp.boundaries(nside, ipix, step=64)[2]
        dec = np.degrees(np.arcsin(np.clip(z, -1.0, 1.0)))
        window = HealpixWindow(nside, ipix, exposure_model)
        assert window._dec_range_e == pytest.approx((dec.min(), dec.max()))


def test_healpix_expected_n_unweighted_sums_to_n_events(exposure_model):
    nside = 4
    total = sum(
        HealpixWindow(nside, i, exposure_model).expected_n_in_window(10_000)
        for i in range(12 * nside**2)
    )
    assert total == pytest.approx(10_000)


def test_healpix_expected_n_with_exposure_model_uses_exposure_share(exposure_model):
    win = HealpixWindow(nside=32, ipix=5000, exposure_model=exposure_model)
    share = exposure_model.relative_window_exposure(win)
    result = win.expected_n_in_window(10_000, exposure_model)
    assert result == pytest.approx(10_000 * share)


def test_healpix_expected_n_weighted_sums_to_n_events(exposure_model):
    """Pixels do not overlap, so their exposure shares add up to the whole
    sky, up to the error of evaluating the exposure at each pixel centre."""
    nside = 8
    total = sum(
        HealpixWindow(nside, i, exposure_model).expected_n_in_window(1.0, exposure_model)
        for i in range(12 * nside**2)
    )
    assert total == pytest.approx(1.0, abs=2e-3)


def test_healpix_window_in_fov_agrees_with_the_grid(exposure_model):
    nside = 16
    kept = HealpixGrid(exposure_model, nside=nside).restrict_to_fov().pixels
    inside = [HealpixWindow(nside, i, exposure_model).in_fov() for i in range(12 * nside**2)]
    assert np.array_equal(np.flatnonzero(inside), kept)


def test_healpix_expected_n_refuses_a_model_of_another_epoch(exposure_model, other_epoch_model):
    win = HealpixWindow(nside=32, ipix=5000, exposure_model=exposure_model)
    with pytest.raises(ValueError):
        win.expected_n_in_window(10_000, other_epoch_model)


# -------------------------------------------------------------------------
# HealpixGrid
# -------------------------------------------------------------------------


def test_healpix_grid_default_is_every_pixel_at_nside_32(exposure_model):
    grid = HealpixGrid(exposure_model)
    assert grid.nside == 32
    assert grid.epoch_year == exposure_model.epoch_year
    assert np.array_equal(grid.pixels, np.arange(12 * 32**2))


def test_healpix_grid_invalid_nside_raises(exposure_model):
    with pytest.raises(ValueError):
        HealpixGrid(exposure_model, nside=0)


def test_healpix_grid_invalid_pixels_raise(exposure_model):
    with pytest.raises(ValueError):
        HealpixGrid(exposure_model, nside=4, pixels=[0, 12 * 4**2])


def test_healpix_grid_restrict_to_fov_keeps_the_pixels_entirely_in_fov(exposure_model):
    # Points along the whole boundary of every pixel, not only its corners,
    # tested in ICRS with the public ExposureModel.in_fov.
    hp = pytest.importorskip("healpy")
    nside = 16
    ipix = np.arange(12 * nside**2)
    grid = HealpixGrid(exposure_model, nside=nside).restrict_to_fov()
    x, y, z = np.moveaxis(hp.boundaries(nside, ipix, step=16), 1, 0)   # epoch frame
    ra_e = np.degrees(np.arctan2(y, x)) % 360.0
    dec_e = np.degrees(np.arcsin(np.clip(z, -1.0, 1.0)))
    ra, dec = to_icrs(ra_e, dec_e, exposure_model)
    inside = np.all(exposure_model.in_fov(ra, dec), axis=1)
    assert np.array_equal(grid.pixels, ipix[inside])


def test_healpix_grid_indexing_builds_matching_window(exposure_model):
    grid = HealpixGrid(exposure_model, nside=16).restrict_to_fov()
    window = grid[10]
    assert isinstance(window, HealpixWindow)
    assert window.ipix == grid.pixels[10]
    assert window.epoch_year == grid.epoch_year
    assert window.centre == pytest.approx(grid.centres[10], abs=1e-10)
    assert window.solid_angle == pytest.approx(grid.solid_angle)


def test_healpix_grid_iterates_over_all_windows(exposure_model):
    grid = HealpixGrid(exposure_model, nside=8).restrict_to_fov()
    assert [w.ipix for w in grid] == list(grid.pixels)


def test_healpix_grid_pixel_of_agrees_with_window_contains(exposure_model, rng):
    grid = HealpixGrid(exposure_model, nside=8).restrict_to_fov()
    ra = rng.uniform(0.0, 360.0, 2000)
    dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, 2000)))
    pix = grid.pixel_of(ra, dec)
    for window in grid:
        assert np.array_equal(pix == window.ipix, window.contains(ra, dec))


def test_healpix_grid_index_of_gives_the_position_in_the_grid(exposure_model, rng):
    grid = HealpixGrid(exposure_model, nside=8).restrict_to_fov()
    ra = rng.uniform(0.0, 360.0, 2000)
    dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, 2000)))
    index, pix = grid.index_of(ra, dec), grid.pixel_of(ra, dec)
    in_grid = np.isin(pix, grid.pixels)
    assert np.any(in_grid) and not np.all(in_grid)
    assert np.array_equal(grid.pixels[index[in_grid]], pix[in_grid])
    assert np.all(index[~in_grid] == -1)


def test_healpix_grid_rings_are_numbered_from_the_north_pole(exposure_model):
    nside = 8
    grid = HealpixGrid(exposure_model, nside=nside)
    assert grid.rings[0] == 1 and grid.rings[-1] == 4 * nside - 1
    assert np.all(np.diff(grid.rings) >= 0)
    # A ring is a circle of constant declination in the epoch frame.
    _, dec_e = rotate(*grid.centres.T, precession_matrix(exposure_model.epoch_year))
    for ring in np.unique(grid.rings):
        assert np.ptp(dec_e[grid.rings == ring]) < 1e-9
    # Restricting the grid keeps the numbers of the full sphere.
    kept = grid.restrict_to_fov()
    assert np.array_equal(kept.rings, grid.rings[kept.pixels])


def test_healpix_grid_rings_are_iso_exposure(exposure_model):
    # The northernmost ring in the field of view, where precession changes
    # the exposure most: max/min - 1 is 8 % for an ICRS layout at this
    # epoch. In the epoch frame what is left (1e-4 here) is the uneven
    # coverage of sidereal time by a run that is not a whole number of
    # sidereal days.
    grid = HealpixGrid(exposure_model, nside=32).restrict_to_fov()
    ring = HealpixGrid(exposure_model, 32, grid.pixels[grid.rings == grid.rings.min()])
    exposure = np.array([exposure_model.relative_window_exposure(w) for w in ring])
    assert exposure.max() / exposure.min() - 1.0 < 5e-3


def test_healpix_grid_expected_n_matches_per_window(exposure_model):
    grid = HealpixGrid(exposure_model, nside=8).restrict_to_fov()
    expected = [w.expected_n_in_window(10_000, exposure_model) for w in grid]
    assert grid.expected_n_in_window(10_000, exposure_model) == pytest.approx(expected)
