import astropy.units as u
import numpy as np
from astropy.coordinates import FK5, SkyCoord
from astropy.time import Time

from spacetimecorr._frames import precession_matrix, rotate

EPOCH = 2014.6


def _random_directions(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    ra = rng.uniform(0.0, 360.0, n)
    dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n)))
    return ra, dec


def test_precession_matrix_is_a_rotation():
    m = precession_matrix(EPOCH)
    np.testing.assert_allclose(m @ m.T, np.eye(3), atol=1e-14)
    assert np.isclose(np.linalg.det(m), 1.0)


def test_rotate_and_back_returns_the_direction():
    m = precession_matrix(EPOCH)
    ra, dec = _random_directions()
    ra_back, dec_back = rotate(*rotate(ra, dec, m), m.T)
    d_ra = (ra_back - ra + 180.0) % 360.0 - 180.0
    np.testing.assert_allclose(d_ra * np.cos(np.radians(dec)), 0.0, atol=1e-10)
    np.testing.assert_allclose(dec_back, dec, atol=1e-10)


def test_rotate_matches_astropy_fk5():
    ra, dec = _random_directions()
    ra_e, dec_e = rotate(ra, dec, precession_matrix(EPOCH))
    fk5 = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs").transform_to(
        FK5(equinox=Time(EPOCH, format="jyear"))
    )
    ours = SkyCoord(ra=ra_e * u.deg, dec=dec_e * u.deg, frame=fk5.frame)
    assert np.max(ours.separation(fk5).arcsec) < 0.1


def test_rotate_ra_is_below_360_at_ra_zero():
    m = precession_matrix(EPOCH)
    dec_e = np.linspace(-89.0, 89.0, 1001)
    ra_i, dec_i = rotate(np.zeros_like(dec_e), dec_e, m.T)
    ra_e, _ = rotate(ra_i, dec_i, m)
    assert np.all((ra_e >= 0.0) & (ra_e < 360.0))
