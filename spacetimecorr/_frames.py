"""Rotation between ICRS and the mean equator and equinox of an epoch."""

import erfa
import numpy as np


def precession_matrix(epoch_year: float) -> np.ndarray:
    """Matrix taking ICRS unit vectors to the mean equator and equinox of
    the Julian epoch ``epoch_year`` (years, e.g. 2014.6); IAU 2006
    precession with frame bias (``erfa.pmat06``). Its transpose is the
    inverse."""
    jd_tt = 2451545.0 + (epoch_year - 2000.0) * 365.25
    return erfa.pmat06(jd_tt, 0.0)


def rotate(ra, dec, matrix):
    """Apply ``matrix`` to the directions ``(ra, dec)`` (deg); return
    ``(ra, dec)`` (deg) with ``ra`` in [0, 360)."""
    ra_rad, dec_rad = np.radians(ra), np.radians(dec)
    cos_dec = np.cos(dec_rad)
    v = np.stack([cos_dec * np.cos(ra_rad), cos_dec * np.sin(ra_rad), np.sin(dec_rad)])
    x, y, z = np.tensordot(matrix, v, axes=1)
    ra_out = np.degrees(np.arctan2(y, x)) % 360.0
    ra_out = np.where(ra_out >= 360.0, 0.0, ra_out)  # -1e-15 % 360 gives 360.0
    dec_out = np.degrees(np.arctan2(z, np.hypot(x, y)))
    return ra_out, dec_out
