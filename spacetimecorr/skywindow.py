"""
Spherical-cap windows on the celestial sphere.

Defines :class:`SkyWindow`, a frozen geometry-only dataclass representing
a circular window (spherical cap) parameterised by a centre
``[RA_deg, Dec_deg]`` and an angular radius in degrees. The class
provides:

- containment masks (which events fall inside the cap),
- the spherical-cap sky fraction,
- uniform sampling within the cap (used by per-window event factories),
- the exposure-weighted expected event count
  (:meth:`expected_n_in_window`), which folds the directional exposure
  at the window centre into the bare sky-fraction expectation.

No exposure or event-generation state is held here — those live on
:class:`~spacetimecorr.exposure.ExposureModel` and
:class:`~spacetimecorr.event_sample.EventSample` respectively.

:class:`HealpixWindow` is the same kind of window built from one HEALPix
pixel instead of a cap. It offers the interface the exposure code reads
from a window (``centre``, ``solid_angle``, ``contains``,
``expected_n_in_window``), so either can be passed wherever a window is
expected. :class:`HealpixGrid` holds pixels at one resolution;
:meth:`HealpixGrid.restrict_to_fov` keeps those that lie entirely inside
the field of view, as :meth:`SkyGrid.restrict_to_fov` does for caps.

Directions are given and returned in ICRS. The HEALPix pixels are laid
out in the epoch frame of the exposure model they are built with (see
:mod:`spacetimecorr.exposure`). The pixels of a ring then share the same
declination in that frame, and so nearly the same exposure. What is left
is a small modulation in right ascension, from changes of the active area
during the run, and the drift of precession within the run.

This module also defines :class:`SkyGrid`, a container for ``N`` such
windows stored struct-of-arrays (``centres`` of shape ``(N, 2)`` and
``radii`` of shape ``(N,)``). Indexing a grid (``grid[i]``) materialises
an ordinary :class:`SkyWindow`, so a multi-window analysis is just the
single-window pipeline run in a loop, while leaving room to vectorise the
deterministic per-window scalars behind that boundary.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterator

import numpy as np
from dataclasses import dataclass, field

from . import _frames

if TYPE_CHECKING:
    from .exposure import ExposureModel


def _healpy():
    """Import ``healpy`` lazily, with a helpful message if it is missing.

    ``healpy`` is an optional dependency (the ``skymap`` extra), only
    needed by the HEALPix windows.
    """
    try:
        import healpy as hp
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "HEALPix windows require the optional dependency 'healpy'. "
            "Install it with `pip install healpy`."
        ) from exc
    return hp


@dataclass(frozen=True)  # NOTE: no slots=True (requires Python >= 3.10)
class SkyWindow:
    """A circular window (spherical cap) on the celestial sphere.

    Parameters
    ----------
    centre : array-like of shape (2,)
        [RA_deg, Dec_deg] in degrees, ICRS.
        RA must be in [0, 360), Dec in [-90, 90].
    radius : float
        Angular radius in degrees, in (0, 180].

    Notes
    -----
    This class is *geometry-only*. It provides selection masks, spherical-cap
    sky fraction, and uniform sampling within the cap.
    """

    centre: np.ndarray  # shape (2,) -> [RA_deg, Dec_deg]
    radius: float       # degrees

    # Cached private attributes (set in __post_init__)
    _center_vec: np.ndarray = field(init=False, repr=False, compare=False)
    _e_east: np.ndarray     = field(init=False, repr=False, compare=False)
    _e_north: np.ndarray    = field(init=False, repr=False, compare=False)
    _cos_radius: float      = field(init=False, repr=False, compare=False)
    _sky_fraction: float    = field(init=False, repr=False, compare=False)

    # -------------------------------------------------------------------------
    # Construction
    # -------------------------------------------------------------------------

    def __post_init__(self) -> None:
        # --- coerce + validate centre ---
        c = np.asarray(self.centre, dtype=float)
        if c.size != 2:
            raise TypeError("centre must be array-like with 2 elements: [RA_deg, Dec_deg].")
        c = c.reshape(2,)
        ra, dec = float(c[0]), float(c[1])

        if not (0.0 <= ra < 360.0):
            raise ValueError("RA must be in [0, 360).")
        if not (-90.0 <= dec <= 90.0):
            raise ValueError("Dec must be in [-90, 90].")

        r = float(self.radius)
        if not (0.0 < r <= 180.0):
            raise ValueError("Radius must be in (0, 180].")

        # write back coerced values into frozen dataclass
        object.__setattr__(self, "centre", c)
        object.__setattr__(self, "radius", r)

        # --- cache constants (radians, vectors, cos cut) ---
        ra_c_rad, dec_c_rad = np.deg2rad(c)
        radius_rad = np.deg2rad(r)

        center_vec = np.array(
            [
                np.cos(dec_c_rad) * np.cos(ra_c_rad),
                np.cos(dec_c_rad) * np.sin(ra_c_rad),
                np.sin(dec_c_rad),
            ],
            dtype=float,
        )

        e_east  = np.array([-np.sin(ra_c_rad), np.cos(ra_c_rad), 0.0])
        e_north = np.cross(center_vec, e_east)

        object.__setattr__(self, "_center_vec", center_vec)
        object.__setattr__(self, "_e_east", e_east)
        object.__setattr__(self, "_e_north", e_north)
        object.__setattr__(self, "_cos_radius", float(np.cos(radius_rad)))
        object.__setattr__(self, "_sky_fraction", float((1.0 - np.cos(radius_rad)) / 2.0))

    # -------------------------------------------------------------------------
    # Basic properties
    # -------------------------------------------------------------------------

    @property
    def sky_fraction(self) -> float:
        """Fraction of the full sky covered by this window (spherical cap)."""
        return self._sky_fraction

    @property
    def solid_angle(self) -> float:
        """
        Solid angle subtended by the window, in steradians::

            Omega = 4 pi * sky_fraction = 2 pi (1 - cos radius)
        """
        return 4.0 * np.pi * self._sky_fraction

    @property
    def dec_range(self) -> tuple[float, float]:
        """
        Lowest and highest declination of the cap, in degrees::

            dec_c - radius, dec_c + radius

        clipped to ``[-90, 90]``. Both are reached on the meridian through
        the centre.
        """
        dec_c = float(self.centre[1])
        return max(dec_c - self.radius, -90.0), min(dec_c + self.radius, 90.0)

    def in_fov(self, exposure_model: "ExposureModel") -> bool:
        """
        Whether the cap lies entirely inside the field of view: with its
        centre rotated to the epoch frame of ``exposure_model``, its
        declination range lies inside the declination band of the field
        of view.
        """
        _, dec_e = _frames.rotate(self.centre[0], self.centre[1], exposure_model._to_epoch)
        lo = max(float(dec_e) - self.radius, -90.0)
        hi = min(float(dec_e) + self.radius, 90.0)
        return bool(np.all(exposure_model._in_fov_epoch(np.array([lo, hi]))))

    # -------------------------------------------------------------------------
    # Geometric selection
    # -------------------------------------------------------------------------

    def contains(
        self,
        ra: np.ndarray,
        dec: np.ndarray,
        dec_sorted: bool = False,
    ) -> np.ndarray:
        """Return boolean mask selecting coordinates inside the window.

        The angular distance to the centre is only computed for the
        coordinates inside the box that encloses the cap: Dec in
        ``[dec_c - radius, dec_c + radius]`` and RA, modulo 360, within
        ``arcsin(sin radius / cos dec_c)`` of ``ra_c``. When the cap
        contains a pole the box spans all RA.

        Parameters
        ----------
        ra : np.ndarray
            Right ascension values in degrees.
        dec : np.ndarray
            Declination values in degrees.
        dec_sorted : bool, optional
            If True, ``ra`` and ``dec`` are 1-D with ``dec`` in ascending
            order, and the Dec band of the box is found by binary search
            instead of a pass over all coordinates. This is not checked:
            an unsorted ``dec`` gives a wrong mask.

        Returns
        -------
        np.ndarray of bool
            True for coordinates within the angular radius of the window centre.
        """
        ra = np.asarray(ra, dtype=float)
        dec = np.asarray(dec, dtype=float)

        if ra.shape != dec.shape:
            raise ValueError(
                f"ra and dec must have the same shape, got {ra.shape} vs {dec.shape}."
            )

        ra_flat = ra.ravel()
        dec_flat = dec.ravel()

        ra_c, dec_c = self.centre
        r = self.radius

        # The box is widened by `pad` so that rounding never drops a
        # coordinate the exact test below would keep.
        pad = 1e-9  # deg
        dec_min = dec_c - r - pad
        dec_max = dec_c + r + pad

        # --- Dec band ---
        if dec_sorted:
            lo = np.searchsorted(dec_flat, dec_min, side="left")
            hi = np.searchsorted(dec_flat, dec_max, side="right")
            idx = np.arange(lo, hi)
        else:
            idx = np.flatnonzero((dec_flat >= dec_min) & (dec_flat <= dec_max))

        # --- RA band (all RA if the cap contains a pole) ---
        if abs(dec_c) + r < 90.0:
            sin_half = np.sin(np.deg2rad(r)) / np.cos(np.deg2rad(dec_c))
            ra_half = np.rad2deg(np.arcsin(min(sin_half, 1.0))) + pad
            dra = (ra_flat[idx] - ra_c + 180.0) % 360.0 - 180.0
            idx = idx[np.abs(dra) <= ra_half]

        # --- exact test on the coordinates left in the box ---
        ra_rad  = np.deg2rad(ra_flat[idx])
        dec_rad = np.deg2rad(dec_flat[idx])

        cos_dec = np.cos(dec_rad)
        sin_dec = np.sin(dec_rad)

        sin_ra = np.sin(ra_rad)
        cos_ra = np.cos(ra_rad)

        cx, cy, cz = self._center_vec

        dots = (
            cos_dec * cos_ra * cx
            + cos_dec * sin_ra * cy
            + sin_dec * cz
        )

        mask = np.zeros(ra_flat.size, dtype=bool)
        mask[idx[dots >= self._cos_radius]] = True
        return mask.reshape(ra.shape)

    # -------------------------------------------------------------------------
    # Uniform sampling
    # -------------------------------------------------------------------------

    def sample_uniform(
        self,
        n: int,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Sample ``n`` points distributed uniformly in solid angle within the window.

        The method samples in a local frame with the cap centre at the north
        pole and then rotates to the true centre direction.  In the local
        frame, ``cos(theta_local)`` is drawn uniformly in
        ``[cos(radius), 1]`` (which gives uniform solid-angle coverage) and
        the azimuthal angle ``phi`` is drawn uniformly in ``[0, 2π)``.

        Parameters
        ----------
        n : int
            Number of points to sample.
        rng : numpy.random.Generator
            Random generator.

        Returns
        -------
        ra, dec : numpy.ndarray
            Right ascension and declination in degrees, each of shape ``(n,)``.
        """
        if n == 0:
            return np.empty(0, dtype=float), np.empty(0, dtype=float)

        # --- local-frame sampling (cap centre = north pole) ---
        cos_theta = rng.uniform(self._cos_radius, 1.0, size=n)
        phi       = rng.uniform(0.0, 2.0 * np.pi, size=n)

        sin_theta = np.sqrt(1.0 - cos_theta * cos_theta)
        x_local   = sin_theta * np.cos(phi)
        y_local   = sin_theta * np.sin(phi)
        z_local   = cos_theta

        # --- cached orthonormal frame ---
        e_east  = self._e_east
        e_north = self._e_north
        n_hat   = self._center_vec

        # --- rotate local samples into the equatorial frame ---
        x = e_east[0] * x_local + e_north[0] * y_local + n_hat[0] * z_local
        y = e_east[1] * x_local + e_north[1] * y_local + n_hat[1] * z_local
        z = e_east[2] * x_local + e_north[2] * y_local + n_hat[2] * z_local

        ra  = np.degrees(np.arctan2(y, x)) % 360.0
        dec = np.degrees(np.arcsin(np.clip(z, -1.0, 1.0)))

        return ra, dec

    # -------------------------------------------------------------------------
    # Expected event counts
    # -------------------------------------------------------------------------

    def expected_n_in_window(
        self,
        n_events: int | float,
        exposure_model: "ExposureModel | None" = None,
    ) -> float:
        """
        Expected number of events in the window.

        When an :class:`ExposureModel` is supplied, the count follows the
        share of the observatory's exposure that falls on this window::

            expected_n = n_events * ℰ(window) / ℰ_sky

        i.e. :meth:`ExposureModel.relative_window_exposure`, so windows at
        well-exposed declinations get more events and poorly-exposed ones
        fewer.  Both exposures run over the full interval ``[t0, tf]``.
        ``ℰ(window)`` is evaluated at the window centre (see
        :meth:`ExposureModel.cumul_exposure`), so over a full-sky tiling the
        counts sum to ``n_events`` only approximately.

        If no exposure model is provided, all directions are weighted
        equally and the formula reduces to::

            expected_n = n_events * sky_fraction

        Parameters
        ----------
        n_events : int or float
            Total number of events in the full sky.
        exposure_model : ExposureModel or None, optional
            If provided, weights the result by
            ``exposure_model.relative_window_exposure(self)``.  If ``None``
            (default), assumes uniform full-sky exposure.

        Returns
        -------
        float
            Expected number of events in the window.
        """
        if exposure_model is None:
            return float(n_events) * self._sky_fraction

        return float(n_events) * exposure_model.relative_window_exposure(self)


@dataclass(frozen=True)
class HealpixWindow:
    """One HEALPix pixel used as a window on the celestial sphere.

    Parameters
    ----------
    nside : int
        HEALPix resolution. All ``12 nside^2`` pixels have the same solid
        angle, ``4 pi / (12 nside^2)`` sr.
    ipix : int
        Pixel index in RING ordering, in ``[0, 12 nside^2)``.
    exposure_model : ExposureModel
        The pixel is laid out in its epoch frame.

    Attributes
    ----------
    epoch_year : float
        Epoch of the frame the pixel is laid out in (see
        :mod:`spacetimecorr.exposure`). Windows are equal when ``nside``,
        ``ipix`` and ``epoch_year`` are.
    centre : np.ndarray
        ``[RA_deg, Dec_deg]`` of the pixel centre, ICRS.
    solid_angle : float
        Solid angle of the pixel, in sr.
    """

    nside: int
    ipix: int
    exposure_model: "ExposureModel" = field(repr=False, compare=False)

    # Set in __post_init__
    epoch_year: float = field(init=False)
    centre: np.ndarray = field(init=False, compare=False)              # [RA_deg, Dec_deg], ICRS
    solid_angle: float = field(init=False, repr=False, compare=False)  # sr

    def __post_init__(self) -> None:
        hp = _healpy()
        nside = int(self.nside)
        ipix = int(self.ipix)

        if not hp.isnsideok(nside):
            raise ValueError(f"nside={self.nside} is not a valid HEALPix resolution.")
        npix = hp.nside2npix(nside)
        if not (0 <= ipix < npix):
            raise ValueError(f"ipix must be in [0, {npix}) for nside={nside}; got {self.ipix}.")

        ra_e, dec_e = hp.pix2ang(nside, ipix, lonlat=True)
        ra, dec = _frames.rotate(ra_e, dec_e, self.exposure_model._to_epoch.T)

        object.__setattr__(self, "nside", nside)
        object.__setattr__(self, "ipix", ipix)
        object.__setattr__(self, "epoch_year", self.exposure_model.epoch_year)
        object.__setattr__(self, "centre", np.array([float(ra), float(dec)]))
        object.__setattr__(self, "solid_angle", float(hp.nside2pixarea(nside)))

    @property
    def _dec_range_e(self) -> tuple[float, float]:
        """
        Lowest and highest declination of the pixel in the epoch frame, in
        degrees: those of its bottom and top corners, which are always its
        extremes.
        """
        z = _healpy().boundaries(self.nside, self.ipix, step=1)[2]  # corners N, W, S, E
        dec = np.degrees(np.arcsin(np.clip(z, -1.0, 1.0)))
        return float(dec[2]), float(dec[0])

    def in_fov(self) -> bool:
        """
        Whether the pixel lies entirely inside the field of view of its
        exposure model: its declination range in the epoch frame lies
        inside the declination band of the field of view.
        """
        dec_range = np.array(self._dec_range_e)
        return bool(np.all(self.exposure_model._in_fov_epoch(dec_range)))

    def contains(self, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
        """Return a boolean mask, True for coordinates (deg, ICRS) inside
        this pixel."""
        ra = np.asarray(ra, dtype=float)
        dec = np.asarray(dec, dtype=float)

        if ra.shape != dec.shape:
            raise ValueError(
                f"ra and dec must have the same shape, got {ra.shape} vs {dec.shape}."
            )

        ra_e, dec_e = _frames.rotate(ra, dec, self.exposure_model._to_epoch)
        return _healpy().ang2pix(self.nside, ra_e, dec_e, lonlat=True) == self.ipix

    def expected_n_in_window(
        self,
        n_events: int | float,
        exposure_model: "ExposureModel | None" = None,
    ) -> float:
        """
        Expected number of events in the pixel.

        Same as :meth:`SkyWindow.expected_n_in_window`::

            expected_n = n_events * ℰ(pixel) / ℰ_sky

        with ``ℰ(pixel)`` from the exposure at the pixel centre, or
        ``n_events * solid_angle / 4 pi`` if no exposure model is given.
        ``exposure_model`` must have the epoch of the pixel's own model.
        """
        if exposure_model is None:
            return float(n_events) * self.solid_angle / (4.0 * np.pi)

        if exposure_model.epoch_year != self.epoch_year:
            raise ValueError(
                f"The pixel is laid out in the frame of epoch {self.epoch_year}, "
                f"the exposure model works in that of {exposure_model.epoch_year}."
            )
        return float(n_events) * exposure_model.relative_window_exposure(self)


class SkyGrid:
    """A collection of ``N`` spherical-cap windows.

    Parameters
    ----------
    centres : array-like of shape (N, 2)
        One ``[RA_deg, Dec_deg]`` per window, ICRS. RA in ``[0, 360)``,
        Dec in ``[-90, 90]``.
    radii : float or array-like of shape (N,)
        Angular radius in degrees, in ``(0, 180]``. A scalar is
        broadcast to all ``N`` windows (the common case for a uniform
        tiling or a fixed search radius).

    Notes
    -----
    Storage is *struct-of-arrays*: the grid keeps only the raw ``centres``
    and ``radii`` arrays, never any :class:`SkyWindow` objects. This keeps
    construction cheap for large grids, keeps memory flat across a long
    loop (each window is freed once its iteration ends), and leaves the
    door open to vectorising the deterministic per-window scalars
    (sky fraction, expected counts, containment) behind this boundary
    without changing the public API.

    Usage mirrors indexing an array: ``grid[i]`` builds and returns a
    fresh :class:`SkyWindow`, so a multi-window analysis is just the
    existing single-window pipeline run in a loop::

        grid = SkyGrid(centres, radii)
        for window in grid:
            sample = EventSample.in_window(window=window, ...)
            sample.assign_cumul_exposure(window=window, ...)
            lam = lambda_estimator(sample)

    Validation mirrors :class:`SkyWindow` so that a window obtained via
    ``grid[i]`` is indistinguishable from one built directly.
    """

    # -------------------------------------------------------------------------
    # Construction
    # -------------------------------------------------------------------------

    def __init__(self, centres: np.ndarray, radii: float | np.ndarray):
        # --- coerce + validate centres ---
        c = np.asarray(centres, dtype=float)
        if c.ndim != 2 or c.shape[1] != 2:
            raise ValueError(
                f"centres must have shape (N, 2) -> [RA_deg, Dec_deg]; got {c.shape}."
            )
        n = c.shape[0]
        if n == 0:
            raise ValueError("centres must contain at least one window.")

        ra = c[:, 0]
        dec = c[:, 1]
        if np.any((ra < 0.0) | (ra >= 360.0)):
            raise ValueError("All RA values must be in [0, 360).")
        if np.any((dec < -90.0) | (dec > 90.0)):
            raise ValueError("All Dec values must be in [-90, 90].")

        # --- coerce + validate radii (scalar broadcasts) ---
        r = np.asarray(radii, dtype=float)
        if r.ndim == 0:
            r = np.full(n, float(r))
        else:
            r = r.reshape(-1)
            if r.shape[0] != n:
                raise ValueError(
                    f"radii must be a scalar or have shape (N,) with N={n}; "
                    f"got shape {r.shape}."
                )
        if np.any((r <= 0.0) | (r > 180.0)):
            raise ValueError("All radii must be in (0, 180].")

        self._centres = c
        self._radii = r

    @classmethod
    def from_arrays(
        cls,
        centres: np.ndarray,
        radii: float | np.ndarray,
    ) -> "SkyGrid":
        """
        Build a grid from explicit centre and radius arrays.

        Named factory parallel to the
        :class:`~spacetimecorr.event_sample.EventSample` constructors;
        equivalent to ``SkyGrid(centres, radii)``.

        Parameters
        ----------
        centres : array-like of shape (N, 2)
            One ``[RA_deg, Dec_deg]`` per window.
        radii : float or array-like of shape (N,)
            Angular radius/radii in degrees; a scalar broadcasts to all
            windows.

        Returns
        -------
        SkyGrid
        """
        return cls(centres=centres, radii=radii)

    # -------------------------------------------------------------------------
    # Container protocol
    # -------------------------------------------------------------------------

    def __len__(self) -> int:
        return self._centres.shape[0]

    def __getitem__(self, index: int | slice | np.ndarray) -> "SkyWindow | SkyGrid":
        """
        Index the grid like an array.

        - An integer returns the corresponding :class:`SkyWindow`,
          freshly built from the stored ``centres``/``radii`` and ready
          to drop into the existing single-window pipeline.
        - A slice or an array of indices returns a new :class:`SkyGrid`
          sub-grid.

        Notes
        -----
        The grid stores no window objects: each integer index builds and
        returns a new :class:`SkyWindow`. Bind it once per iteration
        (``for window in grid`` or ``window = grid[i]``) and reuse that
        reference — passing the same ``window`` to several callers does
        not rebuild it. Only re-indexing the grid (``grid[i]`` again)
        constructs another instance. This keeps memory flat across a long
        loop, since each window is freed once the iteration that built it
        ends.
        """
        if isinstance(index, (int, np.integer)):
            i = int(index)
            if i < 0:
                i += len(self)
            if not (0 <= i < len(self)):
                raise IndexError(
                    f"window index {index} out of range for grid of size {len(self)}."
                )
            return SkyWindow(centre=self._centres[i], radius=float(self._radii[i]))

        # slice / fancy index -> sub-grid
        return SkyGrid(centres=self._centres[index], radii=self._radii[index])

    def __iter__(self) -> Iterator["SkyWindow"]:
        for i in range(len(self)):
            yield self[i]  # type: ignore[misc]

    def __repr__(self) -> str:
        return f"SkyGrid(n_windows={len(self)})"

    # -------------------------------------------------------------------------
    # Array accessors
    # -------------------------------------------------------------------------

    @property
    def centres(self) -> np.ndarray:
        """Window centres, shape ``(N, 2)`` -> ``[RA_deg, Dec_deg]``."""
        return self._centres

    @property
    def radii(self) -> np.ndarray:
        """Window radii in degrees, shape ``(N,)``."""
        return self._radii

    # -------------------------------------------------------------------------
    # Vectorised deterministic per-window scalars
    # -------------------------------------------------------------------------

    @property
    def sky_fraction(self) -> np.ndarray:
        """Per-window full-sky fraction (spherical cap), shape ``(N,)``.

        Vectorised counterpart of :attr:`SkyWindow.sky_fraction`:
        ``(1 - cos(radius)) / 2`` evaluated over all radii at once.
        """
        return (1.0 - np.cos(np.deg2rad(self._radii))) / 2.0

    @property
    def dec_range(self) -> tuple[np.ndarray, np.ndarray]:
        """Lowest and highest declination of every cap, in degrees, each of
        shape ``(N,)``: vectorised :attr:`SkyWindow.dec_range`."""
        dec_c = self._centres[:, 1]
        return (
            np.maximum(dec_c - self._radii, -90.0),
            np.minimum(dec_c + self._radii, 90.0),
        )

    def restrict_to_fov(self, exposure_model: "ExposureModel") -> "SkyGrid":
        """New grid with only the caps that lie entirely inside the field of
        view: vectorised :meth:`SkyWindow.in_fov`."""
        _, dec_e = _frames.rotate(
            self._centres[:, 0], self._centres[:, 1], exposure_model._to_epoch
        )
        lo = np.maximum(dec_e - self._radii, -90.0)
        hi = np.minimum(dec_e + self._radii, 90.0)
        return self[exposure_model._in_fov_epoch(lo) & exposure_model._in_fov_epoch(hi)]

    def expected_n_in_window(
        self,
        n_events: int | float,
        exposure_model: "ExposureModel | None" = None,
    ) -> np.ndarray:
        """
        Expected event count in each window, shape ``(N,)``.

        Mirrors :meth:`SkyWindow.expected_n_in_window` for every window.
        With no exposure model the result is ``n_events * sky_fraction``;
        with one, each window takes its share of the observatory's total
        exposure (see
        :meth:`ExposureModel.relative_window_exposure`).

        Notes
        -----
        Currently delegates per window (the exposure weight loops over
        centres). It is exposed here as a single ``(N,)`` array so the
        weighting can be vectorised later without changing callers.
        """
        if exposure_model is None:
            return float(n_events) * self.sky_fraction

        weights = np.array(
            [
                exposure_model.relative_window_exposure(
                    SkyWindow(centre=c, radius=r)
                )
                for c, r in zip(self._centres, self._radii)
            ],
            dtype=float,
        )
        return float(n_events) * weights


class HealpixGrid:
    """A collection of HEALPix pixels at resolution ``nside``.

    Parameters
    ----------
    exposure_model : ExposureModel
        The pixels are laid out in its epoch frame, so that the pixels of
        a ring have nearly the same exposure (see the module docstring).
    nside : int, optional
        HEALPix resolution, RING ordering. Defaults to 32: pixels of
        ~3.4 deg², about the area of a cap of radius 1.05 deg.
    pixels : array-like of int, optional
        RING indices of the pixels to hold. Defaults to all
        ``12 nside^2`` pixels.

    Notes
    -----
    Only the indices and centres of the pixels are stored; ``grid[i]``
    builds the :class:`HealpixWindow` of the ``i``-th one.

    The pixels entirely inside the field of view, with all events
    assigned to their pixel at once instead of filtering the sample once
    per window::

        grid = HealpixGrid(exposure_model, nside=32).restrict_to_fov()
        index = grid.index_of(sample.ra, sample.dec)
        for i, window in enumerate(grid):
            subsample = sample.select_subsample(window, mask=index == i)
    """

    def __init__(
        self,
        exposure_model: "ExposureModel",
        nside: int = 32,
        pixels: np.ndarray | None = None,
    ):
        hp = _healpy()
        nside = int(nside)
        if not hp.isnsideok(nside):
            raise ValueError(f"nside={nside} is not a valid HEALPix resolution.")

        npix = hp.nside2npix(nside)
        if pixels is None:
            ipix = np.arange(npix)
        else:
            ipix = np.asarray(pixels, dtype=int).reshape(-1)
            if np.any((ipix < 0) | (ipix >= npix)):
                raise ValueError(f"pixels must be in [0, {npix}) for nside={nside}.")
        ra_e, dec_e = hp.pix2ang(nside, ipix, lonlat=True)
        ra, dec = _frames.rotate(ra_e, dec_e, exposure_model._to_epoch.T)

        self._model = exposure_model
        self._nside = nside
        self._pixels = ipix
        self._centres = np.column_stack((ra, dec))

    # -------------------------------------------------------------------------
    # Container protocol
    # -------------------------------------------------------------------------

    def __len__(self) -> int:
        return self._pixels.size

    def __getitem__(self, index: int) -> HealpixWindow:
        """The :class:`HealpixWindow` of the ``index``-th kept pixel."""
        return HealpixWindow(self._nside, int(self._pixels[index]), self._model)

    def __iter__(self) -> Iterator[HealpixWindow]:
        for i in range(len(self)):
            yield self[i]

    def __repr__(self) -> str:
        return (
            f"HealpixGrid(nside={self._nside}, epoch_year={self.epoch_year}, "
            f"n_windows={len(self)})"
        )

    # -------------------------------------------------------------------------
    # Array accessors
    # -------------------------------------------------------------------------

    @property
    def nside(self) -> int:
        """HEALPix resolution."""
        return self._nside

    @property
    def epoch_year(self) -> float:
        """Epoch of the frame the pixels are laid out in (see
        :mod:`spacetimecorr.exposure`)."""
        return self._model.epoch_year

    @property
    def pixels(self) -> np.ndarray:
        """RING indices of the pixels, shape ``(N,)``."""
        return self._pixels

    @property
    def centres(self) -> np.ndarray:
        """Pixel centres, shape ``(N, 2)`` -> ``[RA_deg, Dec_deg]``, ICRS."""
        return self._centres

    @property
    def solid_angle(self) -> float:
        """Solid angle of every pixel, in sr."""
        return float(_healpy().nside2pixarea(self._nside))

    @property
    def rings(self) -> np.ndarray:
        """Ring of every pixel, numbered from 1 at the north pole as in
        healpy, shape ``(N,)``. The pixels of a ring have nearly the same
        exposure (see the module docstring)."""
        # The centres of a ring share their declination in the epoch frame.
        hp = _healpy()
        _, dec_all = hp.pix2ang(self._nside, np.arange(hp.nside2npix(self._nside)), lonlat=True)
        _, dec = hp.pix2ang(self._nside, self._pixels, lonlat=True)
        dec_rings = np.unique(dec_all)                      # south to north
        return dec_rings.size - np.searchsorted(dec_rings, dec)

    @property
    def _dec_range_e(self) -> tuple[np.ndarray, np.ndarray]:
        """Lowest and highest declination of every pixel in the epoch frame,
        in degrees, each of shape ``(N,)``: vectorised
        :attr:`HealpixWindow._dec_range_e`."""
        z = _healpy().boundaries(self._nside, self._pixels, step=1)[:, 2, :]  # N, W, S, E
        dec = np.degrees(np.arcsin(np.clip(z, -1.0, 1.0)))
        return dec[:, 2], dec[:, 0]

    def restrict_to_fov(self) -> "HealpixGrid":
        """New grid with only the pixels that lie entirely inside the field
        of view of the exposure model: vectorised
        :meth:`HealpixWindow.in_fov`."""
        lo, hi = self._dec_range_e
        inside = self._model._in_fov_epoch(lo) & self._model._in_fov_epoch(hi)
        return HealpixGrid(self._model, self._nside, self._pixels[inside])

    # -------------------------------------------------------------------------
    # Event assignment and expected counts
    # -------------------------------------------------------------------------

    def pixel_of(self, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
        """RING index of the pixel containing each direction (deg, ICRS).

        Directions falling in a dropped pixel get an index that matches
        no window of the grid.
        """
        ra = np.asarray(ra, dtype=float)
        dec = np.asarray(dec, dtype=float)
        if ra.shape != dec.shape:
            raise ValueError(
                f"ra and dec must have the same shape, got {ra.shape} vs {dec.shape}."
            )
        ra_e, dec_e = _frames.rotate(ra, dec, self._model._to_epoch)
        return _healpy().ang2pix(self._nside, ra_e, dec_e, lonlat=True)

    def index_of(self, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
        """Position in the grid (``grid[i]``) of the pixel containing each
        direction (deg, ICRS); -1 for the directions in no pixel of the
        grid."""
        position = np.full(_healpy().nside2npix(self._nside), -1)
        position[self._pixels] = np.arange(self._pixels.size)
        return position[self.pixel_of(ra, dec)]

    def expected_n_in_window(
        self,
        n_events: int | float,
        exposure_model: "ExposureModel | None" = None,
    ) -> np.ndarray:
        """
        Expected event count in each window, shape ``(N,)``.

        :meth:`HealpixWindow.expected_n_in_window` evaluated for every
        window of the grid.
        """
        return np.array(
            [window.expected_n_in_window(n_events, exposure_model) for window in self],
            dtype=float,
        )
