"""
spacetimecorr
=============

Tools for simulating and analysing spatiotemporal correlations in
ultra-high-energy cosmic-ray (UHECR) arrival directions.

The package exposes:

- ``Observatory`` / ``ExposureModel``
    The observatory and its exposure.
- ``SkyWindow`` / ``HealpixWindow`` / ``SkyGrid`` / ``HealpixGrid``
    Sky windows (caps and HEALPix pixels) and grids of them.
- ``EventSample`` / ``Flare``
    Event-level data containers and flare generators.
- ``RNGManager``
    Reproducible, named random-number streams.
- ``lambda_*`` / ``lambda_estimator`` / ``empirical_pvalue``
    The Lambda statistic, its null distribution, and empirical p-values.
- ``fisher_*``
    Fisher's method for combining independent p-values.
- ``poisson_mid_sigma`` / ``pvalue_to_sigma`` / ``sigma_to_pvalue``
    Significance conversion utilities.

Input and output (reading the active area and mock samples, run
directories, metadata, loggers) are in the ``spacetimecorr.io``
subpackage, imported separately.

Recommended usage
-----------------
Import the package as ``stc`` in scripts and notebooks::

    import spacetimecorr as stc
"""

from .observatory import Observatory
from .skywindow import SkyWindow, HealpixWindow, SkyGrid, HealpixGrid
from .exposure import ExposureModel
from .event_sample import EventSample
from .flare import Flare
from .statistics import (
    lambda_pdf,
    lambda_cdf,
    lambda_sf,
    lambda_logsf,
    lambda_sigma,
    lambda_rvs,
    lambda_estimator,
    lambda_estimator_bounded,
    fisher_statistic,
    fisher_logsf,
    fisher_sf,
    fisher_sigma,
    fisher_equal_pvalue,
    fisher_equal_sigma,
    empirical_pvalue,
    pvalue_to_sigma,
    sigma_to_pvalue,
    poisson_mid_pvalue,
    poisson_mid_sigma,
)
from .rng import RNGManager

__all__ = [
    "Observatory",
    "SkyWindow",
    "HealpixWindow",
    "SkyGrid",
    "HealpixGrid",
    "ExposureModel",
    "EventSample",
    "Flare",
    "RNGManager",
    "lambda_pdf",
    "lambda_cdf",
    "lambda_sf",
    "lambda_logsf",
    "lambda_sigma",
    "lambda_rvs",
    "lambda_estimator",
    "lambda_estimator_bounded",
    "fisher_statistic",
    "fisher_logsf",
    "fisher_sf",
    "fisher_sigma",
    "fisher_equal_pvalue",
    "fisher_equal_sigma",
    "empirical_pvalue",
    "pvalue_to_sigma",
    "sigma_to_pvalue",
    "poisson_mid_pvalue",
    "poisson_mid_sigma",
]
