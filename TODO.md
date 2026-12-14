# TODO / Deferred items

Items identified during code reviews that we have consciously chosen not to
fix right now, but which should be revisited.

## Physics / modelling

- **Flare events near the FoV edge are thinned at the wrong direction**
  The FoV is defined once, `ExposureModel.in_fov`, and only windows
  entirely inside it are analysed (`window.in_fov`, `grid.restrict_to_fov`).
  What is left is flare generation. `Flare._accumulate_events` thins each
  event with the detection probability of the reference direction (window
  or flare centre) at the event's time, not of the event's own direction.
  It keeps events the array cannot see, drops some it can, and misses the
  `cos(theta)` weighting. The physicist's check (sigma = 1 deg, cap 1.05
  deg, long flare): 0.4-1.5 % of flare events misplaced in the interior,
  4-8 % in the outermost rings inside the FoV, 17 % at dec 24; `generate()`
  without a window puts 6-20 % of events at never-visible declinations for
  centres within ~1.5 deg of the edge. Fix: thin each event at its own
  direction and time (changes results). Also decide how
  `_draw_flare_start` draws the start: it checks the centre's visibility
  only at the two endpoints, which skews short flares; uniform start or
  exposure-weighted (fixed number of detected events vs fixed flux) is a
  physics choice.

- **Declination-only exposure ignores the leftover partial sidereal day**
  The closed form for the exposure per solid angle over the run assumes
  `T_obs` is a whole number of sidereal days. With the real `t0`/`tf` there
  is a leftover partial day, during which directions whose RA crosses the
  meridian collect extra exposure, so the exact result depends weakly on RA.
  `max_norm_cumul_exposure` (per direction) keeps this term; the
  declination-only form used for whole-sky sampling drops it. The size is
  at most `1 sidereal day / T_obs`: ~3e-4 for 10 yr, but ~3% for the 1-month
  run in `sampling_diagnostic.py`. Revisit if short runs matter.

- **Whole-sky direction sampling ignores A(t)**
  `EventSample.full_sky` thins isotropic candidate directions with
  `ExposureModel.detect_directions`, keeping each one with probability
  `spatial_exposure / max over the sky`. `spatial_exposure` is the
  closed form for a constant area: the integral of `H cos(theta)` over one
  sidereal day, a function of declination only. With `A = A(t)` the
  integrand is no longer periodic, and the exposure per solid angle over
  the run,

      dE/dOmega(tf) = ∫_{t0}^{tf} H(theta_max - theta(t')) cos(theta(t')) A(t') dt'

  (`_directional_exposure_tf`), can also depend on RA: two directions at
  the same declination are in the FoV at different sidereal hours, and see
  `A(t)` at different moments. The expected counts
  (`relative_window_exposure`) use this exact value; the full-sky samples
  do not, so simulated null samples and expected counts can disagree.

  Not needed to analyse data (mock samples): there `spatial_exposure` is
  only used as a FoV test (`> 0`), which is geometric and unaffected.

  *Plan.* Computing `dE/dOmega(tf)` exactly per candidate (~0.15-0.2 s
  each, ~2e6 candidates for 1e6 events) would take days per sample.
  Instead:
  1. First measure how much `dE/dOmega(tf)` varies with RA at fixed
     declination (a few declinations, every ~10 deg in RA). If far below
     the Poisson fluctuations of a pixel, keeping the declination-only
     form is enough and only the docstring needs updating.
  2. Otherwise, compute `dE/dOmega(tf)` once at the centres of the
     nside-32 HEALPix pixels in the FoV (~10,500, ~25-35 min on one core,
     independent pixels so it parallelises) and save it to a file
     (~100 KB) with what it was computed for: `t0`, `tf`, `theta_max`,
     nside and the A(t) file. Check these on reading.
  3. Store the ratio of that value to the declination-only closed form.
     The steep fall at the FoV edge depends on declination only and is
     exact in the closed form; the ratio is smooth, so it interpolates
     well. For each candidate: closed form at its own declination times
     the ratio interpolated with `healpy.get_interp_val` (bilinear, 4
     nearest pixel centres). Check the interpolation error against the
     exact integral at directions off the grid.
  4. The same file holds the values the expected counts need at nside 32
     (`relative_window_exposure` at the pixel centres), so reading them
     from it saves one of the two passes over the A(t) steps per pixel in
     the blind search (~half its run time). Only useful if all datasets
     share a common `[t0, tf]`: `run_blind_search_mock.py` currently takes
     `t0`, `tf` from each sample.

  Also update the `spatial_exposure` docstring: it is the constant-area
  (geometric) profile, and its normalisation is no longer that of
  `norm_cumul_exposure` when `A` varies.

- **Mock events in minutes with no active cells (`dataset_stcwg_vert`)**
  `dataset_0` (and `dataset_1`, which shares its arrival times to the
  second) has 5 events, all in 2009, in minutes where the hexagon files
  give 0 cells of every type (6T5, 5T5, 4T5), outside any bad period, and
  surrounded by minutes with hundreds of cells (e.g. 2009-08-02 14:48 UTC).
  Our A(t) is 0 there, so the model gives them zero detection probability
  and a flat cumulative exposure. The production apparently did not treat
  those minutes as A = 0 (another version of the files, or a coarser time
  resolution?). Ask whoever ran it. Harmless for now (5 in ~2e5 events; it
  only breaks Lambda if two fall in the same such minute and pixel).

- **Efficiency `P` in the detection probability but not in the exposure**
  `ExposureModel.detection_probability` (and `detect_times`, which thins
  events with it) can take an efficiency `P(t)`, but the cumulative
  exposure (`norm_cumul_exposure`, `cumul_exposure`,
  `relative_window_exposure`) always assumes `P = 1`. Events thinned with
  a `P < 1` then carry exposures computed as if `P = 1`. No analysis uses a
  `P` other than 1 yet, so it has no effect now. If one is used, `P` has to
  enter the exposure integral too: piecewise constant in time it fits the
  step integral as `A(t)` does; if it depends on the direction (`theta`) it
  breaks the closed form.

- **H0 MC: the `mu` passed to the suppressed Lambda is not the skies' true
  expected count** (physicist review, 2026-11-25)
  `lambda_estimator_bounded` is exact only if the events of a pixel
  are a Poisson process of mean `mu`, uniform in exposure on `[0, eps_max]`.
  In the H0 MC (`h0_pipeline.py`), `mu` comes from the analytic model at
  the pixel centre, while the skies take their zenith angles from the
  sample (`isotropic_scrambling.py`). Two
  mismatches:
  - the sample's zenith distribution differs from the model's (e.g.
    +7.7 ± 1.6% events at theta 58-59 deg, about -2% at 50-56 deg);
  - the exposure at the pixel centre exceeds the pixel average near the
    FoV edge, by 1.6% on the outermost ring (ring 45, dec 23.3 deg).

  Measured on run `20261111_004947`: per ring, `<n>/<mu> - 1` reaches +4.9%
  (ring 45) and -1.3% (ring 127), and the MC mean of Lambda departs from the
  exact `(mu - 1 + e^-mu) / (1 - e^-mu (1 + mu))` by 0.05-0.12 standard
  deviations. The empirical null stays self-consistent as long as the data
  are analysed the same way. Decision pending: should the H0 MC reproduce
  the data's acceptance (current choice, the scrambling logic) or the
  idealised model? If kept, the "exact" properties of the suppressed Lambda
  hold only approximately in the MC.

- **Exposure-space background is not bounded to `[0, eps_max]`**
  (physicist review, 2026-11-25)
  `ExposureModel.sample_iso_cumul_exposure` (via
  `EventSample.assign_cumul_exposure`) draws the background of a window as
  a chain of exponential gaps from `eps = 0`, so it ends near
  `(n - 1) eps_max / mu`, scattering by ~`1/sqrt(mu)`, and the first event
  always sits at 0. Flare events keep their true exposures in
  `[0, eps_max]`, so a late flare can fall beyond the end of the
  background (more so with `no_overdensity`). Not checked numerically.
  Affects only the older MC scripts (`run_null`, `run_targeted_search`,
  `run_scan_*`, `run_grid_p50`, `run_compare_bg_signal`,
  `run_blind_search_null`); the H0 MC and the mock blind search compute
  every event's exposure from its time. Being addressed by those other
  methods. If the older scripts are revived: draw the background as `n`
  sorted uniforms on `[0, eps_max]` (changes results; tied to the choice
  of the Lambda null).

## Ideas for the future

- **Particle-nature weighting in the estimator**
  The estimator is currently purely statistical. Incorporating the probability
  that a cosmic ray is a neutral particle (e.g. a photon) could increase
  sensitivity. The Polish group is reportedly already working on photon
  probability weights in their method. Extending our estimator in this
  direction is a natural next step once the current pipeline is stable.

- **Finer grid of window centres in the blind search (nside 256)**
  For reference only, not planned. `run_blind_search_mock.py` centres the
  1.05 deg windows on the nside-128 HEALPix pixels in the FoV. Estimated
  per dataset (scaled from the nside-32 batch, same cost per window, which
  is set by the exposure step):

  | nside | spacing  | windows | time (cluster)   | `results.npz` |
  |-------|----------|--------:|------------------|---------------|
  | 128   | 0.46 deg | 139,520 | ~6-13 h (median ~9 h)  | ~7 MB  |
  | 256   | 0.23 deg | 558,592 | ~24-50 h (median ~35 h) | ~28 MB |

  At nside 256 the slowest datasets exceed the 48 h of the "medium"
  flavour, so each dataset would have to be split over several jobs (e.g.
  by window range). The gain: the largest distance from a flare to the
  nearest window centre drops from ~0.3 to ~0.15 deg.

- **Python 3.9 support**
  Some clusters keep Python 3.9. `pyproject.toml` declares `>=3.9` and the
  package has no 3.10-only syntax left, but it has never been tested on
  3.9: the last releases for 3.9 are about numpy 2.0, scipy 1.13 and
  astropy 6.0, and the code may use newer features of them. Before using
  such a cluster, run the tests in a `python=3.9` conda environment and
  check the scripts too.

## Current homework

- **Blind search with flares: decisions before injecting signal**
  `run_blind_search_null.py` scans a background-only full-sky sample over a
  `HealpixGrid`. Adding flares needs these decisions first:
  1. *Positions.* The old script took catalogue sources. For random
     positions: uniform in solid angle over the FoV band, or weighted by
     exposure? How many flares, and can they overlap?
  2. *Multiplicity.* The old `mu_flare = S/N * sqrt(expected_n)` used the
     bare sky fraction of a 1.05 deg cap, the same for every flare. With
     exposure, `expected_n` of the pixel holding the flare ranges from ~3
     to ~125 (nside 32, `n_total = 5e5`). Fix the S/N (so `n_flare` varies
     with position) or fix `n_flare`?
  3. *Detection thinning.* `Flare._accumulate_events` thins every candidate
     with the detection probability at the flare *centre*. Events up to a
     few sigma away are kept even when they arrive from outside the
     instantaneous FoV: 7-10% of events for 1 h flares, 0.4-7% for 1-30 d
     flares (sigma = 1 deg; the larger values near the FoV edge). The
     full-sky background uses each event's own direction. Thin flare
     events at their own direction in `generate`?
  4. *`no_overdensity` on a full-sky sample.* `inject_flare` removes its
     background events at random from the *whole sky*
     (event_sample.py:906), so `n_total` is kept but the pixel holding the
     flare gains ~`n_flare` events. In the blind search a flare is then a
     spatial *and* temporal excess, which the Poisson test also sees. A
     temporal-only signal per pixel (the meaning of `no_overdensity` in the
     targeted search) would need the removal to be local to the flare.
  5. *Flare exposure.* Flare events carry the exposure evaluated at the
     flare centre at generation time, while the background of a pixel is
     sampled for the pixel centre. `EventSample` does not store event
     times, so it cannot be re-evaluated per window. Expected to be small
     (all events of one flare shift by about the same amount); accept, or
     store times?

  Also: a flare at a random position is split between neighbouring pixels.
  At nside 32 the median S/N is ~0.81 of that of a 1.05 deg cap centred on
  the flare (worst 10%: ~0.67).

- **Effect of T_obs on signal significance**
  Produce a plot analogous to Fig. 1 of the paper comparing two scenarios:
  `(T_obs = 10 yr, flare duration = 1 day)` vs.
  `(T_obs = 1 yr,  flare duration = 1 day)`.
  As the signal fraction increases the significance should grow, but results
  must be penalised for the number of tested intervals: if `T_obs` is divided
  into 10 windows, p-values should be multiplied by 10.

- **Symbols for the cumulative exposures**
  The docstrings write the exposure as `ℰ` (`dℰ/dOmega`, `ℰ_sky`,
  `ℰ(window)`), keeping `E` for the energy in `P(E, ...)`. For now `ε(t)`
  stands for both cumulative exposures: `norm_cumul_exposure`
  (dimensionless, in [0, 1]) and `cumul_exposure` (km² sr yr). Decide
  which symbol each one should have.



## `lambda_estimator` duplicate-exposure crash in grid_p50 (fixed 2026-09-22, one loose end)

A job of the 800-cell `grid_p50` run died on the guard at statistics.py:382,
`duplicate (or non-increasing) exposure values`. Two flare events had landed
on *exactly* the same exposure, so their spacing was zero.

### Cause

`Flare._accumulate_events` rebuilt its times through `.jd`, collapsing
astropy's two-number time representation into a single float64. A Julian Date
is ~2.46e6, and a float64 only carries ~16 digits, so once the date part is
stored there are only ~9 digits left for the fraction of a day — a resolution
of 40 us. Every flare time was snapped onto that grid. Flare exposure is a
function of time alone, so two events in the same 40 us bin got identical
exposure. A flare packs many events into a short window, hence the risk went
as intensity^2 / duration and the short-duration, high-intensity cells were
the ones that died. (Background exposure is sampled directly in exposure
space, never from times, so it was never at risk.)

### Fix — both parts were needed

- **Times** (flare.py:475-482): concatenate `jd1` and `jd2` separately instead
  of going through `.jd`. Resolution 40 us -> ~5 ps. Measured on 12 flares of
  3000 events at duration 0.001 d: **19 ties -> 0**.
- **Estimator** (statistics.py:390): use `-np.expm1(-x)` instead of
  `1 - np.exp(-x)`. This was *required*, not optional: restoring the time
  precision pushes typical spacings below `x = 2**-53`, where `1 - exp(-x)`
  underflows to exactly 0.0 and Lambda becomes `+inf` — silently, because the
  duplicate guard only catches `delta <= 0`. Fixing the times alone would
  have turned a loud `ValueError` into a wrong `p_value = 0`. Verified:
  agrees with the old form to 6.5e-15 over 200 realizations, and returns
  39.41 instead of `inf` at x = 7.7e-18.

Note earlier runs are no longer bit-reproducible against the pre-fix code —
worth recording in the run metadata.

### Loose end

The tie-rate model predicted ~0.10 failing cells across the 800-cell grid and
we saw 1. Plausible as a fluctuation, but the dead job was never identified.
If it died at *long* duration the 40 us mechanism does not explain it and
there is a second cause still unfound. Recover its `(duration, intensity)`
from the Condor logs to close this properly.

## Failure handling: "too few events" is not distinguished from real errors (2026-09-30)

"Too few events in the window" and genuine bugs both raise `ValueError`,
and the two MC scripts handle that differently. Problem only; no solution
agreed yet.

### The raise sites

- `EventSample.in_window` (event_sample.py:255): `ValueError` if the
  Poisson draw gives `n_sample == 0`. `n_sample == 1` passes through.
- `lambda_estimator` (statistics.py): `RuntimeError` if exposure is
  not set; `ValueError` for `n_sample < 2`, for non-finite exposures
  (forgotten `assign_cumul_exposure`), and for duplicate exposures
  (quantisation bug, see previous section).

So `ValueError` mixes one *normal* outcome (too few events) with two
*pathologies* (a caller mistake, a numerics bug).

### How the scripts react

- `run_grid_p50.py:264` catches only `RuntimeError` and then `continue`s,
  i.e. discards the realization and draws a new one until `n_simulations`
  successes. Any `ValueError` escapes and kills the whole Condor job.
- `run_blind_search_null.py` catches only `ValueError` and records NaN for
  the window. It tells the two cases apart by the window's event count:
  `n < 2` is counted as a routine drop, while `n >= 2` is logged with its
  traceback and counted separately as a failure (a bug). `RuntimeError`
  is not caught.

### Why "too few events" is not rare

1.05 deg window, `n_total = 1e5`, Auger site:

| dec  | expected_n | P(n < 2) |
|------|-----------:|---------:|
| -35  | 15.4       | 3e-6     |
| 0    | 9.2        | 1e-3     |
| +15  | 5.1        | 4e-2     |
| +24  | 1.3        | 0.61     |
| >=28 | 0 (outside FoV) | 1   |

Negligible at the zenith, but the normal outcome across a large part of
the sky in a blind search.

### Why simply widening grid_p50's `except` is not neutral

Its loop throws away failed realizations and draws new ones, so p50 becomes
conditional on the realization being computable. For the duplicate-exposure
failures those were the high-Lambda realizations, so p50 would be biased low
with no sign of it. For too-few-events at high dec the conditioning changes
what p50 means. The narrow `except` currently makes these failures loud,
which is accidentally the safer behaviour.
