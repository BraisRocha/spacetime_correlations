# Broken by the review-A fixes

Temporary list of things that stopped working because of the fixes from the
deep review A (sky and statistics, 2026-11-25). They are left broken on
purpose and will be fixed later. Delete an entry when it is
fixed, and this file when it is empty.

## Epoch frame for precession: regenerate the results (2026-12-10)

The package (steps 1-3) and the scripts of the H0 MC, the blind searches
and their plots (step 4) are updated. `ExposureModel` rotates every ICRS
direction to the mean equator of `epoch_year`, and the HEALPix grids are laid
out in that frame. Everything public is ICRS. Results change: the pixels move
on the sky by up to 0.19°, and 11.6 % of the events of dataset_2 change
pixel. **Regenerate the H0 skies and the blind searches** with the new code
(the cluster's copy of the package must be updated with the scripts), and
never combine an H0 null from the old code with data analysed by the new one.

Also changed by step 4:

- The FoV cut is now `restrict_to_fov()` everywhere (all four corners
  inside). In `run_blind_search_mock_linexp.py` and `mocksamples_diagnosis.py`
  this adds ring 45 (8512 → 8640 pixels), and in
  `run_blind_search_mock_nside8.py` ring 12 (496 → 528 windows); the old cut
  was stricter than needed.
- `results.npz` of `run_blind_search_null.py`, linexp, nside8 and
  `isotropic_sky_pvalues.py` now cover all `12 nside²` pixels (0 or NaN
  outside the FoV), and `n_edge` counts every pixel not inside the FoV.
  Old and new result files do not line up.

- `skies.npz` of `h0_pipeline.py` and `results.npz` of
  `run_blind_search_mock.py` record `epoch_year` and `nside`, and
  `mc_pvalues_blind_search.py` refuses a pair that does not share them, or
  files made before the fix.

## Marginal Lambda replaced by `lambda_sf`: not yet run (2026-12-14)

The removed `lambda_marginal_*` p-values were replaced by `lambda_sf(Lambda, n)`
(Gamma(n-1, 1) given the window's n). This changes results. The scripts compile
but have not been run since. Run them once, and check that they finish and that
their plots are made:

- `scripts/montecarlo/`: `run_null.py`, `run_scan_intensity.py`,
  `run_scan_correlation.py`, `run_compare_bg_signal.py`, `run_grid_p50.py`
  (and the Condor job in `condor/grid_p50/`), `run_targeted_search.py`,
  `run_blind_search_null.py`
- `scripts/plots/`: `plot_null.py`, `plot_compare_bg_signal.py`,
  `plot_scan_correlation.py`, `plot_scan_intensity.py`, `plot_scan_tobs.py`
- `scripts/analysis/mocksamples/`: `run_blind_search_mock_nside8.py`,
  `run_blind_search_mock_linexp.py`

Output files changed:
- `run_null` no longer saves `p_values_marginal`;
- `run_scan_intensity` also saves `n_sample_bkg` and `n_sample_flare`.

Old and new output files have the same keys, and nothing records which null
was used. Never mix runs from before and after this change in one folder:
`merge_grid_pvalues` would merge `grid_p50` jobs of both kinds into one grid
without noticing.

Disabled until a threshold given n is worked out: the 3σ/5σ lines in
`plot_scan_intensity` and `plot_scan_tobs`, and the σ at the Λ quantiles in
`plot_compare_bg_signal` and `plot_scan_correlation`.
