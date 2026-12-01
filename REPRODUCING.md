# Reproduce the numerical results

Run commands from the repository root after following the [environment setup](../README.md). The archived numerical evidence is independent of the LaTeX source of the manuscript.

## Evidence and case design

Each flow supplies two chronological blocks crossed with gaps of 2, 8 and 20 missing frames. Within each of the six cells, there are 64 windows of 32 target particles and 16 continuously visible reference tracks. Each case has 384 windows and 12,288 identity decisions. Different windows can reuse particles, frames or both. The two observed target flanks have 11 samples each. The position noise scale is 2.5% of the old-boundary nearest-neighbor spacing.

[reproduction_manifest.json](reproduction_manifest.json) identifies the exact archived code and SHA-256 hashes, eight primary cases, original and expanded weight files, case-wise kinematic winners, and paired input and prediction arrays. Historical commit hashes identify states of the study's internal provenance. The published snapshot can be verified without that Git history. The manifest's `--write` option is for reconstructing the manifest from the original archival Git history. For public verification, run the default command.

```sh
python -B manuscript_cycle/reproduction_manifest.py
python -B -c 'from verify_targeted_cycle import RUN, verify; print(verify(RUN)["count_rows_recomputed"])'
```

The audit regenerates anonymous windows from the derived coordinates, verifies the prediction and scoring separation, and recomputes exact compatibility selections, repairs and introduced errors from the archived predictions. The counts are in the following files:

- [Paired counts by flow, time block and missing-frame count](../runs/targeted-ring-risk/paired_counts.csv)
- [Matched-edit comparisons](../runs/targeted-ring-risk/equal_coverage.csv)
- [Whole-field method totals](../runs/targeted-ring-risk/method_totals.csv)

## Two additional MHD cases

The separately [recorded protocol](confirmation_plan.md) fixed the previously trained expected-gain decoder before either member was scored. Per member, the `confirmation/` folders contain the source and decision hashes, 32-column assignments and separate scoring truth, block-by-gap counts, and summaries. The two whole-field net gains against their respective kinematic winners are +339 and +321. The two cases give block gains of +179/+160 and +177/+144.

```sh
python -B manuscript_cycle/confirmation_check.py
python -B manuscript_cycle/confirmation_check.py --replay manuscript_cycle/build/confirmation_replay
```

The replay requires a fresh output directory. It regenerates the classical and graph costs, candidate cycles, assignments and counts from derived coordinates and frozen weights. To replay an original case, use a disposable copy. Move that case's output folder out of `runs/targeted-ring-risk/holdout/` within the copy and run `python -B targeted_cycle_study.py evaluate <case>`, using one of the eight original case keys listed in the manifest. The evaluator refuses to replace an existing scored case.

## Controls and figures

The scripts below can recreate the control CSVs and the manuscript figures. Some regenerate costly per-window intermediate computations. Commands that recreate CSVs are best run in a separate disposable copy so archived CSV bytes remain available for verification.

```sh
python -B manuscript_cycle/published_reconnection.py
python -B manuscript_cycle/scientific_controls.py --workers 1
python -B manuscript_cycle/velocity_increment.py
python -B manuscript_cycle/native_increment.py
python -B manuscript_cycle/confirmation_sensitivity.py --check
python -B manuscript_cycle/marginal_readout.py --check
python -B manuscript_cycle/make_figures.py
```

The same-network marginal readout uses the frozen model and replaces the count score with the sum of auxiliary edge probability differences. The stratified baseline independently chooses the strongest kinematic rule in each time-by-gap cell. The newer physical diagnostic uses centered differences of clean numerical tracer positions to define reference velocity increments. All three checks are retrospective. See [native increment data](native_increment.csv), [scoring control](marginal_readout.csv) and [stratified comparison](confirmation_sensitivity.csv).

## Regenerate inputs or retrain

[Data provenance](../DATA_SOURCES.md) describes the raw input sources and licensing. The field preparation entry points are `fetch_shear_expanded.py`, `fetch_mhd_expanded.py`, `fetch_mhd_flatiron_ranges.py`, `publish_mhd_expanded.py` and `simulate_stress_reserves.py`. Public source downloads and HDF5 processing require network access and additional libraries used by the applicable preparation script.

The expanded network used source-grouped development packets from 25 opened sources. The later risk calibration included six further development sources. The published snapshot contains the fitted weights and archived calibration forecasts. Full retraining also requires the historical development feature packets and earlier baseline inputs, some of which must be regenerated from upstream data. The `prepare` and `freeze` commands in `expanded_cycle_study.py` and `targeted_cycle_study.py` document the fitting stages.
