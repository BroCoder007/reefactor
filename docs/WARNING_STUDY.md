# Seven-day CoralWatch warnings on the Great Barrier Reef

Can waves and ocean transport improve a seven-day warning for a survey of hard corals?
The study compares models on the same survey IDs. The primary outcome is the
[CoralWatch potential-bleaching flag](https://coralwatch.org/new-coralwatch-interactive-data-map/).
It describes a chart survey. It cannot determine bleaching onset or mortality.

## What we measured on 13 December 2026

We selected a small southern area using survey availability and ran a temporal pilot
on [NOAA CoralTemp and DHW](https://coralreefwatch.noaa.gov/product/5km/index.php).
Four 0.25° cells retained both fields over 1,637 UTC days in January 2021 through
June 2025. The PacIOOS mirror lacked 30 January, 4–6 July and 25 July 2024.
The configuration lists those dates. The ledger rejects any example crossing a
gap, including one in a forecast target. No missing day was interpolated.

| Partition | Surveys | Flags | Cell-date histories | Cells | 1° blocks |
|---|---:|---:|---:|---:|---:|
| Train, 2021 | 67 | 1 | 19 | 2 | 1 |
| Validation, 2022–24 | 287 | 58 | 84 | 1 | 1 |
| Test, January–June 2025 | 62 | 2 | 23 | 1 | 1 |

![Survey coverage by partition for the four-cell temporal pilot](evidence/warning_support_2026-12-13.svg)

| Model | Raw Brier | Reported Brier | Average precision after calibration |
|---|---:|---:|---:|
| Training prevalence | 0.03152 | 0.0315 | 0.0323 |
| DHW logistic | 0.03152 | 0.0601 | 0.0323 |
| Random forest | 0.03211 | 0.0505 | 0.0319 |
| Gradient boosting | 0.03226 | 0.0601 | 0.0323 |
| SST ConvLSTM | 0.20407 | 0.0601 | 0.1454 |
| Spatial DHW logistic | 0.03152 | 0.0601 | 0.0323 |

**Failure analysis.** The validation prevalence was 20.2%, compared with 1.5%
in training and 3.2% in testing. After sigmoid calibration, the ConvLSTM assigned
a mean probability of 20.2% to the test surveys. At the prespecified 0.5 cutoff
every model missed both flags. The SST forecasts also lost to persistence.
Across all nine forecast steps, persistence RMSE was 0.457°C and model RMSE
was 1.635°C and 2.043°C for seeds 17 and 42. With one year and one test block,
cluster intervals are undefined. Repeating the run gave identical M4 predictions.
The tree models here only had SST summaries. The pilot cannot answer the wave
or heat-budget questions. Future confirmatory work should reserve fresh outcomes
because these pilot observations have already been inspected.

The original full-envelope calendar and geometry audit yields 4,557 candidate
surveys. The 1993–August 2026 PacIOOS time axis contains 12,290 days. It also
lacks 25 April 2026. Purging windows crossing those six gaps leaves 4,406
candidate surveys before environmental checks. Of 1,095 later test surveys,
1,019 fall in a single rotation. A separate March–April 2022 cube matched 3,596 eligible colony records
and zero primary surveys. The two public southern probes in January 1993 and August
2026 retained the same 19 of 20 cells for all 20 fields. A continuous multidecade
coverage claim needs the intervening data. The full M0–M11 and A–D matrix has
been exercised on generated data. See the [aggregate run record](evidence/warning_pilot_2026-12-13.json).

## Reproduce the pilot

Run from the repository root with Python 3.11. Use fresh output directories.
The ingest commands print a run directory. Replace RUN with that path. The
CoralWatch command checks the earlier public snapshot hash and stops on a
changed release. A newer release needs its own audit.

```sh
python -m pip install -r requirements-research.lock
python -m pytest tests -q
python run_smoke_test.py
python run_research.py coralwatch --expected-sha256 03e6888802334a2696f0323f556a803035dd93b0420c6b9744f2c7b38bb516c9
python run_research.py plan --config configs/chart_pilot.yaml
python run_research.py ingest --config configs/chart_pilot.yaml
python run_study.py --root RUN --chart data/labels_gbr/coralwatch/surveys.parquet --output data/experiments/warning_pilot --mode temporal --patch 2 --epochs 2 --hidden 4 --seeds 17 42 --explain --models M0 M1 M2 M3 M4 spatial_dhw
```

## Environmental coverage and survey design

The default BGC and wave spatial chunks returned HTTP 403 in the southern probe.
The alternate time-chunked layouts serve the same pinned datasets. The selected
indices are part of the configuration fingerprint. Run both endpoint checks with

```sh
python run_research.py ingest --config configs/southern_probe.yaml
python run_research.py ingest --config configs/southern_probe.yaml --start 2026-08-29 --end 2026-08-31
python run_research.py ingest --profile transport
python run_research.py plan --config configs/gbr_warning.yaml
python run_research.py survey-design --config configs/gbr_warning.yaml
```

The transport probe requires a CDS account, acceptance of the
[ERA5 terms](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels)
and CDSAPI_KEY. Live ERA5 verification is pending. Offline tests exercise all
16 variables, NetCDF readback, units, cross-month retrieval and the
[ending-hour convention](https://confluence.ecmwf.int/pages/viewpage.action?pageId=228853000).
The net heat input sums net shortwave, net longwave, latent and sensible fluxes,
positive downwards in W m⁻². Inspect the returned units and fixed-domain support
before a full ingest. A large request may encounter additional source gaps.
Only declare exclusions after checking the provider calendar. Recompute the same
domain for every field over all retained dates. A missing wave chunk must never
be filled with zeros.

The full plan has 3,264 jobs and an estimated 4.34 GB of uncompressed data.
Use `python run_research.py ingest --config configs/gbr_warning.yaml` for that
request or add `--profile gbr_wave_public` to omit ERA5. Verify transfer and
storage budgets first. Use a READY daily cube and run the audit before fitting. The original design in
[GBR_STUDY.md](GBR_STUDY.md) describes the independent study. All selected models
must share the same cube, observations, exclusions and split arguments.

```sh
python run_study.py --root RUN --chart CHART --output data/experiments/audit --audit
python run_study.py --root RUN --chart CHART --output data/experiments/public --models M0 M1 M2 M3 M4 M5 M6 M8 M9 --seeds 17 42 --weights 0.01 0.1 1 --explain
python run_study.py --root RUN --chart CHART --percent PERCENT --severity COLONIES --output data/experiments/full --models M0 M1 M2 M3 M4 M5 M6 M7 M8 M9 M10 M11 A B C D --seeds 17 42 --weights 0.01 0.1 1 --explain
```

CHART is the prepared CoralWatch Parquet. PERCENT and COLONIES are the paths
returned by `run_research.py labels` and `run_research.py colonies`.
The last command requires heat fluxes, ocean and wave data, and at least one
additional training protocol. Use an identical audit with the optional tables
included before comparing those models. The default spatiotemporal design trains
through 2021, validates in 2022–24 and tests in 2025 through August 2026. Each
rotation reserves a test bucket and the next validation bucket of whole 1° blocks.
The 50 km buffer removes validation cells near test observations and training
cells near either held-out set. Masks also restrict patches, pretraining, statistics
and physics. The full-time fixed-domain selection itself remains retrospective.

Use `--mode temporal` to remove spatial separation and `--mode spatial` to remove
calendar separation. The spatial-only study can train on later dates. Use
`--balanced` to assign intact blocks greedily by total eligible survey count
without inspecting flags. Freeze that choice before fitting. `--rotations 0 1`
runs a declared subset. The runner records empty test rotations in `rotations.json`
and preserves their ledgers. It stops if there are no test surveys anywhere or
a nonempty test rotation lacks training or validation support. Do not drop sparse
folds after seeing their outcomes. QC, missing data, duplicate coral identifiers,
excluded dates, geography and buffer decisions are recorded in each ledger.

## Why these comparisons matter

[Cheung et al. (2025)](https://doi.org/10.1111/geb.70105) studied interpretable
multivariate models of GBR bleaching severity. Their spatial validation motivates
strong tree baselines and geographic holdouts. [Heron et al.](https://researchonline.jcu.edu.au/27878/1/27878_Heron_etal_2008.pdf)
describe wave mixing on exposed reef fronts. The spatial scale of those processes
limits what a gridded wave proxy can resolve. A [preprint on physics and SST
calibration](https://arxiv.org/abs/2611.23129) finds that smoothness can match a
transport penalty in a different ocean basin. This motivates comparing the same
encoder and training budget with distinct penalties and scoring biological skill.

| Code | Information or constraint |
|---|---|
| M0 | Training survey prevalence, unchanged by calibration |
| M1 | Logistic regression of the last available NOAA DHW |
| spatial_dhw | DHW logistic regression with 100 km radial basis functions at training cells |
| M2, M3 | Random forest and gradient boosting on last value, mean and standard deviation of each historical input at the site |
| M4, M5, M6 | SST, then ocean state, then waves. These runs exclude ERA5 |
| M7 | All admitted fields without a penalty. On the public wave profile M6 and M7 coincide |
| M8, M9, M10 | Same inputs with temporal smoothness, transport, or the full heat budget |
| M11 | M10 plus supported percentage and ordered severity supervision |
| A, B, C, D | Heat budget with neither wave pathway, input only, exchange only or both. B repeats M10 |

All neural variants have a common tensor width and hidden size. Excluded channels
and their validity indicators are zeroed. Keep the optimizer, epochs, seeds,
dropout and pretraining fixed. Every run with the same input tables sees the same
cell-date exposures for SST. The optional `--pretrain N` uses N passes over
nonoverlapping environmental windows confined to training geography and dates
before fine-tuning. Treat the weight sweep as sensitivity analysis. Choose
settings on development data and never pick a winner by minimum test error.

## Formulation and timing

For local survey day d and lead L, the issue time is 14 UTC on d − L − 1,
equivalent to local midnight minus L days. The last complete UTC day is d − L − 2.
The default 14-day encoder feeds a nine-step daily SST decoder through d.
The sigmoid head reads the final decoder state at the site. Only historical
fields enter the encoder. Future SST is supervised truth. Forcing affects the
penalty during training and residual diagnostics during evaluation.

The reduced residual in K s⁻¹ is

```text
R = (T_next − T)/86400 + u T_x + v T_y − div(K grad T) − Q/(ρ cp h) − E
E = ε (Hs / Te) (T_ocean − T) / h
```

The finite differences use the spherical grid, positive K (default 500 m² s⁻¹)
and complete five-point stencils. M8 keeps only the temperature tendency. M9
omits Q and E. M10 and M11 omit E. C and D use an **experimental** exchange term
with ε = 0.0001 by default. Hs is significant wave height and Te is energy period.
The temperature proxy comes from a near-surface ocean model. This relaxation
ansatz requires independent validation with vertical profiles. It cannot
identify vertical mixing or reef-depth temperature. Density is 1025 kg m⁻³
and heat capacity is 3990 J kg⁻¹ K⁻¹. A fold without eligible training stencils
cannot support a physical penalty.

The objective sums standardized SST MSE, the selected weight times mean
(R / 10⁻⁵)², chart binary cross-entropy, percentage MSE on fractions and
ranked probability score over the three cumulative cut points of four severity
categories. Only observed protocols contribute their respective loss, averaged
within an exposure. The chart rule requires at least 15 unique hard corals,
at least 30% with mean score below 2.1. Mortality stays separate. AIMS 2022
falls outside chronological training, so a severity head needs additional
training data or a spatial-only study. Untrained heads receive no performance score.

`--forcing persistence` repeats issuance-day available fields. `auxiliary` fits
a bounded per-cell AR(1) using only the input history. `archive --archive FILE`
selects the latest published forecast at or before issue from a versioned NetCDF
with publication, time, lat and lon coordinates in UTC and canonical field names
and units. Supply net_heat_flux already combined. The requested valid times and
grid must match exactly. `oracle` is an explicitly retrospective upper-bound
sensitivity using future environmental fields. Reanalysis publication timestamps
are unknown and recorded as null. None of these runs establishes operational availability.

## Reading and releasing outputs

- `protocol.json`, `domain.npz`, `geography.npz` and `training_statistics.json` preserve
  settings, source identity, hashes, masks and training normalization. The runner
  verifies partition inventories. A complete run writes `completed.json` last.
- `ledger.parquet`, `support.json` and `support.svg` show exclusions, effective
  sample sizes and the retained grid. Hover over a survey cell for its count.
- `best_sst.pt` minimizes validation RMSE. `best_bleaching.pt` minimizes validation
  mean block Brier and supplies the final predictions. No joint score was assumed.
  Each neural test file reports RMSE, MAE, skill 1 − MSE / persistence MSE,
  per-day counts, common budget residual RMS, percentage MAE in points and
  site-level ordinal scores where supported. Zero denominators yield null.
- Per-seed raw probabilities, ensemble spread and validation-calibrated predictions
  are saved per survey. A logistic recalibration of the ensemble logit needs at
  least five positives and five negatives in validation. Otherwise the runner
  records identity calibration. Raw and calibrated scores are both retained.
  Seed variation measures sensitivity to fitting and cannot describe all uncertainty.
- `comparison.md`, `metrics.json` and the reliability SVGs report survey and equal-block
  Brier, precision and recall at 0.5, discrimination, calibration, years, blocks
  and the ten largest errors. A one-class split has undefined PR-AUC and AP.
  Trapezoidal PR-AUC can look optimistic with ties. For a constant predictor AP
  equals prevalence. Group and recent-history occlusion measure probability
  changes under masking. Correlation and out-of-distribution inputs limit causal interpretation.
- `paired_brier.json` subtracts reference errors from candidate errors on identical
  surveys. Negative differences favor the candidate. The 95% percentile intervals
  use 1,000 paired replicates of whole blocks or calendar years as event proxies.
  Leave-one-block-out scores show sensitivity. Fewer than two clusters gives null.
  Even two years provide weak evidence of event generalization.
- Keep local rows, coordinates, IDs and checkpoints private pending source terms
  review. Share aggregate tables, configs, hashes, scripts and limitations.
  Independent reef loggers, local habitat features, hydrodynamic graphs and
  depth-resolved transport remain future work. Their evaluation needs measured
  local inputs with defensible release times and independently sampled reefs.
