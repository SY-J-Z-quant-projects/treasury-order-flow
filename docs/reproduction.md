# Reproducing the analysis

## Environment and checks

Use Python 3.12 and the pinned packages in `requirements.txt`. Run from the repository root:

```sh
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s analysis -p 'test_*.py'
python -m unittest discover -s analysis/validation_supplements -p 'test_*.py'
```

The suites exercise residual boundaries and numerical checks, conditional Hawkes forecasts, input validation, quote filtering, CSV precision, and safe download boundaries using small fixtures. There are 67 tests in total; one optional raw-data integration check is skipped without the reference monthly files. These tests do not download data. GitHub Actions runs the same suites.

## Market-data inputs

The study uses Databento dataset `GLBX.MDP3`, schema `tbbo`, continuous symbol `ZN.v.0`, and monthly Parquet files in `data/databento/ZN_tbbo/`. The full interval is `[2025-11-01, 2026-11-01)`.

| Split | Months | Purpose |
|---|---|---|
| Fit | November 2025–April 2026 | Estimate models and choose settings |
| Validation | May–August 2026 | Check frozen models and supplementary diagnostics |
| Test | September–October 2026 | Evaluate final out-of-sample performance |

Use filenames such as `20260501_20260601.parquet`, with the inclusive start and exclusive end of the month. Raw market data and event-level exports are excluded from this public repository. Data access and redistribution depend on the provider and exchange permissions. No API key is stored in the repository.

The [reference input manifest](../data/reference-inputs.json) records the sizes, row counts, and hashes of the four validation files. It lets licensed users verify whether their files match the frozen supplemental analysis. It is a file-integrity record, not a data download or redistribution license.

Licensed users can download the inputs with their own Databento credentials. Set `DATABENTO_API_KEY` in your local environment, inspect the request cost in your Databento account, and then run:

```sh
python analysis/fetch.py GLBX.MDP3 ZN.v.0 2025-11-01 2026-11-01 data/databento/ZN_tbbo
```

This command requests billable data. Existing monthly files are skipped. Files are first written to a temporary `.part` path before being renamed after a successful download. An interrupted request can be billed again when retried. Invalid or reversed date ranges are rejected before the data client is initialized.

## Rebuild the main study

Use a separate checkout if you want to preserve the included frozen outputs. These commands update `output/`:

```sh
python analysis/run.py fit
python analysis/run.py quoting
python analysis/run.py validate
python analysis/run.py test
```

The models, calendar, configuration, figures, and result tables included in this repository capture the frozen empirical run. Exact reconstruction depends on the source data, record ordering, package versions, and the order-consolidation rule.

## Reproduce the validation supplements

Use a fresh checkout with the included frozen model and the four reference May–August 2026 Parquet files. Do not refit before running these checks.

The first two commands export arrival residuals and verify their ordered content and reference counts. The final command, `check_validation_supplements.py`, invokes `export_validation_diagnostic.py`, which validates the frozen source fingerprint and all four raw-file hashes before producing the supplementary inputs. A freshly downloaded or re-encoded Parquet file can contain identical market records but have a different byte hash; the strict supplementary export deliberately rejects that mismatch.

```sh
python analysis/export_validation_residuals.py
python analysis/residual_pipeline.py data/validation_arrival_residuals.parquet --output-dir data/residual_checks --model-file output/model.json --require-official-counts --include-ad --report
python analysis/check_validation_supplements.py
```

Choose a new residual output directory on each run. Supplementary quote-filter, markout, and forecast tables are written under a timestamped directory in `data/supplementary_validation_runs/`.

The source fingerprint covers `analysis/config.json`, `analysis/flow.py`, `output/model.json`, and `data/news_releases.csv`. Changes to those files invalidate strict frozen-run verification. Do not bypass the fingerprint checks to label a different run as the reference result.

## Additional experiments

These scripts extend the core study; their results are not included in the research report.

```sh
python analysis/follow_up/direction_latency.py --repo . --data data/databento/ZN_tbbo --output data/direction_results
python analysis/follow_up/quote_latency.py . data/databento/ZN_tbbo
python analysis/validation_supplements/export_validation_diagnostic.py --repo . --out ../zn_follow_up_export
python analysis/follow_up/forecast_pace.py . ../zn_follow_up_export
python analysis/follow_up/size_placement.py ../zn_follow_up_export/validation_events.csv.gz output/tables/validation_market_maker_view.csv
```

Receipt-time experiments distinguish exchange timestamps from feed availability. Pace and size-placement experiments examine within-day count errors and signed-volume variation.

## Interpreting differences

- Current-trade quote features support contemporaneous direction classification; a tradable signal requires a correctly lagged information set.
- Historical capture is a proxy without fees, queue position, fill probability, or inventory costs.
- Ten-minute forecasts based on a known full-day total are retrospective diagnostics; do not describe them as live forecasts.
- Two tied fills on 2 July can shift a quote-matching reconciliation by approximately 0.00000244 ticks per contract.
- The strict validation sample contains 80 sessions, 2,414,025 reconstructed orders, and 2,413,945 within-session gaps.
