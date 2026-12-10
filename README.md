# Treasury Order Flow

An empirical market microstructure study of CME 10-year US Treasury note futures (`ZN`). The project models **when orders arrive, how large they are, and which side they take**, then checks how statistical improvements translate into forecasting and historical liquidity-provider outcomes.

[Research report](reports/research-report.pdf) · [Reproduction guide](docs/reproduction.md) · [中文研究说明](docs/research-overview.zh-CN.md)

## Research objective

Evaluate how intraday seasonality, macroeconomic announcements, clustered arrivals, heavy-tailed sizes, and order-book imbalance improve order-flow modelling.

The pipeline reconstructs market orders from trade records, compares simple benchmarks with richer models, and evaluates them on chronological validation and test windows. It also separates statistical fit from information that would actually be available at a trading decision.

## Results at a glance

The frozen models use November 2025–April 2026 for fitting, May–August 2026 for validation, and September–October 2026 for testing.

| Test-set metric | Baseline | Refined model |
|---|---:|---:|
| Joint log likelihood per order ↑ | -4.5886 | -0.6683 |
| Arrival time-rescaling KS distance ↓ | 0.6734 | 0.0508 |
| Order-direction classification accuracy ↑ | 49.64% | 91.46% |
| Ten-minute count relative error ↓ | 45.38% | 38.89% |

Sources: [joint scores](output/tables/test_main_score.csv), [arrival diagnostics](output/tables/test_arrivals.csv), and [direction scores](output/tables/test_direction.csv). The direction classifier uses the quote attached to the current trade; its accuracy is not a forward trading hit rate. The time-of-day plus news model has slightly lower ten-minute count error (38.63%) than the full self-exciting model.

![Test-period arrival gap diagnostics](output/figures/fig4_gaps_test.png)

## Approach

- **Order reconstruction:** consolidate same-side trade prints within 100 microseconds; use the 08:20–15:00 New York session.
- **Arrivals:** compare constant rate, time-of-day, announcement-aware, and self-exciting Hawkes models.
- **Size and direction:** model discrete size concentrations and the tail; compare directional persistence with size and queue imbalance features.
- **Validation:** use chronological splits, frozen parameters, residual diagnostics, conditional count forecasts, and sensitivity to exchange versus receipt timestamps.
- **Liquidity-provider view:** compare historical markout and capture proxies across news and order-flow filters at 1, 100, and 1,000 ms reaction delays.

## Interpretation

Better arrival fit does not automatically produce a better trading strategy. On validation data, the refined arrival residuals still have variance above one, serial dependence, and 19 nonpositive gaps; the Anderson–Darling statistic is infinite for those gaps. At 1 ms latency, conditional one-second count forecasts reduce MSE by about 2.51%, while the ten-minute gain is about 0.009%.

The validation 1 ms quote filter has pooled historical capture of about **0.0110 ticks per contract**, with a bootstrap interval of **[-0.0019, 0.0242]**. Its incremental gain over news-only filtering is positive in that comparison, but absolute capture remains uncertain. These measures exclude fees, queue position, fill probability, inventory management, and realistic execution. They are research diagnostics, not a demonstrated profitable strategy.

## Explore the repository

| Path | Contents |
|---|---|
| [`reports/research-report.pdf`](reports/research-report.pdf) | Full research narrative, methods, figures, tables, and references |
| [`analysis/`](analysis/) | Model estimation, evaluation, residual checks, and tests |
| [`analysis/validation_supplements/`](analysis/validation_supplements/) | Quote-filter attribution, markout sensitivity, conditional count forecasts |
| [`analysis/follow_up/`](analysis/follow_up/) | Additional latency, within-day pace, and size-placement experiments; their results are not presented in the report |
| [`output/`](output/) | Frozen parameters, 9 figures, and saved aggregate result tables |
| [`data/news_releases.csv`](data/news_releases.csv) | Announcement calendar with source links |
| [`docs/reproduction.md`](docs/reproduction.md) | Environment, data requirements, execution order, and verification |

## Quick start

Use Python 3.12. The fixture tests do not require a market-data account or API access.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s analysis -p 'test_*.py'
python -m unittest discover -s analysis/validation_supplements -p 'test_*.py'
```

On Windows, activate with `.\.venv\Scripts\Activate.ps1` in PowerShell or `.venv\Scripts\activate.bat` in Command Prompt. One optional integration test is skipped when the reference market-data files are absent. See the [reproduction guide](docs/reproduction.md) for empirical runs; the saved report and tables can be reviewed immediately.

## Data sources

The empirical input is Databento `GLBX.MDP3`, schema `tbbo`, volume-ranked continuous contract `ZN.v.0`. Full reconstruction requires twelve monthly files covering 2025-11-01 inclusive to 2026-11-01 exclusive. Raw market data and event-level exports are not distributed here. Licensed users can obtain the inputs with the included download script. This repository does not grant rights to provider or exchange datasets.

The announcement calendar cites individual releases from the [Bureau of Labor Statistics](https://www.bls.gov/bls/news-release/) and [Federal Reserve](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm). Research references appear in the report.
