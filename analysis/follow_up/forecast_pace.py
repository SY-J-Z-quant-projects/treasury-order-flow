"""Compare ten-minute order-count forecasts on the frozen May–August validation sessions.

From the project Python environment:
    python forecast_pace.py /path/to/treasury-order-flow /path/to/diagnostic_export

The first ten minutes initialise the two pace estimates. At each later ten-minute
boundary, multiply the frozen time-of-day and news profile by observed / expected
arrivals over the previous bucket or since the open. Both histories end 1 ms
before the target. Delays are simulated and arrivals are reconstructed order starts.
"""

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
import csv
from datetime import date, timedelta
import json
from math import isclose
from pathlib import Path
from statistics import mean
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repo", type=Path, help="ZN repository containing the frozen model and the validation supplements")
    parser.add_argument("export", type=Path, help="Diagnostic export from the validation supplements")
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / "analysis/validation_supplements"))
    from conditional_forecast import baseline_integral, from_saved_model
    from export_validation_diagnostic import sha256, verify_export_input
    from run_validation_forecast import days_from_csv

    manifest = json.loads((args.export / "export_manifest.json").read_text())
    for filename in ["validation_orders.csv.gz", "frozen_config.json", "frozen_model.json", "news_releases.csv"]:
        verify_export_input(manifest, filename, sha256(args.export / filename))
    model = json.loads((args.export / "frozen_model.json").read_text())
    config = json.loads((args.export / "frozen_config.json").read_text())
    with (args.export / "news_releases.csv").open(newline="") as stream:
        kinds = {r["date"]: "fed decision" if r["release"] == "FOMC" else "data release"
                 for r in csv.DictReader(stream) if r["date"]}
    schedules = {k: from_saved_model(model, config, k) for k in ["none", "data release", "fed decision"]}
    first = date.fromisoformat(config["fit_end"]) + timedelta(days=1)
    last = date.fromisoformat(config["validate_end"])
    horizon = 600
    delay = 0.001
    close = schedules["none"][1][-1].end
    anchors = range(horizon, int(close), horizon)
    days = []
    total_orders = 0
    scores = defaultdict(list)
    for day, times in days_from_csv(args.export / "validation_orders.csv.gz", first, last, close):
        days.append(day)
        total_orders += len(times)
        hawkes, schedule = schedules[kinds.get(day, "none")]
        errors = {"Frozen profile": [], "Previous ten minutes": [], "Since open": []}
        observed = 0
        for t in anchors:
            cutoff = t - delay
            count_at_cut = bisect_right(times, cutoff)
            actual = bisect_left(times, t+horizon) - bisect_left(times, t)
            observed += actual
            profile = baseline_integral(schedule, t, t+horizon) / (1-hawkes.n)
            past = baseline_integral(schedule, 0, cutoff) / (1-hawkes.n)
            previous = baseline_integral(schedule, t-horizon, cutoff) / (1-hawkes.n)
            previous_count = count_at_cut - bisect_left(times, t-horizon)
            errors["Frozen profile"].append(profile - actual)
            errors["Previous ten minutes"].append(profile * previous_count / previous - actual)
            errors["Since open"].append(profile * count_at_cut / past - actual)
        for method, values in errors.items():
            summary = (mean(v*v for v in values), sum(abs(v) for v in values), observed)
            scores["Overall", method].append(summary)
            scores[day[:7], method].append(summary)
    if days != manifest["days"] or total_orders != manifest["n_orders"]:
        raise ValueError("Validation days or order count differ from the export manifest")

    with (args.repo / "output/validation_supplements/count_forecast.tsv").open(newline="") as stream:
        benchmark = next(r for r in csv.DictReader(stream, delimiter="\t")
                         if r["Horizon (s)"] == "600" and r["Delay (ms)"] == "1")
    baseline_mse = mean(row[0] for row in scores["Overall", "Frozen profile"])
    # The committed results round this MSE to the nearest whole squared count.
    if not isclose(baseline_mse, float(benchmark["Profile MSE"]), abs_tol=0.5, rel_tol=0):
        raise ValueError("Frozen-profile MSE differs from the project's published ten-minute benchmark")

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["Period", "Forecast", "Days", "Windows", "MAE (orders)", "MSE (orders squared)",
                     "Absolute error / orders (%)", "MSE reduction vs frozen (%)", "Days with lower MSE"])
    for period, method in sorted(scores, key=lambda key: (key[0] != "Overall", key[0])):
        rows = scores[period, method]
        base = scores[period, "Frozen profile"]
        n_windows = len(rows) * len(anchors)
        mae = sum(ab for _, ab, _ in rows) / n_windows
        mse = mean(row[0] for row in rows)
        error_share = 100 * sum(ab for _, ab, _ in rows) / sum(n for _, _, n in rows)
        gain = 100 * (1 - mse / mean(row[0] for row in base))
        wins = sum(row[0] < reference[0] for row, reference in zip(rows, base))
        writer.writerow([period, method, len(rows), n_windows, f"{mae:.2f}", f"{mse:.2f}",
                         f"{error_share:.2f}", f"{gain:.2f}", wins])


if __name__ == "__main__":
    main()
