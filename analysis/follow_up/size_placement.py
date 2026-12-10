"""Assess where large trades occur, conditional on observed order times and sides."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def minute_statistics(minute, signed_size):
    net = np.bincount(minute, weights=signed_size, minlength=400)
    return net.std(), np.quantile(np.abs(net), 0.99)


def compare_day(orders, rng, draws):
    if orders.kind.nunique(dropna=False) != 1:
        raise ValueError("Inconsistent session type")
    if not np.array_equal(orders.cluster_id.to_numpy(), np.arange(len(orders))):
        raise ValueError("Missing or unordered clusters")
    t = orders.t.to_numpy()
    side = orders.side.to_numpy()
    size = orders["size"].to_numpy()
    if not ((t >= 0) & (t < 24000)).all() or not np.isin(side, [-1, 1]).all():
        raise ValueError("Invalid session time or side")
    if not (np.isfinite(size) & (size > 0)).all():
        raise ValueError("Invalid order size")
    minute = (t // 60).astype(int)
    stratum = 2 * (minute // 10) + (side > 0)
    # A permutation within a stratum preserves its number of orders and signed volume.
    order = np.argsort(stratum, kind="stable")
    boundaries = np.flatnonzero(np.diff(stratum[order])) + 1
    starts = np.r_[0, boundaries]
    ends = np.r_[boundaries, len(orders)]
    signed = (side * size)[order]
    sorted_minute = minute[order]
    observed = minute_statistics(sorted_minute, signed)
    shuffled = signed.copy()
    reference = np.empty((draws, 2))
    for draw in range(draws):
        for first, last in zip(starts, ends):
            shuffled[first:last] = rng.permutation(signed[first:last])
        reference[draw] = minute_statistics(sorted_minute, shuffled)
    return {
        "kind": orders.kind.iloc[0], "orders": len(orders),
        "busiest_second": np.bincount(t.astype(int)).max(),
        "observed_sd": observed[0], "shuffled_sd": reference[:, 0].mean(),
        "observed_p99": observed[1], "shuffled_p99": reference[:, 1].mean(),
    }


def simulation_coverage(days, table):
    reference = pd.read_csv(table, index_col=0)
    metrics = {"orders": "orders", "busiest_second": "busiest_second",
               "observed_sd": "net_per_min_sd", "observed_p99": "net_per_min_p99"}
    print("Coverage of the published 5th to 95th percentiles on ordinary sessions")
    for measure, row_name in metrics.items():
        values = days[measure]
        row = reference.loc[row_name]
        actual_columns = ["actual, average day", "actual, 5th percentile day",
                          "actual, 95th percentile day"]
        np.testing.assert_allclose([values.mean(), values.quantile(.05), values.quantile(.95)],
                                   row[actual_columns], rtol=1e-12)
        lo, hi = row["refined model, 5th percentile day"], row["refined model, 95th percentile day"]
        print(f"  {row_name}: {values.between(lo, hi).sum()}/{len(values)} inside "
              f"[{lo:.2f}, {hi:.2f}], {(values < lo).sum()} below, {(values > hi).sum()} above")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path, help="validation_events.csv.gz from the supplementary export")
    parser.add_argument("simulation_table", type=Path, help="validation_market_maker_view.csv from the repository")
    parser.add_argument("--draws", type=int, default=99)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    columns = ["day", "cluster_id", "t", "side", "size", "kind"]
    events = pd.read_csv(args.events, usecols=columns, float_precision="round_trip")
    if not events.day.between("2026-05-01", "2026-08-31").all():
        raise ValueError("Expected the May–August validation export")
    if (events.day.nunique(), len(events)) != (80, 2414025):
        raise ValueError("The export does not match the project's 80 validation sessions")
    rng = np.random.default_rng(3666)
    days = pd.DataFrame([compare_day(group, rng, args.draws)
                         for _, group in events.groupby("day", sort=True)])
    ordinary = days[days.kind == "none"]
    if len(ordinary) != 70:
        raise ValueError("Expected 70 sessions without a release on the project calendar")
    for label, subset in [("All", days), ("No release on the project calendar", ordinary)]:
        print(f"{label} ({len(subset)} sessions, {subset.orders.sum():,} orders)")
        for stat in ["sd", "p99"]:
            actual = subset["observed_" + stat]
            reference = subset["shuffled_" + stat]
            print(f"  {stat}: observed {actual.mean():.2f}, shuffled {reference.mean():.2f}, "
                  f"observed higher on {(actual > reference).sum()}/{len(subset)} days")
    simulation_coverage(ordinary, args.simulation_table)


if __name__ == "__main__":
    main()
