"""Replay frozen direction models using only TBBO prints observable before each cutoff.

Example:
    python direction_latency.py --repo treasury-order-flow --data validation_parquets --output results

Uses the four May–August 2026 monthly files and the project's session, holiday,
roll and clustering rules. Writes pooled and daily summary statistics only.
"""
import argparse
import json
from pathlib import Path
import sys

import duckdb
import numpy as np
import pandas as pd
from scipy.special import expit


HISTORY_MODEL = "previous order and its size"
QUEUE_MODEL = HISTORY_MODEL + " + queue sizes"
MONTHS = [
    ("20260501", "20260601"),
    ("20260601", "20260701"),
    ("20260701", "20260801"),
    ("20260801", "20260901"),
]


def read_session_prints(file, flow, skip):
    # Match receive/sequence ordering. A single exchange message may contain
    # multiple trades. Resolve identical keys in original Parquet row order.
    prints = duckdb.sql(
        """SELECT epoch_ns(ts_event) AS ts, epoch_ns(ts_recv) AS rx,
                  side, size::double AS size, price AS px,
                  bid_px_00 AS bid, ask_px_00 AS ask,
                  bid_sz_00::double AS bsz, ask_sz_00::double AS asz
           FROM read_parquet(?, file_row_number=true) WHERE action = 'T'
           ORDER BY ts_recv, sequence, file_row_number""",
        params=[str(file)],
    ).df()
    local = pd.to_datetime(prints.ts, utc=True).dt.tz_convert(flow.TZ)
    start_ns = local.dt.normalize().dt.tz_convert("UTC").astype("int64")
    tod = (prints.ts - start_ns) / 1e9
    keep = (tod >= flow.OPEN_S) & (tod < flow.CLOSE_S) & ~local.dt.date.isin(skip)
    prints = prints.loc[keep].copy()
    prints["day"] = local[keep].dt.date
    prints["t"] = tod[keep] - flow.OPEN_S
    prints["sgn"] = prints.side.map({"B": 1, "A": -1})
    prints["mid"] = (prints.bid + prints.ask) / 2
    if not prints.side.isin(["A", "B", "N"]).all():
        raise ValueError("Unexpected aggressor side")
    if (prints.rx < prints.ts).any() or not prints.rx.is_monotonic_increasing:
        raise ValueError("The receive clock must be ordered and cannot precede the event clock")
    if not (prints.bsz + prints.asz > 0).all():
        raise ValueError("Undefined queue imbalance")
    return prints


def predict(frozen, side, size, queue):
    weighted_size = side * np.log(size)
    a, b, c, d = frozen[QUEUE_MODEL]
    queue_p = expit(a + b * side + c * weighted_size + d * queue)
    a, b, c = frozen[HISTORY_MODEL]
    history_p = expit(a + b * side + c * weighted_size)
    return queue_p, history_p


def score(day, clock, lag, target_buy, queue_p, history_p, side, instant_p, total):
    count = len(target_buy)
    row = dict(day=day, clock=clock, lag_ms=lag, eligible=count, excluded=total-count)
    for name, p in [("queue", queue_p), ("history", history_p), ("instant", instant_p)]:
        row[name+"_correct"] = int(((p > .5) == target_buy).sum())
        row[name+"_loss_sum"] = -np.log(np.where(target_buy, p, 1-p)).sum()
    row["last_side_correct"] = int(((side > 0) == target_buy).sum())
    return row


def observable_history(stream, merge_ns):
    # Accumulate the latest signed cluster through each available print. The
    # eventual end, completed size and identity of the next cluster are unknown.
    signed = stream.loc[stream.side != "N"]
    sign = signed.sgn.to_numpy()
    ts = signed.ts.to_numpy()
    size = signed["size"].to_numpy()
    # Match the project's within-session pandas diff, including its precision.
    group = np.zeros(len(signed), dtype=np.int8)
    gap = pd.Series(ts).groupby(group).diff().to_numpy()
    new_cluster = (gap > merge_ns) | (gap < 0) | np.r_[True, sign[1:] != sign[:-1]]
    index = np.arange(len(signed))
    first = np.maximum.accumulate(np.where(new_cluster, index, 0))
    cumulative = np.r_[0., np.cumsum(size)]
    partial_size = cumulative[1:] - cumulative[first]
    return signed, sign, partial_size


def replay_day(frame, day, flow, merge_ns, frozen, delays):
    event_stream = frame.sort_values("ts", kind="stable")
    signed = event_stream.loc[event_stream.side != "N"]
    if signed.empty:
        return [], 0, 0
    # Actual targets are reconstructed offline. The comparator matches the
    # project and gets the snapshot attached to each target's first print.
    orders = flow.to_orders(signed, merge_ns)
    # Compare the frozen cluster boundaries with a subtraction of integer
    # nanoseconds at the same 100 microsecond threshold and in the same order.
    frozen_starts = np.zeros(len(signed), dtype=bool)
    frozen_starts[np.r_[0, np.cumsum(orders.trades.to_numpy()[:-1])]] = True
    exact_starts = np.r_[True, (np.diff(signed.ts.to_numpy()) > merge_ns) |
                         (np.diff(signed.sgn.to_numpy()) != 0)]
    extra_splits = np.count_nonzero(frozen_starts & ~exact_starts)
    missed_splits = np.count_nonzero(~frozen_starts & exact_starts)
    t = orders.ts.to_numpy()
    y = orders.sgn.to_numpy() > 0
    previous = np.r_[0, orders.sgn.to_numpy()[:-1]]
    previous_size = np.r_[1., orders["size"].to_numpy()[:-1]]
    instant, history = predict(frozen, previous, previous_size,
                               (orders.bsz-orders.asz)/(orders.bsz+orders.asz))
    instant = np.asarray(instant)
    rows = [score(day, "current_tbbo", 0, y, instant, history, previous, instant, len(t))]

    # Both cutoff definitions are tied to the target's exchange timestamp.
    # Event replay ignores dissemination time. Receipt replay observes the
    # vendor capture clock and adds no assumed client or order-routing delay.
    for clock, column, stream in [("event", "ts", event_stream), ("receipt", "rx", frame)]:
        prior, sign, observed_size = observable_history(stream, merge_ns)
        quote_clock = stream[column].to_numpy()
        sign_clock = prior[column].to_numpy()
        imbalance = ((stream.bsz-stream.asz)/(stream.bsz+stream.asz)).to_numpy()
        for delay in delays:
            cutoff = t - delay*1_000_000
            # Exclude *all* prints stamped exactly at the cutoff. Among earlier
            # tied prints, retain the last update under the source feed ordering.
            qi = np.searchsorted(quote_clock, cutoff, side="left") - 1
            si = np.searchsorted(sign_clock, cutoff, side="left") - 1
            known = (qi >= 0) & (si >= 0)
            s = sign[si[known]]
            qp, hp = predict(frozen, s, observed_size[si[known]], imbalance[qi[known]])
            rows.append(score(day, clock, delay, y[known], qp, hp, s, instant[known], len(t)))
    return rows, extra_splits, missed_splits


def summarise(daily):
    numeric = [c for c in daily if c not in ("day", "clock", "lag_ms")]
    out = daily.groupby(["clock", "lag_ms"], sort=False)[numeric].sum().reset_index()
    for name in ("queue", "history", "instant", "last_side"):
        out[name+"_accuracy"] = out[name+"_correct"] / out.eligible
    for name in ("queue", "history", "instant"):
        out[name+"_log_loss"] = out[name+"_loss_sum"] / out.eligible
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Repository containing the frozen model")
    parser.add_argument("--data", type=Path, required=True, help="Monthly TBBO Parquet directory")
    parser.add_argument("--output", type=Path, required=True, help="Directory for two summary CSV files")
    args = parser.parse_args()
    sys.path.insert(0, str((args.repo / "analysis").resolve()))
    import flow
    cfg = json.loads((args.repo / "analysis/config.json").read_text())
    model = json.loads((args.repo / "output/model.json").read_text())
    if (cfg["fit_end"], cfg["validate_end"]) != ("2026-04-30", "2026-08-31"):
        raise ValueError("Expected the May–August 2026 validation split")
    if model["merge_us"] != cfg["merge_us"]:
        raise ValueError("The frozen model and cleaning window disagree")
    flow.configure(cfg["session_open"], cfg["session_close"], cfg["bucket_seconds"])
    paths = [args.data / f"{a}_{b}.parquet" for a,b in MONTHS]
    skip = flow.skipped_days([str(p) for p in paths])
    rows = []
    extra_splits = missed_splits = 0
    for file in paths:
        prints = read_session_prints(file, flow, skip)
        for day, group in prints.groupby("day", sort=True):
            scored, extra, missed = replay_day(group, day, flow, model["merge_us"]*1000,
                                               model["direction"], cfg["reaction_ms"])
            rows.extend(scored)
            extra_splits += extra
            missed_splits += missed
    daily = pd.DataFrame(rows)
    pooled = summarise(daily)
    ref = pd.read_csv(args.repo / "output/tables/validation_direction.csv", index_col=0)
    current = pooled.loc[pooled.clock == "current_tbbo"].iloc[0]
    for label, model_name in [("queue", QUEUE_MODEL), ("history", HISTORY_MODEL)]:
        for metric in ("accuracy", "log_loss"):
            if not np.isclose(current[label+"_"+metric], ref.loc[model_name, metric], rtol=0, atol=1e-9):
                raise ValueError(f"Original validation result did not reproduce for {model_name}, {metric}")
    args.output.mkdir(parents=True, exist_ok=True)
    daily.to_csv(args.output / "direction_daily.csv", index=False)
    pooled.to_csv(args.output / "direction_pooled.csv", index=False)
    print(f"Verified the frozen validation scores across {daily.day.nunique()} sessions.")
    print(f"Compared with integer nanoseconds, the frozen code made {extra_splits} extra splits "
          f"and missed {missed_splits}. Exact reconstruction gives "
          f"{int(current.eligible) - extra_splits + missed_splits:,} orders.")
    print(pooled[["clock","lag_ms","eligible","queue_accuracy","history_accuracy",
                  "queue_log_loss","history_log_loss"]].to_string(index=False))


if __name__ == "__main__":
    main()
