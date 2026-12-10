"""Replay the frozen 1 ms quote filter on exchange and Databento receipt clocks."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def session_trades(path, flow, skipped):
    columns = {"ts_event": "ts", "ts_recv": "received", "price": "px",
               "size": "size", "bid_px_00": "bid", "ask_px_00": "ask",
               "bid_sz_00": "bsz", "ask_sz_00": "asz", "action": "action",
               "side": "side", "sequence": "sequence"}
    trades = pq.read_table(path, columns=list(columns)).to_pandas(ignore_metadata=True).rename(columns=columns)
    for field in ("ts", "received"):
        if trades[field].isna().any():
            raise ValueError(f"Missing {field} timestamp in {path.name}")
        trades[field] = trades[field].astype("datetime64[ns, UTC]").astype("int64")
    trades = flow._add_session_time(trades)
    keep = ((trades.action == "T") & trades.side.isin(["B", "A"]) & ~trades.day.isin(skipped)
            & (trades.tod >= flow.OPEN_S) & (trades.tod < flow.CLOSE_S))
    trades = trades.loc[keep].sort_values(["ts", "received", "sequence"], kind="stable").copy()
    trades["t"] = trades.tod - flow.OPEN_S
    trades["sgn"] = np.where(trades.side == "B", 1, -1)
    trades["mid"] = (trades.bid + trades.ask) / 2
    return trades


def capture_signal(flow, arrivals, kind, times, exchange_ns, received_ns):
    # A burst starts at its first print. No final cluster size is used in this decision.
    if (received_ns < exchange_ns).any() or (np.diff(received_ns) < 0).any():
        raise ValueError("Negative feed delay or out-of-order capture requires a different replay")
    idx = np.searchsorted(received_ns, exchange_ns - 1_000_000, side="right") - 1
    seen = idx >= 0
    idx = np.maximum(idx, 0)
    base = arrivals.base(kind)[flow.bucket(times)]
    rate = base.copy()
    for alpha, beta in zip(arrivals.alpha, arrivals.beta):
        state = flow._excite(times, beta) + 1
        rate += np.where(seen, alpha * beta * state[idx] * np.exp(-beta * (times - times[idx])), 0)
    return rate / base


def summarise(days, trade_delays, order_delays, published):
    totals = days.sum(numeric_only=True)
    for arm, original in (("news", "news_only"), ("exchange", "news_plus_1ms")):
        ref = published.loc[original]
        if (totals[f"{arm}_orders"], totals[f"{arm}_volume"]) != (ref.retained_events, ref.retained_volume):
            raise ValueError(f"Order or volume totals differ from the published {original} benchmark")
        np.testing.assert_allclose(totals[f"{arm}_value"] / totals[f"{arm}_volume"],
                                   ref.pooled_capture_ticks_per_contract, rtol=0, atol=1e-9)
    ratios = {}
    for arm in ("news", "exchange", "capture"):
        ratios[arm] = totals[f"{arm}_value"] / totals[f"{arm}_volume"]
        print(f"{arm}: {int(totals[f'{arm}_orders']):,} retained orders, "
              f"{int(totals[f'{arm}_volume']):,} contracts, {ratios[arm]:+.8f} ticks per contract")
    print(f"{len(days)} sessions, {int(totals.eligible):,} eligible orders, {int(totals.changed):,} decisions changed")
    for label, parts in (("Signed trade", trade_delays), ("Order first print", order_delays)):
        delay = np.concatenate(parts) / 1_000_000
        print(f"{label}: n={len(delay):,}, median {np.median(delay):.3f} ms, "
              f"90th percentile {np.quantile(delay, .9):.3f} ms, over 1 ms {(delay > 1).mean():.2%}")
    index = np.random.default_rng(20261119).integers(0, len(days), (5000, len(days)))
    pooled = {arm: (days[f"{arm}_value"].to_numpy()[index].sum(axis=1) /
                    days[f"{arm}_volume"].to_numpy()[index].sum(axis=1)) for arm in ratios}
    for a, b in (("exchange", "news"), ("capture", "news"), ("capture", "exchange")):
        low, high = np.quantile(pooled[a] - pooled[b], [.025, .975])
        print(f"{a} minus {b}: {ratios[a] - ratios[b]:+.8f} ticks, paired session 95% CI [{low:+.8f}, {high:+.8f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="treasury-order-flow checkout with validation_supplements")
    parser.add_argument("data", type=Path, help="folder with the four May–August 2026 monthly TBBO Parquets")
    args = parser.parse_args()
    analysis = args.repo.resolve() / "analysis"
    sys.path.insert(0, str(analysis))
    from validation_supplements.export_validation_diagnostic import REFINED, day_frame
    import flow

    cfg = json.loads((analysis / "config.json").read_text())
    model = json.loads((args.repo / "output/model.json").read_text())
    flow.configure(cfg["session_open"], cfg["session_close"], cfg["bucket_seconds"])
    arrivals = flow.Arrivals(**model["arrivals"][REFINED])
    threshold = model["quoting"]["1"]
    release = pd.read_csv(args.repo / cfg["news_file"])
    kinds = {pd.Timestamp(d).date(): "fed decision" if r == "FOMC" else "data release"
             for d, r in zip(release.date, release.release)}
    edges = pd.date_range("2026-05-01", "2026-09-01", freq="MS")
    paths = [args.data / f"{a:%Y%m%d}_{b:%Y%m%d}.parquet" for a, b in zip(edges, edges[1:])]
    for path in paths:
        if not path.is_file():
            parser.error(f"Missing {path}")
    skipped = flow.skipped_days([str(path) for path in paths])
    rows, trade_delays, order_delays = [], [], []
    for path in paths:
        for date, trades in session_trades(path, flow, skipped).groupby("day", sort=True):
            orders = flow.to_orders(trades, model["merge_us"] * 1000)
            starts = np.r_[0, np.cumsum(orders.trades.to_numpy()[:-1])]
            received = trades.received.to_numpy()[starts]
            if not np.array_equal(trades.ts.to_numpy()[starts], orders.ts.to_numpy()):
                raise ValueError(f"First-print alignment failed for {date}")
            kind = kinds.get(date)
            events = day_frame(trades, orders, arrivals, kind, cfg)
            signal = capture_signal(flow, arrivals, kind, orders.t.to_numpy(), orders.ts.to_numpy(), received)
            trade_delays.append((trades.received - trades.ts).to_numpy())
            order_delays.append(received - orders.ts.to_numpy())
            outcome_cols = ["earned"] + [f"back_{h}" for h in cfg["horizons_s"]]
            eligible = events[outcome_cols].notna().all(axis=1).to_numpy()
            news = eligible & ~events.news_window.to_numpy()
            exchange = news & (events.seen_1.to_numpy() <= threshold)
            capture = news & (signal <= threshold)
            size = events["size"].to_numpy()
            value = size * (events.earned.to_numpy() - events.back_10.to_numpy())
            row = {"day": date, "eligible": eligible.sum(), "changed": (exchange != capture).sum()}
            for name, mask in (("news", news), ("exchange", exchange), ("capture", capture)):
                row.update({f"{name}_orders": mask.sum(), f"{name}_volume": size[mask].sum(),
                            f"{name}_value": value[mask].sum()})
            rows.append(row)
    published = pd.read_csv(args.repo / "output/validation_supplements/news_only_increment_table.csv")
    published = published.loc[published.scenario == "common_horizons"].set_index("arm")
    summarise(pd.DataFrame(rows), trade_delays, order_delays, published)


if __name__ == "__main__":
    main()
