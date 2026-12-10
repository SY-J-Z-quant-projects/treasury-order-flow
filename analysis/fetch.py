"""Download monthly Databento TBBO files for an inclusive start and exclusive end.

Existing Parquet files are skipped. Incomplete downloads use a .part path and
are requested again on retry; skipping complete files is not a billing guarantee.
"""
import argparse
from datetime import date
from pathlib import Path


def iso_date(value):
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use a valid date in YYYY-MM-DD format") from exc
    if value != parsed.isoformat():
        raise argparse.ArgumentTypeError("Use YYYY-MM-DD format")
    return parsed


def download(dataset, symbol, start, end, output, *, client_factory=None):
    if start >= end:
        raise ValueError("start must be earlier than end")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    client = None
    cursor = start
    while cursor < end:
        following = date(cursor.year + (cursor.month == 12), cursor.month % 12 + 1, 1)
        stop = min(following, end)
        target = output / f"{cursor:%Y%m%d}_{stop:%Y%m%d}.parquet"
        if not target.is_file():
            if target.exists():
                raise IsADirectoryError(target)
            if client is None:
                if client_factory is None:
                    import databento as db
                    client_factory = db.Historical
                client = client_factory()
            part = target.with_name(target.name + ".part")
            client.timeseries.get_range(
                dataset=dataset, symbols=[symbol], stype_in="continuous", schema="tbbo",
                start=cursor.isoformat(), end=stop.isoformat(),
            ).to_parquet(part)
            part.replace(target)
            print(target.name, flush=True)
        cursor = stop


def main(argv=None, *, client_factory=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Databento dataset, for example GLBX.MDP3")
    parser.add_argument("symbol", help="Continuous symbol, for example ZN.v.0")
    parser.add_argument("start", type=iso_date, help="Inclusive start date (YYYY-MM-DD)")
    parser.add_argument("end", type=iso_date, help="Exclusive end date (YYYY-MM-DD)")
    parser.add_argument("output", type=Path, help="Directory for monthly Parquet files")
    args = parser.parse_args(argv)
    if args.start >= args.end:
        parser.error("start must be earlier than end")
    download(args.dataset, args.symbol, args.start, args.end, args.output,
             client_factory=client_factory)


if __name__ == "__main__":
    main()
