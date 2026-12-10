"""Downloader contract checks with fake clients and no network requests."""
from contextlib import redirect_stderr, redirect_stdout
from datetime import date
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import fetch


class DownloadTests(unittest.TestCase):
    def test_invalid_dates_and_ranges_fail_before_client_or_output_creation(self):
        cases = [
            ("2026-09-01", "2026-05-01"),
            ("2026-05-01", "2026-05-01"),
            ("2026-02-30", "2026-05-01"),
            ("20260501", "2026-09-01"),
            ("2026-W19-1", "2026-09-01"),
        ]
        with TemporaryDirectory() as folder:
            output = Path(folder) / "data"
            client_factory = Mock()
            for start, end in cases:
                with self.subTest(start=start, end=end), redirect_stderr(StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        fetch.main(["GLBX.MDP3", "ZN.v.0", start, end, str(output)],
                                   client_factory=client_factory)
                    self.assertEqual(error.exception.code, 2)
                    self.assertFalse(output.exists())
            client_factory.assert_not_called()

    def test_complete_month_does_not_create_client_or_replace_file(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            target = output / "20260501_20260601.parquet"
            target.write_bytes(b"existing data")
            client_factory = Mock()
            fetch.download("GLBX.MDP3", "ZN.v.0", date(2026, 5, 1), date(2026, 6, 1),
                           output, client_factory=client_factory)
            client_factory.assert_not_called()
            self.assertEqual(target.read_bytes(), b"existing data")

    def test_partial_month_boundaries_skip_complete_month_and_publish_atomically(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            existing = output / "20260601_20260701.parquet"
            existing.write_bytes(b"existing data")
            client = Mock()
            requests = []

            def get_range(**request):
                requests.append(request)
                result = Mock()

                def write(path):
                    self.assertTrue(path.name.endswith(".parquet.part"))
                    self.assertFalse(path.with_suffix("").exists())
                    path.write_bytes(b"downloaded data")

                result.to_parquet.side_effect = write
                return result

            client.timeseries.get_range.side_effect = get_range
            with redirect_stdout(StringIO()):
                fetch.download("GLBX.MDP3", "ZN.v.0", date(2026, 5, 15), date(2026, 7, 10),
                               output, client_factory=lambda: client)
            self.assertEqual([(r["start"], r["end"]) for r in requests],
                             [("2026-05-15", "2026-06-01"), ("2026-07-01", "2026-07-10")])
            self.assertTrue(all(r["schema"] == "tbbo" and r["stype_in"] == "continuous"
                                and r["symbols"] == ["ZN.v.0"] for r in requests))
            self.assertEqual(existing.read_bytes(), b"existing data")
            self.assertEqual(len(list(output.glob("*.parquet"))), 3)
            self.assertEqual(list(output.glob("*.part")), [])

    def test_failed_download_never_leaves_completed_target(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            client = Mock()

            def interrupted(path):
                path.write_bytes(b"partial")
                raise OSError("interrupted")

            client.timeseries.get_range.return_value.to_parquet.side_effect = interrupted
            with self.assertRaises(OSError):
                fetch.download("GLBX.MDP3", "ZN.v.0", date(2026, 5, 1), date(2026, 6, 1),
                               output, client_factory=lambda: client)
            self.assertFalse((output / "20260501_20260601.parquet").exists())
            self.assertEqual((output / "20260501_20260601.parquet.part").read_bytes(), b"partial")


if __name__ == "__main__":
    unittest.main()
