import csv
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from obspy import Stream, Trace


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
SPEC = importlib.util.spec_from_file_location(
    "qc_preprocessing", PROJECT_ROOT / "02_qc_dan_preprocessing.py",
)
QC_MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(QC_MODULE)


class QCResumeTests(unittest.TestCase):
    def test_resume_rejects_processed_file_with_missing_samples(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source.mseed"
            processed = root / "processed.mseed"
            stats = {
                "network": "XX", "station": "ST01", "location": "",
                "channel": "HHZ", "sampling_rate": 20.0,
            }
            source_stream = Stream([
                Trace(data=np.ones(1000, dtype=np.int32), header=stats),
            ])
            source_stream.write(str(source), format="MSEED", encoding="STEIM2")
            Stream([
                Trace(data=np.ones(999, dtype=np.int32), header=stats),
            ]).write(str(processed), format="MSEED", encoding="STEIM2")
            os.utime(source, (1_700_000_000, 1_700_000_000))
            os.utime(processed, (1_700_000_100, 1_700_000_100))

            checkpoint, reason = QC_MODULE.load_processed_checkpoint(
                processed, source, source_stream, None,
            )

            self.assertIsNone(checkpoint)
            self.assertIn("jumlah sampel", reason)

    def test_resume_reuses_valid_processed_file_and_finishes_qc_report(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            out = root / "data"
            for folder in ("raw", "processed", "meta"):
                (out / folder).mkdir(parents=True)

            station_file = out / "meta" / "stations_selected.csv"
            with station_file.open("w", newline="") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=["net", "sta", "loc", "cha", "lat", "lon", "elev"],
                )
                writer.writeheader()
                writer.writerow({
                    "net": "XX", "sta": "ST01", "loc": "", "cha": "HHZ",
                    "lat": 0, "lon": 0, "elev": 0,
                })

            stats = {
                "network": "XX", "station": "ST01", "location": "",
                "channel": "HHZ", "sampling_rate": 1.0,
            }
            data = np.random.default_rng(42).integers(-10000, 10000, 86401, dtype=np.int32)
            waveform = Stream([Trace(data=data, header=stats)])
            source = out / "raw" / "XX.ST01.--.HHZ.2021-01-01.mseed"
            processed = out / "processed" / "XX.ST01.--.HHZ.2021-01-01.proc.mseed"
            waveform.write(str(source), format="MSEED", encoding="STEIM2")
            waveform.write(str(processed), format="MSEED", encoding="STEIM2")
            os.utime(source, (1_700_000_000, 1_700_000_000))
            os.utime(processed, (1_700_000_100, 1_700_000_100))
            processed_mtime = processed.stat().st_mtime_ns

            result = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "02_qc_dan_preprocessing.py"),
                    "--outdir", str(out),
                    "--resume",
                    "--expected-days", "1",
                    "--min-qc-stations", "1",
                ],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("Resume: 1 file processed digunakan ulang.", result.stdout)
            self.assertEqual(processed.stat().st_mtime_ns, processed_mtime)
            with (out / "qc" / "qc_report.csv").open(newline="") as stream:
                report = next(csv.DictReader(stream))
            self.assertEqual(report["processed_reused"], "True")
            with (out / "meta" / "stations_qc_pass.csv").open(newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 1)


if __name__ == "__main__":
    unittest.main()
