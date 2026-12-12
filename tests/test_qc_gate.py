import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class QCGateTests(unittest.TestCase):
    def test_missing_waveforms_stop_with_minimum_station_message(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            out = root / "data"
            (out / "meta").mkdir(parents=True)
            stations_file = root / "stations.csv"
            fields = ["net", "sta", "loc", "cha", "lat", "lon", "elev"]
            with stations_file.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for index in range(9):
                    writer.writerow({
                        "net": "XX", "sta": f"ST{index:02}", "loc": "",
                        "cha": "HHZ", "lat": index, "lon": index, "elev": 0,
                    })

            result = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "02_qc_dan_preprocessing.py"),
                    "--outdir", str(out),
                    "--stations-file", str(stations_file),
                    "--no-plots",
                ],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("hanya 0 stasiun lolos QC; minimal 10", result.stderr)
            self.assertNotIn("KeyError", result.stderr)


if __name__ == "__main__":
    unittest.main()
