#!/usr/bin/env python3
"""
06_uji_false_alarm.py  (BARU)  Uji kontrol laju asosiasi palsu.
Waktu pick tiap stasiun digeser secara acak (offset berbeda per stasiun, mis. 600-20000 s) sehingga koherensi
antarstasiun hancur tetapi laju pick per stasiun tetap. Asosiasi (04) dijalankan pada pick teracak; jumlah
'event' yang masih ditemukan = perkiraan kasar jumlah asosiasi palsu pada parameter yang sama. Ulangi
dengan beberapa --seed dan laporkan rata-rata. Jumlah event nyata yang jauh lebih besar daripada nilai ini
mendukung bahwa hasil bukan kebetulan. Uji ini TIDAK membuktikan bahwa setiap event nyata benar.

Contoh:  python 06_uji_false_alarm.py --outdir data --trials 5 --min-stations 5 --tol 2.5
"""
import argparse
import csv
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from obspy import UTCDateTime

from common import pipeline_stations_path

ap = argparse.ArgumentParser()
ap.add_argument("--outdir", default="data")
ap.add_argument("--trials", type=int, default=5)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--min-stations", type=int, default=3)
ap.add_argument("--min-p", type=int, default=3)
ap.add_argument("--max-dist-km", type=float, default=80.0)
ap.add_argument("--max-ptravel-s", type=float, default=40.0)
ap.add_argument("--fixed-depth-km", type=float, default=10.0)
ap.add_argument("--tol", type=float, default=2.5)
ap.add_argument("--grid-step", type=float, default=0.1)
ap.add_argument("--min-shift", type=float, default=600.0)
ap.add_argument("--max-shift", type=float, default=20000.0)
a = ap.parse_args()
out = Path(a.outdir)
picks = list(csv.DictReader(open(out / "picks" / "picks.csv", newline="")))
if not picks:
    raise SystemExit("Tidak ada pick untuk uji false alarm.")
if a.trials < 1:
    raise SystemExit("--trials harus minimal 1.")
stations_path = pipeline_stations_path(out)
here = Path(__file__).resolve().parent
counts = []
for k in range(a.trials):
    rng = np.random.default_rng(a.seed + k)
    off = {}
    rows = []
    for p in picks:
        key = (p["net"], p["sta"])
        off.setdefault(key, rng.uniform(a.min_shift, a.max_shift) * rng.choice([-1, 1]))
        q = dict(p)
        q["time"] = (UTCDateTime(p["time"]) + off[key]).isoformat()
        rows.append(q)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "picks").mkdir()
        (td / "meta").mkdir()
        shutil.copy(stations_path, td / "meta" / "stations_qc_pass.csv")
        for f in (out / "meta").glob("ttt_iasp91.npz"):
            shutil.copy(f, td / "meta" / f.name)
        with open(td / "picks" / "picks.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        subprocess.run([sys.executable, str(here / "04_asosiasi_fase.py"), "--outdir", str(td),
                        "--min-stations", str(a.min_stations), "--tol", str(a.tol),
                        "--min-p", str(a.min_p), "--max-dist-km", str(a.max_dist_km),
                        "--max-ptravel-s", str(a.max_ptravel_s),
                        "--fixed-depth-km", str(a.fixed_depth_km),
                        "--grid-step", str(a.grid_step)], check=True, capture_output=True)
        n = sum(1 for _ in csv.DictReader(open(td / "results" / "events_assoc.csv")))
    counts.append(n)
    print(f"percobaan {k + 1}: {n} event palsu")
results_dir = out / "results"
results_dir.mkdir(parents=True, exist_ok=True)
with open(results_dir / "false_alarm_trials.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["trial", "seed", "false_associations"])
    writer.writerows((index + 1, a.seed + index, count) for index, count in enumerate(counts))
mean_count = float(np.mean(counts))
print(f"rata-rata {mean_count:.2f} event asosiasi pada pick teracak ({a.trials} percobaan): {counts}")
print(f"Hasil per percobaan -> {results_dir / 'false_alarm_trials.csv'}")
