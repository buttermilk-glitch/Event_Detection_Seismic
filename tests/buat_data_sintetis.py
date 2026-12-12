#!/usr/bin/env python3
"""
Membuat dataset SINTETIS (jaringan fiktif 'XX', 10 stasiun, 1 hari, 20 Hz, HHZ) untuk menguji
skrip 02-05 tanpa internet. Bukan data nyata dan TIDAK boleh dilaporkan sebagai hasil penelitian.
Berisi 3 event (2 ada di katalog sintetis, 1 tidak) + 2 burst noise lokal (single-station) sebagai trigger palsu.
Pakai:  python tests/buat_data_sintetis.py --outdir /tmp/uji
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from obspy import Catalog, Stream, Trace, UTCDateTime
from obspy.core.event import Event, Magnitude, Origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import KM_PER_DEG, TTTable, haversine_deg  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--outdir", default="data_uji")
a = ap.parse_args()
out = Path(a.outdir)
(out / "raw").mkdir(parents=True, exist_ok=True)
(out / "meta").mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)
SR, T0 = 20.0, UTCDateTime("2021-09-21T00:00:00")
N = int(86400 * SR)
stas = []
for i in range(10):
    stas.append(dict(net="XX", sta=f"ST{i:02d}", loc="", cha="HHZ", lat=round(rng.uniform(-38.2, -36.9), 4),
                     lon=round(rng.uniform(145.0, 147.6), 4), elev=0.0, sample_rate=SR, dist_km=0, coverage_pct=100))
with open(out / "meta" / "stations_selected.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(stas[0].keys()))
    w.writeheader()
    w.writerows(stas)
ttt = TTTable(cache=out / "meta" / "ttt_iasp91.npz")
events = [("2021-09-21T06:00:00", -37.55, 146.30, 8.0, 4000.0, True, 3.5),
          ("2021-09-21T14:00:00", -37.30, 146.80, 10.0, 1500.0, True, 2.8),
          ("2021-09-21T20:00:00", -37.90, 145.70, 6.0, 900.0, False, 0)]
t = np.arange(N) / SR
data = {}
for s in stas:
    micro = 3 * np.sin(2 * np.pi * 0.2 * t + rng.uniform(0, 6))
    data[s["sta"]] = rng.normal(0, 1, N) + micro
for te, la, lo, dep, A0, _, _ in events:
    to = (UTCDateTime(te) - T0)
    for s in stas:
        d = haversine_deg(la, lo, s["lat"], s["lon"])
        dist = max(d * KM_PER_DEG, 10)
        tp, ts = to + ttt.tp(d, dep)[0], to + ttt.ts(d, dep)[0]
        x = data[s["sta"]]
        for tt, f0, dec, amp in ((tp, 5.0, 1.5, A0 / dist), (ts, 3.0, 3.0, 2.5 * A0 / dist)):
            m = t >= tt
            tau = t[m] - tt
            x[m] += amp * np.exp(-tau / dec) * np.sin(2 * np.pi * f0 * tau)
for sta, tt in (("ST03", 10 * 3600.0), ("ST07", 17 * 3600.0)):  # noise burst lokal
    m = (t >= tt) & (t < tt + 15)
    data[sta][m] += 40 * rng.normal(0, 1, m.sum()) * np.exp(-(t[m] - tt) / 5)
for s in stas:
    tr = Trace((data[s["sta"]] * 100).astype(np.int32))
    tr.stats.network, tr.stats.station, tr.stats.location, tr.stats.channel = s["net"], s["sta"], "", "HHZ"
    tr.stats.sampling_rate, tr.stats.starttime = SR, T0
    tr.write(str(out / "raw" / f"XX.{s['sta']}.--.HHZ.2021-09-21.mseed"), format="MSEED")
cat = Catalog()
for te, la, lo, dep, A0, incat, mag in events:
    if not incat:
        continue
    e = Event()
    o = Origin(time=UTCDateTime(te) + 0.8, latitude=la + 0.03, longitude=lo - 0.02, depth=dep * 1000)
    e.origins.append(o)
    e.magnitudes.append(Magnitude(mag=mag, magnitude_type="ML"))
    cat.append(e)
cat.write(str(out / "meta" / "catalog_window.xml"), format="QUAKEML")
print("data sintetis ->", out)
