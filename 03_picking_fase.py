#!/usr/bin/env python3
"""
03_picking_fase.py  (BARU)  Picking fase P (dan S bila ada komponen horizontal) per stasiun.

Keluaran: data/picks/picks.csv  (net, sta, cha, phase, time, score, method)
Pick di sini bersifat OTOMATIS (bukan manual pick). 'score' = SNR sederhana (maks|x| 5 s setelah pick
dibagi RMS 20 s sebelum pick), bukan probabilitas.

Dua metode:
  --method stalta    (default, teruji pada data sintetis)
        CF = envelope; classic_sta_lta (ObsPy); trigger_onset; durasi minimum & pemisahan minimum;
        onset dihaluskan dengan AIC (Maeda-style) di jendela sekitar trigger  [--no-aic untuk mematikan].
        S: HANYA bila stasiun punya komponen horizontal (N/E atau 1/2): STA/LTA pendek pada envelope
        horizontal di jendela setelah P. Belum divalidasi pada data nyata.
  --method phasenet  (opsional; BELUM diuji di lingkungan penulis)
        Memakai SeisBench PhaseNet. Perlu: pip install seisbench torch, dan unduhan bobot model.
        Model dilatih untuk 3 komponen; bila hanya Z tersedia, hasil S tidak dapat diandalkan -> gunakan
        pick P saja (--phasenet-p-only, default aktif). Verifikasi pada sampling rate data Anda.
        Rujukan metode (perlu Anda verifikasi sebelum dikutip): Zhu & Beroza (2019) GJI 216(1).

Contoh:
    python 03_picking_fase.py --outdir data --method stalta --sta-len 1 --lta-len 30 --on 4 --off 1.5
"""
import argparse
import csv
import glob
from collections import defaultdict
from pathlib import Path

import numpy as np
from obspy import Stream, UTCDateTime, read
from obspy.signal.filter import envelope
from obspy.signal.trigger import classic_sta_lta, trigger_onset

from common import load_stations, pipeline_stations_path


def merge_triggers(trigs, sr, min_dur, min_sep):
    out = []
    for on, off in trigs:
        if (off - on) / sr < min_dur:
            continue
        if out and (on - out[-1][1]) / sr < min_sep:
            out[-1] = (out[-1][0], off)
        else:
            out.append((on, off))
    return out


def aic_refine(x, i0, i1):
    """Indeks minimum fungsi AIC pada x[i0:i1]; None bila di tepi/ tidak informatif."""
    seg = x[i0:i1].astype(np.float64)
    n = len(seg)
    if n < 20:
        return None
    k = np.arange(2, n - 2)
    c1 = np.cumsum(seg), np.cumsum(seg ** 2)
    m1 = c1[0][k - 1] / k
    v1 = np.maximum(c1[1][k - 1] / k - m1 ** 2, 1e-30)
    tot0, tot1 = c1[0][-1], c1[1][-1]
    cnt2 = n - k
    m2 = (tot0 - c1[0][k - 1]) / cnt2
    v2 = np.maximum((tot1 - c1[1][k - 1]) / cnt2 - m2 ** 2, 1e-30)
    aic = k * np.log(v1) + cnt2 * np.log(v2)
    j = int(np.argmin(aic))
    if j < 3 or j > len(aic) - 4:
        return None
    return i0 + int(k[j])


def snr_at(x, i, sr):
    a, b = max(0, i - int(20 * sr)), i
    c, d = i, min(len(x), i + int(5 * sr))
    if b - a < 10 or d - c < 10:
        return float("nan")
    noise = np.sqrt(np.mean(x[a:b].astype(float) ** 2))
    return float(np.max(np.abs(x[c:d])) / noise) if noise > 0 else float("nan")


def pick_p_stalta(tr, args):
    sr = tr.stats.sampling_rate
    x = tr.data.astype(np.float64)
    env = envelope(x)
    nsta, nlta = int(args.sta_len * sr), int(args.lta_len * sr)
    if len(x) <= nlta + nsta:
        return []
    cft = classic_sta_lta(env, nsta, nlta)
    cft[:nlta] = 0.0  # LTA belum penuh
    trigs = merge_triggers(trigger_onset(cft, args.on, args.off), sr, args.min_dur, args.min_sep)
    picks = []
    for on, off in trigs:
        i = on
        if not args.no_aic:
            j = aic_refine(x, max(0, on - int(args.aic_pre * sr)), min(len(x), on + int(args.aic_post * sr)))
            if j is not None:
                i = j
        picks.append(("P", tr.stats.starttime + i / sr, snr_at(x, i, sr)))
    return picks


def pick_s_horizontal(h_traces, p_time, args):
    """S: STA/LTA pendek pada envelope gabungan horizontal setelah P. Heuristik, belum divalidasi."""
    sr = h_traces[0].stats.sampling_rate
    t0, t1 = p_time + args.s_min_after, p_time + args.s_max_after
    segs = [tr.slice(p_time - 30, t1) for tr in h_traces]
    if any(len(s.data) < 50 for s in segs):
        return None
    n = min(len(s.data) for s in segs)
    env = np.sqrt(sum(envelope(s.data[:n].astype(float)) ** 2 for s in segs))
    nsta, nlta = max(1, int(0.5 * sr)), int(5 * sr)
    if n <= nlta + nsta:
        return None
    cft = classic_sta_lta(env, nsta, nlta)
    sample_times = segs[0].stats.starttime.timestamp + np.arange(n) / sr
    ok = (sample_times >= t0.timestamp) & (sample_times <= t1.timestamp) & (cft > args.s_thresh)
    if not ok.any():
        return None
    i = int(np.argmax(ok))
    return UTCDateTime(sample_times[i]), float(cft[i])


def read_station_files(out, net, sta, band):
    by_day = defaultdict(lambda: defaultdict(Stream))
    for fn in sorted(glob.glob(str(out / "processed" / f"{net}.{sta}.*.{band}?.*.proc.mseed"))):
        parts = Path(fn).name.split(".")
        day, cha = parts[4], parts[3]
        by_day[day][cha] += read(fn)
    return by_day


def run_phasenet(out, stations, args):
    try:
        import seisbench.models as sbm
    except ImportError:
        raise SystemExit("seisbench belum terpasang. pip install seisbench torch (lihat README).")
    model = sbm.PhaseNet.from_pretrained(args.phasenet_weights)
    rows = []
    for s in stations:
        net, sta, band = s["net"], s["sta"], s["cha"][:2]
        for day, chans in read_station_files(out, net, sta, band).items():
            st = Stream()
            for c in chans.values():
                st += c
            st.merge(method=1, fill_value=0)
            res = model.classify(st, P_threshold=args.p_thresh, S_threshold=args.s_thresh_pn)
            for p in res.picks:
                if args.phasenet_p_only and p.phase != "P":
                    continue
                rows.append(dict(net=net, sta=sta, cha=s["cha"], phase=p.phase, time=p.peak_time.isoformat(),
                                 score=round(float(p.peak_value), 3), method="phasenet"))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="data")
    ap.add_argument("--stations-file", default="")
    ap.add_argument("--method", choices=["stalta", "phasenet"], default="stalta")
    ap.add_argument("--sta-len", type=float, default=1.0)
    ap.add_argument("--lta-len", type=float, default=30.0)
    ap.add_argument("--on", type=float, default=4.0)
    ap.add_argument("--off", type=float, default=1.5)
    ap.add_argument("--min-dur", type=float, default=2.0)
    ap.add_argument("--min-sep", type=float, default=30.0)
    ap.add_argument("--aic-pre", type=float, default=4.0, help="detik sebelum onset trigger untuk jendela AIC")
    ap.add_argument("--aic-post", type=float, default=2.0)
    ap.add_argument("--no-aic", action="store_true")
    ap.add_argument("--s-min-after", type=float, default=1.0)
    ap.add_argument("--s-max-after", type=float, default=60.0)
    ap.add_argument("--s-thresh", type=float, default=3.0)
    ap.add_argument("--no-s", action="store_true", help="jangan coba pick S dari horizontal")
    ap.add_argument("--phasenet-weights", default="original")
    ap.add_argument("--p-thresh", type=float, default=0.3)
    ap.add_argument("--s-thresh-pn", type=float, default=0.3)
    ap.add_argument("--phasenet-p-only", action="store_true", default=True)
    args = ap.parse_args()

    out = Path(args.outdir)
    (out / "picks").mkdir(parents=True, exist_ok=True)
    stations = load_stations(pipeline_stations_path(out, args.stations_file))

    if args.method == "phasenet":
        rows = run_phasenet(out, stations, args)
    else:
        rows = []
        for s in stations:
            net, sta, band = s["net"], s["sta"], s["cha"][:2]
            days = read_station_files(out, net, sta, band)
            if not days:
                print(f"[PERINGATAN] {net}.{sta}: tidak ada file processed")
                continue
            n0 = len(rows)
            for day, chans in sorted(days.items()):
                zc = [c for c in chans if c.endswith("Z")]
                hc = [c for c in chans if c[-1] in "NE12"]
                if not zc:
                    continue
                if not args.no_s and len(hc) < 2:
                    print(f"[PERINGATAN] {net}.{sta} {day}: komponen horizontal tidak tersedia; "
                          "S tidak dipick (S dari Z lemah dan tidak dipakai).")
                for tr in chans[zc[0]]:
                    for ph, t, sc in pick_p_stalta(tr, args):
                        rows.append(dict(net=net, sta=sta, cha=zc[0], phase=ph, time=t.isoformat(),
                                         score=round(sc, 2), method="stalta"))
                        if not args.no_s and len(hc) >= 2:
                            hs = [chans[h].slice(t - 40, t + args.s_max_after + 5) for h in hc[:2]]
                            hs = [x[0] for x in hs if len(x)]
                            if len(hs) == 2:
                                r = pick_s_horizontal(hs, t, args)
                                if r:
                                    rows.append(dict(net=net, sta=sta, cha="+".join(hc[:2]), phase="S",
                                                     time=r[0].isoformat(), score=round(r[1], 2),
                                                     method="stalta_horiz"))
            print(f"{net}.{sta}: {len(rows) - n0} pick")
    rows.sort(key=lambda r: r["time"])
    with open(out / "picks" / "picks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["net", "sta", "cha", "phase", "time", "score", "method"])
        w.writeheader()
        w.writerows(rows)
    nP = sum(r["phase"] == "P" for r in rows)
    print(f"Total {len(rows)} pick (P={nP}, S={len(rows) - nP}) -> {out/'picks'/'picks.csv'}")
    print("Ingat: ini pick OTOMATIS; mayoritas dapat berupa noise sampai lolos asosiasi (skrip 04).")


if __name__ == "__main__":
    main()
