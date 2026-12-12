#!/usr/bin/env python3
"""
04_asosiasi_fase.py  (BARU)  Asosiasi fase lintas stasiun (grid search / stacking waktu origin).

Gagasan: untuk setiap titik grid (lintang, bujur, kedalaman) dan setiap pick, hitung waktu origin yang
tersirat  t0 = t_pick - T_fase(jarak, kedalaman)  menurut model iasp91 (tabel TauP). Pick-pick yang berasal
dari event yang sama di titik grid yang benar akan menumpuk pada t0 yang sama. Kelompok yang memuat pick dari
>= --min-stations stasiun berbeda (dan >= --min-p pick P) menjadi event; pick yang dipakai tidak dipakai lagi.

Masukan : data/picks/picks.csv, data/meta/stations_selected.csv
Keluaran: data/results/events_assoc.csv, data/results/pick_assignment.csv

Parameter penting (sesuaikan & catat di laporan):
  --tol          toleransi |t0 - t0_median| (detik). Mencakup galat pick + galat model 1D. Default 2,5 s.
  --min-stations jumlah stasiun berbeda minimal per event. Default 3 (pool QC >= 10).
  --fixed-depth-km kedalaman tetap untuk event tepat 3 stasiun (kualitas rendah).
  --max-dist-km / --max-ptravel-s batas jarak dan waktu tempuh P yang ikut asosiasi.
  --grid-step    langkah grid derajat (0,1 deg ~ 11 km).
Risiko: terlalu kecil min-stations/terlalu besar tol -> asosiasi palsu. Ukur dengan uji sintetis/kontrol
(mis. geser waktu pick secara acak lalu jalankan ulang; jumlah event 'palsu' = perkiraan laju false alarm).
Rujukan konsep: asosiasi fase berbasis grid/stacking (mis. REAL, GaMMA, PyOcto) -> verifikasi sitasi sendiri.

Contoh:
    python 04_asosiasi_fase.py --outdir data --min-stations 3 --min-p 3 --max-dist-km 80 --max-ptravel-s 40
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from obspy import UTCDateTime

from common import (
    KM_PER_DEG,
    TTTable,
    azimuth_deg,
    azimuthal_gap,
    haversine_deg,
    inside_station_hull,
    load_stations,
    pipeline_stations_path,
)


def associate(args, stations, picks, min_stations, results_dir):
    results_dir.mkdir(parents=True, exist_ok=True)
    skey = {s["key"]: i for i, s in enumerate(stations)}
    slat = np.array([s["lat"] for s in stations])
    slon = np.array([s["lon"] for s in stations])
    picks = [p for p in picks
             if f"{p['net']}.{p['sta']}" in skey
             and p["phase"] in ("P", "S")
             and float(p["score"] or 0) >= args.min_score]
    if not picks:
        raise SystemExit("Tidak ada pick yang dapat dipakai.")
    pk_sta = np.array([skey[f"{p['net']}.{p['sta']}"] for p in picks])
    pk_ph = np.array([0 if p["phase"] == "P" else 1 for p in picks])
    pk_t = np.array([UTCDateTime(p["time"]).timestamp for p in picks])
    n = len(picks)
    print(f"\nAsosiasi min-stations={min_stations}, min-P={args.min_p}, "
          f"max-dist={args.max_dist_km:g} km, max-P-travel={args.max_ptravel_s:g} s")
    print(f"{n} pick dari {len(set(pk_sta))} stasiun; grid dibangun...")

    if args.bbox:
        la0, la1, lo0, lo1 = args.bbox
    else:
        la0, la1 = slat.min() - args.margin_deg, slat.max() + args.margin_deg
        lo0, lo1 = slon.min() - args.margin_deg, slon.max() + args.margin_deg
    lats = np.arange(la0, la1 + 1e-9, args.grid_step)
    lons = np.arange(lo0, lo1 + 1e-9, args.grid_step)
    ttt = TTTable(cache=args.outdir / "meta" / "ttt_iasp91.npz")
    tol, w2 = args.tol, 2 * args.tol
    depths = list(args.depths)
    if min_stations == 3 and not any(
            np.isclose(depth, args.fixed_depth_km) for depth in depths):
        depths.append(args.fixed_depth_km)

    cands = []
    for dep in depths:
        for la in lats:
            for lo in lons:
                d = haversine_deg(la, lo, slat, slon)
                tp, ts = ttt.tp(d, dep), ttt.ts(d, dep)
                p_eligible = (d * KM_PER_DEG <= args.max_dist_km) & np.isfinite(tp) & (tp <= args.max_ptravel_s)
                phase_tt = np.where(pk_ph == 0, tp[pk_sta], ts[pk_sta])
                active = np.isfinite(phase_tt) & p_eligible[pk_sta]
                active_idx = np.flatnonzero(active)
                if len(active_idx) < min_stations:
                    continue
                t0 = pk_t[active_idx] - phase_tt[active_idx]
                order = np.argsort(t0)
                sorted_t0 = t0[order]
                right = np.searchsorted(sorted_t0, sorted_t0 + w2, side="right")
                counts = right - np.arange(len(active_idx))
                starts = np.where(counts >= min_stations)[0]
                if not len(starts):
                    continue
                used = np.zeros(len(active_idx), bool)
                for i in starts[np.argsort(-counts[starts], kind="stable")]:
                    if used[i]:
                        continue
                    local = order[i:right[i]]
                    idx = active_idx[local]
                    if len(np.unique(pk_sta[idx])) >= min_stations:
                        cands.append((dep, la, lo, idx.copy(),
                                      (pk_t[idx] - phase_tt[idx]).copy()))
                        used[local] = True
    print(f"{len(cands)} kandidat kelompok sebelum seleksi")

    def summarize(idx, t0_values):
        median = np.median(t0_values)
        best = {}
        for pick_index, implied_origin in zip(idx, t0_values):
            key = (pk_sta[pick_index], pk_ph[pick_index])
            if key not in best or abs(implied_origin - median) < abs(best[key][1] - median):
                best[key] = (pick_index, implied_origin)
        keep = [(pick_index, implied_origin) for pick_index, implied_origin in best.values()
                if abs(implied_origin - median) <= tol]
        if not keep:
            return None
        kept_idx = np.array([pick_index for pick_index, _ in keep])
        kept_t0 = np.array([implied_origin for _, implied_origin in keep])
        median = np.median(kept_t0)
        return kept_idx, median, float(np.sqrt(np.mean((kept_t0 - median) ** 2)))

    scored = []
    for dep, la, lo, idx, implied_origins in cands:
        result = summarize(idx, implied_origins)
        if result:
            station_count = len(set(pk_sta[result[0]]))
            scored.append((station_count, result[2], dep, la, lo, idx, implied_origins))
    scored.sort(key=lambda item: (-item[0], item[1]))

    used_pick = np.zeros(n, bool)
    events, assignments = [], []
    for _, _, dep, la, lo, idx, implied_origins in scored:
        free = ~used_pick[idx]
        if free.sum() < min_stations:
            continue
        result = summarize(idx[free], implied_origins[free])
        if not result:
            continue
        kept, origin, rms = result
        station_ids = sorted(set(pk_sta[kept]))
        if len(station_ids) < min_stations or int((pk_ph[kept] == 0).sum()) < args.min_p:
            continue
        if len(station_ids) == 3 and not np.isclose(dep, args.fixed_depth_km):
            continue
        used_pick[kept] = True
        event_id = f"A{len(events) + 1:03d}"
        station_dists = haversine_deg(la, lo, slat[station_ids], slon[station_ids]) * KM_PER_DEG
        station_azimuths = azimuth_deg(la, lo, slat[station_ids], slon[station_ids])
        max_p_travel = float(np.max(ttt.tp(
            station_dists / KM_PER_DEG, dep)))
        event = dict(
            event_id=event_id,
            origin_time=UTCDateTime(origin).isoformat(),
            lat=round(la, 4),
            lon=round(lo, 4),
            depth_km=float(dep),
            depth_mode="fixed_low_quality" if len(station_ids) == 3 else "grid",
            n_stations=len(station_ids),
            n_picks=len(kept),
            n_P=int((pk_ph[kept] == 0).sum()),
            n_S=int((pk_ph[kept] == 1).sum()),
            rms_s=round(rms, 3),
            azimuthal_gap_deg=round(azimuthal_gap(station_azimuths), 1),
            inside_station_hull=inside_station_hull(la, lo, stations),
            max_station_distance_km=round(float(np.max(station_dists)), 1),
            max_p_travel_s=round(max_p_travel, 2),
            association_min_stations=min_stations,
        )
        events.append(event)
        for pick_index in kept:
            station_id = pk_sta[pick_index]
            phase_time = (ttt.tp if pk_ph[pick_index] == 0 else ttt.ts)(
                station_dists[np.where(station_ids == station_id)[0][0]] / KM_PER_DEG, dep
            )[0]
            assignments.append(dict(
                event_id=event_id,
                net=stations[station_id]["net"],
                sta=stations[station_id]["sta"],
                phase="P" if pk_ph[pick_index] == 0 else "S",
                pick_time=UTCDateTime(pk_t[pick_index]).isoformat(),
                residual_s=round(pk_t[pick_index] - origin - phase_time, 3),
                dist_km=round(float(haversine_deg(
                    la, lo, stations[station_id]["lat"], stations[station_id]["lon"]) * KM_PER_DEG), 1),
            ))

    events.sort(key=lambda event: event["origin_time"])
    event_fields = [
        "event_id", "origin_time", "lat", "lon", "depth_km", "depth_mode",
        "n_stations", "n_picks", "n_P", "n_S", "rms_s",
        "azimuthal_gap_deg", "inside_station_hull", "max_station_distance_km",
        "max_p_travel_s", "association_min_stations",
    ]
    with open(results_dir / "events_assoc.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=event_fields)
        writer.writeheader()
        writer.writerows(events)
    with open(results_dir / "pick_assignment.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "event_id", "net", "sta", "phase", "pick_time", "residual_s", "dist_km",
        ])
        writer.writeheader()
        writer.writerows(assignments)
    params = dict(
        min_stations=min_stations, min_p=args.min_p, max_dist_km=args.max_dist_km,
        max_ptravel_s=args.max_ptravel_s, fixed_depth_km=args.fixed_depth_km,
        tol_s=args.tol, grid_step_deg=args.grid_step, depths_km=depths,
    )
    with open(results_dir / "association_parameters.json", "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)
    print(f"{len(events)} event hasil asosiasi -> {results_dir / 'events_assoc.csv'}")
    print(f"Pick terpakai: {int(used_pick.sum())}/{n}; sisanya tidak terasosiasi.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="data")
    ap.add_argument("--stations-file", default="")
    ap.add_argument("--picks", default="")
    ap.add_argument("--tol", type=float, default=2.5)
    ap.add_argument("--min-stations", type=int, default=3)
    ap.add_argument("--min-p", type=int, default=3, help="pick P minimal dalam kelompok")
    ap.add_argument("--sweep-min-stations", type=int, nargs="+", default=[],
                    help="juga jalankan ambang terpisah, misalnya 3 4 5 6")
    ap.add_argument("--fixed-depth-km", type=float, default=10.0,
                    help="kedalaman tetap untuk event yang didukung tepat 3 stasiun")
    ap.add_argument("--max-dist-km", type=float, default=80.0,
                    help="jarak episenter-stasiun maksimum yang dipakai")
    ap.add_argument("--max-ptravel-s", type=float, default=40.0,
                    help="waktu tempuh P maksimum stasiun yang dipakai")
    ap.add_argument("--grid-step", type=float, default=0.1)
    ap.add_argument("--margin-deg", type=float, default=0.5, help="perluasan grid di luar sebaran stasiun")
    ap.add_argument("--bbox", type=float, nargs=4, metavar=("LAT_MIN", "LAT_MAX", "LON_MIN", "LON_MAX"))
    ap.add_argument("--depths", type=float, nargs="+", default=[5.0, 10.0, 20.0, 30.0])
    ap.add_argument("--min-score", type=float, default=0.0, help="buang pick dengan score < nilai ini")
    args = ap.parse_args()

    args.outdir = Path(args.outdir)
    if args.min_stations < 3 or args.min_p < 1:
        raise SystemExit("--min-stations minimal 3 dan --min-p minimal 1.")
    if args.max_dist_km <= 0 or args.max_ptravel_s <= 0:
        raise SystemExit("--max-dist-km dan --max-ptravel-s harus lebih besar dari 0.")
    stations = load_stations(pipeline_stations_path(args.outdir, args.stations_file))
    picks_path = Path(args.picks) if args.picks else args.outdir / "picks" / "picks.csv"
    with open(picks_path, newline="") as f:
        picks = list(csv.DictReader(f))
    run_association = lambda threshold, target: associate(
        args, stations, picks, threshold, target
    )
    run_association(args.min_stations, args.outdir / "results")
    sweep = sorted(set(args.sweep_min_stations))
    for threshold in sweep:
        if threshold < 3:
            raise SystemExit("Semua nilai --sweep-min-stations harus >= 3.")
        if threshold == args.min_stations:
            target = args.outdir / "results" / f"sweep_min_stations_{threshold}"
            target.mkdir(parents=True, exist_ok=True)
            for name in ("events_assoc.csv", "pick_assignment.csv", "association_parameters.json"):
                (target / name).write_bytes((args.outdir / "results" / name).read_bytes())
            print(f"Hasil sweep min-stations={threshold} disimpan di {target}")
        else:
            run_association(threshold, args.outdir / "results" / f"sweep_min_stations_{threshold}")


if __name__ == "__main__":
    main()
