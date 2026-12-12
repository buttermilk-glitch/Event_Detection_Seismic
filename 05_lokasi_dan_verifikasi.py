#!/usr/bin/env python3
"""
05_lokasi_dan_verifikasi.py  (BARU)  Relokasi, pembandingan katalog, status event, plot.

Masukan : data/results/events_assoc.csv, pick_assignment.csv, data/meta/stations_selected.csv,
          data/meta/catalog_window.xml (opsional), data/processed/*.proc.mseed (untuk record section)
Keluaran: data/results/events_final.csv       tabel akhir per event (untuk laporan)
          data/results/catalog_missed.csv     event katalog yang TIDAK menghasilkan event asosiasi
          data/figures/events/evt_<ID>.png    record section (urut waktu tiba P prediksi)
          data/results/catalog_arrival_validation.csv, catalog_pair_checks.csv
          data/figures/peta_event_stasiun.png skema lintang-bujur (tanpa peta dasar)

Relokasi: kuadrat terkecil robust (soft-L1) atas (lintang, bujur, [kedalaman], t0) dengan tabel waktu
tempuh iasp91. Kedalaman default DIKUNCI pada nilai grid asosiasi (--depth-mode fixed) karena sebaran stasiun
regional biasanya tidak membatasi kedalaman; pakai --depth-mode free dengan hati-hati.
err_h_km adalah perkiraan dari linearisasi (JtJ), BUKAN estimasi formal (mis. NonLinLoc).

STATUS (definisi OPERASIONAL proyek; ambang bukan dari literatur, ubah lewat argumen & laporkan):
  CONFIRMED_KATALOG : cocok katalog (|dt|<=--cat-dt s dan jarak<=--cat-km km), n_stasiun>=--conf-stations,
                      rms<=--conf-rms s, gap azimut<=--max-gap-deg derajat, dan coverage event cukup
  KANDIDAT_BARU     : memenuhi syarat kualitas yang sama tetapi TIDAK ada di katalog -> perlu tinjauan manual
  PROBABLE          : lainnya (stasiun lebih sedikit/rms lebih besar/gap azimut besar, atau cocok katalog lemah)
Bukan validasi badan seismologi dan bukan hasil manual picking.

Contoh:
    python 05_lokasi_dan_verifikasi.py --outdir data --conf-stations 6 --conf-rms 1.0
"""
import argparse
import csv
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from obspy import UTCDateTime, read, read_events
from scipy.optimize import least_squares

from common import (
    KM_PER_DEG,
    TTTable,
    azimuth_deg,
    azimuthal_gap,
    haversine_deg,
    has_full_coverage,
    inside_station_hull,
    load_stations,
    pipeline_stations_path,
)


def load_trace_intervals(out, stations):
    intervals = {}
    for station in stations:
        pattern = str(out / "processed" /
                     f"{station['net']}.{station['sta']}.*.{station['cha']}.*.proc.mseed")
        station_intervals = []
        for filename in glob.glob(pattern):
            for trace in read(filename, headonly=True):
                station_intervals.append((
                    trace.stats.starttime.timestamp,
                    trace.stats.endtime.timestamp,
                    1.0 / trace.stats.sampling_rate,
                ))
        intervals[station["key"]] = sorted(station_intervals)
    return intervals


def relocate(ev, picks, stations_by_key, ttt, mode, t_ref):
    sl = np.array([stations_by_key[p["key"]]["lat"] for p in picks])
    so = np.array([stations_by_key[p["key"]]["lon"] for p in picks])
    isS = np.array([p["phase"] == "S" for p in picks])
    tt = np.array([UTCDateTime(p["pick_time"]).timestamp - t_ref for p in picks])
    lat0, lon0, dep0 = float(ev["lat"]), float(ev["lon"]), float(ev["depth_km"])
    t00 = UTCDateTime(ev["origin_time"]).timestamp - t_ref
    free = mode == "free"

    def unpack(x):
        return x[0], x[1], (x[2] if free else dep0), x[-1]

    def res(x):
        la, lo, dp, t0 = unpack(x)
        d = haversine_deg(la, lo, sl, so)
        pred = np.where(isS, ttt.ts(d, dp), ttt.tp(d, dp))
        return tt - t0 - pred

    x0 = [lat0, lon0] + ([dep0] if free else []) + [t00]
    lo_b = [lat0 - 1, lon0 - 1] + ([0.0] if free else []) + [t00 - 20]
    hi_b = [lat0 + 1, lon0 + 1] + ([50.0] if free else []) + [t00 + 20]
    xs = [0.1, 0.1] + ([10.0] if free else []) + [1.0]
    r = least_squares(res, x0, bounds=(lo_b, hi_b), loss="soft_l1", f_scale=1.0, x_scale=xs)
    la, lo, dp, t0 = unpack(r.x)
    resid = res(r.x)
    n, k = len(picks), len(r.x)
    rms = float(np.sqrt(np.mean(resid ** 2)))
    errh = float("nan")
    if n > k:
        try:
            J = r.jac
            cov = np.linalg.inv(J.T @ J) * (np.sum(resid ** 2) / (n - k))
            sx = np.sqrt(np.abs(np.diag(cov)[:2])) * KM_PER_DEG
            errh = float(np.hypot(sx[0], sx[1] * np.cos(np.radians(la))))
        except np.linalg.LinAlgError:
            pass
    unique_stations = {}
    for pick in picks:
        unique_stations.setdefault(pick["key"], stations_by_key[pick["key"]])
    az = azimuth_deg(
        la, lo,
        np.array([station["lat"] for station in unique_stations.values()]),
        np.array([station["lon"] for station in unique_stations.values()]),
    )
    return dict(lat=la, lon=lo, depth=dp, t0=t_ref + t0, rms=rms, errh=errh,
                gap=azimuthal_gap(az), resid=resid)


def load_catalog(path):
    if not path.exists():
        print("[info] katalog tidak ditemukan -> semua event dianggap tanpa pembanding katalog")
        return []
    out = []
    for e in read_events(str(path)):
        o = e.preferred_origin() or e.origins[0]
        m = e.preferred_magnitude() or (e.magnitudes[0] if e.magnitudes else None)
        out.append(dict(id=str(e.resource_id).split("/")[-1], t=o.time.timestamp, lat=o.latitude, lon=o.longitude,
                        depth_km=(o.depth / 1000.0 if o.depth is not None else None),
                        mag=(m.mag if m else float("nan")), mtype=(m.magnitude_type if m else "")))
    return out


def record_section(out, ev, stations, ttt, window_pre=10):
    t0 = ev["t0"]
    rows = []
    for s in stations:
        d = haversine_deg(ev["lat"], ev["lon"], s["lat"], s["lon"])
        p_arrival = float(ttt.tp(d, ev["depth"])[0])
        s_arrival = float(ttt.ts(d, ev["depth"])[0])
        rows.append((p_arrival, s_arrival, d, s))
    rows.sort(key=lambda row: row[0])
    tmax = max((row[1] for row in rows if np.isfinite(row[1])), default=40.0) + 10.0
    t_start, t_end = UTCDateTime(t0 - window_pre), UTCDateTime(t0 + tmax)
    fig, ax = plt.subplots(figsize=(12, 7))
    station_y = {row[3]["key"]: index for index, row in enumerate(rows)}
    for index, (p_arrival, s_arrival, d, s) in enumerate(rows):
        st = None
        for day in sorted({t_start.strftime("%Y-%m-%d"), t_end.strftime("%Y-%m-%d")}):
            fn = out / "processed" / f"{s['net']}.{s['sta']}.{s['loc'] or '--'}.{s['cha']}.{day}.proc.mseed"
            if fn.exists():
                part = read(str(fn), starttime=t_start, endtime=t_end)
                st = part if st is None else st + part
        if st is None or not len(st):
            ax.text(0, index, f"{s['key']} (data tidak tersedia)", fontsize=7, va="center")
            continue
        st.merge(method=1, fill_value=0)
        tr = st[0]
        x = tr.data.astype(float)
        if np.max(np.abs(x)) == 0:
            continue
        amplitude = 0.35 * x / np.max(np.abs(x))
        ax.plot(tr.times("timestamp") - t0, index + amplitude, lw=0.5, color="k")
        ax.plot([p_arrival] * 2, [index - 0.35, index + 0.35], color="tab:blue", lw=1.2)
        if np.isfinite(s_arrival):
            ax.plot([s_arrival] * 2, [index - 0.35, index + 0.35], color="tab:green", lw=1.2)
    for p in ev["picks"]:
        key = p.get("key", f"{p['net']}.{p['sta']}")
        if key in station_y:
            ax.plot(UTCDateTime(p["pick_time"]).timestamp - t0, station_y[key],
                    marker="v" if p["phase"] == "P" else "^", color="tab:red", ms=5, ls="")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([row[3]["key"] for row in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("waktu sejak origin hasil relokasi (s)")
    ax.set_ylabel("stasiun (urut waktu tiba P prediksi; terawal di atas)")
    ax.set_title(
        f"{ev['event_id']} {UTCDateTime(t0).isoformat()}  n={ev['n_st']}  "
        f"gap={ev['gap']:.1f}°  RMS={ev['rms']:.2f}s  [{ev['status']}]\n"
        "P biru, S hijau = prediksi iasp91; segitiga merah = pick otomatis",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "figures" / "events" / f"evt_{ev['event_id']}.png", dpi=130)
    plt.close(fig)


def plot_sp_time_distance(out, pairs, ttt, max_dist_km):
    fig, ax = plt.subplots(figsize=(8, 5))
    event_ids = sorted({pair["event_id"] for pair in pairs})
    for event_id in event_ids:
        selected = [pair for pair in pairs if pair["event_id"] == event_id]
        ax.scatter([pair["distance_km"] for pair in selected],
                   [pair["sp_s"] for pair in selected], s=28, label=event_id)
    depths = sorted({pair["depth_km"] for pair in pairs})
    distances = np.linspace(0.0, max_dist_km, 160)
    for depth in depths:
        delta = ttt.ts(distances / KM_PER_DEG, depth) - ttt.tp(distances / KM_PER_DEG, depth)
        ax.plot(distances, delta, lw=1, alpha=0.65, label=f"iasp91 h={depth:g} km")
    if not pairs:
        ax.text(0.5, 0.5, "Belum ada pasangan pick P-S untuk dibandingkan",
                ha="center", va="center", transform=ax.transAxes)
    ax.set_xlim(0, max_dist_km)
    ax.set_xlabel("jarak episentral hasil relokasi (km)")
    ax.set_ylabel("waktu S-P teramati (s)")
    ax.set_title("Waktu S-P terhadap jarak; garis = prediksi iasp91")
    ax.grid(alpha=0.3)
    if event_ids or depths:
        ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "figures" / "sp_time_distance.png", dpi=140)
    plt.close(fig)


def validate_catalog_arrivals(catalog, stations, picks, ttt, tolerance_s, vmin_km_s):
    arrivals, station_arrivals = [], {}
    picks_by_station_phase = {}
    for pick in picks:
        key = (f"{pick['net']}.{pick['sta']}", pick["phase"])
        picks_by_station_phase.setdefault(key, []).append(pick)
    for catalog_event in catalog:
        origin = catalog_event["t"]
        depth_km = catalog_event.get("depth_km")
        depth_assumed = depth_km is None
        if depth_assumed:
            depth_km = 10.0
        by_phase = {"P": [], "S": []}
        for station in stations:
            distance_deg = haversine_deg(
                catalog_event["lat"], catalog_event["lon"], station["lat"], station["lon"])
            for phase, travel_time in (
                ("P", float(ttt.tp(distance_deg, depth_km)[0])),
                ("S", float(ttt.ts(distance_deg, depth_km)[0])),
            ):
                predicted = origin + travel_time
                station_picks = picks_by_station_phase.get((station["key"], phase), [])
                nearest = min(
                    station_picks,
                    key=lambda pick: abs(UTCDateTime(pick["time"]).timestamp - predicted),
                    default=None,
                )
                delta = (UTCDateTime(nearest["time"]).timestamp - predicted
                         if nearest else float("nan"))
                hit = bool(nearest and abs(delta) <= tolerance_s)
                method = nearest.get("method", "unknown") if hit else "none"
                guided = "guided" in method.lower()
                row = dict(
                    catalog_id=catalog_event["id"], station=station["key"], phase=phase,
                    catalog_depth_km=depth_km, depth_assumed=depth_assumed,
                    predicted_arrival_utc=UTCDateTime(predicted).isoformat(),
                    observed_pick_utc=nearest["time"] if hit else "",
                    pick_delta_s=round(delta, 3) if hit else "",
                    within_tolerance=hit, picker=method,
                    count_for_blind_recall=bool(hit and not guided),
                )
                arrivals.append(row)
                if hit:
                    by_phase[phase].append((station, UTCDateTime(nearest["time"]).timestamp))
        station_arrivals[catalog_event["id"]] = by_phase

    pair_checks = []
    for catalog_event in catalog:
        by_phase = station_arrivals[catalog_event["id"]]
        for phase, picks_for_phase in by_phase.items():
            for i, (station_a, time_a) in enumerate(picks_for_phase):
                for station_b, time_b in picks_for_phase[i + 1:]:
                    station_distance = haversine_deg(
                        station_a["lat"], station_a["lon"],
                        station_b["lat"], station_b["lon"],
                    ) * KM_PER_DEG
                    observed_delta = abs(time_a - time_b)
                    max_allowed = station_distance / vmin_km_s
                    pair_checks.append(dict(
                        catalog_id=catalog_event["id"], phase=phase,
                        station_a=station_a["key"], station_b=station_b["key"],
                        station_distance_km=round(station_distance, 2),
                        observed_arrival_delta_s=round(observed_delta, 3),
                        max_allowed_delta_s=round(max_allowed, 3),
                        passes_physical_bound=observed_delta <= max_allowed,
                    ))
    return arrivals, pair_checks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="data")
    ap.add_argument("--stations-file", default="")
    ap.add_argument("--catalog", default="")
    ap.add_argument("--depth-mode", choices=["fixed", "free"], default="fixed")
    ap.add_argument("--max-dist-km", type=float, default=80.0)
    ap.add_argument("--max-ptravel-s", type=float, default=40.0)
    ap.add_argument("--max-gap-deg", type=float, default=180.0)
    ap.add_argument("--min-data-stations", type=int, default=3)
    ap.add_argument("--sp-tol-km", type=float, default=20.0)
    ap.add_argument("--catalog-arrival-tol-s", type=float, default=2.5)
    ap.add_argument("--vmin-km-s", type=float, default=2.0,
                    help="minimum velocity for the station-pair arrival-time bound")
    ap.add_argument("--cat-dt", type=float, default=10.0, help="toleransi selisih origin vs katalog (s)")
    ap.add_argument("--cat-km", type=float, default=60.0, help="toleransi selisih episenter vs katalog (km)")
    ap.add_argument("--conf-stations", type=int, default=4)
    ap.add_argument("--conf-rms", type=float, default=1.0)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    out = Path(args.outdir)
    if args.max_dist_km <= 0 or args.max_ptravel_s <= 0 or not 0 < args.max_gap_deg <= 360:
        raise SystemExit("--max-dist-km/--max-ptravel-s harus > 0 dan --max-gap-deg harus di antara 0 dan 360.")
    if args.min_data_stations < 1 or args.sp_tol_km < 0:
        raise SystemExit("--min-data-stations harus >= 1 dan --sp-tol-km harus >= 0.")
    (out / "figures" / "events").mkdir(parents=True, exist_ok=True)
    stations = load_stations(pipeline_stations_path(out, args.stations_file))
    by_key = {s["key"]: s for s in stations}
    ttt = TTTable(cache=out / "meta" / "ttt_iasp91.npz")
    evs = list(csv.DictReader(open(out / "results" / "events_assoc.csv", newline="")))
    asg = list(csv.DictReader(open(out / "results" / "pick_assignment.csv", newline="")))
    with open(out / "picks" / "picks.csv", newline="") as f:
        all_picks = list(csv.DictReader(f))
    for a in asg:
        a["key"] = f"{a['net']}.{a['sta']}"
        a["dist_km"] = float(a["dist_km"])
    cat = load_catalog(Path(args.catalog) if args.catalog else out / "meta" / "catalog_window.xml")
    if args.vmin_km_s <= 0 or args.catalog_arrival_tol_s < 0:
        raise SystemExit("--vmin-km-s harus > 0 dan --catalog-arrival-tol-s harus >= 0.")
    catalog_arrivals, catalog_pair_checks = validate_catalog_arrivals(
        cat, stations, all_picks, ttt, args.catalog_arrival_tol_s, args.vmin_km_s,
    )
    with open(out / "results" / "catalog_arrival_validation.csv", "w", newline="") as f:
        fields = [
            "catalog_id", "station", "phase", "catalog_depth_km", "depth_assumed",
            "predicted_arrival_utc",
            "observed_pick_utc", "pick_delta_s", "within_tolerance", "picker",
            "count_for_blind_recall",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(catalog_arrivals)
    with open(out / "results" / "catalog_pair_checks.csv", "w", newline="") as f:
        fields = [
            "catalog_id", "phase", "station_a", "station_b", "station_distance_km",
            "observed_arrival_delta_s", "max_allowed_delta_s", "passes_physical_bound",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(catalog_pair_checks)
    t_ref = UTCDateTime(evs[0]["origin_time"]).timestamp if evs else 0.0
    trace_intervals = load_trace_intervals(out, stations)
    print(f"Quality checks: max-dist={args.max_dist_km:g} km, max-P-travel={args.max_ptravel_s:g} s, "
          f"max-gap={args.max_gap_deg:g} deg, min event data stations={args.min_data_stations}, "
          f"S-P tolerance={args.sp_tol_km:g} km")

    final, matched_cat, filter_report, sp_pairs = [], set(), [], []
    for ev in evs:
        picks = [a for a in asg if a["event_id"] == ev["event_id"]]
        for pick in picks:
            pick["key"] = f"{pick['net']}.{pick['sta']}"
            pick["dist_km"] = float(pick["dist_km"])
        n_st = len({p["key"] for p in picks})
        relocation_mode = "fixed" if n_st == 3 else args.depth_mode
        r = relocate(ev, picks, by_key, ttt, relocation_mode, t_ref)
        used_stations = [by_key[key] for key in {p["key"] for p in picks}]
        used_distances = np.array([
            haversine_deg(r["lat"], r["lon"], station["lat"], station["lon"])
            for station in used_stations
        ])
        used_distances_km = used_distances * KM_PER_DEG
        max_used_distance_km = float(np.max(used_distances_km)) if len(used_distances_km) else 0.0
        max_used_p_travel_s = (
            float(np.max(ttt.tp(used_distances, r["depth"]))) if len(used_distances) else 0.0
        )
        best = None
        for c in cat:
            dt = r["t0"] - c["t"]
            dkm = haversine_deg(r["lat"], r["lon"], c["lat"], c["lon"]) * KM_PER_DEG
            if abs(dt) <= args.cat_dt and dkm <= args.cat_km and (best is None or abs(dt) < abs(best[1])):
                best = (c, dt, dkm)

        covered_keys = set()
        for station in stations:
            distance_deg = haversine_deg(
                r["lat"], r["lon"], station["lat"], station["lon"])
            s_travel = float(ttt.ts(distance_deg, r["depth"])[0])
            if not np.isfinite(s_travel):
                continue
            start = r["t0"] - 10.0
            end = r["t0"] + s_travel + 30.0
            if has_full_coverage(trace_intervals.get(station["key"], []), start, end):
                covered_keys.add(station["key"])
        n_stations_with_data = len(covered_keys)
        coverage_pct = 100.0 * n_stations_with_data / len(stations) if stations else 0.0

        phase_by_station = {}
        for pick in picks:
            phase_by_station.setdefault(pick["key"], {})[pick["phase"]] = pick
        event_sp_residuals = []
        for station_key, phases in phase_by_station.items():
            if "P" not in phases or "S" not in phases:
                continue
            p_time = UTCDateTime(phases["P"]["pick_time"]).timestamp
            s_time = UTCDateTime(phases["S"]["pick_time"]).timestamp
            sp_s = s_time - p_time
            distance_deg = haversine_deg(
                r["lat"], r["lon"], by_key[station_key]["lat"], by_key[station_key]["lon"])
            actual_distance = distance_deg * KM_PER_DEG
            apparent_distance = ttt.distance_from_sp(
                sp_s, r["depth"], max_dist_deg=args.max_dist_km / KM_PER_DEG)
            residual = (apparent_distance - actual_distance
                        if np.isfinite(apparent_distance) else float("nan"))
            if np.isfinite(residual):
                event_sp_residuals.append(residual)
            sp_pairs.append(dict(
                event_id=ev["event_id"], depth_km=r["depth"], station=station_key,
                sp_s=round(sp_s, 3), apparent_distance_km=round(apparent_distance, 2)
                if np.isfinite(apparent_distance) else "",
                distance_km=round(actual_distance, 2),
                residual_km=round(residual, 2) if np.isfinite(residual) else "",
            ))
        sp_mean_abs = (float(np.mean(np.abs(event_sp_residuals)))
                       if event_sp_residuals else float("nan"))
        sp_max_abs = (float(np.max(np.abs(event_sp_residuals)))
                      if event_sp_residuals else float("nan"))
        event_sp_pairs = [pair for pair in sp_pairs if pair["event_id"] == ev["event_id"]]
        in_hull = inside_station_hull(r["lat"], r["lon"], stations)
        filter_reasons = []
        quality_flags = []
        if r["gap"] > args.max_gap_deg:
            filter_reasons.append("AZIMUTHAL_GAP_GT_MAX")
        if max_used_distance_km > args.max_dist_km:
            filter_reasons.append("EVENT_STATION_DISTANCE_GT_MAX")
        if max_used_p_travel_s > args.max_ptravel_s:
            filter_reasons.append("P_TRAVEL_TIME_GT_MAX")
        if n_stations_with_data < args.min_data_stations:
            filter_reasons.append("INSUFFICIENT_EVENT_DATA_COVERAGE")
        if not in_hull:
            quality_flags.append("OUTSIDE_STATION_CONVEX_HULL")
        if np.isfinite(sp_max_abs) and sp_max_abs > args.sp_tol_km:
            quality_flags.append("SP_DISTANCE_RESIDUAL_GT_TOL")
        if any(not pair["apparent_distance_km"] for pair in event_sp_pairs):
            quality_flags.append("SP_OUTSIDE_MODEL_DISTANCE_RANGE")
        if n_st == 3:
            quality_flags.append("LOW_QUALITY_3_STATIONS_FIXED_DEPTH")
        passed = not filter_reasons
        filter_report.append(dict(
            event_id=ev["event_id"], accepted=passed,
            rejection_reasons="|".join(filter_reasons),
            quality_flags="|".join(quality_flags) or "OK",
            n_stations=n_st, n_stations_with_data=n_stations_with_data,
            azimuthal_gap_deg=round(r["gap"], 1), rms_s=round(r["rms"], 3),
            max_station_distance_km=round(max_used_distance_km, 1),
            max_p_travel_s=round(max_used_p_travel_s, 2),
            sp_dist_residual_km=round(sp_mean_abs, 2) if np.isfinite(sp_mean_abs) else "",
        ))

        good = (passed and n_st >= args.conf_stations and r["rms"] <= args.conf_rms
                and r["gap"] <= args.max_gap_deg)
        if best and good:
            status = "CONFIRMED_KATALOG"
        elif good and not best:
            status = "KANDIDAT_BARU"
        elif not passed:
            status = "FILTERED"
        else:
            status = "PROBABLE"
        if best:
            matched_cat.add(best[0]["id"])
        rec = dict(event_id=ev["event_id"], origin_utc=UTCDateTime(r["t0"]).isoformat(), lat=round(r["lat"], 4),
                   lon=round(r["lon"], 4), depth_km=round(r["depth"], 1),
                   depth_mode="fixed_low_quality" if n_st == 3 else args.depth_mode,
                   n_stations=n_st, n_stations_with_data=n_stations_with_data,
                   event_data_coverage_pct=round(coverage_pct, 1),
                   max_station_distance_km=round(max_used_distance_km, 1),
                   max_p_travel_s=round(max_used_p_travel_s, 2),
                   n_P=sum(p["phase"] == "P" for p in picks), n_S=sum(p["phase"] == "S" for p in picks),
                   rms_s=round(r["rms"], 3), gap_deg=round(r["gap"], 1),
                   inside_station_hull=in_hull,
                   sp_dist_residual_km=round(sp_mean_abs, 2) if np.isfinite(sp_mean_abs) else "",
                   sp_max_abs_residual_km=round(sp_max_abs, 2) if np.isfinite(sp_max_abs) else "",
                   sp_pair_count=len(event_sp_pairs),
                   rejection_reasons="|".join(filter_reasons),
                   quality_flags="|".join(quality_flags) or "OK",
                   err_h_km=round(r["errh"], 1) if np.isfinite(r["errh"]) else "",
                   status=status, cat_id=best[0]["id"] if best else "", cat_origin=UTCDateTime(best[0]["t"]).isoformat() if best else "",
                   cat_mag=best[0]["mag"] if best else "", cat_mtype=best[0]["mtype"] if best else "",
                   dt_cat_s=round(best[1], 2) if best else "", dist_cat_km=round(best[2], 1) if best else "")
        final.append(rec)
        if not args.no_plots:
            record_section(out, dict(
                event_id=ev["event_id"], t0=r["t0"], lat=r["lat"], lon=r["lon"],
                depth=r["depth"], picks=picks, n_st=n_st, rms=r["rms"],
                gap=r["gap"], status=status,
            ), stations, ttt)
    final.sort(key=lambda r: r["origin_utc"])
    final_fields = list(final[0].keys()) if final else [
        "event_id", "origin_utc", "lat", "lon", "depth_km", "depth_mode",
        "n_stations", "n_stations_with_data", "event_data_coverage_pct",
        "max_station_distance_km", "max_p_travel_s",
        "n_P", "n_S", "rms_s", "gap_deg", "inside_station_hull",
        "sp_dist_residual_km", "sp_max_abs_residual_km", "sp_pair_count",
        "rejection_reasons", "quality_flags", "status",
    ]
    with open(out / "results" / "events_final.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=final_fields)
        w.writeheader()
        w.writerows(final)
    with open(out / "results" / "event_filter_report.csv", "w", newline="") as f:
        fields = [
            "event_id", "accepted", "rejection_reasons", "quality_flags",
            "n_stations", "n_stations_with_data", "azimuthal_gap_deg",
            "rms_s", "max_station_distance_km", "max_p_travel_s",
            "sp_dist_residual_km",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(filter_report)
    with open(out / "results" / "sp_pair_checks.csv", "w", newline="") as f:
        fields = [
            "event_id", "depth_km", "station", "sp_s", "apparent_distance_km",
            "distance_km", "residual_km",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(sp_pairs)
    if not args.no_plots:
        plot_sp_time_distance(out, sp_pairs, ttt, args.max_dist_km)
    missed = [c for c in cat if c["id"] not in matched_cat]
    with open(out / "results" / "catalog_missed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cat_id", "origin_utc", "lat", "lon", "mag", "mag_type"])
        for c in missed:
            w.writerow([c["id"], UTCDateTime(c["t"]).isoformat(), round(c["lat"], 4), round(c["lon"], 4), c["mag"], c["mtype"]])
    # peta skema
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter([s["lon"] for s in stations], [s["lat"] for s in stations], marker="^", s=70, c="tab:blue", label="stasiun")
    colors = {"CONFIRMED_KATALOG": "tab:green", "KANDIDAT_BARU": "tab:red", "PROBABLE": "tab:orange"}
    for k, col in colors.items():
        sel = [r for r in final if r["status"] == k]
        if sel:
            ax.scatter([r["lon"] for r in sel], [r["lat"] for r in sel], s=40, c=col, edgecolor="k", label=f"{k} ({len(sel)})")
    if cat:
        ax.scatter([c["lon"] for c in cat], [c["lat"] for c in cat], s=60, facecolors="none", edgecolors="k", label=f"katalog ({len(cat)})")
    ax.set_xlabel("Bujur (°)")
    ax.set_ylabel("Lintang (°)")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    ax.set_title("Skema koordinat stasiun dan event (tanpa peta dasar)")
    fig.tight_layout()
    fig.savefig(out / "figures" / "peta_event_stasiun.png", dpi=130)
    plt.close(fig)
    from collections import Counter
    print(f"{len(final)} event: {dict(Counter(r['status'] for r in final))}")
    print(f"Event katalog tanpa event asosiasi: {len(missed)}/{len(cat)} -> catalog_missed.csv")
    print(f"Tabel event -> {out/'results'/'events_final.csv'}")
    print(f"Alasan penolakan/quality flag -> {out/'results'/'event_filter_report.csv'}")
    print(f"Pasangan S-P -> {out/'results'/'sp_pair_checks.csv'}")
    print(f"Validasi waktu tiba katalog -> {out/'results'/'catalog_arrival_validation.csv'}")
    print(f"Batas beda waktu pasangan stasiun -> {out/'results'/'catalog_pair_checks.csv'}")


if __name__ == "__main__":
    main()
