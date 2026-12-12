#!/usr/bin/env python3
"""Generate report-ready figures from the saved multi-station pipeline outputs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull, QhullError


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def required_rows(path):
    if not path.is_file():
        raise SystemExit(f"Input output tidak ditemukan: {path}")
    rows = read_csv(path)
    if not rows:
        raise SystemExit(f"Input output kosong: {path}")
    return rows


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Gambar -> {path}")


def plot_station_event_map(out, figures, stations, catalog, events):
    fig, ax = plt.subplots(figsize=(11, 8))
    station_xy = np.array([[float(s["lon"]), float(s["lat"])] for s in stations])
    ax.scatter(station_xy[:, 0], station_xy[:, 1], marker="^", s=95,
               color="#1976A5", edgecolor="white", linewidth=0.7,
               label=f"Stasiun QC ({len(stations)})", zorder=4)
    for station, (lon, lat) in zip(stations, station_xy):
        ax.annotate(station["sta"], (lon, lat), xytext=(4, 4),
                    textcoords="offset points", fontsize=7, color="#16445C")

    if len(station_xy) >= 3:
        try:
            hull = ConvexHull(station_xy)
            hull_xy = station_xy[hull.vertices]
            hull_xy = np.vstack((hull_xy, hull_xy[0]))
            ax.plot(hull_xy[:, 0], hull_xy[:, 1], "--", color="#1976A5",
                    alpha=0.7, linewidth=1.2, label="Convex hull stasiun")
        except QhullError:
            pass

    if catalog:
        cat_lon = [float(row["lon"]) for row in catalog]
        cat_lat = [float(row["lat"]) for row in catalog]
        ax.scatter(cat_lon, cat_lat, marker="o", s=56, facecolors="none",
                   edgecolors="#343A40", linewidth=1.2,
                   label=f"Katalog ({len(catalog)})", zorder=3)

    if events:
        event_lon = [float(row["lon"]) for row in events]
        event_lat = [float(row["lat"]) for row in events]
        ax.scatter(event_lon, event_lat, marker="X", s=95, color="#D1495B",
                   edgecolor="white", linewidth=0.6,
                   label=f"Kandidat asosiasi tersaring ({len(events)})", zorder=5)
        for row in events:
            ax.annotate(row["event_id"], (float(row["lon"]), float(row["lat"])),
                        xytext=(5, 5), textcoords="offset points",
                        fontsize=8, color="#9B2635")

    ax.set_xlabel("Bujur (°)")
    ax.set_ylabel("Lintang (°)")
    ax.set_title("Sebaran stasiun QC, katalog, dan kandidat asosiasi\n"
                 "Kandidat berstatus FILTERED; bukan event terkonfirmasi")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8, framealpha=0.95)
    save_figure(fig, figures / "peta_stasiun_katalog_kandidat.png")


def plot_qc_coverage(figures, qc_rows, qc_summary):
    daily = {}
    for row in qc_rows:
        if row.get("cha", "").endswith("Z"):
            daily.setdefault(row["sta"], []).append(float(row["coverage_pct"]))
    summary_by_station = {row["sta"]: row for row in qc_summary}
    stations = sorted(daily, key=lambda sta: float(summary_by_station[sta]["coverage_mean_pct"]))
    means = [float(summary_by_station[sta]["coverage_mean_pct"]) for sta in stations]
    mins = [min(daily[sta]) for sta in stations]
    y = np.arange(len(stations))

    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.barh(y, means, color="#73A9C2", edgecolor="white",
            label="Rata-rata coverage Z (7 hari)")
    ax.scatter(mins, y, marker="D", s=43, color="#D1495B",
               label="Coverage harian terendah", zorder=3)
    ax.axvline(90, color="#343A40", linestyle="--", linewidth=1.3,
               label="Ambang gate QC rata-rata (90%)")
    for index, (mean, minimum) in enumerate(zip(means, mins)):
        ax.text(101.5, index, f"{mean:.1f}%  (min {minimum:.1f}%)",
                va="center", ha="left", fontsize=8)
    ax.set_yticks(y, stations)
    ax.set_xlim(0, 125)
    ax.set_xlabel("Coverage sampel komponen vertikal Z (%)")
    ax.set_title("Coverage QC per stasiun\n"
                 "Gate memakai rata-rata 7 hari; titik merah menunjukkan hari terburuk")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12),
              ncol=1, fontsize=8, frameon=False)
    save_figure(fig, figures / "coverage_qc_per_stasiun.png")


def plot_candidate_filters(figures, events, filter_rows):
    filters = {row["event_id"]: row for row in filter_rows}
    ids = [row["event_id"] for row in events]
    gaps = [float(filters[event_id]["azimuthal_gap_deg"]) for event_id in ids]
    distances = [float(filters[event_id]["max_station_distance_km"]) for event_id in ids]
    counts = [int(filters[event_id]["n_stations"]) for event_id in ids]
    x = np.arange(len(ids))

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    gap_colors = ["#D1495B" if gap > 180 else "#69A889" for gap in gaps]
    axes[0].bar(x, gaps, color=gap_colors, edgecolor="white")
    axes[0].axhline(180, color="#343A40", linestyle="--", linewidth=1.3,
                    label="Ambang maksimum 180°")
    for i, (gap, n) in enumerate(zip(gaps, counts)):
        axes[0].text(i, gap + 5, f"{gap:.0f}°\nn={n}", ha="center", va="bottom", fontsize=8)
    axes[0].set_ylabel("Azimuthal gap (°)")
    axes[0].set_ylim(0, max(390, max(gaps, default=0) + 35))
    axes[0].set_title("Pemeriksaan kualitas kandidat asosiasi")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(axis="y", alpha=0.2)

    distance_colors = ["#D1495B" if distance > 80 else "#69A889" for distance in distances]
    axes[1].bar(x, distances, color=distance_colors, edgecolor="white")
    axes[1].axhline(80, color="#343A40", linestyle="--", linewidth=1.3,
                    label="Batas jarak 80 km")
    for i, distance in enumerate(distances):
        axes[1].text(i, distance + 2, f"{distance:.1f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_ylabel("Jarak stasiun terjauh (km)")
    axes[1].set_xticks(x, ids)
    axes[1].set_xlabel("ID kandidat (semua status FILTERED)")
    axes[1].set_ylim(0, max(140, max(distances, default=0) + 15))
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(axis="y", alpha=0.2)
    fig.suptitle("Mayoritas kandidat memakai tepat 3 stasiun; gap besar membatasi lokasi")
    save_figure(fig, figures / "alasan_kandidat_tersaring.png")


def plot_catalog_validation(figures, arrival_rows, n_stations):
    phases = ("P", "S")
    totals = []
    matched = []
    for phase in phases:
        rows = [row for row in arrival_rows if row["phase"] == phase]
        totals.append(len(rows))
        matched.append(sum(row["within_tolerance"].lower() == "true" for row in rows))
    missed = [total - hit for total, hit in zip(totals, matched)]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    y = np.arange(len(phases))
    ax.barh(y, matched, color="#4F9D69", label="Pick dalam toleransi ±2.5 s")
    ax.barh(y, missed, left=matched, color="#D7DCE2",
            label="Tidak ada pick dalam toleransi")
    for i, (hit, total) in enumerate(zip(matched, totals)):
        pct = 100 * hit / total if total else 0
        ax.text(total + 1, i, f"{hit}/{total} ({pct:.1f}%)", va="center", fontsize=9)
    ax.set_yticks(y, [f"{phase} (18 event × {n_stations} stasiun)" for phase in phases])
    ax.set_xlim(0, max(totals, default=1) * 1.22)
    ax.set_xlabel("Jumlah pasangan event-katalog × stasiun")
    ax.set_title("Perbandingan pick otomatis dengan waktu tiba katalog\n"
                 "Hitungan mentah; belum dikoreksi coverage data per event")
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="lower right", fontsize=8)
    save_figure(fig, figures / "validasi_pick_katalog.png")


def plot_false_alarms(figures, trial_rows):
    counts = [int(row["false_associations"]) for row in trial_rows]
    trials = [int(row["trial"]) for row in trial_rows]
    mean_count = float(np.mean(counts))
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#D1495B" if count else "#69A889" for count in counts]
    bars = ax.bar(trials, counts, color=colors, width=0.65)
    ax.axhline(mean_count, color="#3D405B", linestyle="--", linewidth=1.4,
               label=f"Rata-rata = {mean_count:.2f}")
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.04,
                str(count), ha="center", va="bottom", fontsize=10)
    ax.set_xticks(trials, [f"Uji {trial}" for trial in trials])
    ax.set_ylim(0, max(2.7, max(counts, default=0) + 0.6))
    ax.set_ylabel("Asosiasi yang muncul setelah waktu pick diacak")
    ax.set_title(f"Kontrol false alarm ({len(counts)} pengacakan)\n"
                 "Kontrol kasar; jumlah uji kecil")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="upper right")
    save_figure(fig, figures / "kontrol_false_alarm.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", default="data")
    args = parser.parse_args()
    out = Path(args.outdir)
    figures = out / "figures" / "laporan"
    figures.mkdir(parents=True, exist_ok=True)

    stations = required_rows(out / "meta" / "stations_qc_pass.csv")
    events = required_rows(out / "results" / "events_final.csv")
    qc_rows = required_rows(out / "qc" / "qc_report.csv")
    qc_summary = required_rows(out / "qc" / "qc_station_summary.csv")
    filter_rows = required_rows(out / "results" / "event_filter_report.csv")
    arrival_rows = required_rows(out / "results" / "catalog_arrival_validation.csv")
    catalog_path = out / "results" / "catalog_missed.csv"
    catalog = read_csv(catalog_path) if catalog_path.is_file() else []
    trial_path = out / "results" / "false_alarm_trials.csv"

    plot_station_event_map(out, figures, stations, catalog, events)
    plot_qc_coverage(figures, qc_rows, qc_summary)
    plot_candidate_filters(figures, events, filter_rows)
    plot_catalog_validation(figures, arrival_rows, len(stations))
    if trial_path.is_file():
        plot_false_alarms(figures, required_rows(trial_path))
    else:
        print(f"[info] {trial_path} belum ada; jalankan 06_uji_false_alarm.py untuk membuat grafik kontrol.")


if __name__ == "__main__":
    main()
