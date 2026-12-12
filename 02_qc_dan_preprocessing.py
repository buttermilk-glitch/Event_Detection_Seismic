#!/usr/bin/env python3
"""
02_qc_dan_preprocessing.py  (REVISI multi-stasiun)
QC + preprocessing data harian SEMUA stasiun pada data/meta/stations_selected.csv.

Perubahan terhadap versi 2 stasiun:
  - Loop semua stasiun & semua komponen band terpilih (mis. HHZ, HHN, HHE).
  - qc_report.csv TIDAK lagi tertimpa per stasiun: berisi baris semua stasiun (kolom net, sta, cha).
  - qc_station_summary.csv: ringkasan per stasiun (cakupan efektif, total gap) -> dipakai di laporan.
  - Satu file gagal tidak menghentikan seluruh proses (dicatat di kolom flags).

Input : data/raw/NET.STA.LOC.CHA.YYYY-MM-DD.mseed   (TIDAK diubah)
        data/meta/NET.STA.response.xml               (untuk remove_response)
Output: data/processed/*.proc.mseed (float32; m/s bila respons dikoreksi, selain itu counts)
        data/qc/qc_report.csv, data/qc/qc_station_summary.csv
        data/figures/qc_continuous_NET.STA.png (+ raw_vs_processed & psd per stasiun)

Contoh:
    python 02_qc_dan_preprocessing.py --outdir data --freqmin 1 --freqmax 10
Langkah (alasan: NMSOP-2 Ch.16; dokumentasi ObsPy): split di gap -> demean -> detrend linear ->
taper Hann -> remove_response (pre_filt) -> bandpass zero-phase 1-10 Hz (batas atas <= 0,9 Nyquist)
-> float32. Resampling hanya bila --resample diberikan.
"""
import argparse
import csv
import glob
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from obspy import Stream, UTCDateTime, read, read_inventory

from common import DAY, load_stations


def qc_file(fn):
    st = read(fn)
    gaps = st.get_gaps()
    real_gaps = [g for g in gaps if g[6] > 0]
    overlaps = [g for g in gaps if g[6] < 0]
    srs = sorted({float(t.stats.sampling_rate) for t in st})
    npts = sum(t.stats.npts for t in st)
    sr = srs[0]
    t0 = min(t.stats.starttime for t in st)
    t1 = max(t.stats.endtime for t in st)
    data = np.concatenate([t.data.astype(float) for t in st])
    amax = np.max(np.abs(data)) if data.size else 0
    n_at_max = int(np.sum(np.abs(data) == amax)) if amax > 0 else 0
    rec = dict(file=Path(fn).name, start=t0, end=t1, sampling_rates=";".join(map(str, srs)), npts=npts,
               coverage_pct=round(100 * npts / (DAY * sr), 3), n_gaps=len(real_gaps),
               gap_total_s=round(sum(g[6] for g in real_gaps), 2), n_overlaps=len(overlaps),
               rms_counts=round(float(np.sqrt(np.mean(data ** 2))), 2), max_abs_counts=amax,
               n_samples_at_max=n_at_max, n_nonfinite=int(np.sum(~np.isfinite(data))),
               flat_fraction=round(float(np.mean(np.diff(data) == 0)), 4) if data.size > 1 else 1)
    flags = []
    if len(srs) > 1:
        flags.append("SAMPLING_RATE_TIDAK_KONSISTEN")
    if rec["coverage_pct"] < 95:
        flags.append("COVERAGE<95%")
    if n_at_max > 10 and n_at_max / max(npts, 1) > 1e-4:
        flags.append("KEMUNGKINAN_CLIPPING")
    if rec["flat_fraction"] > 0.2:
        flags.append("BANYAK_SAMPEL_DATAR")
    if rec["n_nonfinite"]:
        flags.append("NaN/Inf")
    rec["flags"] = "|".join(flags) or "OK"
    return rec, st


def load_processed_checkpoint(processed_path, source_path, source_stream, resample):
    processed_path, source_path = Path(processed_path), Path(source_path)
    if not processed_path.is_file() or processed_path.stat().st_size == 0:
        return None, "file hasil tidak ada atau kosong"
    if processed_path.stat().st_mtime_ns < source_path.stat().st_mtime_ns:
        return None, "file hasil lebih lama daripada waveform sumber"
    try:
        stream = read(str(processed_path), headonly=True)
    except Exception as exc:
        return None, f"file hasil tidak dapat dibaca ({type(exc).__name__})"
    if not stream or any(trace.stats.npts <= 0 for trace in stream):
        return None, "file hasil tidak berisi trace yang valid"
    expected_counts = {}
    for trace in source_stream.copy().split():
        if trace.stats.npts <= 20 * trace.stats.sampling_rate:
            continue
        target_rate = resample or trace.stats.sampling_rate
        expected_npts = (
            int(round((trace.stats.npts - 1) * target_rate / trace.stats.sampling_rate)) + 1
        )
        expected_counts[trace.id] = expected_counts.get(trace.id, 0) + expected_npts
    actual_counts = {}
    for trace in stream:
        actual_counts[trace.id] = actual_counts.get(trace.id, 0) + trace.stats.npts
    if not expected_counts or actual_counts != expected_counts:
        return None, "jumlah sampel/identitas trace file hasil tidak cocok dengan sumber"
    return stream, ""


def preprocess(st, inv, args):
    st = st.copy().split()
    st = Stream([t for t in st if t.stats.npts > 20 * t.stats.sampling_rate])
    if not len(st):
        raise ValueError("semua segmen < 20 s setelah pemisahan gap")
    for tr in st:
        tr.data = tr.data.astype(np.float64)
    st.detrend("demean")
    st.detrend("linear")
    st.taper(max_percentage=0.02, max_length=10.0, type="hann")
    unit = "counts"
    if inv is not None and not args.no_response:
        nyq = st[0].stats.sampling_rate / 2.0
        st.remove_response(inventory=inv, output="VEL", pre_filt=(0.02, 0.05, 0.85 * nyq, 0.95 * nyq),
                           zero_mean=True, taper=False)
        unit = "m/s"
    if args.resample:
        st.resample(args.resample, no_filter=False)
    nyq = st[0].stats.sampling_rate / 2.0
    fmax = min(args.freqmax, 0.9 * nyq)
    st.filter("bandpass", freqmin=args.freqmin, freqmax=fmax, corners=4, zerophase=True)
    for tr in st:
        tr.data = tr.data.astype(np.float32)
        tr.stats.processing_unit = unit
    return st, unit


def plots_station(out, tag, minmax, first_raw, first_proc, args):
    if minmax:
        fig, ax = plt.subplots(figsize=(14, 4))
        for tt, lo, hi in minmax:
            ax.fill_between(tt, lo, hi, color="k", lw=0)
        ax.xaxis_date()
        ax.set_title(f"Continuous waveform {tag} (min/max per menit, terproses)")
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(out / "figures" / f"qc_continuous_{tag}.png", dpi=130)
        plt.close(fig)
    if first_raw is None:
        return
    t_mid = UTCDateTime(args.demo_start) if args.demo_start else min(t.stats.starttime for t in first_raw) + 12 * 3600
    raw10, pro10 = first_raw.copy().trim(t_mid, t_mid + 600), first_proc.copy().trim(t_mid, t_mid + 600)
    if not (raw10 and pro10):
        return
    r, p = raw10[0], pro10[0]
    fig, ax = plt.subplots(3, 1, figsize=(11, 8))
    ax[0].plot(r.times(), r.data, lw=0.4)
    ax[0].set_title(f"Mentah (counts) {r.id} {t_mid}")
    ax[1].plot(p.times(), p.data, lw=0.4, color="C1")
    ax[1].set_title(f"Setelah preprocessing ({p.stats.processing_unit}), bandpass {args.freqmin}-{args.freqmax} Hz")
    ax[1].set_xlabel("detik sejak awal jendela")
    ax[2].psd(r.data - np.mean(r.data), NFFT=2048, Fs=r.stats.sampling_rate, label="mentah (counts)")
    ax[2].legend()
    ax[2].set_title("PSD jendela 10 menit (mentah)")
    fig.tight_layout()
    fig.savefig(out / "figures" / f"qc_raw_vs_processed_{tag}.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.psd(r.data - np.mean(r.data), NFFT=2048, Fs=r.stats.sampling_rate, label="mentah (counts)")
    ax.psd(p.data, NFFT=2048, Fs=p.stats.sampling_rate, label=f"proses ({p.stats.processing_unit})")
    ax.legend()
    ax.set_title(f"Noise sebelum vs sesudah preprocessing, {tag}")
    fig.tight_layout()
    fig.savefig(out / "figures" / f"qc_noise_psd_{tag}.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="data")
    ap.add_argument("--stations-file", default="")
    ap.add_argument("--freqmin", type=float, default=1.0)
    ap.add_argument("--freqmax", type=float, default=10.0)
    ap.add_argument("--resample", type=float, default=None)
    ap.add_argument("--no-response", action="store_true")
    ap.add_argument("--demo-start", default=None)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="gunakan ulang file processed yang valid dan lebih baru dari raw; proses ulang yang lain")
    ap.add_argument("--expected-days", type=int, default=1,
                    help="jumlah file Z harian yang wajib berhasil diproses per stasiun")
    ap.add_argument("--min-qc-stations", type=int, default=10,
                    help="jumlah minimal stasiun lolos QC; pipeline berhenti bila kurang")
    ap.add_argument("--min-qc-coverage", type=float, default=90.0,
                    help="cakupan rata-rata komponen Z minimal per stasiun (%%)")
    args = ap.parse_args()

    out = Path(args.outdir)
    if args.resume:
        print("[RESUME] Pakai ulang hasil processed yang valid; pastikan parameter preprocessing sama.")
    for d in ("processed", "qc", "figures"):
        (out / d).mkdir(parents=True, exist_ok=True)
    stations = load_stations(args.stations_file or out / "meta" / "stations_selected.csv")

    report, summary = [], []
    for s in stations:
        net, sta, band = s["net"], s["sta"], s["cha"][:2]
        files = sorted(glob.glob(str(out / "raw" / f"{net}.{sta}.*.{band}?.*.mseed")))
        if not files:
            print(f"[PERINGATAN] {net}.{sta}: tidak ada file raw ({band}?)")
            summary.append(dict(
                net=net, sta=sta, n_files=0, n_z_files=0, coverage_mean_pct=0,
                gap_total_s=0, n_flagged=0, qc_pass=False, qc_reason="TIDAK_ADA_DATA",
            ))
            continue
        xml = out / "meta" / f"{net}.{sta}.response.xml"
        inv = read_inventory(str(xml)) if xml.exists() else None
        if inv is None:
            print(f"[PERINGATAN] {net}.{sta}: StationXML tidak ada -> satuan counts")
        rows, minmax, first_raw, first_proc = [], [], None, None
        for fn in files:
            cha = Path(fn).name.split(".")[3]
            try:
                rec, st = qc_file(fn)
            except Exception as e:
                rec = dict(file=Path(fn).name, flags=f"QC_GAGAL:{type(e).__name__}")
                rec.update(net=net, sta=sta, cha=cha)
                report.append(rec)
                continue
            rec.update(net=net, sta=sta, cha=cha)
            processed_path = out / "processed" / Path(fn).name.replace(".mseed", ".proc.mseed")
            proc = None
            try:
                checkpoint = None
                if args.resume:
                    checkpoint, reason = load_processed_checkpoint(
                        processed_path, fn, st, args.resample,
                    )
                    if checkpoint is None and processed_path.exists():
                        print(f"[RESUME] {processed_path.name}: {reason}; diproses ulang")
                if checkpoint is not None:
                    rec["processed_reused"] = True
                    if not args.no_plots and cha.endswith("Z"):
                        proc = read(str(processed_path))
                    unit = "m/s" if inv is not None and not args.no_response else "counts"
                    for trace in checkpoint:
                        trace.stats.processing_unit = unit
                    if proc is not None:
                        for trace in proc:
                            trace.stats.processing_unit = unit
                    print(f"[RESUME] {processed_path.name}: preprocessing dilewati")
                else:
                    proc, unit = preprocess(st, inv, args)
                    rec["processed_unit"] = unit
                    rec["processed_reused"] = False
                    temporary_path = processed_path.with_name(processed_path.name + ".tmp")
                    proc.write(str(temporary_path), format="MSEED", encoding="FLOAT32")
                    os.replace(temporary_path, processed_path)
            except Exception as e:
                rec["flags"] += f"|PREPROCESS_GAGAL:{type(e).__name__}:{str(e)[:60]}"
                rec["processed_unit"] = ""
                rec["processed_reused"] = False
                report.append(rec)
                continue
            report.append(rec)
            rows.append(rec)
            if not args.resume or not rec["processed_reused"]:
                print(f"{rec['file']}: cov={rec['coverage_pct']}% gaps={rec['n_gaps']} flags={rec['flags']}")
            if cha.endswith("Z") and not args.no_plots:
                for tr in proc:
                    n = int(60 * tr.stats.sampling_rate)
                    m = len(tr.data) // n
                    if m:
                        a = tr.data[: m * n].reshape(m, n)
                        tt = tr.stats.starttime.matplotlib_date + (np.arange(m) * 60 + 30) / DAY
                        minmax.append((tt, a.min(1), a.max(1)))
                if first_raw is None:
                    first_raw, first_proc = st, proc
        z = [r for r in rows if r["cha"].endswith("Z")]
        z_report = [r for r in report if r.get("net") == net and r.get("sta") == sta
                    and str(r.get("cha", "")).endswith("Z")]
        fatal_flags = {
            "SAMPLING_RATE_TIDAK_KONSISTEN", "KEMUNGKINAN_CLIPPING",
            "BANYAK_SAMPEL_DATAR", "NaN/Inf",
        }
        qc_errors = []
        for rec in z_report:
            flags = str(rec.get("flags", ""))
            processing_failed = (
                not rec.get("processed_unit") and not rec.get("processed_reused")
            )
            has_fatal_flag = (
                any(flag in flags for flag in fatal_flags)
                or "QC_GAGAL" in flags
                or "PREPROCESS_GAGAL" in flags
            )
            if processing_failed or has_fatal_flag:
                qc_errors.append(flags or "PREPROCESS_GAGAL")
        z_coverage = (float(np.mean([r["coverage_pct"] for r in z]))
                      if z else 0.0)
        station_qc_pass = (
            len(z) >= args.expected_days
            and z_coverage >= args.min_qc_coverage
            and not qc_errors
        )
        summary.append(dict(net=net, sta=sta, n_files=len(rows),
                            n_z_files=len(z), coverage_mean_pct=round(z_coverage, 3),
                            gap_total_s=round(sum(r["gap_total_s"] for r in z), 2),
                            n_flagged=sum(1 for r in rows if r["flags"] != "OK"),
                            qc_pass=station_qc_pass,
                            qc_reason=("OK" if station_qc_pass else
                                       "|".join(qc_errors) if qc_errors else
                                       "Z_FILES_LT_EXPECTED" if len(z) < args.expected_days else
                                       "Z_COVERAGE_BELOW_THRESHOLD")))
        if not args.no_plots and z:
            plots_station(out, f"{net}.{sta}", minmax, first_raw, first_proc, args)

    cols = ["net", "sta", "cha", "file", "start", "end", "sampling_rates", "npts", "coverage_pct", "n_gaps",
            "gap_total_s", "n_overlaps", "rms_counts", "max_abs_counts", "n_samples_at_max", "n_nonfinite",
            "flat_fraction", "flags", "processed_unit", "processed_reused"]
    with open(out / "qc" / "qc_report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(report)
    with open(out / "qc" / "qc_station_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    passing = [s for s in summary if s["qc_pass"]]
    passing_keys = {(s["net"], s["sta"]) for s in passing}
    station_fields = [key for key in stations[0] if key != "key"]
    with open(out / "meta" / "stations_qc_pass.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=station_fields)
        w.writeheader()
        w.writerows({key: value for key, value in station.items() if key != "key"}
                    for station in stations if (station["net"], station["sta"]) in passing_keys)
    print(f"QC lolos: {len(passing)}/{len(stations)} stasiun -> {out/'meta'/'stations_qc_pass.csv'}")
    reused_count = sum(bool(rec.get("processed_reused")) for rec in report)
    if args.resume:
        print(f"Resume: {reused_count} file processed digunakan ulang.")
    if len(passing) < args.min_qc_stations:
        raise SystemExit(
            f"GAGAL: hanya {len(passing)} stasiun lolos QC; minimal {args.min_qc_stations}. "
            f"Periksa {out/'qc'/'qc_station_summary.csv'} dan data raw/preprocessing."
        )


if __name__ == "__main__":
    main()
