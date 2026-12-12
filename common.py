"""
common.py - fungsi bersama untuk skrip 03-05 (multi-stasiun).
  - load_stations : baca data/meta/stations_selected.csv
  - TTTable       : tabel waktu tempuh P/S 1D (model iasp91 via obspy.taup), interpolasi cepat
  - haversine_deg : jarak episentral (derajat, bola) untuk grid search
Catatan: jarak bola dipakai agar cepat; selisih terhadap elipsoid jauh lebih kecil daripada
ketidakpastian model kecepatan 1D pada jarak regional.
"""
import csv
from pathlib import Path

import numpy as np

DAY = 86400.0
R_EARTH = 6371.0
KM_PER_DEG = np.pi * R_EARTH / 180.0


def load_stations(path):
    rows = list(csv.DictReader(open(path, newline="")))
    if not rows:
        raise SystemExit(f"{path} kosong. Jalankan 01 ... select terlebih dahulu.")
    for r in rows:
        r["lat"], r["lon"], r["elev"] = float(r["lat"]), float(r["lon"]), float(r.get("elev") or 0)
        r["key"] = f"{r['net']}.{r['sta']}"
    return rows


def pipeline_stations_path(outdir, requested=""):
    if requested:
        return Path(requested)
    qc_pass = Path(outdir) / "meta" / "stations_qc_pass.csv"
    if qc_pass.exists():
        return qc_pass
    return Path(outdir) / "meta" / "stations_selected.csv"


def haversine_deg(lat1, lon1, lat2, lon2):
    p = np.pi / 180.0
    a = (np.sin((lat2 - lat1) * p / 2) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 2 * np.degrees(np.arcsin(np.sqrt(np.clip(a, 0, 1))))


def azimuth_deg(lat1, lon1, lat2, lon2):
    p = np.pi / 180.0
    y = np.sin((lon2 - lon1) * p) * np.cos(lat2 * p)
    x = np.cos(lat1 * p) * np.sin(lat2 * p) - np.sin(lat1 * p) * np.cos(lat2 * p) * np.cos((lon2 - lon1) * p)
    return (np.degrees(np.arctan2(y, x)) + 360) % 360


def azimuthal_gap(azs):
    a = np.sort(np.asarray(azs) % 360)
    if len(a) < 2:
        return 360.0
    d = np.diff(np.r_[a, a[0] + 360])
    return float(d.max())


def inside_station_hull(lat, lon, stations):
    from scipy.spatial import ConvexHull, QhullError

    station_lat = np.asarray([s["lat"] for s in stations], dtype=float)
    station_lon = np.asarray([s["lon"] for s in stations], dtype=float)
    lat_ref = float(np.mean(station_lat))
    lon_ref = float(np.mean(station_lon))
    scale_x = 111.195 * np.cos(np.radians(lat_ref))
    points = np.column_stack(((station_lon - lon_ref) * scale_x,
                              (station_lat - lat_ref) * 111.195))
    point = np.array([(lon - lon_ref) * scale_x, (lat - lat_ref) * 111.195])
    if len(np.unique(points, axis=0)) < 3:
        return False
    try:
        hull = ConvexHull(points)
    except QhullError:
        return False
    return bool(np.all(hull.equations[:, :2] @ point + hull.equations[:, 2] <= 1e-8))


def has_full_coverage(intervals, start, end):
    cursor = None
    tolerance = 0.0
    for segment_start, segment_end, delta in intervals:
        if segment_end < start:
            continue
        if cursor is None:
            if segment_start > start + 1.5 * delta:
                return False
            cursor = segment_end
        elif segment_start > cursor + 1.5 * max(delta, tolerance):
            return False
        else:
            cursor = max(cursor, segment_end)
        tolerance = delta
        if cursor >= end - 1.5 * delta:
            return True
    return False


class TTTable:
    """Tabel waktu tempuh P (p,P,Pn) dan S (s,S,Sn) menurut model 1D (default iasp91).
    Waktu tempuh = nilai terkecil di antara fase pada daftar (fase pertama yang tiba)."""

    P_PH = ["p", "P", "Pn"]
    S_PH = ["s", "S", "Sn"]

    def __init__(self, model="iasp91", dist_max_deg=6.0, ddist=0.05,
                 depths=(0, 5, 10, 15, 20, 30, 40, 60), cache=None):
        from scipy.interpolate import RegularGridInterpolator
        cache = Path(cache) if cache else None
        self.depths = np.array(depths, float)
        self.dists = np.arange(0.0, dist_max_deg + 1e-9, ddist)
        if cache and cache.exists():
            z = np.load(cache)
            ok = (np.allclose(z["depths"], self.depths) and np.allclose(z["dists"], self.dists)
                  and str(z["model"]) == model)
            if ok:
                TP, TS = z["TP"], z["TS"]
            else:
                TP = TS = None
        else:
            TP = TS = None
        if TP is None:
            from obspy.taup import TauPyModel
            m = TauPyModel(model=model)
            TP = np.full((len(self.depths), len(self.dists)), np.nan)
            TS = TP.copy()
            for i, h in enumerate(self.depths):
                for j, d in enumerate(self.dists):
                    dd = max(d, 0.005)
                    try:
                        a = m.get_travel_times(source_depth_in_km=float(h), distance_in_degree=float(dd),
                                               phase_list=self.P_PH + self.S_PH)
                    except Exception:
                        continue
                    tp = [x.time for x in a if x.name in self.P_PH]
                    ts = [x.time for x in a if x.name in self.S_PH]
                    if tp:
                        TP[i, j] = min(tp)
                    if ts:
                        TS[i, j] = min(ts)
            for T in (TP, TS):  # isi celah dengan interpolasi linear sepanjang jarak
                for i in range(T.shape[0]):
                    ok = np.isfinite(T[i])
                    if ok.sum() >= 2:
                        T[i] = np.interp(self.dists, self.dists[ok], T[i][ok])
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cache, TP=TP, TS=TS, depths=self.depths, dists=self.dists, model=model)
        self.model = model
        self._fp = RegularGridInterpolator((self.depths, self.dists), TP, bounds_error=False, fill_value=None)
        self._fs = RegularGridInterpolator((self.depths, self.dists), TS, bounds_error=False, fill_value=None)

    def _q(self, f, dist_deg, depth_km):
        d = np.atleast_1d(np.asarray(dist_deg, float))
        h = np.broadcast_to(np.asarray(depth_km, float), d.shape)
        h = np.clip(h, self.depths[0], self.depths[-1])
        return f(np.column_stack([h, d]))

    def tp(self, dist_deg, depth_km):
        return self._q(self._fp, dist_deg, depth_km)

    def ts(self, dist_deg, depth_km):
        return self._q(self._fs, dist_deg, depth_km)

    def distance_from_sp(self, sp_s, depth_km, max_dist_deg=6.0):
        """Invert first-arrival S-P time to epicentral distance using this TauP table."""
        distances = self.dists[self.dists <= max_dist_deg]
        tp = self.tp(distances, depth_km)
        ts = self.ts(distances, depth_km)
        delta = ts - tp
        valid = np.isfinite(delta) & (delta >= 0)
        if valid.sum() < 2:
            return float("nan")
        delta, distances = delta[valid], distances[valid]
        order = np.argsort(delta)
        delta, distances = delta[order], distances[order]
        delta, unique = np.unique(delta, return_index=True)
        distances = distances[unique]
        if sp_s < delta[0] or sp_s > delta[-1]:
            return float("nan")
        return float(np.interp(sp_s, delta, distances) * KM_PER_DEG)
