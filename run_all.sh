#!/usr/bin/env bash
# Urutan lengkap (data nyata). Jalankan di komputer yang punya internet. Sesuaikan tanggal/jaringan.
set -e
START=2021-09-21; DAYS=7; NET=S1; OUT=data
REF_LAT=-37.57; REF_LON=146.26  # sekitar Woods Point, VIC; sesuaikan area studi
MAXDIST_KM=400
MAX_EVENT_DIST_KM=80
MAX_P_TRAVEL_S=40
FIXED_DEPTH_KM=10
CATALOG_ARRIVAL_TOL_S=2.5
VMIN_KM_S=2.0
python 01_cek_dan_unduh_auspass.py discover     --start $START --days $DAYS --network $NET --ref-lat $REF_LAT --ref-lon $REF_LON --maxdist-km $MAXDIST_KM --outdir $OUT
python 01_cek_dan_unduh_auspass.py availability --start $START --days $DAYS --max-stations 80 --outdir $OUT
python 01_cek_dan_unduh_auspass.py select       --days $DAYS --min-stations 10 --outdir $OUT   # BERHENTI bila < 10
python 01_cek_dan_unduh_auspass.py download     --start $START --days $DAYS --ref-lat $REF_LAT --ref-lon $REF_LON --outdir $OUT
python 02_qc_dan_preprocessing.py --outdir $OUT --expected-days $DAYS --min-qc-stations 10 --min-qc-coverage 90
python 03_picking_fase.py         --outdir $OUT --method stalta
python 04_asosiasi_fase.py        --outdir $OUT --min-stations 3 --min-p 3 --fixed-depth-km $FIXED_DEPTH_KM --max-dist-km $MAX_EVENT_DIST_KM --max-ptravel-s $MAX_P_TRAVEL_S --sweep-min-stations 3 4 5 6 --tol 2.5
python 06_uji_false_alarm.py      --outdir $OUT --trials 5 --min-stations 3 --min-p 3 --fixed-depth-km $FIXED_DEPTH_KM --max-dist-km $MAX_EVENT_DIST_KM --max-ptravel-s $MAX_P_TRAVEL_S --tol 2.5
python 05_lokasi_dan_verifikasi.py --outdir $OUT --max-dist-km $MAX_EVENT_DIST_KM --max-ptravel-s $MAX_P_TRAVEL_S --max-gap-deg 180 --min-data-stations 3 --sp-tol-km 20 --catalog-arrival-tol-s $CATALOG_ARRIVAL_TOL_S --vmin-km-s $VMIN_KM_S
