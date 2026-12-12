# Revisi pipeline: minimal 10 stasiun + asosiasi fase

Paket ini menggantikan alur lama (2 stasiun, STA/LTA lalu dicocokkan ke prediksi katalog) dengan alur
**multi-stasiun (>= 10) + picking + asosiasi fase + relokasi + verifikasi terhadap katalog**.

## Isi
| Berkas | Status | Fungsi |
|---|---|---|
| `01_cek_dan_unduh_auspass.py` | REVISI | discover -> availability -> **select (BARU, gagal bila < 10 stasiun)** -> download semua komponen |
| `02_qc_dan_preprocessing.py` | REVISI | QC + preprocessing; membuat `stations_qc_pass.csv` dan berhenti jika kurang dari 10 stasiun lolos |
| `03_picking_fase.py` | BARU | pick P (STA/LTA+AIC) dan S (hanya jika ada horizontal); opsi PhaseNet (SeisBench) |
| `04_asosiasi_fase.py` | BARU | asosiasi fase (minimal 3 stasiun unik), kedalaman tetap untuk 3 stasiun, sweep 3-6, batas jarak/waktu P |
| `05_lokasi_dan_verifikasi.py` | BARU | relokasi, gap/hull, coverage per event, validasi S-P, laporan filter, record section, peta |
| `06_uji_false_alarm.py` | BARU | kontrol: pick diacak -> berapa asosiasi palsu |
| `common.py` | BARU | tabel waktu tempuh iasp91, jarak, loader stasiun |
| `tests/buat_data_sintetis.py` | BARU | data sintetis untuk menguji skrip 02-06 tanpa internet |
| `legacy_2stasiun/` | LAMA | skrip 03-07 versi dua stasiun (tidak dipakai lagi; sebagai arsip) |
| `run_all.sh` | BARU | urutan perintah lengkap |

## Instalasi
```
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
Python 3.10-3.12. Hanya langkah `01` yang butuh internet.

## Urutan menjalankan
Lihat `run_all.sh`. Atur `REF_LAT`/`REF_LON` ke pusat area studi, `MAXDIST_KM` untuk radius penemuan stasiun,
`MAX_EVENT_DIST_KM` untuk jarak episenter-stasiun dalam asosiasi, `MAX_P_TRAVEL_S` untuk waktu tempuh P maksimum,
dan `FIXED_DEPTH_KM` untuk event tiga stasiun. Default contoh adalah radius penemuan 400 km, jarak event-stasiun 80 km,
waktu tempuh P 40 s, dan kedalaman tetap 10 km; konfirmasikan parameter ilmiah ini dengan pembimbing sebelum melaporkan.
Tanpa koordinat acuan,
langkah `discover` dapat memilih event terbesar di seluruh katalog, termasuk event di luar area jaringan. Ringkas:
1. `01 ... discover/availability/select/download` -> `data/raw`, `data/meta` (StationXML, katalog), `download_log.csv`
2. `02` -> `data/processed`, QC reports, `data/meta/stations_qc_pass.csv`; proses berhenti jika <10 stasiun lolos QC
3. `03` -> `data/picks/picks.csv`
4. `04` -> `data/results/events_assoc.csv`, `pick_assignment.csv`; sweep tersimpan di `data/results/sweep_min_stations_*/`
5. `06` (kontrol false alarm) -> angka rata-rata asosiasi palsu
6. `05` -> `data/results/events_final.csv`, `catalog_missed.csv`, `data/figures/events/*.png`
7. `07_grafik_laporan.py` -> gambar ringkasan siap laporan di `data/figures/laporan/`

Buat/segarkan gambar ringkasan setelah hasil 05 dan 06 tersedia:
```
python 06_uji_false_alarm.py --outdir data --trials 5 --seed 1 --min-stations 3 --min-p 3 --fixed-depth-km 10 --max-dist-km 80 --max-ptravel-s 40 --tol 2.5
python 07_grafik_laporan.py --outdir data
```
`false_alarm_trials.csv` menyimpan hasil setiap pengacakan; angka dari 5 percobaan adalah kontrol awal, bukan estimasi statistik kuat.

### Melanjutkan QC setelah laptop mati
File `.proc.mseed` disimpan satu per satu. Jika laptop harus dimatikan sebelum tahap QC selesai, jalankan kembali
hanya tahap 02 dengan `--resume` (jangan jalankan ulang `run_all.sh`, karena itu juga mengulang langkah unduh):
```
python 02_qc_dan_preprocessing.py --outdir data --expected-days 7 --min-qc-stations 10 --min-qc-coverage 90 --resume
```
Mode resume memakai ulang file processed yang bisa dibaca, lebih baru dari raw, dan jumlah sampelnya cocok;
file yang hilang/tidak valid akan diproses ulang. Gunakan parameter preprocessing yang sama seperti run sebelumnya.
QC membaca ulang raw untuk membangun laporan akhir; laporan stasiun ditulis setelah proses selesai.

## Mengapa berubah (dan apa gunanya)
- **>= 10 stasiun**: dengan 2 stasiun lokasi tidak dapat dihitung dan kecocokan waktu hanya "konsisten". Dengan banyak
  stasiun, event didukung pola waktu tiba terhadap jarak (moveout) dan dapat direlokasi sendiri.
- **Asosiasi fase**: pick dari banyak stasiun dikelompokkan ke satu event. Trigger noise yang muncul di satu stasiun tersingkir
  dan event yang **tidak ada di katalog** dapat ditemukan (status `KANDIDAT_BARU`). Alur lama hanya mencocokkan dengan katalog.

## Status pengujian (jujur)
Perubahan QC, picking, asosiasi, relokasi, coverage, dan plotting diuji dengan dataset SINTETIS (`XX`, 10 stasiun,
1 hari, 20 Hz), bukan data seismik nyata. Pada konfigurasi contoh 80 km/40 s, QC meloloskan 10/10 stasiun,
asosiasi berjalan untuk ambang 3/4/5/6, dan tabel/plot hasil dibuat. Uji ini hanya memeriksa alur perangkat lunak;
hasil asosiasi dan ambang belum dikalibrasi atau divalidasi pada data nyata. Dataset sintetis hanya menyediakan HHZ,
sehingga tidak menguji pick S horizontal atau residual jarak S-P dari pick nyata.

**Belum terverifikasi pada data nyata:**
- Langkah jaringan di `01` (discover, availability, download). Hanya sintaks dan logika `select` yang diuji dengan berkas palsu.
  Periksa `candidate_stations.csv`, `availability_summary.csv`, dan `download_log.csv` secara manual.
- Pick S dari horizontal (heuristik), mode `--method phasenet` (butuh `seisbench`+`torch`, bobot model diunduh; model dilatih
  untuk 3 komponen), koreksi respons pada StationXML nyata multi-stasiun.
- Seluruh parameter belum dikalibrasi pada data nyata.

## Pemeriksaan event tambahan
- Pool stasiun QC harus berjumlah minimal 10; syarat ini berbeda dari asosiasi per event (minimal 3 stasiun unik).
- Sweep 3/4/5/6 disimpan terpisah. Event tepat 3 stasiun memakai `FIXED_DEPTH_KM` dan diberi label kualitas rendah.
- Batas jarak event-stasiun dan waktu tempuh P dicetak serta disimpan di `association_parameters.json`.
- `events_final.csv` memuat `n_stations_with_data`, coverage, gap azimut, posisi dalam hull, residual jarak S-P,
  jarak stasiun maksimum, dan waktu tempuh P maksimum setelah relokasi.
- `event_filter_report.csv` mencatat event yang ditolak oleh gap, coverage, batas jarak/waktu P serta flag kualitas
  (di luar hull atau residual S-P besar).
- `sp_pair_checks.csv` dan `figures/sp_time_distance.png` merangkum pasangan pick P/S.
- `catalog_arrival_validation.csv` membandingkan pick dengan prediksi P/S katalog; `catalog_pair_checks.csv`
  memeriksa batas beda waktu antarpasangan stasiun. Pick yang metodenya bertanda `guided` tidak masuk recall buta.
- Record section diurutkan menurut waktu tiba P iasp91 yang diprediksi (tiba paling awal di atas).
- Batas 80 km dan 40 s adalah parameter default contoh, bukan ambang tervalidasi. Jika radius 80 km menghasilkan sedikit/tidak ada event,
  pertimbangkan ulang berdasarkan tujuan penelitian; jangan otomatis memperlebar tanpa persetujuan pembimbing.

## Catatan ilmiah yang wajib masuk laporan
- Pool stasiun akhir ditentukan oleh `stations_qc_pass.csv`; QC berhenti bila kurang dari 10. Periksa jaringan,
  periode, dan data yang tersedia. Jangan turunkan syarat jumlah stasiun untuk memaksa proses berlanjut.
- Pick otomatis bukan manual pick. Status `CONFIRMED_KATALOG`/`KANDIDAT_BARU`/`PROBABLE`/`FILTERED` adalah definisi **operasional**
  (ambang di argumen `05`: `--conf-stations`, `--conf-rms`, `--max-gap-deg`, `--cat-dt`, `--cat-km`), bukan standar literatur
  dan bukan validasi badan seismologi. Ubah ambang secara sadar dan catat.
- Relokasi memakai model 1D iasp91 dan kedalaman default dikunci (`--depth-mode fixed`); `err_h_km` hanya perkiraan linearisasi.
- Tabel waktu tempuh iasp91 dihitung dengan `obspy.taup` (min fase p/P/Pn dan s/S/Sn). Sitasi model iasp91/TauP belum
  diverifikasi: lengkapi sebelum dikutip.
- Referensi konsep (asosiasi grid/stacking, PhaseNet, AIC picker) yang disebut di komentar kode **harus Anda verifikasi**
  (judul, tahun, jurnal, DOI) sebelum masuk daftar pustaka.
- Asosiasi event memerlukan minimal 3 stasiun unik; event yang lolos sweep 3/4/5/6 disimpan pada jalur terpisah.
  Event katalog yang tidak menghasilkan asosiasi dicatat di `catalog_missed.csv`.

## Dampak ke laporan dan PPT
Bab II (tambah asosiasi fase, picker, relokasi), Bab III (alur baru, pemilihan >= 10 stasiun, parameter picking/asosiasi,
definisi status baru), Bab IV (QC 10+ stasiun, jumlah pick, event hasil asosiasi, perbandingan katalog, event baru, kontrol
false alarm, record section), Bab V, daftar gambar/tabel, dan lampiran. Hasil lama 13 kandidat dua stasiun dapat dipertahankan
sebagai studi pendahuluan (pilot), bukan hasil utama.
