# SIAGA-API

Prediksi kelas risiko kebakaran tujuh hari per kabupaten/kota di Kalimantan Tengah menggunakan Random Forest. Notebook mencakup preprocessing dataset, Random Forest, XGBoost dan evaluasi kompleksitas.

## Jalankan dashboard

Dari folder deployment, gunakan Python 3.13 dengan paket dalam requirements.txt.

```powershell
cd deployment
py -3.13 -m pip install -r requirements.txt
py -3.13 app.py
```

Buka http://127.0.0.1:5050/. Untuk mengakses tanggal di luar dataset historis lokal, dapatkan MAP_KEY dari https://firms.modaps.eosdis.nasa.gov/api/area/ dan buat file deployment/firms_key.local.txt berisi key pada satu baris. File ini diabaikan Git. Mode harian mendukung tanggal 2023–2026 yang telah berlalu selama data sumber tersedia. Mode terkini diperbarui tiap jam.

Dataset olahan, batas administrasi, model terlatih dan hasil evaluasi tersedia di repository. Arsip mentah ERA5-Land dan FIRMS disimpan lokal di folder Dataset dan diperlukan untuk menjalankan preprocessing ulang. Mode daring membutuhkan internet, NASA FIRMS dan Open-Meteo. Akurasi historis belum mengukur kinerja mode terkini dengan sumber cuaca dan sensor pengganti.
