# SIAGA-API deployment lokal

Prototipe historis Random Forest refit 2015–2022. Data input 2023–2024 dari ../siaga_output/dataset_siaga_api.csv. Bukan layanan prediksi operasional saat ini.

## Jalankan di Windows PowerShell

    cd D:\DAA\project_UAS\SIAGA_API_Evaluasi\Final\deployment
    $python = "$env:USERPROFILE\AppData\Local\Programs\Python\Python313\python.exe"
    & $python app.py

Buka http://127.0.0.1:5050. Pilih tanggal dan klik Prediksi 7 hari. Tekan Ctrl+C untuk berhenti.

Model sudah diekspor ke models/rf_refit.npz. Tidak perlu training setiap membuka website. Jika model belum ada, jalankan sekali: & $python train_export.py

Endpoint:
- GET /api/health
- GET /api/peta (batas 14 wilayah dalam bentuk SVG)
- GET /api/tanggal
- GET /api/prediksi?tanggal=2023-01-01
- POST /api/prediksi dengan tepat 13 fitur numerik, sesuai metadata.json.

Jika dependensi tidak tersedia, instal dari requirements.txt menggunakan interpreter yang sama. Jangan gunakan data historis sebagai data aktual.

Dashboard menyediakan peta vektor lokal, filter tanggal, detail wilayah, legenda dan toggle aktual/prediksi. Tidak memerlukan internet.

## Prediksi terkini per jam

Dari folder deployment, jalankan di PowerShell dengan Python yang memiliki dependensi requirements.txt.

```powershell
$env:FIRMS_MAP_KEY = Read-Host "Masukkan MAP_KEY NASA FIRMS"
py app.py
```

Buka http://127.0.0.1:5050/ (mode awal terkini; mode historis: http://127.0.0.1:5050/?mode=historis). API JSON tersedia di /api/terkini.
Daftarkan kunci di https://firms.modaps.eosdis.nasa.gov/api/area/. Aplikasi memakai folder Dataset dan siaga_output di samping deployment.

Saat halaman terbuka, browser meminta pembaruan tiap jam. Server memakai batas jam terakhir, menghitung fitur dari jendela 24 jam bergulir dan menyimpan hasil untuk jam tersebut di memori. Setiap wilayah menerima satu kelas risiko untuk tujuh tanggal kalender berikutnya (WIB). Pembaruan bergantung pada waktu publikasi sumber. FIRMS melaporkan deteksi satelit, sehingga awan dan waktu lintasan memengaruhi jumlah deteksi.

Cuaca memakai data model Open-Meteo per jam dari satu titik representatif per wilayah. Pelatihan memakai ERA5-Land berbasis grid dan hari kalender. Akurasi historis belum mengukur akurasi mode ini. Respons 503 menandakan data atau kredensial belum tersedia.
