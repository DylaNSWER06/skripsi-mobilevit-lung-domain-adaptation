# Prototipe Web Streamlit — MobileViT-XS Lintas Domain (E1–E8)

Aplikasi web interaktif pendamping skripsi:
**"Generalisasi Lintas Domain MobileViT-XS pada Histopatologi Kanker Paru: Normalisasi, Augmentasi Stain, dan DANN"**
— Dylan Akhtarreza (`230441100027`), S1 Sistem Informasi, Universitas Trunodjoyo Madura (2026).

> **Catatan Akademik:** Prototipe ini digunakan untuk demonstrasi evaluasi lintas domain (`LC25000 → LungHist700`), **bukan alat diagnosis klinis**. Kinerja *target inductive* terbaik adalah Macro-F1 `0,543` (`E6`) dan `0,538` (`E3`), yang tidak berbeda signifikan satu sama lain.

## Struktur Folder `STREAMLIT_APP/`
```text
STREAMLIT_APP/
├── app.py                              # Aplikasi utama Streamlit (4 Tab)
├── requirements.txt                    # Daftar dependensi untuk lokal & Streamlit Cloud
├── run_local.bat                       # Shortcut klik ganda menjalankan aplikasi di Windows
├── README.md                           # Ringkasan & panduan cepat
├── .streamlit/
│   └── config.toml                     # Tema tampilan akademik
├── src/
│   ├── __init__.py
│   ├── macenko.py                      # Pipeline Macenko v4.1 identik eksperimen V3
│   ├── model.py                        # Arsitektur MobileViT-XS (+DANN) & helper inferensi
│   └── charts.py                       # Grafik Matplotlib berbahasa Indonesia (desimal koma)
├── models/
│   ├── E1.pt ... E8.pt                 # 8 bobot checkpoint representatif V3 (~8 MB/file)
│   └── models_manifest.json            # Asal run (seed, fold, rotasi, val_f1, sha256)
├── sample_images/
│   ├── source/                         # 6 citra uji held-out LC25000 (2 ACA, 2 SCC, 2 Normal)
│   ├── target/                         # 6 citra uji LungHist700 20× & 40× (2 ACA, 2 SCC, 2 Normal)
│   └── sample_manifest.json            # Metadata sampel galeri
├── data/                               # Salinan CSV ringkasan resmi V3 (240 run)
└── docs_alur/
    ├── generate_flow_diagrams.py       # Skrip pembuat diagram alur & wireframe
    ├── alur_sistem_streamlit.png       # Diagram alur proses end-to-end
    ├── wireframe_tampilan_aplikasi.png # Wireframe 4 tab aplikasi web
    └── PANDUAN_ALUR_STREAMLIT.md       # Penjelasan alur lengkap, deploy & demo sidang
```

## Menjalankan di Laptop (Lokal)
1. **Cara paling mudah:** klik ganda berkas `run_local.bat`.
2. **Atau via terminal:**
   ```powershell
   cd "c:\Users\USER\Documents\RISET SEMESTER 7\STREAMLIT_APP"
   python -m streamlit run app.py
   ```
3. Browser akan otomatis terbuka di `http://localhost:8501`.

## Deploy Gratis ke Streamlit Community Cloud
Panduan langkah demi langkah (upload ke GitHub, deploy ke `share.streamlit.io`, dan membuat QR Code untuk **Lampiran Skripsi** seperti skripsi Agus Wedi) tersedia di [`docs_alur/PANDUAN_ALUR_STREAMLIT.md`](docs_alur/PANDUAN_ALUR_STREAMLIT.md).
