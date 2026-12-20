# Panduan Alur Sistem, Deploy Online, dan Skenario Demo Sidang (Streamlit)

Dokumen ini menjelaskan secara lengkap **bagaimana alur proses aplikasi web Streamlit** bekerja, cara menjalankannya di laptop, cara menayangkannya gratis ke internet (**Streamlit Community Cloud**), serta skenario demo 2 menit saat **Sidang Skripsi**.

---

## 1. Alur Proses End-to-End Aplikasi

Lihat gambar visualnya di:
- `alur_sistem_streamlit.png` — Diagram alur proses teknis 5 tahap.
- `wireframe_tampilan_aplikasi.png` — Peta tampilan 4 tab aplikasi web.

Secara ringkas, alur aplikasi terdiri dari **5 tahap**:

1. **Tahap 1 — Input Pengguna (Sidebar)**
   - Memilih citra dari **Galeri Sampel Uji Bawaan** (`6` citra *held-out* `LC25000` *source* + `6` citra `LungHist700` *target* perbesaran `20×` dan `40×`), atau mengunggah citra histopatologi H&E mandiri (`.jpg/.jpeg/.png`).
   - Memilih skenario model yang dibandingkan:
     - **Fokus Temuan Utama** (`E1, E2, E3, E6`) — direkomendasikan untuk presentasi sidang.
     - **Semua 8 Skenario Faktorial** (`E1–E8`).
     - **Pilih Manual**.

2. **Tahap 2 — Pra-pemrosesan Dasar**
   - Setiap citra dikonversi ke RGB `uint8` lalu di-*resize bilinear* menjadi `224 × 224 px` (identik dengan eksperimen V3, tanpa augmentasi acak saat inferensi).

3. **Tahap 3 — Percabangan Normalisasi Warna (Macenko v4.1)**
   - **Jalur Non-SN (`E1, E3, E5, E6`):** Citra `224 × 224 px` langsung diteruskan (`0 ms` tambahan).
   - **Jalur SN (`E2, E4, E7, E8`):** Menjalankan **`macenko_v4.1` (`V2_mask_wb_m2_srcref`)**:
     - Estimasi titik putih $I_0$ per citra (persentil-99 luminansi + pengaman jaringan padat).
     - Konversi ke *Optical Density* (`OD`) skala logaritma natural & masker jaringan valid (`||OD||₂ > 0,576`).
     - Dekomposisi eigen (EVD) matriks momen kedua tak-terpusat & proyeksi sudut persentil `1%–99%`.
     - Dekonvolusi konsentrasi **Hematoxylin (H)** dan **Eosin (E)** lalu rekonstruksi Beer-Lambert ke matriks referensi `LC25000` (`I₀ = 240`).
   - *Optimasi:* Macenko cukup dihitung **1 kali** per citra dan di-*cache* untuk semua skenario SN.

4. **Tahap 4 — Normalisasi Tensor & Inferensi MobileViT-XS**
   - Normalisasi ImageNet (`mean=(0,485; 0,456; 0,406)`, `std=(0,229; 0,224; 0,225)`).
   - *Forward pass* pada *backbone* `MobileViT-XS` (`384-D` *Global Average Pooling*) dan `Label Classifier Linear (384 → 3)` + `Softmax`.
   - **Poin penting untuk penguji:** Pada skenario DANN (`E3, E4, E6, E8`), **`Domain Classifier` + GRL hanya aktif saat pelatihan**. Saat inferensi di aplikasi web ini tidak dijalankan, sehingga parameter aktif inferensi tetap `1.934.003` (`+0 ms` tambahan latensi model).

5. **Tahap 5 — Visualisasi Output (4 Tab)**
   - **Tab 1 — Simulasi & Perbandingan (`E1–E8`):** Citra asli vs Macenko, kartu prediksi, grafik batang probabilitas 3 kelas, tabel perbandingan + latensi `ms`, serta *insight* otomatis.
   - **Tab 2 — Bedah Visual Macenko H&E:** 5 panel (Asli, Masker, Kanal H, Kanal E, Hasil Normalisasi) + diagnostik $I_0$, `%` jaringan valid, dan *cosine similarity*.
   - **Tab 3 — Dasbor Hasil Skripsi (240 Run):** Grafik *Source* vs *Target*, efek utama faktorial (`SN`, `SA`, `DANN`), matriks konfusi `E1` vs `E3`, ketahanan `20×` vs `40×`, dan tabel efisiensi GPU L4.
   - **Tab 4 — Alur Sistem & Batasan:** Diagram alur, wireframe antarmuka, penjelasan UDA vs DG, dan 7 batasan penelitian.

---

## 2. Mengapa Ukuran Model Aman untuk GitHub & Streamlit Cloud?
- Setiap bobot `E1.pt ... E8.pt` berukuran hanya **~7,9–8,1 MB**.
- Total seluruh 8 model adalah **~64 MB** (jauh di bawah batas ukuran berkas tunggal GitHub `100 MB`).
- Seluruh 12 citra contoh dan CSV ringkasan hanya beberapa MB.

---

## 3. Cara Menjalankan Lokal di Windows
1. Pastikan Anda berada di folder `STREAMLIT_APP`.
2. Klik ganda `run_local.bat`, atau jalankan di PowerShell:
   ```powershell
   cd "c:\Users\USER\Documents\RISET SEMESTER 7\STREAMLIT_APP"
   python -m streamlit run app.py
   ```
3. Buka `http://localhost:8501` di browser.

---

## 4. Cara Deploy Gratis ke Streamlit Community Cloud (Seperti Agus Wedi)
1. Buat repository **Public** baru di GitHub (misalnya `skripsi-mobilevit-histopatologi`).
2. Upload seluruh isi folder `STREAMLIT_APP/` ke root repository tersebut (bukan folder induk `RISET SEMESTER 7`, agar `app.py` dan `requirements.txt` ada di paling atas repo).
   - *Tip:* File `.pt` berukuran ~8 MB aman di-*push* langsung dengan Git biasa tanpa Git LFS.
3. Buka [https://share.streamlit.io](https://share.streamlit.io) → Login dengan akun GitHub.
4. Klik **Create app** → pilih repository `skripsi-mobilevit-histopatologi` → Branch `main` → Main file path `app.py` → klik **Deploy!**.
5. Tunggu 2–4 menit hingga aplikasi aktif di URL seperti `https://skripsi-mobilevit-histopatologi.streamlit.app/`.
6. Untuk membuat **QR Code** yang dipasang di **Lampiran Skripsi** (seperti Lampiran 4 Agus Wedi):
   ```powershell
   python -m pip install qrcode[pil]
   python -c "import qrcode; qrcode.make('https://URL-STREAMLIT-ANDA.streamlit.app/').save('qr_streamlit.png')"
   ```

---

## 5. Skenario Demo 2 Menit Saat Sidang Skripsi
1. **Buka Tab 1 (Fokus E1, E2, E3, E6):** Pilih 1 sampel **Target `LungHist700` kelas `Normal`**. Tunjukkan bahwa **E1 (Baseline)** salah memprediksi menjadi `SCC`, **E2 (Macenko SN)** belum membantu, sedangkan **E3 (DANN)** & **E6 (SA+DANN)** berhasil memulihkan prediksi `Normal`.
2. **Tunjukkan transparansi ilmiah:** Pilih 1 sampel **Target kelas `ACA`**. Jelaskan secara jujur bahwa kelas `ACA` masih sulit dikenali (`AUROC 0,55–0,58`), sehingga model belum layak klinis.
3. **Buka Tab 2:** Tunjukkan hasil dekonvolusi 5-panel **Macenko v4.1** (pemisahan inti sel *Hematoxylin* dan sitoplasma *Eosin*) untuk membuktikan pra-pemrosesan berjalan benar secara fisik walaupun secara statistik tidak menaikkan Macro-F1.
4. **Buka Tab 3:** Tunjukkan grafik **Source vs Target** dan **Efek Faktorial** (`DANN +0,255, p Holm = 0,0014`) sebagai rangkuman resmi 240 *run*.
