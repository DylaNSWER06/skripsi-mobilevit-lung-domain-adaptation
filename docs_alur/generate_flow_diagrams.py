"""generate_flow_diagrams.py - Membuat diagram alur sistem & wireframe antarmuka Streamlit."""
from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_DIR = Path(__file__).resolve().parent


def add_box(ax, x, y, w, h, title, body="", fc="#FFFFFF", ec="#1B4F72", lw=1.6, title_color="#1B4F72", body_color="#2C3E50", title_fs=9.4, body_fs=7.6, radius=0.14, title_frac=0.28):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.04,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    if body:
        n_title_lines = title.count("\n") + 1
        eff_top = max(title_frac, 0.22 * n_title_lines)
        ty = y + h * (1.0 - eff_top * 0.55)
        by = y + h * (1.0 - eff_top) * 0.48
        ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color, linespacing=1.18, zorder=4)
        ax.text(x + w / 2, by, body, ha="center", va="center", fontsize=body_fs, color=body_color, linespacing=1.28, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color, linespacing=1.25, zorder=4)


def add_arrow(ax, x1, y1, x2, y2, color="#34495E", lw=1.6, ls="-", label=None, lx=None, ly=None, lfs=7.6):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6.5,head_width=4.0",
        color=color, linewidth=lw, linestyle=ls, zorder=2
    )
    ax.add_patch(arr)
    if label:
        ax.text(
            (x1 + x2) / 2 if lx is None else lx,
            (y1 + y2) / 2 if ly is None else ly,
            label, ha="center", va="center", fontsize=lfs, color=color, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.92),
            zorder=5
        )


def build_alur_sistem():
    fig, ax = plt.subplots(figsize=(13.5, 9.2), dpi=300)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10.0)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # Header bar
    hdr = FancyBboxPatch((0.35, 9.02), 13.3, 0.72, boxstyle="round,pad=0.04,rounding_size=0.12", fc="#1B4F72", ec="#154360", lw=1.2, zorder=3)
    ax.add_patch(hdr)
    ax.text(7.0, 9.48, "ALUR PROSES END-TO-END APLIKASI PROTOTIPE STREAMLIT (SKRIPSI V3)", ha="center", va="center", fontsize=12.5, fontweight="bold", color="white", zorder=4)
    ax.text(7.0, 9.19, "Generalisasi Lintas Domain MobileViT-XS pada Histopatologi Kanker Paru: Macenko SN v4.1, HED-light SA, dan DANN (E1–E8)", ha="center", va="center", fontsize=8.8, color="#D6EAF8", zorder=4)

    # Tahap bands (left labels)
    stages = [
        (7.55, 1.15, "#EBF5FB", "#2980B9", "TAHAP 1\nInput Pengguna"),
        (6.05, 1.05, "#F4F6F7", "#5D6D7E", "TAHAP 2\nPra-proses Dasar"),
        (3.85, 1.75, "#FEF9E7", "#B7950B", "TAHAP 3\nPercabangan SN"),
        (1.85, 1.55, "#E8F8F5", "#148F77", "TAHAP 4\nInferensi Model"),
        (0.30, 1.15, "#FDEDEC", "#922B21", "TAHAP 5\nOutput Antarmuka"),
    ]
    for y, h, fc, ec, lbl in stages:
        band = FancyBboxPatch((0.35, y), 13.3, h, boxstyle="round,pad=0.02,rounding_size=0.10", fc=fc, ec=ec, lw=1.0, ls="--", alpha=0.55, zorder=1)
        ax.add_patch(band)
        tag = FancyBboxPatch((0.45, y + 0.14), 1.65, h - 0.28, boxstyle="round,pad=0.02,rounding_size=0.10", fc=ec, ec=ec, lw=0.8, zorder=2)
        ax.add_patch(tag)
        ax.text(1.275, y + h / 2, lbl, ha="center", va="center", fontsize=8.4, fontweight="bold", color="white", linespacing=1.25, zorder=3)

    # Tahap 1 boxes slightly taller label fraction
    add_box(ax, 2.45, 7.66, 3.65, 0.92,
            "Galeri Sampel Uji Bawaan",
            "6 citra LC25000 (test_source)\n+ 6 citra LungHist700 (20× & 40×)",
            fc="#FFFFFF", ec="#2980B9", title_fs=8.8, body_fs=7.3, title_frac=0.34)
    add_box(ax, 6.40, 7.66, 3.25, 0.92,
            "Unggah Citra Mandiri",
            "Berkas histopatologi H&E\nformat .jpg / .jpeg / .png",
            fc="#FFFFFF", ec="#2980B9", title_fs=8.8, body_fs=7.3, title_frac=0.34)
    add_box(ax, 9.95, 7.66, 3.40, 0.92,
            "Pilihan Skenario Model",
            "Fokus (E1, E2, E3, E6), Semua\n(E1–E8), atau pilih manual",
            fc="#FFFFFF", ec="#1B4F72", title_fs=8.8, body_fs=7.3, title_frac=0.34)

    # TAHAP 2 box
    add_box(ax, 2.75, 6.20, 8.20, 0.78,
            "Konversi RGB uint8 & Resize Bilinear 224 × 224 px",
            "Menyeragamkan dimensi input sesuai protokol terkunci eksperimen V3 (tanpa augmentasi saat inferensi)",
            fc="#FFFFFF", ec="#5D6D7E", title_color="#2C3E50", title_fs=9.2, body_fs=7.5, title_frac=0.38)

    add_arrow(ax, 4.27, 7.72, 5.40, 6.98, color="#2980B9")
    add_arrow(ax, 8.02, 7.72, 7.50, 6.98, color="#2980B9")
    # Control line from Scenario Selection down to Tahap 3 & Tahap 4
    ax.plot([11.65, 11.65], [7.72, 5.75], color="#1B4F72", lw=1.3, ls=":", zorder=2)
    add_arrow(ax, 11.65, 5.75, 10.65, 5.45, color="#1B4F72", lw=1.3, ls=":", label="Flag SN?", lx=12.18, ly=6.55)

    # TAHAP 3 boxes (split branch)
    add_box(ax, 2.45, 4.10, 3.45, 1.25,
            "Jalur Non-SN (E1, E3, E5, E6)",
            "Citra RGB 224 × 224 px langsung\nditeruskan ke normalisasi ImageNet\n\nTambahan waktu: 0 ms",
            fc="#FFFFFF", ec="#7F8C8D", title_color="#34495E")

    add_box(ax, 6.30, 3.96, 7.05, 1.52,
            "Jalur Macenko Stain Normalization v4.1 (E2, E4, E7, E8)",
            "1) Estimasi titik putih I₀ (persentil-99 luminansi + pengaman jaringan padat)\n"
            "2) Konversi OD = −ln((I+1)/(I₀+1)) & Masker jaringan (||OD||₂ > 0,576)\n"
            "3) EVD momen kedua tak-terpusat → proyeksi sudut persentil 1%–99%\n"
            "4) Dekonvolusi kanal H & E → rekonstruksi Beer-Lambert ke referensi LC25000 (I₀=240)\n"
            "(Dihitung 1× dan di-cache lintas skenario SN  |  ±20 ms di GPU / CPU menyesuaikan)",
            fc="#FFFFFF", ec="#B7950B", title_color="#7D6608", title_fs=8.8, body_fs=7.1, title_frac=0.22)

    add_arrow(ax, 5.60, 6.22, 4.18, 5.39, color="#5D6D7E", label="Tanpa SN", lx=4.35, ly=5.82)
    add_arrow(ax, 7.90, 6.22, 9.20, 5.46, color="#B7950B", label="Dengan SN", lx=8.98, ly=5.85)

    # TAHAP 4 boxes
    add_box(ax, 2.45, 2.12, 2.55, 1.00,
            "Normalisasi ImageNet",
            "Skala [0,1] → (x − μ) / σ\nTensor [1, 3, 224, 224]\nμ=(0,485; 0,456; 0,406)",
            fc="#FFFFFF", ec="#148F77", title_color="#0E6251", body_fs=7.5)

    add_box(ax, 5.30, 2.02, 3.65, 1.20,
            "Backbone MobileViT-XS",
            "Ekstraksi fitur lokal (CNN) +\nglobal (Transformer) → GAP 384-D\n\n1.934.003 parameter aktif inferensi",
            fc="#FFFFFF", ec="#148F77", title_color="#0E6251", body_fs=7.7)

    add_box(ax, 9.25, 2.06, 2.35, 1.12,
            "Label Classifier & Softmax",
            "Linear (384 → 3)\nP(ACA), P(SCC),\nP(Normal)",
            fc="#FFFFFF", ec="#148F77", title_color="#0E6251", title_fs=8.5, body_fs=7.5, title_frac=0.32)

    # Note box: Domain classifier NOT used at inference
    note = FancyBboxPatch((11.82, 2.04), 1.56, 1.16, boxstyle="round,pad=0.03,rounding_size=0.10", fc="#EBF5FB", ec="#1B4F72", lw=1.1, ls="--", zorder=3)
    ax.add_patch(note)
    ax.text(12.60, 2.62, "Kepala DANN\n(GRL + MLP\n49.665 param)\n\nTIDAK AKTIF\nsaat inferensi!", ha="center", va="center", fontsize=6.9, color="#1B4F72", fontweight="bold", linespacing=1.22, zorder=4)

    add_arrow(ax, 4.18, 4.10, 3.72, 3.16, color="#34495E")
    add_arrow(ax, 9.20, 4.02, 4.25, 3.16, color="#B7950B")
    add_arrow(ax, 5.04, 2.62, 5.26, 2.62, color="#148F77")
    add_arrow(ax, 8.99, 2.62, 9.21, 2.62, color="#148F77")

    # TAHAP 5 boxes
    out_items = [
        (2.45, 2.62, "Tab 1: Prediksi & Grafik", "Kartu prediksi E1–E8,\ngrafik probabilitas, tabel\n& latensi real-time (ms)"),
        (5.28, 2.62, "Tab 2: Bedah Macenko", "5 panel: Asli, Masker,\nKanal H, Kanal E, Hasil,\nI₀ & cosine similarity"),
        (8.11, 2.62, "Tab 3: Dasbor V3", "Macro-F1 Source→Target,\nefek faktorial, CM E1 vs\nE3, 20×/40× & efisiensi"),
        (10.94, 2.41, "Tab 4: Alur & Batasan", "Diagram alur, wireframe,\nstatus UDA (DANN), &\n7 batasan penelitian"),
    ]
    for ox, ow, ot, ob in out_items:
        add_box(ax, ox, 0.42, ow, 0.92, ot, ob, fc="#FFFFFF", ec="#922B21", title_color="#78281F", title_fs=8.3, body_fs=7.1, title_frac=0.32)

    add_arrow(ax, 10.42, 2.12, 3.76, 1.32, color="#922B21", lw=1.35)
    add_arrow(ax, 10.42, 2.12, 6.59, 1.32, color="#922B21", lw=1.35)
    add_arrow(ax, 10.42, 2.12, 9.42, 1.32, color="#922B21", lw=1.35)
    add_arrow(ax, 10.42, 2.12, 12.14, 1.32, color="#922B21", lw=1.35)

    # Bottom caption note
    ax.text(7.0, 0.08, "Catatan: Seluruh inferensi memakai bobot asli V3 (best_model.pt) dengan mode eval() tanpa pembaruan bobot. Prototipe akademik — bukan alat diagnosis klinis.",
            ha="center", va="center", fontsize=7.5, color="#566573", style="italic")

    out_path = OUT_DIR / "alur_sistem_streamlit.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"SAVED: {out_path}")


def build_wireframe_ui():
    fig, ax = plt.subplots(figsize=(13.2, 8.0), dpi=300)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8.8)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # Outer browser window frame
    win = FancyBboxPatch((0.35, 0.35), 13.3, 8.05, boxstyle="round,pad=0.04,rounding_size=0.16", fc="#F8F9FA", ec="#2C3E50", lw=1.8, zorder=1)
    ax.add_patch(win)

    # Browser top bar
    bar = FancyBboxPatch((0.35, 7.90), 13.3, 0.50, boxstyle="round,pad=0.02,rounding_size=0.12", fc="#2C3E50", ec="#2C3E50", lw=1.0, zorder=2)
    ax.add_patch(bar)
    for cx, col in [(0.72, "#E74C3C"), (0.98, "#F1C40F"), (1.24, "#2ECC71")]:
        ax.add_patch(patches.Circle((cx, 8.15), 0.09, fc=col, ec="none", zorder=3))
    addr = FancyBboxPatch((2.0, 8.01), 9.8, 0.28, boxstyle="round,pad=0.02,rounding_size=0.08", fc="#FFFFFF", ec="none", zorder=3)
    ax.add_patch(addr)
    ax.text(6.9, 8.15, "https://<nama-app-dylan>.streamlit.app/  —  Prototipe Evaluasi MobileViT-XS (E1–E8)", ha="center", va="center", fontsize=8.0, color="#34495E", zorder=4)

    # Sidebar (left)
    sb = FancyBboxPatch((0.55, 0.58), 2.75, 7.12, boxstyle="round,pad=0.03,rounding_size=0.10", fc="#EBF5FB", ec="#1B4F72", lw=1.3, zorder=2)
    ax.add_patch(sb)
    ax.text(1.925, 7.42, "SIDEBAR KONTROL", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1B4F72", zorder=3)
    add_box(ax, 0.72, 6.20, 2.41, 0.96, "Sumber Citra", "• Galeri Sampel Uji\n• Unggah Citra H&E", fc="#FFFFFF", ec="#2980B9", title_fs=8.2, body_fs=7.3)
    add_box(ax, 0.72, 4.92, 2.41, 1.05, "Pilih Domain & Sampel", "Dropdown LC25000 /\nLungHist700 (20× / 40×)\n+ Label Ground Truth", fc="#FFFFFF", ec="#2980B9", title_fs=8.2, body_fs=7.1)
    add_box(ax, 0.72, 3.38, 2.41, 1.30, "Preset Skenario Model", "◉ Fokus Utama\n   (E1, E2, E3, E6)\n○ Semua E1–E8\n○ Pilih Manual", fc="#FFFFFF", ec="#1B4F72", title_fs=8.2, body_fs=7.2)
    add_box(ax, 0.72, 1.00, 2.41, 2.12, "Legenda Singkat", "E1: Baseline\nE2: SN (Macenko)\nE3: DANN\nE4: SN + DANN\nE5: SA (HED-light)\nE6: SA + DANN\nE7: SN + SA\nE8: SN + SA + DANN", fc="#FFFFFF", ec="#7F8C8D", title_fs=8.2, body_fs=7.1)

    # Main Header
    add_box(ax, 3.55, 6.80, 9.85, 0.90,
            "Evaluasi Lintas Domain MobileViT-XS — Histopatologi Kanker Paru (LC25000 → LungHist700)",
            "Banner Identitas Skripsi (Dylan Akhtarreza | 230441100027 | S1 Sistem Informasi UTM) + Disclaimer Akademik",
            fc="#1B4F72", ec="#154360", title_color="#FFFFFF", body_color="#D6EAF8", title_fs=8.5, body_fs=7.2, title_frac=0.40)

    # Tab strip
    tab_specs = [
        (3.55, "Tab 1: Simulasi E1–E8", "#1B4F72", "#FFFFFF"),
        (6.02, "Tab 2: Bedah Macenko", "#D6EAF8", "#1B4F72"),
        (8.49, "Tab 3: Dasbor V3", "#D6EAF8", "#1B4F72"),
        (10.96, "Tab 4: Alur & Batasan", "#D6EAF8", "#1B4F72"),
    ]
    for tx, tlbl, tfc, ttc in tab_specs:
        tb = FancyBboxPatch((tx, 6.26), 2.40, 0.42, boxstyle="round,pad=0.02,rounding_size=0.08", fc=tfc, ec="#1B4F72", lw=1.0, zorder=3)
        ax.add_patch(tb)
        ax.text(tx + 1.20, 6.47, tlbl, ha="center", va="center", fontsize=8.0, fontweight="bold", color=ttc, zorder=4)

    # Active Tab 1 Mockup
    add_box(ax, 3.55, 4.18, 3.15, 1.88,
            "Preview Citra (224×224)",
            "[ Citra Asli ]   [ Macenko v4.1 ]\n\nInfo Domain, Perbesaran,\nID Pasien, Label Asli",
            fc="#FFFFFF", ec="#2980B9", title_fs=8.8, body_fs=7.6)
    add_box(ax, 6.92, 4.18, 6.48, 1.88,
            "Grafik Batang Probabilitas Kelas Lintas Skenario",
            "Perbandingan P(ACA), P(SCC), dan P(Normal)\nuntuk seluruh skenario yang dipilih\n(otomatis menyorot prediksi & confidence)",
            fc="#FFFFFF", ec="#148F77", title_fs=8.8, body_fs=7.8)

    add_box(ax, 3.55, 2.75, 9.85, 1.24,
            "Kartu Prediksi per Skenario + Tabel Ringkasan (Prediksi | Confidence | Probabilitas | Latensi ms | Status)",
            "Menampilkan kontras kunci secara langsung: mis. E1 (Baseline) kolaps ke SCC vs E3 (DANN) memulihkan prediksi Normal",
            fc="#FFFFFF", ec="#5D6D7E", title_fs=8.6, body_fs=7.6)

    # Bottom overview strip for Tabs 2, 3, 4
    add_box(ax, 3.55, 0.62, 3.15, 1.90,
            "Isi Tab 2: Bedah Macenko",
            "5 panel visual:\n• Asli 224×224\n• Masker jaringan valid\n• Kanal Hematoxylin (H)\n• Kanal Eosin (E)\n• Hasil normalisasi + I₀",
            fc="#FEF9E7", ec="#B7950B", title_color="#7D6608", title_fs=8.3, body_fs=7.2)
    add_box(ax, 6.90, 0.62, 3.15, 1.90,
            "Isi Tab 3: Dasbor V3",
            "Data resmi 240 run:\n• Source vs Target F1\n• Efek utama SN, SA, DANN\n• Confusion matrix E1 vs E3\n• Ketahanan 20× vs 40×\n• Tabel efisiensi GPU L4",
            fc="#E8F8F5", ec="#148F77", title_color="#0E6251", title_fs=8.3, body_fs=7.2)
    add_box(ax, 10.25, 0.62, 3.15, 1.90,
            "Isi Tab 4: Alur & Batasan",
            "Dokumentasi akademik:\n• Diagram alur sistem\n• Wireframe antarmuka\n• Penjelasan UDA vs DG\n• Alasan DANN +0 ms infer.\n• 7 batasan penelitian",
            fc="#FDEDEC", ec="#922B21", title_color="#78281F", title_fs=8.3, body_fs=7.2)

    out_path = OUT_DIR / "wireframe_tampilan_aplikasi.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"SAVED: {out_path}")


if __name__ == "__main__":
    build_alur_sistem()
    build_wireframe_ui()
