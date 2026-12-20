"""app.py - Aplikasi Web Prototipe Streamlit Skripsi MobileViT-XS (E1-E8).

Menjalankan inferensi real-time menggunakan bobot asli V3 (best_model.pt),
pipeline Macenko Stain Normalization v4.1, dan dasbor hasil 240 run V3.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src import charts, macenko
from src.model import (
    ALL_SCENARIOS,
    CLASS_COLORS,
    CLASS_SHORT,
    DEFAULT_FOCUS_SCENARIOS,
    SCENARIO_INFO,
    compute_macenko_result,
    load_models_manifest,
    load_scenario_model,
    resize_to_224,
    run_single_inference,
)

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
SAMPLES_DIR = APP_DIR / "sample_images"
DATA_DIR = APP_DIR / "data"
DOCS_DIR = APP_DIR / "docs_alur"

st.set_page_config(
    page_title="MobileViT-XS Histopatologi Kanker Paru (E1–E8)",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS ringkas dan bersih
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #1B4F72 0%, #2471A3 100%);
        padding: 1.15rem 1.45rem;
        border-radius: 10px;
        color: #FFFFFF;
        margin-bottom: 0.9rem;
    }
    .hero-box h2 {
        margin: 0 0 0.25rem 0;
        color: #FFFFFF;
        font-size: 1.45rem;
        font-weight: 700;
    }
    .hero-box p {
        margin: 0;
        color: #EBF5FB;
        font-size: 0.92rem;
    }
    .pred-card {
        border: 1px solid #D5DBDB;
        border-top: 4px solid #1B4F72;
        border-radius: 8px;
        padding: 0.7rem 0.85rem;
        background-color: #FFFFFF;
        margin-bottom: 0.5rem;
    }
    .pred-card-good {
        border-top: 4px solid #1E8449;
    }
    .pred-card-warn {
        border-top: 4px solid #C0392B;
    }
    .pred-card .sc-title {
        font-size: 0.82rem;
        font-weight: 700;
        color: #566573;
        margin-bottom: 0.2rem;
    }
    .pred-card .sc-pred {
        font-size: 1.15rem;
        font-weight: 700;
        margin-bottom: 0.1rem;
    }
    .pred-card .sc-meta {
        font-size: 0.78rem;
        color: #5D6D7E;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_model(scenario_code: str):
    return load_scenario_model(scenario_code, MODELS_DIR, device="cpu")


@st.cache_data(show_spinner=False)
def get_sample_manifest() -> list[dict]:
    p = SAMPLES_DIR / "sample_manifest.json"
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return []


@st.cache_data(show_spinner=False)
def get_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / name)


def fmt_id(val: float, digits: int = 3) -> str:
    return f"{val:.{digits}f}".replace(".", ",")


# ---------------------------------------------------------------------------
# HEADER UTAMA
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <h2>Generalisasi Lintas Domain MobileViT-XS pada Histopatologi Kanker Paru</h2>
        <p>Prototipe Evaluasi Normalisasi Stain (Macenko v4.1), Augmentasi Stain (HED-light), dan DANN (Skenario E1–E8) &nbsp;|&nbsp;
        Dylan Akhtarreza (230441100027) — S1 Sistem Informasi, Universitas Trunojoyo Madura</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(
    "**Disclaimer Akademik:** Aplikasi ini merupakan **prototipe penelitian** untuk mengevaluasi perpindahan domain "
    "(*Source* **LC25000** → *Target* **LungHist700**). Kinerja *target inductive* terbaik adalah Macro-F1 **0,543** "
    "(E6, tidak berbeda signifikan dari E3: **0,538**), sehingga **bukan alat diagnosis klinis**."
)

# ---------------------------------------------------------------------------
# SIDEBAR KONTROL
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Pengaturan Uji")
    source_mode = st.radio(
        "Sumber Citra Histopatologi",
        ["Galeri Sampel Uji Bawaan", "Unggah Citra H&E Mandiri"],
        index=0,
    )

    selected_sample = None
    pil_input = None
    true_label_short = None

    if source_mode == "Galeri Sampel Uji Bawaan":
        samples = get_sample_manifest()
        if samples:
            domain_filter = st.selectbox(
                "Filter Domain",
                ["Target — LungHist700 (Uji Lintas Domain)", "Source — LC25000 (In-Domain)"],
                index=0,
            )
            dom_key = "target" if domain_filter.startswith("Target") else "source"
            filtered = [s for s in samples if s["domain"] == dom_key]
            choice_idx = st.selectbox(
                "Pilih Citra Uji",
                range(len(filtered)),
                format_func=lambda i: filtered[i]["display_label"],
            )
            selected_sample = filtered[choice_idx]
            img_path = APP_DIR / selected_sample["rel_path"]
            pil_input = Image.open(img_path).convert("RGB")
            true_label_short = selected_sample["class_short"]
            st.caption(
                f"**Berkas:** `{selected_sample['filename']}`  \n"
                f"**Perbesaran:** `{selected_sample['resolution']}`  \n"
                f"**Label Sebenarnya:** **{true_label_short}**"
            )
        else:
            st.warning("Galeri sampel belum tersedia. Silakan unggah citra mandiri.")
    else:
        uploaded = st.file_uploader(
            "Unggah citra histopatologi H&E (.jpg/.jpeg/.png)",
            type=["jpg", "jpeg", "png"],
        )
        if uploaded is not None:
            pil_input = Image.open(uploaded).convert("RGB")

    st.divider()
    preset = st.radio(
        "Skenario Model yang Dibandingkan",
        [
            "Fokus Temuan Utama (E1, E2, E3, E6)",
            "Semua 8 Skenario Faktorial (E1–E8)",
            "Pilih Manual",
        ],
        index=0,
    )
    if preset.startswith("Fokus"):
        active_scenarios = list(DEFAULT_FOCUS_SCENARIOS)
    elif preset.startswith("Semua"):
        active_scenarios = list(ALL_SCENARIOS)
    else:
        active_scenarios = st.multiselect(
            "Pilih Skenario",
            ALL_SCENARIOS,
            default=DEFAULT_FOCUS_SCENARIOS,
            format_func=lambda s: f"{s} — {SCENARIO_INFO[s]['short']}",
        )
        if not active_scenarios:
            active_scenarios = ["E1", "E3"]
            st.warning("Minimal pilih 1 skenario; menampilkan E1 dan E3.")

    st.divider()
    with st.expander("Legenda Skenario E1–E8", expanded=False):
        for sc in ALL_SCENARIOS:
            inf = SCENARIO_INFO[sc]
            st.markdown(f"**{sc}** — {inf['short']} *(F1 Target: {fmt_id(inf['tgt_f1'])})*")

    manifest = load_models_manifest(MODELS_DIR)
    if manifest:
        st.caption(f"Bobot aktif: `{len(manifest)}` skenario representatif V3 (`eval()` CPU).")

# ---------------------------------------------------------------------------
# SIAPKAN PREPROSES & INFERENSI SEKALI (EFISIEN DENGAN CACHE)
# ---------------------------------------------------------------------------
rgb_224 = resize_to_224(pil_input) if pil_input is not None else None
macenko_cache = None
if rgb_224 is not None:
    macenko_cache = compute_macenko_result(rgb_224)

# ---------------------------------------------------------------------------
# 4 TAB UTAMA
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Simulasi & Perbandingan (E1–E8)",
        "2. Bedah Visual Macenko H&E",
        "3. Dasbor Hasil Skripsi (240 Run)",
        "4. Alur Sistem & Batasan",
    ]
)

# ================= TAB 1 =================
with tab1:
    if rgb_224 is None:
        st.warning("Silakan pilih citra dari Galeri di sidebar atau unggah berkas citra H&E terlebih dahulu.")
    else:
        mac_res, mac_ms, mac_fb = macenko_cache
        col_img1, col_img2, col_info = st.columns([1.0, 1.0, 1.35])
        with col_img1:
            st.image(rgb_224, caption="Citra Masukan (Resize 224 × 224 px)", use_container_width=True)
        with col_img2:
            st.image(
                mac_res["img"],
                caption=f"Hasil Macenko v4.1 (224 × 224 px) — {fmt_id(mac_ms, 1)} ms",
                use_container_width=True,
            )
        with col_info:
            st.subheader("Informasi Citra Uji")
            if selected_sample is not None:
                st.markdown(
                    f"- **Domain:** `{selected_sample['domain'].upper()}` ({selected_sample['dataset']})\n"
                    f"- **Nama Berkas:** `{selected_sample['filename']}`\n"
                    f"- **Perbesaran:** `{selected_sample['resolution']}`\n"
                    f"- **Pasien / Grup:** `{selected_sample['patient_info']}`\n"
                    f"- **Label Sebenarnya (*Ground Truth*):** **{selected_sample['class_full']}**"
                )
            else:
                st.markdown(
                    "- **Sumber:** Citra unggahan pengguna\n"
                    f"- **Dimensi Asli:** `{pil_input.size[0]} × {pil_input.size[1]} px`\n"
                    "- **Dimensi Model:** `224 × 224 px` (RGB *Bilinear*)\n"
                    "- **Label Sebenarnya:** *(tidak tersedia)*"
                )
            if mac_fb:
                st.warning(
                    "Piksel jaringan valid < 1.000; Macenko menggunakan *fallback* matriks referensi LC25000 "
                    "untuk mencegah estimasi warna tidak stabil."
                )

        st.divider()
        with st.spinner("Menjalankan inferensi MobileViT-XS pada skenario terpilih..."):
            results = []
            for sc in active_scenarios:
                mdl, _ = get_model(sc)
                res = run_single_inference(rgb_224, sc, mdl, macenko_cache=macenko_cache, device="cpu")
                results.append(res)

        st.subheader("Hasil Prediksi per Skenario")
        n_cols = min(4, len(results))
        for start in range(0, len(results), n_cols):
            cols = st.columns(n_cols)
            for col, r in zip(cols, results[start : start + n_cols]):
                cls_col = CLASS_COLORS[r["pred_short"]]
                card_cls = "pred-card"
                status_txt = ""
                if true_label_short is not None:
                    if r["pred_short"] == true_label_short:
                        card_cls += " pred-card-good"
                        status_txt = " | Cocok"
                    else:
                        card_cls += " pred-card-warn"
                        status_txt = " | Meleset"
                sn_tag = "SN" if r["sn"] else "no-SN"
                dann_tag = "DANN" if r["dann"] else "no-DANN"
                col.markdown(
                    f"""
                    <div class="{card_cls}">
                        <div class="sc-title">{r['scenario']} — {r['label']} ({sn_tag}, {dann_tag})</div>
                        <div class="sc-pred" style="color:{cls_col};">{r['pred_short']} ({fmt_id(r['confidence']*100, 1)}%)</div>
                        <div class="sc-meta">Model: {fmt_id(r['model_ms'], 1)} ms | Total: {fmt_id(r['total_ms'], 1)} ms{status_txt}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        fig_probs = charts.plot_scenario_probs(results, true_short=true_label_short)
        st.pyplot(fig_probs, use_container_width=True)

        # Tabel ringkas
        table_rows = []
        for r in results:
            row = {
                "Skenario": r["scenario"],
                "Konfigurasi": r["label"],
                "Prediksi": r["pred_short"],
                "Keyakinan (%)": fmt_id(r["confidence"] * 100, 1),
                "P(ACA)": fmt_id(r["prob_ACA"], 3),
                "P(SCC)": fmt_id(r["prob_SCC"], 3),
                "P(Normal)": fmt_id(r["prob_Normal"], 3),
                "Macenko (ms)": fmt_id(r["macenko_ms"], 1),
                "Model (ms)": fmt_id(r["model_ms"], 1),
                "Total (ms)": fmt_id(r["total_ms"], 1),
            }
            if true_label_short is not None:
                row["Status"] = "Benar" if r["pred_short"] == true_label_short else "Salah"
            table_rows.append(row)
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

        # Interpretasi otomatis untuk membantu demo sidang
        r_map = {r["scenario"]: r for r in results}
        if "E1" in r_map and "E3" in r_map and true_label_short is not None:
            e1_ok = r_map["E1"]["pred_short"] == true_label_short
            e3_ok = r_map["E3"]["pred_short"] == true_label_short
            if not e1_ok and e3_ok:
                st.success(
                    f"**Insight Sidang:** Pada citra ini (**{true_label_short}**), **E1 (Baseline)** memprediksi "
                    f"**{r_map['E1']['pred_short']}** (pola *domain shift* klasik menuju SCC), sedangkan **E3 (DANN)** "
                    f"berhasil mengenali **{r_map['E3']['pred_short']}** dengan keyakinan {fmt_id(r_map['E3']['confidence']*100, 1)}%."
                )
            elif not e1_ok and not e3_ok and true_label_short == "ACA":
                st.warning(
                    "**Insight Sidang (Transparansi Ilmiah):** Baik E1 maupun E3 masih kesulitan pada sampel **ACA** ini. "
                    "Ini konsisten dengan temuan Bab IV bahwa kelas **ACA** memiliki AUROC rendah (**0,55–0,58**) pada LungHist700."
                )

        with st.expander("Catatan Asal Checkpoint Representatif yang Dipakai di Web", expanded=False):
            st.write(
                "Setiap skenario `E1–E8` memuat **1 bobot checkpoint representatif** dari eksperimen V3 "
                "(dipilih yang paling dekat dengan rata-rata Macro-F1 *target inductive* Bab IV). "
                "Angka statistik akhir skripsi pada **Tab 3** tetap merupakan agregasi penuh dari **240 *run***."
            )
            if manifest:
                rows_m = [
                    {
                        "Skenario": k,
                        "Seed": v["seed"],
                        "Fold": v["fold"],
                        "Rotasi": "-" if v["rotation"] is None else str(v["rotation"]),
                        "Epoch Terbaik": v["best_epoch"],
                        "Val F1 Source": fmt_id(v["val_f1_source"], 3),
                        "Target F1 Run": fmt_id(v["run_target_f1"], 3),
                        "Rata-rata Bab IV": fmt_id(v["official_mean_target_f1"], 3),
                    }
                    for k, v in sorted(manifest.items())
                ]
                st.dataframe(pd.DataFrame(rows_m), use_container_width=True, hide_index=True)

# ================= TAB 2 =================
with tab2:
    st.subheader("Bedah Visual Normalisasi Stain Macenko (`macenko_v4.1`)")
    if rgb_224 is None:
        st.warning("Silakan pilih atau unggah citra di sidebar.")
    else:
        mac_res, mac_ms, mac_fb = macenko_cache
        mask_overlay = macenko.render_mask_overlay(rgb_224, mac_res["mask"])
        st.write(
            "Pipeline **Macenko v4.1 (`V2_mask_wb_m2_srcref`)** mengonversi citra RGB ke ruang *Optical Density* (OD), "
            "memisahkan komponen **Hematoxylin** (inti sel ungu-biru) dan **Eosin** (sitoplasma/stroma merah muda), "
            "lalu merekonstruksinya ke matriks referensi warna *source* **LC25000** (`I₀ = 240`)."
        )
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.image(rgb_224, caption="1. Citra Asli\n(224 × 224)", use_container_width=True)
        c2.image(mask_overlay, caption="2. Masker Jaringan\n(Toska = Latar)", use_container_width=True)
        c3.image(mac_res["img_H"], caption="3. Kanal Hematoxylin\n(Inti Sel / H)", use_container_width=True)
        c4.image(mac_res["img_E"], caption="4. Kanal Eosin\n(Sitoplasma / E)", use_container_width=True)
        c5.image(mac_res["img"], caption="5. Hasil Normalisasi\n(Referensi LC25000)", use_container_width=True)

        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        i0_vals = mac_res["i0"]
        m1.metric("Titik Putih I₀ (R, G, B)", f"({int(i0_vals[0])}, {int(i0_vals[1])}, {int(i0_vals[2])})")
        m2.metric("Piksel Jaringan Valid", f"{fmt_id(mac_res['valid_pct'], 1)}%", f"{mac_res['n_mask']:,} px".replace(",", "."))
        cos_h = "fallback" if np.isnan(mac_res["cosH"]) else fmt_id(mac_res["cosH"], 3)
        cos_e = "fallback" if np.isnan(mac_res["cosE"]) else fmt_id(mac_res["cosE"], 3)
        m3.metric("Cosine Similarity (H / E)", f"{cos_h} / {cos_e}")
        m4.metric("Waktu Eksekusi CPU", f"{fmt_id(mac_ms, 1)} ms")

        st.info(
            "**Catatan Hasil Skripsi:** Walaupun Macenko secara visual menyeragamkan warna antar-laboratorium, "
            "eksperimen faktorial 240 *run* membuktikan bahwa efek utama SN terhadap Macro-F1 target **tidak signifikan** "
            "(**−0,038**; *p* Holm = **0,466**) namun menambah biaya komputasi ±20–23 ms per citra."
        )

# ================= TAB 3 =================
with tab3:
    st.subheader("Dasbor Ringkasan Hasil Eksperimen Skripsi V3 (240 Run)")
    df_main = get_csv("table_bab4_main.csv")
    df_src = get_csv("perf_source_test_summary.csv")
    df_tgt = get_csv("perf_target_inductive_summary.csv")
    df_f1 = get_csv("bootstrap_family1_vs_E1.csv")
    df_f2 = get_csv("bootstrap_family2_factorial.csv")
    df_cm = get_csv("confusion_target_inductive.csv")
    df_mag = get_csv("magnification_target_inductive_summary.csv")
    df_eff = get_csv("efficiency_merged.csv")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Macro-F1 Source (LC25000)", "0,951 – 0,961", "In-domain stabil")
    k2.metric("Target Baseline (E1)", "0,249", "Kolaps ke SCC (99,7%)")
    k3.metric("Efek Utama DANN", "+0,255", "p Holm = 0,0014*")
    k4.metric("Macro-F1 Terbaik (E6 / E3)", "0,543 / 0,538", "Tidak beda signifikan")

    st.pyplot(charts.plot_source_vs_target(df_src, df_tgt), use_container_width=True)
    st.dataframe(df_main, use_container_width=True, hide_index=True)

    c_l, c_r = st.columns(2)
    with c_l:
        st.pyplot(charts.plot_factorial_effects(df_tgt), use_container_width=True)
    with c_r:
        st.pyplot(charts.plot_confusion_e1_e3(df_cm), use_container_width=True)

    st.markdown("#### Uji Ketahanan Perbesaran (20× vs 40× pada LungHist700)")
    st.pyplot(charts.plot_magnification(df_mag), use_container_width=True)

    st.markdown("#### Ringkasan Efisiensi Komputasi (GPU NVIDIA L4 — Data Resmi Bab IV)")
    eff_show = df_eff[
        [
            "scenario",
            "params_total",
            "params_inference",
            "pt_size_mb",
            "lat_model_only_ms_mean",
            "macenko_ms_mean",
            "lat_e2e_ms_mean",
            "run_sec_mean",
            "vram_train_mb_mean",
        ]
    ].copy()
    eff_show.columns = [
        "Skenario",
        "Param Total",
        "Param Inferensi",
        "Ukuran .pt (MB)",
        "Model-Only (ms)",
        "Macenko (ms)",
        "End-to-End (ms)",
        "Durasi Latih/Run (s)",
        "VRAM Latih (MB)",
    ]
    st.dataframe(eff_show, use_container_width=True, hide_index=True)

    with st.expander("Lihat Tabel Uji Bootstrap Klaster Pasien (B = 10.000, Koreksi Holm)", expanded=False):
        st.markdown("**Keluarga 1 — Kontras terhadap Baseline E1 (Macro-F1)**")
        st.dataframe(df_f1[df_f1["metric"] == "macro_f1"], use_container_width=True, hide_index=True)
        st.markdown("**Keluarga 2 — Efek Utama & Interaksi Faktorial (Macro-F1)**")
        st.dataframe(df_f2[df_f2["metric"] == "macro_f1"], use_container_width=True, hide_index=True)

# ================= TAB 4 =================
with tab4:
    st.subheader("Alur Proses Sistem & Dokumentasi Penelitian")
    alur_png = DOCS_DIR / "alur_sistem_streamlit.png"
    wf_png = DOCS_DIR / "wireframe_tampilan_aplikasi.png"
    if alur_png.is_file():
        st.image(str(alur_png), caption="Gambar 1. Diagram Alur Proses End-to-End Aplikasi Streamlit", use_container_width=True)
    if wf_png.is_file():
        st.image(str(wf_png), caption="Gambar 2. Peta Antarmuka (UI Blueprint) 4 Tab Aplikasi Web", use_container_width=True)

    st.markdown(
        """
        ### Mengapa DANN Menambah 0 ms saat Inferensi?
        - Saat **pelatihan** (`03_train_experiment.py`), skenario DANN (`E3, E4, E6, E8`) menambahkan cabang
          *Gradient Reversal Layer* (GRL) + `Domain Classifier` (`49.665` parameter) agar fitur `384-D`
          dari *backbone* `MobileViT-XS` sulit dibedakan antara domain *source* dan *target*.
        - Saat **inferensi** di aplikasi web ini, `Domain Classifier` **tidak dijalankan**. Hanya `MobileViT-XS`
          + `Label Classifier (384 → 3)` (`1.934.003` parameter) yang aktif, sehingga latensi *model-only* tetap **~11 ms** di GPU L4.

        ### Batasan Penelitian Utama (Transparansi Akademik)
        1. **Pergeseran domain multifaktor:** LC25000 dan LungHist700 berbeda institusi, pemindai, resolusi, rasio aspek, perbesaran, dan prior kelas.
        2. **Ukuran sampel target kecil:** 45 pasien (hanya 13 pasien *Normal*); CI 95% lebar (±0,07–0,09) dan heterogen antar-rotasi pasien.
        3. **Asimetri metode (UDA vs DG):** DANN memanfaatkan citra *target* tanpa label dari 30 pasien adaptasi, sedangkan SN dan SA tidak memakai data *target*.
        4. **Efek BatchNorm belum dipisahkan:** Kontribusi statistik BN target (*AdaBN-like*) terhadap kenaikan DANN belum diuji terpisah.
        5. **Satu metode per faktor:** Hanya Macenko v4.1 (satu referensi), HED-light (satu rentang), dan satu arsitektur (`MobileViT-XS`).
        6. **Kelas Adenocarcinoma (ACA) belum teratasi:** AUROC ACA hanya **0,55–0,58**; kinerja terbaik (0,543) belum layak untuk klinis.
        7. **Pengukuran efisiensi GPU tunggal:** Latensi resmi diukur di NVIDIA L4, belum pada perangkat *edge*/seluler sungguhan.
        """
    )
