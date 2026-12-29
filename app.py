"""app.py - Aplikasi Web Prototipe Streamlit Skripsi MobileViT-XS (E1-E8).

Menjalankan inferensi real-time menggunakan bobot asli V3 (best_model.pt),
pipeline Macenko Stain Normalization v4.1, dan dasbor hasil 240 run V3.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src import charts, macenko, validator


def _ensure_fresh_module(mod):
    """Muat ulang modul lokal jika berkas di disk berubah (mencegah cache basi di Streamlit Cloud)."""
    mod_file = getattr(mod, "__file__", None)
    if not mod_file:
        return mod
    mtime = Path(mod_file).stat().st_mtime
    if getattr(mod, "_st_loaded_mtime", None) != mtime:
        mod = importlib.reload(mod)
        mod._st_loaded_mtime = mtime
    return mod


charts = _ensure_fresh_module(charts)
validator = _ensure_fresh_module(validator)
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

CLASS_DESC_ID = {
    "ACA": "Adenocarcinoma — jenis kanker paru yang berasal dari sel kelenjar penghasil lendir.",
    "SCC": "Squamous Cell Carcinoma — jenis kanker paru yang berasal dari sel skuamosa saluran napas.",
    "Normal": "Jaringan Paru Normal — jaringan paru sehat/jinak tanpa tanda keganasan.",
}

CLASS_BADGE_BG = {
    "ACA": ("#FEF2F2", "#DC2626", "#FECACA"),
    "SCC": ("#FFFBEB", "#D97706", "#FDE68A"),
    "Normal": ("#ECFDF5", "#059669", "#A7F3D0"),
}

SCENARIO_PLAIN_DESC = {
    "E1": "Model dasar tanpa adaptasi warna maupun domain.",
    "E2": "Menyamakan warna H&E menggunakan Macenko v4.1.",
    "E3": "Melatih fitur tahan beda domain lewat DANN.",
    "E4": "Gabungan normalisasi warna Macenko + DANN.",
    "E5": "Variasi warna acak (HED-light) saat pelatihan.",
    "E6": "Gabungan variasi warna HED-light + DANN (F1 tertinggi).",
    "E7": "Gabungan normalisasi Macenko + variasi HED-light.",
    "E8": "Semua teknik aktif bersamaan (Macenko + HED + DANN).",
}

st.set_page_config(
    page_title="MobileViT-XS Histopatologi Kanker Paru (E1–E8)",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CUSTOM CSS MODERN & INFORMATIF
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Tata letak global */
    .block-container {
        padding-top: 2.8rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }

    /* Hero Banner */
    .hero-box {
        background: linear-gradient(135deg, #0B2545 0%, #0F4C81 58%, #0D9488 100%);
        padding: 1.45rem 1.75rem;
        border-radius: 14px;
        color: #FFFFFF;
        margin-bottom: 0.9rem;
        box-shadow: 0 8px 24px rgba(11, 37, 69, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.12);
    }
    .hero-kicker {
        display: inline-block;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        background: rgba(255, 255, 255, 0.16);
        color: #E0F2FE;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.55rem;
    }
    .hero-box h1 {
        margin: 0 0 0.35rem 0;
        color: #FFFFFF;
        font-size: 1.55rem;
        font-weight: 800;
        line-height: 1.25;
    }
    .hero-box p {
        margin: 0 0 0.75rem 0;
        color: #E2E8F0;
        font-size: 0.92rem;
        line-height: 1.45;
    }
    .hero-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .hero-pill {
        background: rgba(15, 23, 42, 0.28);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #F8FAFC;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }

    /* Banner Disclaimer Akademik */
    .disclaimer-strip {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 5px solid #D97706;
        border-radius: 10px;
        padding: 0.7rem 1rem;
        color: #78350F;
        font-size: 0.87rem;
        line-height: 1.45;
        margin-bottom: 0.85rem;
    }

    /* Strip 3 Langkah Cepat */
    .steps-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.75rem;
        margin-bottom: 0.8rem;
    }
    .step-item {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.7rem 0.9rem;
        display: flex;
        align-items: flex-start;
        gap: 0.65rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .step-num {
        flex-shrink: 0;
        width: 26px;
        height: 26px;
        border-radius: 999px;
        background: #0F4C81;
        color: #FFFFFF;
        font-weight: 800;
        font-size: 0.82rem;
        display: flex;
        align-items: center;
        justify-content: center;
        margin-top: 0.08rem;
    }
    .step-title {
        font-weight: 700;
        font-size: 0.86rem;
        color: #0F172A;
        margin-bottom: 0.12rem;
    }
    .step-desc {
        font-size: 0.79rem;
        color: #475569;
        line-height: 1.35;
    }

    /* Kartu Umum */
    .ui-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.75rem;
    }
    .ui-card-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: #0F4C81;
        margin-bottom: 0.55rem;
    }

    /* Badge Ground Truth & Domain */
    .gt-badge {
        display: inline-block;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        font-weight: 800;
        font-size: 0.88rem;
        margin-bottom: 0.35rem;
    }
    .meta-row {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 0.9rem;
        padding: 0.36rem 0;
        border-bottom: 1px dashed #E2E8F0;
        font-size: 0.84rem;
    }
    .meta-row:last-child {
        border-bottom: none;
    }
    .meta-key {
        color: #64748B;
        font-weight: 600;
        flex-shrink: 0;
    }
    .meta-val {
        color: #0F172A;
        font-weight: 600;
        text-align: right;
    }

    /* Ringkasan Cepat Prediksi (Verdict Banner) */
    .verdict-box {
        background: linear-gradient(90deg, #F0F9FF 0%, #FFFFFF 100%);
        border: 1px solid #BAE6FD;
        border-left: 5px solid #0284C7;
        border-radius: 11px;
        padding: 0.85rem 1.1rem;
        margin: 0.6rem 0 1rem 0;
        color: #0F172A;
        font-size: 0.9rem;
        line-height: 1.5;
    }

    /* Kartu Prediksi per Skenario */
    .pred-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #0F4C81;
        border-radius: 12px;
        padding: 0.85rem 0.95rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
        margin-bottom: 0.85rem;
        height: 100%;
    }
    .pred-card-good {
        border-top: 4px solid #059669;
        background: linear-gradient(180deg, #F0FDF4 0%, #FFFFFF 28%);
    }
    .pred-card-warn {
        border-top: 4px solid #E11D48;
        background: linear-gradient(180deg, #FFF1F2 0%, #FFFFFF 28%);
    }
    .pred-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.3rem;
    }
    .pred-code {
        font-size: 0.95rem;
        font-weight: 800;
        color: #0F172A;
    }
    .status-pill {
        font-size: 0.72rem;
        font-weight: 800;
        padding: 0.16rem 0.52rem;
        border-radius: 999px;
        letter-spacing: 0.02em;
    }
    .status-ok {
        background: #DCFCE7;
        color: #166534;
        border: 1px solid #86EFAC;
    }
    .status-bad {
        background: #FFE4E6;
        color: #9F1239;
        border: 1px solid #FDA4AF;
    }
    .status-neutral {
        background: #E0F2FE;
        color: #075985;
        border: 1px solid #7DD3FC;
    }
    .pred-subtitle {
        font-size: 0.77rem;
        color: #475569;
        margin-bottom: 0.45rem;
        min-height: 2.05rem;
        line-height: 1.3;
    }
    .chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.28rem;
        margin-bottom: 0.55rem;
    }
    .chip {
        font-size: 0.69rem;
        font-weight: 700;
        padding: 0.12rem 0.44rem;
        border-radius: 6px;
    }
    .chip-dann {
        background: #DBEAFE;
        color: #1E40AF;
    }
    .chip-sn {
        background: #F3E8FF;
        color: #6B21A8;
    }
    .chip-sa {
        background: #FEF3C7;
        color: #92400E;
    }
    .chip-base {
        background: #F1F5F9;
        color: #475569;
    }
    .pred-main {
        font-size: 1.28rem;
        font-weight: 800;
        line-height: 1.2;
        margin-bottom: 0.5rem;
    }
    .prob-row {
        display: flex;
        align-items: center;
        gap: 0.4rem;
        margin-bottom: 0.24rem;
        font-size: 0.75rem;
    }
    .prob-lbl {
        width: 46px;
        font-weight: 700;
        color: #334155;
    }
    .prob-track {
        flex: 1;
        height: 7px;
        background: #E2E8F0;
        border-radius: 999px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        border-radius: 999px;
    }
    .prob-pct {
        width: 42px;
        text-align: right;
        font-weight: 600;
        color: #475569;
    }
    .pred-footer {
        margin-top: 0.5rem;
        padding-top: 0.42rem;
        border-top: 1px solid #F1F5F9;
        font-size: 0.73rem;
        color: #64748B;
        display: flex;
        justify-content: space-between;
    }

    /* KPI Card Dasbor */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0F4C81;
        border-radius: 12px;
        padding: 0.9rem 1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.65rem;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 700;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .kpi-value {
        font-size: 1.48rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0.18rem 0;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #475569;
    }

    /* Pipeline Step Card (Tab 2) */
    .pipe-badge {
        display: inline-block;
        background: #0F4C81;
        color: #FFFFFF;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 0.14rem 0.5rem;
        border-radius: 999px;
        margin-bottom: 0.35rem;
    }
    .pipe-title {
        font-size: 0.86rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.2rem;
    }
    .pipe-desc {
        font-size: 0.78rem;
        color: #475569;
        line-height: 1.35;
        margin-top: 0.35rem;
    }

    /* Caption panduan baca grafik */
    .chart-guide {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.55rem 0.85rem;
        font-size: 0.82rem;
        color: #334155;
        margin-top: 0.35rem;
        margin-bottom: 0.9rem;
    }

    /* Kartu Glosarium & Batasan */
    .gloss-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.8rem 0.95rem;
        margin-bottom: 0.65rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
    }
    .gloss-term {
        font-weight: 800;
        font-size: 0.88rem;
        color: #0F4C81;
        margin-bottom: 0.2rem;
    }
    .gloss-def {
        font-size: 0.82rem;
        color: #334155;
        line-height: 1.45;
    }

    /* Tabs lebih modern */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
        background: #EEF2F6;
        padding: 0.35rem;
        border-radius: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 9px;
        padding: 0.5rem 1rem;
        font-weight: 600;
        color: #334155;
    }
    .stTabs [aria-selected="true"] {
        background: #FFFFFF !important;
        color: #0F4C81 !important;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.08);
    }

    @media (max-width: 900px) {
        .steps-grid {
            grid-template-columns: 1fr;
        }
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


def render_class_badge(class_short: str, prefix: str = "") -> str:
    bg, fg, bd = CLASS_BADGE_BG.get(class_short, ("#F1F5F9", "#0F172A", "#CBD5E1"))
    text = f"{prefix}{class_short}" if prefix else class_short
    return (
        f'<span class="gt-badge" style="background:{bg};color:{fg};border:1px solid {bd};">'
        f"{text}</span>"
    )


def render_feature_chips(sn: bool, sa: bool, dann: bool) -> str:
    chips = []
    if dann:
        chips.append('<span class="chip chip-dann">DANN</span>')
    if sn:
        chips.append('<span class="chip chip-sn">Macenko SN</span>')
    if sa:
        chips.append('<span class="chip chip-sa">HED-light SA</span>')
    if not chips:
        chips.append('<span class="chip chip-base">Tanpa Adaptasi (Baseline)</span>')
    return '<div class="chip-row">' + "".join(chips) + "</div>"


def render_validation_checklist(val_res: validator.ValidationResult) -> str:
    rows_html = []
    for chk in val_res.checks:
        if chk.passed:
            pill = '<span class="status-pill status-ok">✓ LOLOS</span>'
            bd = "#BBF7D0"
            bg = "#F0FDF4"
        else:
            pill = '<span class="status-pill status-bad">✗ GAGAL</span>'
            bd = "#FECDD3"
            bg = "#FFF1F2"
        rows_html.append(
            f'<div style="background:{bg};border:1px solid {bd};border-radius:9px;padding:0.55rem 0.75rem;margin-bottom:0.45rem;">'
            f'  <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;margin-bottom:0.2rem;">'
            f'    <span style="font-weight:700;font-size:0.84rem;color:#0F172A;">{chk.name}</span>'
            f'    {pill}'
            f'  </div>'
            f'  <div style="font-size:0.78rem;color:#334155;line-height:1.4;">'
            f'    <strong>Hasil:</strong> <code>{chk.value_str}</code> &nbsp;|&nbsp; '
            f'    <strong>Syarat:</strong> <code>{chk.rule_str}</code><br/>'
            f'    {chk.detail}'
            f'  </div>'
            f'</div>'
        )
    return "".join(rows_html)


# ---------------------------------------------------------------------------
# HEADER UTAMA + PANDUAN CEPAT
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-kicker">🔬 Prototipe Penelitian Skripsi • Deep Learning Histopatologi</div>
        <h1>Generalisasi Lintas Domain MobileViT-XS pada Kanker Paru</h1>
        <p>
            Simulasi interaktif untuk menguji seberapa baik model AI mengenali citra jaringan paru dari
            <strong>laboratorium/rumah sakit baru</strong> (<em>LC25000 → LungHist700</em>) menggunakan
            Normalisasi Warna <strong>Macenko</strong>, Augmentasi <strong>HED-light</strong>, dan Adaptasi Domain <strong>DANN</strong>.
        </p>
        <div class="hero-pills">
            <span class="hero-pill">Arsitektur: MobileViT-XS</span>
            <span class="hero-pill">3 Kelas: ACA • SCC • Normal</span>
            <span class="hero-pill">8 Skenario Faktorial (E1–E8)</span>
            <span class="hero-pill">240 Run Eksperimen V3</span>
            <span class="hero-pill">Dylan Akhtarreza (230441100027) — UTM</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="disclaimer-strip">
        <strong>⚠️ Catatan Akademik:</strong> Aplikasi ini adalah <strong>prototipe penelitian</strong>,
        <strong>bukan alat diagnosis medis</strong>. Pada uji lintas domain (<em>LungHist700</em>), skor Macro-F1 terbaik adalah
        <strong>0,543 (E6)</strong> / <strong>0,538 (E3)</strong> — menunjukkan kemajuan signifikan dibanding baseline (<strong>0,249</strong>),
        namun belum layak untuk penggunaan klinis.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="steps-grid">
        <div class="step-item">
            <div class="step-num">1</div>
            <div>
                <div class="step-title">Pilih Citra di Sidebar Kiri</div>
                <div class="step-desc">Gunakan sampel uji bawaan (<strong>Target LungHist700</strong> untuk uji lintas domain) atau unggah foto mikroskop H&amp;E sendiri.</div>
            </div>
        </div>
        <div class="step-item">
            <div class="step-num">2</div>
            <div>
                <div class="step-title">Bandingkan Model (E1–E8)</div>
                <div class="step-desc">Lihat langsung perbedaan prediksi antara model biasa (<strong>E1</strong>) dengan model adaptasi domain (<strong>E3 / E6</strong>).</div>
            </div>
        </div>
        <div class="step-item">
            <div class="step-num">3</div>
            <div>
                <div class="step-title">Eksplorasi Warna, Dataset &amp; Dasbor</div>
                <div class="step-desc">Buka <strong>Tab 2</strong> untuk bedah Macenko, <strong>Tab 3</strong> hasil 240 run, <strong>Tab 4</strong> alur dataset &amp; bobot, dan <strong>Tab 5</strong> panduan.</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("💡 Baru pertama kali melihat aplikasi ini? Klik untuk penjelasan singkat (30 detik)", expanded=False):
    g1, g2, g3 = st.columns(3)
    with g1:
        st.markdown(
            """
            **Apa masalah yang diteliti?**
            Model AI yang dilatih pada foto jaringan paru dari satu dataset (**Source: LC25000**) sering gagal total
            saat diuji pada foto dari rumah sakit/pemindai berbeda (**Target: LungHist700**). Masalah ini disebut
            ***Domain Shift***.
            """
        )
    with g2:
        st.markdown(
            """
            **Apa arti 3 kelas prediksi?**
            - **ACA** (*Adenocarcinoma*): Kanker paru sel kelenjar.
            - **SCC** (*Squamous Cell Carcinoma*): Kanker paru sel skuamosa.
            - **Normal**: Jaringan paru sehat (jinak).
            """
        )
    with g3:
        st.markdown(
            """
            **Apa arti E1–E8, SN, SA, dan DANN?**
            - **SN** (*Macenko*): Menyamakan warna ungu-merah muda citra.
            - **SA** (*HED-light*): Mengacak variasi warna saat latihan.
            - **DANN**: Melatih AI agar fokus ke bentuk jaringan, bukan asal lab.
            - **E1–E8**: 8 kombinasi uji dari ketiga metode tersebut.
            """
        )

# ---------------------------------------------------------------------------
# SIDEBAR KONTROL
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🎛️ Panel Kontrol Uji")
    st.caption("Atur citra uji dan skenario model yang ingin dibandingkan.")

    st.markdown("#### Langkah 1 — Pilih Citra Uji")
    source_mode = st.radio(
        "Sumber Citra Histopatologi",
        ["Galeri Sampel Uji Bawaan", "Unggah Citra H&E Mandiri"],
        index=0,
        help="Pilih 'Galeri Sampel Uji Bawaan' untuk langsung melihat perbandingan dengan jawaban asli (Ground Truth).",
    )

    selected_sample = None
    pil_input = None
    true_label_short = None

    sidebar_upload_status = None
    uploaded_name = None
    if source_mode == "Galeri Sampel Uji Bawaan":
        samples = get_sample_manifest()
        if samples:
            domain_filter = st.selectbox(
                "Pilih Domain Dataset",
                [
                    "Target — LungHist700 (Uji Lintas Domain)",
                    "Source — LC25000 (Uji In-Domain)",
                ],
                index=0,
                help=(
                    "Target (LungHist700) = citra dari laboratorium berbeda (di sinilah efek Domain Shift terlihat jelas). "
                    "Source (LC25000) = citra dari dataset asal pelatihan."
                ),
            )
            dom_key = "target" if domain_filter.startswith("Target") else "source"
            filtered = [s for s in samples if s["domain"] == dom_key]
            choice_idx = st.selectbox(
                "Pilih Sampel Citra",
                range(len(filtered)),
                format_func=lambda i: filtered[i]["display_label"],
                help="Setiap sampel target menyertakan catatan perilaku model E1 vs E3 untuk memudahkan eksplorasi.",
            )
            selected_sample = filtered[choice_idx]
            img_path = APP_DIR / selected_sample["rel_path"]
            pil_input = Image.open(img_path).convert("RGB")
            true_label_short = selected_sample["class_short"]

            st.markdown(
                f"""
                <div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:10px;padding:0.65rem 0.75rem;margin-top:0.35rem;">
                    <div style="font-size:0.74rem;font-weight:700;color:#64748B;margin-bottom:0.25rem;">JAWABAN SEBENARNYA (GROUND TRUTH)</div>
                    {render_class_badge(true_label_short, "Label Asli: ")}
                    <div style="font-size:0.78rem;color:#334155;line-height:1.35;">
                        <strong>Berkas:</strong> <code>{selected_sample['filename']}</code><br/>
                        <strong>Perbesaran:</strong> {selected_sample['resolution']}<br/>
                        <strong>Info:</strong> {selected_sample['patient_info']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.warning("Galeri sampel belum tersedia. Silakan unggah citra mandiri.")
    else:
        uploaded = st.file_uploader(
            "Unggah citra histopatologi H&E (.jpg/.jpeg/.png)",
            type=["jpg", "jpeg", "png"],
            help=(
                "Hanya menerima citra mikroskop jaringan berpewarnaan H&E (ungu–merah muda, brightfield). "
                "Citra non-histopatologi akan otomatis ditolak sebelum inferensi."
            ),
        )
        sidebar_upload_status = st.empty()
        if uploaded is not None:
            uploaded_name = uploaded.name
            try:
                pil_input = Image.open(uploaded).convert("RGB")
            except Exception:
                pil_input = None
                sidebar_upload_status.error("Berkas gagal dibaca sebagai citra RGB yang valid.")

    st.divider()
    st.markdown("#### Langkah 2 — Pilih Skenario Model")
    preset = st.radio(
        "Kelompok Model",
        [
            "Fokus Temuan Utama (E1, E2, E3, E6)",
            "Semua 8 Skenario Faktorial (E1–E8)",
            "Pilih Manual",
        ],
        index=0,
        help="Fokus Temuan Utama membandingkan Baseline (E1), Macenko (E2), DANN (E3), dan Terbaik (E6).",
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
    with st.expander("📖 Kamus Cepat Skenario (E1–E8)", expanded=False):
        for sc in ALL_SCENARIOS:
            inf = SCENARIO_INFO[sc]
            star = " ⭐" if sc in ("E3", "E6") else ""
            st.markdown(
                f"**{sc}{star}** — *{inf['short']}*  \n"
                f"<span style='font-size:0.78rem;color:#475569;'>{SCENARIO_PLAIN_DESC[sc]} "
                f"(F1 Target: **{fmt_id(inf['tgt_f1'])}**)</span>",
                unsafe_allow_html=True,
            )

    manifest = load_models_manifest(MODELS_DIR)
    if manifest:
        st.caption(f"⚙️ Status: `{len(manifest)}` bobot checkpoint V3 siap (`eval()` CPU).")

# ---------------------------------------------------------------------------
# SIAPKAN PREPROSES, VALIDASI UNGGAHAN H&E & CACHE MACENKO
# ---------------------------------------------------------------------------
rgb_224 = resize_to_224(pil_input) if pil_input is not None else None
macenko_cache = None
upload_validation: validator.ValidationResult | None = None
if rgb_224 is not None:
    macenko_cache = compute_macenko_result(rgb_224)
    if selected_sample is None:
        upload_validation = validator.validate_he_histopathology(
            rgb_224, pil_input.size, macenko_cache
        )
        if sidebar_upload_status is not None:
            if upload_validation.is_valid:
                sidebar_upload_status.success(
                    "✅ Lolos validasi histopatologi H&E (6/6 kriteria). Lihat prediksi di Tab 1."
                )
            else:
                n_fail = len(upload_validation.failed_reasons)
                sidebar_upload_status.error(
                    f"🚫 Citra ditolak ({n_fail}/6 kriteria gagal). Bukan citra histopatologi H&E yang valid — lihat rincian di Tab 1."
                )

is_upload_blocked = upload_validation is not None and (not upload_validation.is_valid)

# ---------------------------------------------------------------------------
# 5 TAB UTAMA
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "🔬 1. Simulasi & Perbandingan (E1–E8)",
        "🎨 2. Bedah Warna Macenko H&E",
        "📊 3. Dasbor Hasil Skripsi (240 Run)",
        "🧬 4. Dataset & Alur End-to-End",
        "🧭 5. Panduan, BatchNorm & Batasan",
    ]
)

# ================= TAB 1 =================
with tab1:
    if rgb_224 is None:
        st.info("👈 Silakan pilih citra dari **Galeri Sampel** di sidebar kiri atau unggah citra H&E Anda untuk memulai simulasi.")
    elif is_upload_blocked:
        st.markdown(
            f"""
            <div style="background:#FFF1F2;border:1px solid #FECDD3;border-left:6px solid #E11D48;border-radius:12px;padding:1rem 1.2rem;margin-bottom:1rem;">
                <div style="font-size:1.05rem;font-weight:800;color:#9F1239;margin-bottom:0.25rem;">
                    🚫 Citra Unggahan Ditolak — Tidak Terdeteksi sebagai Histopatologi H&amp;E
                </div>
                <div style="font-size:0.88rem;color:#881337;line-height:1.5;">
                    {upload_validation.summary}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        rej_l, rej_r = st.columns([0.95, 1.45], gap="large")
        with rej_l:
            st.image(pil_input, width="stretch")
            st.markdown(
                f"""
                <div class="ui-card" style="margin-top:0.5rem;">
                    <div class="ui-card-title">📋 Informasi Berkas Unggahan</div>
                    <div class="meta-row"><span class="meta-key">Nama Berkas</span><span class="meta-val"><code>{uploaded_name or '-'}</code></span></div>
                    <div class="meta-row"><span class="meta-key">Dimensi Asli</span><span class="meta-val">{pil_input.size[0]} × {pil_input.size[1]} px</span></div>
                    <div class="meta-row"><span class="meta-key">Status Validasi</span><span class="meta-val" style="color:#E11D48;">Ditolak (Inferensi Diblokir)</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.info(
                "**💡 Saran:** Unggah foto mikroskop jaringan paru berpewarnaan **H&E** "
                "(dominan ungu–merah muda dengan pencahayaan *brightfield*), atau coba sampel resmi pada "
                "**Galeri Sampel Uji Bawaan** di sidebar kiri."
            )

        with rej_r:
            st.markdown("#### 🔍 Rincian 6 Pemeriksaan Gerbang Validasi H&E")
            st.markdown(render_validation_checklist(upload_validation), unsafe_allow_html=True)
            st.markdown(
                """
                <div class="chart-guide">
                    <strong>Mengapa pembatasan ini diperlukan?</strong> Model klasifikasi 3 kelas (<em>Softmax</em>) secara matematis
                    selalu memaksa memilih salah satu dari <strong>ACA, SCC, atau Normal</strong> untuk gambar apa pun — bahkan foto selfie,
                    tangkapan layar, atau X-ray. Gerbang validasi berbasis fisika optik <strong>Beer-Lambert Macenko</strong> ini memblokir
                    citra non-histopatologi sebelum masuk ke <code>MobileViT-XS</code>.<br/>
                    <em>Catatan Ilmiah:</em> Pemeriksaan ini memverifikasi karakteristik optik &amp; tekstur histopatologi H&amp;E secara umum;
                    pemastian bahwa jaringan berasal khusus dari organ paru (bukan organ H&amp;E lain) tetap memerlukan verifikasi patolog.
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        mac_res, mac_ms, mac_fb = macenko_cache

        st.markdown("### 1. Pratinjau Citra Uji & Normalisasi Warna")
        col_img1, col_img2, col_info = st.columns([1.0, 1.0, 1.35], gap="medium")

        with col_img1:
            st.image(rgb_224, width="stretch")
            st.markdown(
                """
                <div style="text-align:center;font-size:0.82rem;color:#334155;margin-top:-0.4rem;">
                    <strong>Citra Asli (224 × 224 px)</strong><br/>
                    <span style="color:#64748B;">Dipakai oleh model <em>tanpa</em> Macenko (E1, E3, E5, E6)</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_img2:
            st.image(mac_res["img"], width="stretch")
            st.markdown(
                f"""
                <div style="text-align:center;font-size:0.82rem;color:#334155;margin-top:-0.4rem;">
                    <strong>Hasil Macenko v4.1 ({fmt_id(mac_ms, 1)} ms)</strong><br/>
                    <span style="color:#64748B;">Dipakai oleh model <em>dengan</em> Macenko (E2, E4, E7, E8)</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_info:
            if selected_sample is not None:
                dom_label = (
                    "Target — Uji Lintas Domain"
                    if selected_sample["domain"] == "target"
                    else "Source — Uji In-Domain"
                )
                gt_desc = CLASS_DESC_ID.get(true_label_short, "")
                st.markdown(
                    f"""
                    <div class="ui-card">
                        <div class="ui-card-title">📋 Identitas Citra Uji</div>
                        {render_class_badge(selected_sample['class_full'], "Ground Truth: ")}
                        <div style="font-size:0.81rem;color:#475569;margin-bottom:0.6rem;line-height:1.4;">
                            {gt_desc}
                        </div>
                        <div class="meta-row"><span class="meta-key">Mode Uji</span><span class="meta-val">{dom_label}</span></div>
                        <div class="meta-row"><span class="meta-key">Dataset</span><span class="meta-val">{selected_sample['dataset']}</span></div>
                        <div class="meta-row"><span class="meta-key">Berkas</span><span class="meta-val"><code>{selected_sample['filename']}</code></span></div>
                        <div class="meta-row"><span class="meta-key">Perbesaran</span><span class="meta-val">{selected_sample['resolution']}</span></div>
                        <div class="meta-row"><span class="meta-key">Pasien / Grup</span><span class="meta-val">{selected_sample['patient_info']}</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="ui-card">
                        <div class="ui-card-title">📋 Identitas Citra Unggahan</div>
                        <span class="gt-badge" style="background:#ECFDF5;color:#059669;border:1px solid #A7F3D0;">✓ Lolos Validasi Optik H&amp;E (6/6)</span>
                        <div style="font-size:0.82rem;color:#475569;margin-bottom:0.6rem;">
                            Citra memenuhi karakteristik pewarnaan H&amp;E <em>brightfield</em>. Karena diunggah mandiri, label kebenaran (<em>Ground Truth</em>) tidak diketahui.
                        </div>
                        <div class="meta-row"><span class="meta-key">Sumber</span><span class="meta-val">Unggahan Pengguna (<code>{uploaded_name or '-'}</code>)</span></div>
                        <div class="meta-row"><span class="meta-key">Dimensi Asli</span><span class="meta-val">{pil_input.size[0]} × {pil_input.size[1]} px</span></div>
                        <div class="meta-row"><span class="meta-key">Masukan Model</span><span class="meta-val">224 × 224 px (RGB Bilinear)</span></div>
                        <div class="meta-row"><span class="meta-key">Label Asli</span><span class="meta-val">Tidak tersedia</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if upload_validation is not None:
                    with st.expander("🔍 Lihat Rincian 6 Pemeriksaan Validasi H&E", expanded=False):
                        st.markdown(render_validation_checklist(upload_validation), unsafe_allow_html=True)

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

        st.markdown("### 2. Hasil Prediksi per Skenario Model")

        # Ringkasan Cepat (Executive Verdict) agar pengunjung awam langsung paham
        r_map = {r["scenario"]: r for r in results}
        if true_label_short is not None:
            correct_list = [r["scenario"] for r in results if r["pred_short"] == true_label_short]
            wrong_list = [r["scenario"] for r in results if r["pred_short"] != true_label_short]
            n_ok, n_tot = len(correct_list), len(results)
            ok_str = ", ".join(correct_list) if correct_list else "tidak ada"
            wrong_str = ", ".join(wrong_list) if wrong_list else "tidak ada"
            st.markdown(
                f"""
                <div class="verdict-box">
                    <strong>📌 Ringkasan Cepat:</strong> Pada citra berlabel <strong>{true_label_short}</strong> ini,
                    <strong>{n_ok} dari {n_tot} skenario</strong> menebak <strong>BENAR</strong>
                    (<code>{ok_str}</code>), sedangkan <strong>{n_tot - n_ok} skenario</strong> meleset
                    (<code>{wrong_str}</code>). Lihat batang warna di dalam setiap kartu untuk mengecek seberapa yakin masing-masing model.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            preds_count = {}
            for r in results:
                preds_count[r["pred_short"]] = preds_count.get(r["pred_short"], 0) + 1
            majority_cls = max(preds_count, key=preds_count.get)
            st.markdown(
                f"""
                <div class="verdict-box">
                    <strong>📌 Ringkasan Cepat:</strong> Dari <strong>{len(results)} skenario</strong> yang dijalankan,
                    prediksi terbanyak adalah <strong>{majority_cls}</strong> ({preds_count[majority_cls]} model).
                    Bandingkan skor keyakinan antara model <strong>dengan DANN</strong> dan <strong>tanpa DANN</strong> di bawah ini.
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Kartu Prediksi Kaya Informasi
        n_cols = min(4, len(results))
        for start in range(0, len(results), n_cols):
            cols = st.columns(n_cols)
            for col, r in zip(cols, results[start : start + n_cols]):
                cls_col = CLASS_COLORS[r["pred_short"]]
                card_cls = "pred-card"
                if true_label_short is not None:
                    if r["pred_short"] == true_label_short:
                        card_cls += " pred-card-good"
                        badge_html = '<span class="status-pill status-ok">✓ COCOK</span>'
                    else:
                        card_cls += " pred-card-warn"
                        badge_html = '<span class="status-pill status-bad">✗ MELESET</span>'
                else:
                    badge_html = '<span class="status-pill status-neutral">PREDIKSI</span>'

                chips_html = render_feature_chips(r["sn"], r["sa"], r["dann"])
                desc_txt = SCENARIO_PLAIN_DESC.get(r["scenario"], r["label"])

                # Mini probability bars di dalam kartu
                bars_html = ""
                for cls_key, bar_col in [("ACA", "#DC2626"), ("SCC", "#D97706"), ("Normal", "#059669")]:
                    p_val = r[f"prob_{cls_key}"] * 100.0
                    gt_mark = " ★" if true_label_short == cls_key else ""
                    bars_html += (
                        f'<div class="prob-row">'
                        f'<span class="prob-lbl">{cls_key}{gt_mark}</span>'
                        f'<div class="prob-track"><div class="prob-fill" style="width:{p_val:.1f}%;background:{bar_col};"></div></div>'
                        f'<span class="prob-pct">{fmt_id(p_val, 1)}%</span>'
                        f"</div>"
                    )

                col.markdown(
                    f"""
                    <div class="{card_cls}">
                        <div class="pred-header">
                            <span class="pred-code">{r['scenario']} • {r['label']}</span>
                            {badge_html}
                        </div>
                        <div class="pred-subtitle">{desc_txt}</div>
                        {chips_html}
                        <div class="pred-main" style="color:{cls_col};">
                            {r['pred_short']} <span style="font-size:0.95rem;font-weight:700;color:#334155;">({fmt_id(r['confidence']*100, 1)}%)</span>
                        </div>
                        {bars_html}
                        <div class="pred-footer">
                            <span>Model: {fmt_id(r['model_ms'], 1)} ms</span>
                            <span>Total: <strong>{fmt_id(r['total_ms'], 1)} ms</strong></span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # Insight Kontekstual Otomatis (Lengkap untuk semua skenario uji)
        is_target = selected_sample is not None and selected_sample["domain"] == "target"
        is_source = selected_sample is not None and selected_sample["domain"] == "source"

        if is_target and "E1" in r_map and "E3" in r_map and true_label_short is not None:
            e1_ok = r_map["E1"]["pred_short"] == true_label_short
            e3_ok = r_map["E3"]["pred_short"] == true_label_short
            if not e1_ok and e3_ok:
                st.success(
                    f"**💡 Insight Utama (Pemulihan Domain Shift):** Pada citra target **{true_label_short}** ini, "
                    f"**E1 (Baseline)** keliru menebak **{r_map['E1']['pred_short']}** akibat perbedaan warna/pemindai antar-lab, "
                    f"sedangkan **E3 (DANN)** berhasil memulihkan prediksi ke **{r_map['E3']['pred_short']}** "
                    f"dengan keyakinan **{fmt_id(r_map['E3']['confidence']*100, 1)}%**."
                )
            elif e1_ok and true_label_short == "SCC":
                st.info(
                    "**💡 Insight Penting (Jangan Terkecoh pada Sampel SCC):** Di sini **E1 (Baseline)** memang menebak **SCC** dengan benar, "
                    "tetapi bukan karena E1 mengenali fitur SCC lintas domain — pada keseluruhan dataset target LungHist700, "
                    "**E1 kolaps menebak SCC pada 99,7% citra** (termasuk citra Normal dan ACA). Coba ganti ke sampel **Normal** di sidebar untuk melihat perbedaannya!"
                )
            elif not e1_ok and not e3_ok and true_label_short == "ACA":
                st.warning(
                    "**💡 Insight Transparansi Ilmiah:** Baik **E1** maupun **E3** masih kesulitan pada sampel **ACA** ini. "
                    "Hal ini konsisten dengan temuan Bab IV bahwa kelas **Adenocarcinoma (ACA)** adalah tantangan tersulit "
                    "dengan AUROC hanya **0,55–0,58** pada LungHist700."
                )
        elif is_source and true_label_short is not None:
            st.info(
                "**💡 Insight Uji In-Domain (Source LC25000):** Pada domain asal tempat model dilatih, hampir semua skenario "
                "(termasuk E1 Baseline) memprediksi dengan sangat akurat (Macro-F1 **0,951–0,961**). "
                "Coba alihkan filter domain di sidebar ke **Target — LungHist700** untuk melihat bagaimana E1 langsung runtuh saat pindah laboratorium!"
            )

        st.markdown("### 3. Grafik Perbandingan Keyakinan & Tabel Numerik")
        fig_probs = charts.plot_scenario_probs(results, true_short=true_label_short)
        st.pyplot(fig_probs, width="stretch")
        st.markdown(
            """
            <div class="chart-guide">
                <strong>Cara membaca grafik:</strong> Setiap kelompok batang menunjukkan seberapa yakin model terhadap 3 kelas
                (<strong>Merah = ACA</strong>, <strong>Oranye = SCC</strong>, <strong>Hijau = Normal</strong>).
                Batang dengan garis tepi gelap bertanda <strong>★</strong> adalah jawaban yang benar (<em>Ground Truth</em>).
                Semakin tinggi batang ★, semakin tepat prediksi skenario tersebut.
            </div>
            """,
            unsafe_allow_html=True,
        )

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
                row["Status"] = "✓ Benar" if r["pred_short"] == true_label_short else "✗ Salah"
            table_rows.append(row)
        st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

        with st.expander("ℹ️ Catatan Asal Bobot Checkpoint yang Dipakai di Aplikasi Web", expanded=False):
            st.write(
                "Setiap skenario `E1–E8` memuat **1 bobot checkpoint representatif** dari eksperimen V3 "
                "(dipilih yang paling dekat dengan rata-rata Macro-F1 *target inductive* Bab IV). "
                "Angka statistik resmi skripsi pada **Tab 3** tetap merupakan agregasi penuh dari **240 *run***."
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
                st.dataframe(pd.DataFrame(rows_m), width="stretch", hide_index=True)

# ================= TAB 2 =================
with tab2:
    st.markdown("### Bedah Visual Normalisasi Warna Macenko (`macenko_v4.1`)")
    if rgb_224 is None:
        st.info("👈 Silakan pilih atau unggah citra di sidebar kiri terlebih dahulu.")
    elif is_upload_blocked:
        st.warning(
            "🚫 **Bedah Warna Macenko dinonaktifkan** karena citra yang diunggah tidak lolos gerbang validasi histopatologi H&E. "
            "Silakan lihat rincian penyebab penolakan pada **Tab 1** atau unggah citra histopatologi H&E yang valid."
        )
    else:
        mac_res, mac_ms, mac_fb = macenko_cache
        mask_overlay = macenko.render_mask_overlay(rgb_224, mac_res["mask"])

        st.markdown(
            """
            <div class="verdict-box">
                <strong>🎨 Mengapa perlu bedah warna?</strong> Setiap rumah sakit punya formula pewarnaan
                <strong>H&amp;E (Hematoxylin-Eosin)</strong> dan kamera mikroskop berbeda, sehingga warna foto bisa terlalu pucat atau terlalu ungu.
                Pipeline <strong>Macenko v4.1</strong> memisahkan komponen warna inti sel (ungu) dan jaringan (merah muda),
                lalu menyelaraskannya ke standar warna dataset asal <strong>LC25000</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )

        steps_data = [
            (
                "Langkah 1",
                "Citra Asli",
                rgb_224,
                "Foto jaringan paru ukuran 224×224 piksel sebelum diseragamkan warnanya.",
            ),
            (
                "Langkah 2",
                "Masker Jaringan",
                mask_overlay,
                "Area toska adalah latar kosong/putih yang diabaikan agar tidak merusak estimasi warna.",
            ),
            (
                "Langkah 3",
                "Kanal Hematoxylin (H)",
                mac_res["img_H"],
                "Memisahkan pigmen ungu-biru yang menandai inti sel (nukleus).",
            ),
            (
                "Langkah 4",
                "Kanal Eosin (E)",
                mac_res["img_E"],
                "Memisahkan pigmen merah muda yang menandai sitoplasma dan stroma jaringan.",
            ),
            (
                "Langkah 5",
                "Hasil Normalisasi",
                mac_res["img"],
                "Gabungan ulang H+E dengan palet warna referensi LC25000 (siap masuk model SN).",
            ),
        ]

        cols_pipe = st.columns(5)
        for col, (badge, title, img_arr, desc) in zip(cols_pipe, steps_data):
            with col:
                st.markdown(
                    f'<span class="pipe-badge">{badge}</span><div class="pipe-title">{title}</div>',
                    unsafe_allow_html=True,
                )
                st.image(img_arr, width="stretch")
                st.markdown(f'<div class="pipe-desc">{desc}</div>', unsafe_allow_html=True)

        st.divider()
        st.markdown("#### Metrik Kualitas Dekonvolusi Warna")
        i0_vals = mac_res["i0"]
        cos_h = "fallback" if np.isnan(mac_res["cosH"]) else fmt_id(mac_res["cosH"], 3)
        cos_e = "fallback" if np.isnan(mac_res["cosE"]) else fmt_id(mac_res["cosE"], 3)

        mk1, mk2, mk3, mk4 = st.columns(4)
        mk1.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Titik Putih I₀ (R, G, B)</div>
                <div class="kpi-value">({int(i0_vals[0])}, {int(i0_vals[1])}, {int(i0_vals[2])})</div>
                <div class="kpi-sub">Referensi pencahayaan latar belakang citra (maks. 255).</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        mk2.markdown(
            f"""
            <div class="kpi-card" style="border-left-color:#0D9488;">
                <div class="kpi-label">Piksel Jaringan Valid</div>
                <div class="kpi-value">{fmt_id(mac_res['valid_pct'], 1)}%</div>
                <div class="kpi-sub">{f"{mac_res['n_mask']:,}".replace(",", ".")} piksel jaringan terdeteksi (minimal 1.000 px).</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        mk3.markdown(
            f"""
            <div class="kpi-card" style="border-left-color:#7C3AED;">
                <div class="kpi-label">Cosine Similarity (H / E)</div>
                <div class="kpi-value">{cos_h} / {cos_e}</div>
                <div class="kpi-sub">Kemiripan vektor warna terhadap referensi (mendekati 1,0 = selaras).</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        mk4.markdown(
            f"""
            <div class="kpi-card" style="border-left-color:#D97706;">
                <div class="kpi-label">Waktu Eksekusi CPU</div>
                <div class="kpi-value">{fmt_id(mac_ms, 1)} ms</div>
                <div class="kpi-sub">Beban komputasi tambahan setiap kali Macenko dijalankan.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.info(
            "**📌 Temuan Penting Skripsi:** Meski Macenko membuat warna citra tampak seragam di mata manusia, "
            "eksperimen faktorial 240 *run* membuktikan bahwa **normalisasi warna saja tidak cukup mengatasi Domain Shift** "
            "(efek utama SN = **−0,038**, *p* Holm = **0,466**, tidak signifikan), sementara menambah waktu komputasi ±20–23 ms per citra."
        )

# ================= TAB 3 =================
with tab3:
    st.markdown("### Dasbor Ringkasan Hasil Eksperimen Skripsi V3 (240 Run)")
    df_main = get_csv("table_bab4_main.csv")
    df_src = get_csv("perf_source_test_summary.csv")
    df_tgt = get_csv("perf_target_inductive_summary.csv")
    df_f1 = get_csv("bootstrap_family1_vs_E1.csv")
    df_f2 = get_csv("bootstrap_family2_factorial.csv")
    df_cm = get_csv("confusion_target_inductive.csv")
    df_mag = get_csv("magnification_target_inductive_summary.csv")
    df_eff = get_csv("efficiency_merged.csv")

    st.markdown(
        """
        <div class="verdict-box">
            <strong>🔢 Apa maksud "240 Run" di judul dasbor ini?</strong><br/>
            Agar hasil penelitian <strong>bukan sekadar kebetulan dari 1 kali percobaan</strong>, setiap skenario dilatih dan diuji ulang berkali-kali:<br/>
            • <strong>4 skenario tanpa DANN</strong> (<code>E1, E2, E5, E7</code>): 4 skenario × 5 lipatan data (<em>5-fold CV</em>) × 3 <em>seed</em> acak = <strong>60 run</strong>.<br/>
            • <strong>4 skenario dengan DANN</strong> (<code>E3, E4, E6, E8</code>): 4 skenario × 5-fold × 3 <em>seed</em> × 3 rotasi pasien target = <strong>180 run</strong>.<br/>
            Total = <strong>60 + 180 = 240 kali pelatihan &amp; pengujian model</strong>. Semua grafik dan tabel di bawah adalah rangkuman resmi dari 240 run tersebut!
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 4 KPI Utama
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        """
        <div class="kpi-card" style="border-left-color:#64748B;">
            <div class="kpi-label">Macro-F1 Source (LC25000)</div>
            <div class="kpi-value">0,951 – 0,961</div>
            <div class="kpi-sub">Sangat tinggi &amp; stabil di domain asal pelatihan.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    k2.markdown(
        """
        <div class="kpi-card" style="border-left-color:#E11D48;">
            <div class="kpi-label">Target Baseline (E1)</div>
            <div class="kpi-value">0,249</div>
            <div class="kpi-sub">Anjlok drastis — 99,7% prediksi kolaps ke SCC.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    k3.markdown(
        """
        <div class="kpi-card" style="border-left-color:#059669;">
            <div class="kpi-label">Efek Utama DANN</div>
            <div class="kpi-value">+0,255</div>
            <div class="kpi-sub">Satu-satunya faktor signifikan (p Holm = 0,0014*).</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    k4.markdown(
        """
        <div class="kpi-card" style="border-left-color:#0F4C81;">
            <div class="kpi-label">Terbaik Target (E6 / E3)</div>
            <div class="kpi-value">0,543 / 0,538</div>
            <div class="kpi-sub">E6 tertinggi tipis, tidak beda signifikan dari E3.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Ringkasan 3 Poin TL;DR
    st.markdown("#### Intisari Temuan dalam 3 Poin")
    t1, t2, t3 = st.columns(3)
    t1.markdown(
        """
        <div class="gloss-card">
            <div class="gloss-term">1️⃣ Masalah Domain Shift Sangat Nyata</div>
            <div class="gloss-def">Model yang mendapat <strong>0,957</strong> di LC25000 langsung jatuh ke <strong>0,249</strong> saat pindah ke LungHist700 karena hampir semua foto ditebak sebagai SCC.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    t2.markdown(
        """
        <div class="gloss-card">
            <div class="gloss-term">2️⃣ Hanya DANN yang Signifikan</div>
            <div class="gloss-def">Normalisasi warna (SN) dan augmentasi warna (SA) saja gagal menaikkan skor. Hanya <strong>DANN</strong> yang menaikkan Macro-F1 secara signifikan (+0,255) dengan <strong>0 ms</strong> tambahan saat inferensi.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    t3.markdown(
        """
        <div class="gloss-card">
            <div class="gloss-term">3️⃣ Kelas ACA Masih Jadi PR Besar</div>
            <div class="gloss-def">DANN berhasil memulihkan deteksi jaringan <strong>Normal</strong>, namun kelas <strong>Adenocarcinoma (ACA)</strong> masih sulit dipisahkan (AUROC 0,55–0,58).</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sub_a, sub_b, sub_c = st.tabs(
        [
            "📈 Perbandingan 8 Skenario (E1–E8)",
            "🧪 Efek Faktor, Konfusi & Uji Statistik",
            "🔎 Perbesaran 20× vs 40× & Efisiensi GPU",
        ]
    )

    with sub_a:
        st.pyplot(charts.plot_source_vs_target(df_src, df_tgt), width="stretch")
        st.markdown(
            """
            <div class="chart-guide">
                <strong>Cara membaca grafik:</strong> Batang abu-abu (<em>Source</em>) semuanya tinggi (~0,95).
                Saat diuji ke <em>Target</em>, 4 skenario tanpa DANN (batang <strong>merah</strong>: E1, E2, E5, E7) jatuh di kisaran 0,25,
                sedangkan 4 skenario dengan DANN (batang <strong>biru tua</strong>: E3, E4, E6, E8) naik hingga 0,46–0,54.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("##### Tabel Resmi Ringkasan Kinerja Bab IV")
        st.caption(
            "💡 **Catatan istilah kolom:** `target (inductive)` = pengujian pada pasien baru yang belum pernah dilihat saat adaptasi (metrik utama); "
            "`target (transductive)` = pengujian pada pasien yang citranya (tanpa label) ikut dipakai saat adaptasi; tanda `±` = simpangan baku antar 3 seed."
        )
        st.dataframe(df_main, width="stretch", hide_index=True)

    with sub_b:
        c_l, c_r = st.columns(2)
        with c_l:
            st.pyplot(charts.plot_factorial_effects(df_tgt), width="stretch")
            st.markdown(
                """
                <div class="chart-guide">
                    <strong>Efek Faktorial 2×2×2:</strong> Membandingkan rata-rata 4 skenario <em>tanpa</em> faktor vs 4 skenario <em>dengan</em> faktor.
                    Hanya <strong>DANN</strong> yang memberi lonjakan besar (+0,255) dan lolos uji signifikansi statistik (<code>p Holm = 0,0014*</code>).
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c_r:
            st.pyplot(charts.plot_confusion_e1_e3(df_cm), width="stretch")
            st.markdown(
                """
                <div class="chart-guide">
                    <strong>Matriks Konfusi:</strong> Diagonal kiri-atas ke kanan-bawah adalah tebakan <strong>benar</strong>.
                    Pada <strong>E1</strong>, hampir semua baris menumpuk di kolom SCC. Pada <strong>E3 (DANN)</strong>, kolom Normal pulih drastis!
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("📑 Lihat Tabel Uji Bootstrap Klaster Pasien (B = 10.000, Koreksi Holm) + Panduan Baca", expanded=True):
            st.markdown(
                """
                <div class="gloss-card" style="background:#F8FAFC;border-left:4px solid #0F4C81;">
                    <div class="gloss-term">🎓 Panduan Orang Awam: Untuk Apa Uji Bootstrap Klaster Pasien Ini?</div>
                    <div class="gloss-def">
                        <strong>1. Fungsinya:</strong> Memastikan apakah kenaikan skor suatu model <strong>benar-benar nyata</strong> atau hanya <strong>kebetulan</strong> karena jumlah pasien uji terbatas (45 pasien).<br/>
                        <strong>2. Kenapa "Klaster Pasien" &amp; <code>B = 10.000</code>?</strong> Satu pasien bisa memiliki belasan foto yang mirip. Jadi komputer mengundi ulang per <strong>pasien utuh</strong> sebanyak <strong>10.000 kali</strong> agar pengujiannya adil dan ketat.<br/>
                        <strong>3. Apakah <code>p Holm</code> semakin kecil semakin bagus?</strong> <strong>YA!</strong> Semakin kecil <code>p Holm</code> (mendekati <code>0</code>), semakin kuat bukti bahwa perbedaan tersebut <strong>NYATA</strong> (peluang kebetulannya sangat kecil).<br/>
                        &nbsp;&nbsp;&nbsp;• <strong><code>p Holm &lt; 0,05</code> → ✓ Signifikan (Nyata):</strong> Terbukti secara statistik berdampak (contoh: DANN <code>0,0014</code> = peluang kebetulan &lt; 0,14%).<br/>
                        &nbsp;&nbsp;&nbsp;• <strong><code>p Holm ≥ 0,05</code> → ✗ Tidak Signifikan:</strong> Belum ada bukti kuat bahwa metode tersebut benar-benar menaikkan skor (contoh: SN <code>0,466</code>, SA <code>1,000</code>).<br/>
                        <strong>4. Apa itu Koreksi Holm &amp; Rentang CI 95%?</strong> <em>Koreksi Holm</em> memberi penalti karena kita menguji 7 perbandingan sekaligus (mencegah temuan palsu). <em>Rentang CI 95%</em> adalah kisaran selisih yang paling mungkin: jika angka bawah dan atas <strong>sama-sama positif</strong> (tidak melewati 0), kenaikannya konsisten!
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            def _format_bootstrap_table(df_in: pd.DataFrame) -> pd.DataFrame:
                sub = df_in[df_in["metric"] == "macro_f1"].copy()
                rows_b = []
                for _, r in sub.iterrows():
                    d_val = float(r["delta"])
                    sign = "+" if d_val >= 0 else "−"
                    lo_val, hi_val = float(r["ci95_lo"]), float(r["ci95_hi"])
                    lo_s = ("+" if lo_val >= 0 else "−") + fmt_id(abs(lo_val), 3)
                    hi_s = ("+" if hi_val >= 0 else "−") + fmt_id(abs(hi_val), 3)
                    is_sig = bool(r["reject_holm_0.05"])
                    rows_b.append(
                        {
                            "Perbandingan": str(r["contrast"]),
                            "Selisih (Δ Macro-F1)": f"{sign}{fmt_id(abs(d_val), 3)}",
                            "Rentang CI 95%": f"[{lo_s} ; {hi_s}]",
                            "p mentah": fmt_id(float(r["p_raw"]), 4),
                            "p Holm": fmt_id(float(r["p_holm"]), 4),
                            "Kesimpulan (α = 0,05)": "✓ Signifikan (Nyata)" if is_sig else "✗ Tidak Signifikan",
                        }
                    )
                return pd.DataFrame(rows_b)

            st.markdown("**Keluarga 1 — Membandingkan Tiap Skenario (E2–E8) Melawan Baseline E1**")
            st.caption("Semua skenario dengan DANN (E3, E4, E6, E8) lolos uji signifikansi (p Holm < 0,05), sedangkan non-DANN (E2, E5, E7) tidak signifikan.")
            st.dataframe(_format_bootstrap_table(df_f1), width="stretch", hide_index=True)

            st.markdown("**Keluarga 2 — Mengukur Efek Murni Masing-Masing Faktor (SN, SA, DANN) & Interaksinya**")
            st.caption("Tanda 'x' (seperti SNxDANN) berarti efek interaksi/kombinasi. Hanya efek utama DANN (+0,255; p Holm = 0,0014) yang signifikan.")
            st.dataframe(_format_bootstrap_table(df_f2), width="stretch", hide_index=True)

    with sub_c:
        st.pyplot(charts.plot_magnification(df_mag), width="stretch")
        st.markdown(
            """
            <div class="chart-guide">
                <strong>Ketahanan Perbesaran Mikroskop:</strong> LungHist700 memiliki citra perbesaran <strong>20×</strong> dan <strong>40×</strong>.
                Skenario berbasis DANN (terutama E3 dan E6) tetap jauh lebih unggul dibanding non-DANN pada kedua tingkat perbesaran.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("##### Ringkasan Efisiensi Komputasi (GPU NVIDIA L4 — Data Resmi Bab IV)")
        st.caption(
            "💡 **Cara membaca:** `End-to-End (ms)` = total waktu dari citra masuk hingga prediksi keluar. "
            "Perhatikan: skenario **DANN tanpa Macenko (E3, E6)** hanya butuh **~11,5 ms** (identik dengan Baseline E1!), "
            "sedangkan menambahkan **Macenko (E2, E4, E7, E8)** membuat waktu melonjak ~3× lipat menjadi **~34,5–35,5 ms**."
        )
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
        st.dataframe(eff_show, width="stretch", hide_index=True)

# ================= TAB 4: DATASET & ALUR END-TO-END =================
with tab4:
    st.markdown("### 🧬 Detail Dataset, Proses Pelatihan & Asal Usul Pembobotan (End-to-End)")
    st.markdown(
        """
        <div class="verdict-box">
            <strong>🗺️ Peta Lengkap dari Awal hingga Prediksi:</strong> Halaman ini menjelaskan secara runtut
            <strong>dari mana foto jaringan berasal</strong>, bagaimana data disaring agar bebas kebocoran (<em>data leakage</em>),
            bagaimana model dilatih hingga melahirkan <strong>240 berkas bobot checkpoint (<code>best_model.pt</code>)</strong>,
            serta <strong>bagaimana bobot tersebut dipakai saat melakukan prediksi langsung di Tab 1</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### 1. Profil & Perbandingan 2 Dataset Penelitian (Source vs Target)")
    ds1, ds2 = st.columns(2, gap="medium")
    with ds1:
        st.markdown(
            """
            <div class="ui-card" style="border-top:4px solid #64748B;height:100%;">
                <div class="ui-card-title">🟦 Source Domain — LC25000 (Data Latih &amp; Uji Internal)</div>
                <div class="meta-row"><span class="meta-key">Sumber / Institusi</span><span class="meta-val">Borkowski et al. (2019) — James A. Haley Veterans' Hospital, AS</span></div>
                <div class="meta-row"><span class="meta-key">Data Awal (3 Kelas Paru)</span><span class="meta-val">15.000 citra (banyak duplikat hasil augmentasi)</span></div>
                <div class="meta-row"><span class="meta-key">Setelah Filter <code>group_id</code></span><span class="meta-val"><strong>740 citra unik</strong> (anti-<em>data leakage</em>)</span></div>
                <div class="meta-row"><span class="meta-key">Rincian 3 Kelas</span><span class="meta-val">243 ACA • 248 SCC • 249 Normal (<em>Benign</em>)</span></div>
                <div class="meta-row"><span class="meta-key">Resolusi &amp; Rasio Asli</span><span class="meta-val">768 × 768 px (1:1) → 224 × 224 px</span></div>
                <div class="meta-row"><span class="meta-key">Pembagian Data (80:20)</span><span class="meta-val"><strong>592</strong> Train Pool (5-Fold CV) + <strong>148</strong> Held-out Test</span></div>
                <div style="margin-top:0.55rem;padding:0.48rem 0.65rem;background:#F8FAFC;border-left:3px solid #64748B;border-radius:6px;font-size:0.79rem;color:#334155;line-height:1.45;">
                    <strong>Kenapa disaring dari 15.000 menjadi 740?</strong> LC25000 aslinya hasil perbanyakan (augmentasi) dari sedikit foto asli.
                    Jika dibagi acak, versi putar/geser dari foto yang sama bisa masuk ke latih &amp; uji sekaligus (curang/<em>leakage</em>).
                    Pemakaian <code>group_id</code> (<em>LC25000-clean</em>) mengambil 1 wakil unik per kelompok agar evaluasi jujur.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ds2:
        st.markdown(
            """
            <div class="ui-card" style="border-top:4px solid #0D9488;height:100%;">
                <div class="ui-card-title">🟩 Target Domain — LungHist700 (Uji Lintas Rumah Sakit)</div>
                <div class="meta-row"><span class="meta-key">Sumber / Institusi</span><span class="meta-val">Diosdado et al. (2024) — Hosp. Clínico Univ. Valladolid, Spanyol</span></div>
                <div class="meta-row"><span class="meta-key">Total Data Klinis Riil</span><span class="meta-val"><strong>691 citra</strong> dari <strong>45 pasien</strong> (tanpa augmentasi buatan)</span></div>
                <div class="meta-row"><span class="meta-key">Pemetaan Kelas</span><span class="meta-val">7 subkelas diferensiasi → <strong>3 superclass</strong> (ACA, SCC, Normal)</span></div>
                <div class="meta-row"><span class="meta-key">Rincian 3 Kelas</span><span class="meta-val">280 ACA (21 psn) • 260 SCC (21 psn) • 151 Normal (13 psn)</span></div>
                <div class="meta-row"><span class="meta-key">Resolusi &amp; Perbesaran</span><span class="meta-val">1600 × 1200 px (4:3) • 20× (359) &amp; 40× (332)</span></div>
                <div class="meta-row"><span class="meta-key">Split Pasien (3 Rotasi)</span><span class="meta-val">Tiap rotasi: ±30 psn Adaptasi (tanpa label) + ±15 psn Uji <em>Inductive</em></span></div>
                <div style="margin-top:0.55rem;padding:0.48rem 0.65rem;background:#F0FDFA;border-left:3px solid #0D9488;border-radius:6px;font-size:0.79rem;color:#334155;line-height:1.45;">
                    <strong>Kenapa dibagi per pasien (3 rotasi)?</strong> Satu pasien punya banyak foto mirip. Dengan <em>StratifiedGroupKFold</em> 3 rotasi,
                    pasien ujian (<em>inductive</em>) tidak pernah disentuh saat pelatihan DANN, namun seluruh 691 citra tetap selesai diuji secara bergiliran.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.pyplot(charts.plot_dataset_distribution(), width="stretch")
    st.markdown(
        """
        <div class="chart-guide">
            <strong>Cara membaca grafik:</strong> <strong>Kiri:</strong> Dataset <em>Source</em> (LC25000) sangat seimbang (~33% per kelas),
            sedangkan <em>Target</em> (LungHist700) lebih sedikit pada kelas Normal (151 citra / 13 pasien).
            <strong>Kanan:</strong> Alur penyaringan ketat dari 15.000 citra awal menjadi 740 citra unik (592 latih 5-fold + 148 uji),
            kemudian diuji silang ke 691 citra klinis LungHist700.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("#### 2. Alur Proses End-to-End (6 Tahap: Dari Foto Mentah Hingga Prediksi di Web)")
    e2e_steps = [
        (
            "Tahap 1 • Kurasi & Anti-Leakage",
            "#64748B",
            "LC25000 disaring lewat <code>group_id</code> (15.000 → 740 citra unik) lalu dibagi 80:20 (592 Train Pool, 148 Held-out Test). "
            "LungHist700 (691 citra, 45 pasien) dipetakan ke 3 kelas dan dibagi 3 rotasi berbasis pasien.",
        ),
        (
            "Tahap 2 • Praproses & Faktor SN/SA",
            "#0284C7",
            "Semua citra diubah ke <code>224 × 224</code> px RGB. Skenario <strong>SN</strong> (E2, E4, E7, E8) menjalankan normalisasi warna "
            "<strong>Macenko v4.1</strong>. Saat pelatihan, data <em>source</em> diberi augmentasi flip + rotasi ±15° dan (untuk <strong>SA</strong>: E5–E8) "
            "variasi warna <strong>HED-light</strong> [−0,05; 0,05].",
        ),
        (
            "Tahap 3 • Pelatihan di GPU NVIDIA L4",
            "#7C3AED",
            "<code>MobileViT-XS</code> dimulai dari bobot awal <strong>ImageNet-1K</strong>, lalu dilatih <strong>30 epoch</strong> "
            "(optimizer <code>AdamW</code>, <em>Cosine Annealing</em>, batch 16, AMP fp16). Skenario <strong>DANN</strong> (E3, E4, E6, E8) "
            "memakai <em>dual-stream</em>: 16 citra source berlabel + 16 citra target tanpa label + GRL (<code>λp</code> naik 0 → 1).",
        ),
        (
            "Tahap 4 • Lahirnya 240 Checkpoint (.pt)",
            "#D97706",
            "Di akhir setiap epoch (1–30), model dinilai pada <em>validation fold</em> <strong>source</strong> — <strong>label target tidak pernah dilihat</strong>! "
            "Bobot dengan Macro-F1 validasi source tertinggi disimpan sebagai berkas <code>best_model.pt</code>. Total dari 8 skenario, 5 fold, 3 seed, dan 3 rotasi lahir <strong>240 checkpoint</strong>.",
        ),
        (
            "Tahap 5 • Evaluasi Resmi Bab IV (Tab 3)",
            "#0F4C81",
            "Untuk angka resmi skripsi di <strong>Tab 3</strong>, probabilitas prediksi dari kelima model fold digabungkan menjadi "
            "<strong>5-fold probability ensemble</strong> per seed pada 148 uji source &amp; 691 uji target <em>inductive</em>, lalu dirata-ratakan lintas "
            "3 seed (42, 123, 456) dan diuji <em>Bootstrap</em> klaster pasien (B = 10.000).",
        ),
        (
            "Tahap 6 • Prediksi Live di Web Ini (Tab 1)",
            "#059669",
            "Agar aplikasi web ringan dan cepat di CPU, dipilih <strong>1 checkpoint representatif</strong> per skenario (<code>models/E1.pt</code>–<code>E8.pt</code>, ~7,5–7,7 MB) "
            "yang F1 targetnya paling dekat dengan rata-rata Bab IV. Saat Anda memilih/mengunggah foto, bobot <code>.pt</code> itu melakukan <em>forward pass</em> nyata → <code>Softmax</code> → keluar peluang % ACA, SCC, Normal!",
        ),
    ]
    for row_start in range(0, len(e2e_steps), 3):
        cols_e2e = st.columns(3)
        for col, (etitle, ecol, ebody) in zip(cols_e2e, e2e_steps[row_start : row_start + 3]):
            col.markdown(
                f"""
                <div class="ui-card" style="border-top:4px solid {ecol};height:100%;">
                    <div class="ui-card-title" style="color:{ecol};">{etitle}</div>
                    <div style="font-size:0.82rem;color:#334155;line-height:1.52;">{ebody}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()
    st.markdown("#### 3. Asal Usul Pembobotan & Beda Cara Prediksi (Tab 1 vs Tab 3)")
    diff_c1, diff_c2 = st.columns(2, gap="medium")
    with diff_c1:
        st.markdown(
            """
            <div class="ui-card" style="border-left:5px solid #059669;height:100%;">
                <div class="ui-card-title" style="color:#059669;">🔬 Prediksi Langsung di Tab 1 (Inferensi Real-Time)</div>
                <div style="font-size:0.84rem;color:#334155;line-height:1.58;">
                    <strong>Apakah prediksi Tab 1 dirata-ratakan dengan akurasi? TIDAK!</strong><br/>
                    1. Aplikasi memuat bobot asli <code>models/E1.pt</code> s.d. <code>E8.pt</code> hasil pelatihan V3 (mode <code>eval()</code>, tanpa cabang <code>Domain Classifier</code>).<br/>
                    2. Citra 224×224 (asli atau hasil Macenko untuk E2/E4/E7/E8) dinormalisasi ke skala ImageNet lalu masuk ke <code>MobileViT-XS</code>.<br/>
                    3. Keluaran 3 angka mentah (<em>logits</em>) diubah lewat fungsi <strong>Softmax</strong> menjadi persentase keyakinan (total 100%) untuk <code>ACA</code>, <code>SCC</code>, dan <code>Normal</code>.<br/>
                    4. Kelas dengan persentase tertinggi menjadi <strong>Prediksi Akhir</strong>. Status <code>✓ COCOK / ✗ MELESET</code> dicek langsung terhadap <em>Ground Truth</em> sampel.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with diff_c2:
        st.markdown(
            """
            <div class="ui-card" style="border-left:5px solid #0F4C81;height:100%;">
                <div class="ui-card-title" style="color:#0F4C81;">📊 Statistik Resmi di Tab 3 (Agregasi Penuh 240 Run)</div>
                <div style="font-size:0.84rem;color:#334155;line-height:1.58;">
                    <strong>Dari mana angka Macro-F1 &amp; Bootstrap di Tab 3 berasal?</strong><br/>
                    1. Angka di Tab 3 <strong>bukan</strong> dihitung dari 1 gambar di web, melainkan dibaca langsung dari berkas CSV hasil evaluasi resmi <strong>240 run</strong> eksperimen V3 di GPU NVIDIA L4.<br/>
                    2. Setiap seed menggabungkan probabilitas <strong>5 model fold (5-fold ensemble)</strong> pada seluruh 691 citra uji <em>inductive</em>, lalu dirangkum sebagai rata-rata ± SD lintas 3 seed.<br/>
                    3. Karena itu, 1 checkpoint representatif di Tab 1 dipakai untuk <em>demonstrasi langsung</em>, sedangkan kesimpulan ilmiah skripsi tetap mengacu penuh pada <strong>agregasi 240 run di Tab 3</strong>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### 4. Jejak Asal 8 Berkas Bobot Checkpoint Aktif di Aplikasi Web (`models/*.pt`)")
    st.caption(
        "Tabel berikut dibaca langsung dari `models/models_manifest.json` untuk menunjukkan secara transparan "
        "dari seed, fold, rotasi, dan epoch mana masing-masing berkas bobot `.pt` berasal serta kecocokannya dengan rata-rata resmi Bab IV."
    )
    if manifest:
        rows_trace = []
        for sc_k, mv in sorted(manifest.items()):
            rows_trace.append(
                {
                    "Skenario": sc_k,
                    "Berkas Bobot": f"{sc_k}.pt ({fmt_id(mv['size_mb'], 2)} MB)",
                    "Seed": mv["seed"],
                    "Fold": mv["fold"],
                    "Rotasi": "-" if mv["rotation"] is None else f"Rotasi {mv['rotation']}",
                    "Epoch Terbaik": f"Epoch {mv['best_epoch']}/30",
                    "Val F1 Source": fmt_id(mv["val_f1_source"], 3),
                    "Target F1 Run Ini": fmt_id(mv["run_target_f1"], 3),
                    "Rata-rata Bab IV": fmt_id(mv["official_mean_target_f1"], 3),
                    "SHA-256 (8-hex)": str(mv.get("sha256", ""))[:8],
                }
            )
        st.dataframe(pd.DataFrame(rows_trace), width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### 5. Diagram Alur Sistem & Peta Antarmuka Aplikasi")
    alur_png = DOCS_DIR / "alur_sistem_streamlit.png"
    wf_png = DOCS_DIR / "wireframe_tampilan_aplikasi.png"
    if alur_png.is_file() or wf_png.is_file():
        img_c1, img_c2 = st.columns(2)
        if alur_png.is_file():
            with img_c1:
                st.image(str(alur_png), caption="Gambar 1. Diagram Alur Proses End-to-End Aplikasi Streamlit", width="stretch")
        if wf_png.is_file():
            with img_c2:
                st.image(str(wf_png), caption="Gambar 2. Peta Antarmuka Awal (UI Blueprint) Aplikasi Web", width="stretch")

# ================= TAB 5: PANDUAN, BATCHNORM & BATASAN =================
with tab5:
    st.markdown("### 🧭 Panduan Orang Awam, Kamus Istilah, BatchNorm & Batasan")

    st.markdown(
        """
        <div class="verdict-box">
            <strong>👋 Selamat datang di halaman Panduan!</strong> Jika Anda bukan dari bidang AI atau kedokteran dan
            masih bingung dengan istilah seperti <em>Domain Shift</em>, <em>Macenko</em>, <em>DANN</em>, <em>AdaBN</em>, atau <em>Macro-F1</em>,
            bagian ini menjelaskan <strong>dari mana semua data, metode, dan angka di aplikasi ini berasal</strong> dengan bahasa sehari-hari.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### 🌱 Cerita Singkat: Bagaimana & Dari Mana Semua Ini Berasal?")
    story_cols = st.columns(4)
    story_items = [
        (
            "1️⃣ Asal Foto Jaringan",
            "Model AI dilatih memakai foto mikroskop paru dari dataset <strong>LC25000</strong> (740 citra unik — disebut <em>Source</em>), lalu diuji pada foto dari rumah sakit/pemindai berbeda yaitu <strong>LungHist700</strong> (691 citra dari 45 pasien — disebut <em>Target</em>).",
        ),
        (
            "2️⃣ Masalah Utamanya",
            "Karena kamera mikroskop, perbesaran (20×/40×), dan cairan pewarna tiap lab berbeda, AI yang awalnya pintar sekali (skor <strong>0,96</strong>) langsung kebingungan di lab baru (jatuh ke <strong>0,25</strong>). Ini disebut <strong>Domain Shift</strong>.",
        ),
        (
            "3️⃣ 8 Skenario (E1–E8)",
            "Kami menguji 3 obat untuk masalah tersebut: <strong>SN</strong> (samakan warna), <strong>SA</strong> (acak warna saat latihan), dan <strong>DANN</strong> (latih AI agar tidak peduli asal lab). Semua kombinasi on/off menghasilkan 2×2×2 = <strong>8 skenario (E1–E8)</strong>.",
        ),
        (
            "4️⃣ Dari Mana Angka 240 Run?",
            "Agar hasil bukan sekadar hoki, setiap skenario dilatih dan diuji ulang memakai beberapa <em>seed</em> acak, lipatan data (<em>5-fold</em>), dan rotasi pasien sehingga totalnya <strong>240 kali eksperimen (run)</strong>.",
        ),
    ]
    for col, (st_title, st_body) in zip(story_cols, story_items):
        col.markdown(
            f"""
            <div class="gloss-card" style="height:100%;border-top:3px solid #0F4C81;">
                <div class="gloss-term">{st_title}</div>
                <div class="gloss-def">{st_body}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### 📖 Kamus Istilah Lengkap (Bahasa Awam + Analogi & Asalnya)")
    g_tab1, g_tab2, g_tab3 = st.tabs(
        [
            "🏥 Data & Istilah Medis",
            "🤖 Cara Kerja AI, DANN & AdaBN",
            "📏 Cara Membaca Skor & Statistik",
        ]
    )

    def _render_glossary_grid(items: list[tuple[str, str, str]]) -> None:
        for i in range(0, len(items), 2):
            gc1, gc2 = st.columns(2)
            for col, (term, desc, analogy) in zip((gc1, gc2), items[i : i + 2]):
                col.markdown(
                    f"""
                    <div class="gloss-card">
                        <div class="gloss-term">{term}</div>
                        <div class="gloss-def">{desc}</div>
                        <div style="margin-top:0.45rem;padding:0.42rem 0.6rem;background:#F8FAFC;border-left:3px solid #0D9488;border-radius:6px;font-size:0.79rem;color:#334155;">
                            <strong>💡 Mudahnya / Asalnya:</strong> {analogy}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with g_tab1:
        _render_glossary_grid(
            [
                (
                    "Histopatologi H&E",
                    "Foto jaringan tubuh yang dilihat lewat mikroskop setelah diberi pewarna <strong>Hematoxylin</strong> (ungu-biru untuk inti sel) dan <strong>Eosin</strong> (merah muda untuk jaringan sekitarnya).",
                    "Tanpa pewarna H&E, sel tubuh terlihat bening/transparan di mikroskop. Pewarnaan ini berasal dari standar laboratorium patologi anatomi di rumah sakit.",
                ),
                (
                    "ACA, SCC, dan Normal",
                    "Tiga kategori jaringan paru yang ditebak AI: <strong>ACA</strong> (<em>Adenocarcinoma</em>, kanker sel kelenjar), <strong>SCC</strong> (<em>Squamous Cell Carcinoma</em>, kanker sel skuamosa), dan <strong>Normal</strong> (jaringan paru sehat/jinak).",
                    "Setiap citra uji di aplikasi ini hanya masuk ke salah satu dari 3 kelas ini.",
                ),
                (
                    "Source (LC25000) vs Target (LungHist700)",
                    "<strong>Source</strong> adalah dataset tempat AI belajar (740 citra unik). <strong>Target</strong> adalah dataset ujian dari rumah sakit/pemindai berbeda (691 citra, 45 pasien).",
                    "Berasal dari dua dataset publik berbeda: LC25000 (seragam 768×768 px) dan LungHist700 (beragam perbesaran 20× & 40×, rasio 4:3).",
                ),
                (
                    "Ground Truth (Label Sebenarnya)",
                    "Kunci jawaban resmi dari dokter patologi yang menyatakan jenis jaringan sebenarnya pada sebuah foto uji.",
                    "Dipakai untuk mengecek apakah tebakan AI berstatus <strong>✓ COCOK</strong> atau <strong>✗ MELESET</strong>. Pada foto unggahan mandiri, kunci jawaban tidak diketahui.",
                ),
            ]
        )

    with g_tab2:
        _render_glossary_grid(
            [
                (
                    "Domain Shift (Pergeseran Domain)",
                    "Penurunan akurasi AI secara drastis ketika diuji pada foto dari rumah sakit/kamera baru yang berbeda warna, ukuran, atau ketajamannya dibanding data latihan.",
                    "Ibarat siswa yang selalu belajar dari buku cetak berwarna cerah, lalu saat ujian diberi soal fotokopi buram — nilainya langsung anjlok.",
                ),
                (
                    "MobileViT-XS",
                    "Arsitektur jaringan saraf tiruan ringan (~1,93 juta parameter) yang menggabungkan kejelian CNN (detail lokal) dan Vision Transformer (pola menyeluruh).",
                    "Dipilih karena ukurannya kecil (~7,5 MB) dan cepat (~11 ms/foto di GPU), cocok sebagai prototipe efisien.",
                ),
                (
                    "Macenko SN (Stain Normalization)",
                    "Langkah praproses yang memisahkan warna ungu (H) dan merah muda (E) pada foto baru, lalu menyelaraskannya agar semirip mungkin dengan warna standar LC25000.",
                    "Berasal dari metode matematika Macenko (2009) yang diadaptasi ke v4.1. Ibarat filter otomatis agar warna foto dari semua kamera terlihat seragam.",
                ),
                (
                    "HED-light SA (Stain Augmentation)",
                    "Teknik mengacak tipis-tipis warna H&E (±0,05) pada foto latihan agar AI terbiasa melihat sedikit variasi pewarnaan.",
                    "Ibarat berlatih membaca di ruangan yang lampunya kadang agak terang, kadang agak redup. (Di uji pasca-hoc juga diuji versi lebih kuat: <em>HED-strong</em>).",
                ),
                (
                    "DANN (Domain-Adversarial Neural Network)",
                    "Metode latihan AI dengan dua tugas sekaligus: (1) menebak kelas kanker dengan benar, dan (2) membuat 'detektif domain' gagal menebak foto berasal dari lab mana.",
                    "Dengan begitu, AI dipaksa fokus pada bentuk sel kanker, bukan menghafal warna khas lab tertentu. DANN butuh foto target <em>tanpa label</em> saat latihan.",
                ),
                (
                    "GRL (Gradient Reversal Layer, λ)",
                    "Saklar pembalik sinyal di dalam DANN dengan kekuatan <strong>λ</strong>. Jika <strong>λ = 0</strong>, GRL dimatikan sehingga tidak ada dorongan adversarial.",
                    "Mematikan GRL (<code>λ = 0</code>) dipakai di Subbab 4.7.5 untuk menguji: kenaikan DANN itu murni karena GRL atau karena penyesuaian statistik <em>BatchNorm</em>?",
                ),
                (
                    "BatchNorm & AdaBN (Adaptive Batch Normalization)",
                    "<strong>BatchNorm</strong> adalah lapisan penyeimbang statistik (rata-rata μ &amp; varians σ²) pada <em>peta fitur hasil ekstraksi</em> di dalam MobileViT-XS. <strong>AdaBN</strong> memperbarui μ dan σ² memakai citra target tanpa melatih ulang bobot model.",
                    "Lihat bagian khusus <strong>'Memahami BatchNorm &amp; AdaBN Secara Mendalam'</strong> tepat di bawah untuk alur detail dari mana angka-angka ini berasal!",
                ),
                (
                    "Pelatihan (Training) vs Inferensi",
                    "<strong>Pelatihan</strong> adalah fase AI belajar dari ribuan foto di GPU (butuh waktu & cabang DANN aktif). <strong>Inferensi</strong> adalah fase AI langsung menebak 1 foto baru di aplikasi web ini.",
                    "Saat inferensi, cabang detektif domain DANN dilepas, sehingga kecepatan tebak DANN sama persis dengan Baseline (0 ms tambahan).",
                ),
                (
                    "Gerbang Validasi Unggahan H&E",
                    "Filter pra-inferensi 6 tahap (dimensi, cakupan jaringan, fisika optik Beer-Lambert Macenko, palet warna ungu–merah muda H&amp;E, pencahayaan <em>brightfield</em>, dan tekstur seluler) untuk memblokir citra non-histopatologi.",
                    "Karena model <em>Softmax</em> 3 kelas selalu memaksa memilih ACA/SCC/Normal untuk foto apa pun, gerbang ini mencegah foto biasa (selfie, X-ray, tangkapan layar, dsb.) mendapat prediksi kanker palsu.",
                ),
            ]
        )

    with g_tab3:
        _render_glossary_grid(
            [
                (
                    "Keyakinan / Probabilitas (Softmax %)",
                    "Angka persentase (total 100%) yang menunjukkan seberapa yakin model terhadap masing-masing kelas: ACA, SCC, dan Normal.",
                    "Kelas dengan persentase tertinggi menjadi prediksi akhir. Namun hati-hati: model yang salah (seperti E1) bisa saja 99% yakin padahal keliru!",
                ),
                (
                    "Macro-F1 (Skor 0 sampai 1)",
                    "Nilai rapor utama AI yang merata-ratakan skor ketepatan ketiga kelas (ACA, SCC, Normal) secara adil tanpa memihak kelas yang jumlah fotonya lebih banyak.",
                    "Nilai <strong>1,000</strong> = sempurna; <strong>0,249</strong> (E1) = sangat buruk (hampir semua ditebak SCC); <strong>0,538–0,543</strong> (E3/E6) = membaik jauh tapi belum cukup untuk klinis.",
                ),
                (
                    "AUROC (Area Under ROC Curve)",
                    "Mengukur kemampuan AI membedakan satu kelas dari kelas lainnya (0,50 = seperti lempar koin/tebak acak; 1,00 = pemisahan sempurna).",
                    "Dipakai untuk melihat kelas mana yang paling sulit: pada E3, AUROC Normal tinggi (<strong>0,878</strong>), tetapi AUROC ACA masih rendah (<strong>0,545</strong>).",
                ),
                (
                    "Bootstrap Klaster Pasien & p-value (Holm)",
                    "Uji statistik (diulang 10.000 kali per klaster pasien dengan koreksi Holm) untuk memastikan selisih skor antar model benar-benar nyata, bukan kebetulan.",
                    "Jika <strong>p Holm &lt; 0,05</strong> (seperti DANN: <code>0,0014*</code>), artinya efeknya terbukti signifikan secara statistik. Jika &gt; 0,05 (seperti SN/SA), artinya tidak terbukti berdampak.",
                ),
            ]
        )

    st.divider()
    st.markdown("#### ⚡ Mengapa DANN Menambah 0 ms saat Inferensi?")
    d_col1, d_col2 = st.columns(2)
    with d_col1:
        st.markdown(
            """
            <div class="ui-card" style="border-top:4px solid #D97706;">
                <div class="ui-card-title">🏋️ Saat Pelatihan (Training — 03_train_experiment.py)</div>
                <div style="font-size:0.85rem;color:#334155;line-height:1.55;">
                    Skenario DANN (<code>E3, E4, E6, E8</code>) memasang cabang tambahan berupa
                    <strong>Gradient Reversal Layer (GRL)</strong> + <code>Domain Classifier</code>
                    (<strong>49.665 parameter</strong>) agar fitur <code>384-D</code> dari <em>backbone</em>
                    <code>MobileViT-XS</code> menjadi tidak sensitif terhadap perbedaan domain <em>source</em> vs <em>target</em>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with d_col2:
        st.markdown(
            """
            <div class="ui-card" style="border-top:4px solid #059669;">
                <div class="ui-card-title">🚀 Saat Inferensi (Aplikasi Web Ini)</div>
                <div style="font-size:0.85rem;color:#334155;line-height:1.55;">
                    Cabang <code>Domain Classifier</code> <strong>dilepas / tidak dijalankan</strong>.
                    Hanya <code>MobileViT-XS</code> + <code>Label Classifier (384 → 3)</code>
                    (<strong>1.934.003 parameter</strong>) yang bekerja, sehingga kecepatan inferensi
                    <em>model-only</em> tetap <strong>~11 ms</strong> di GPU NVIDIA L4 (identik dengan E1).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("#### 🧠 Memahami BatchNorm & AdaBN Secara Mendalam (Dari Mana Angka-Angkanya Berasal?)")
    st.markdown(
        """
        <div class="verdict-box">
            <strong>❓ Pertanyaan yang sering muncul:</strong> <em>"BatchNorm itu sebenarnya apa? Angka yang disimpan itu berisi ciri gambar atau statistik? Dan didapat dari mana?"</em><br/>
            Singkatnya: <strong>BatchNorm</strong> (<em>Batch Normalization</em>, Ioffe &amp; Szegedy, 2015) adalah lapisan yang menempel tepat setelah setiap lapisan konvolusi
            di dalam <code>MobileViT-XS</code> (<code>Conv2d → BatchNorm2d → Aktivasi</code>). Angka utamanya adalah <strong>statistik (rata-rata &amp; sebaran) dari peta fitur hasil ekstraksi ciri</strong>, bukan piksel mentah dan bukan bobot bentuk sel.
        </div>
        """,
        unsafe_allow_html=True,
    )

    bn_c1, bn_c2 = st.columns(2)
    with bn_c1:
        st.markdown(
            """
            <div class="ui-card" style="border-top:4px solid #0284C7;height:100%;">
                <div class="ui-card-title">1️⃣ Dari Mana "Angka" BatchNorm Didapat?</div>
                <div style="font-size:0.84rem;color:#334155;line-height:1.58;">
                    Ketika sebuah foto jaringan paru masuk ke <code>MobileViT-XS</code>, lapisan konvolusi mengekstrak puluhan hingga ratusan
                    <strong>peta fitur (<em>feature maps</em>)</strong> — misalnya kanal #1 mendeteksi tepi inti sel ungu, kanal #2 mendeteksi rongga kelenjar, kanal #3 mendeteksi tekstur stroma, dst.<br/><br/>
                    Setiap lapisan <code>BatchNorm2d</code> menyimpan <strong>2 jenis angka berbeda</strong> untuk setiap kanal fitur:<br/>
                    • <strong>Statistik Aktivasi Fitur (<code>running_mean</code> μ &amp; <code>running_var</code> σ²):</strong>
                      Dihitung otomatis sebagai <em>rata-rata</em> dan <em>keragaman/sebaran</em> nilai hasil ekstraksi fitur saat kumpulan foto (<em>mini-batch</em>) lewat di masa pelatihan.
                      Ini berfungsi sebagai <strong>"penggaris kalibrasi"</strong> agar angka tiap kanal berpusat di <code>0</code> dan seragam rentangnya.<br/>
                    • <strong>Bobot Skala &amp; Geser (γ &amp; β):</strong>
                      Dipelajari lewat <em>backpropagation</em> (sama seperti bobot konvolusi) untuk mengatur seberapa kuat tiap fitur dipakai menebak ACA/SCC/Normal.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with bn_c2:
        st.markdown(
            """
            <div class="ui-card" style="border-top:4px solid #059669;height:100%;">
                <div class="ui-card-title">2️⃣ Mengapa Bikin E1 Runtuh &amp; Bagaimana AdaBN Memperbaikinya?</div>
                <div style="font-size:0.84rem;color:#334155;line-height:1.58;">
                    <strong>Masalah pada E1 (Baseline):</strong><br/>
                    Saat dilatih di <strong>LC25000</strong> (<em>Source</em>), penggaris <code>μ_source</code> dan <code>σ²_source</code> yang tersimpan di dalam berkas model hanya cocok untuk kecerahan/warna/skala LC25000.
                    Begitu foto <strong>LungHist700</strong> (<em>Target</em>) masuk, nilai fitur hasil ekstraksinya bergeser — tetapi E1 tetap mengukurnya pakai penggaris lama LC25000, sehingga hasil normalisasi melenceng dan <strong>99,7% foto salah ditebak sebagai SCC</strong>.<br/><br/>
                    <strong>Cara Kerja AdaBN (<em>Adaptive Batch Normalization</em>, Li et al., 2017):</strong><br/>
                    1. Ambil model E1 yang sudah selesai dilatih (<strong>bobot konvolusi, γ, β, dan kepala klasifikasi dibekukan / tidak dilatih ulang</strong>).<br/>
                    2. Alirkan citra <strong>Target tanpa label</strong> melewati model (hanya <em>forward pass</em>).<br/>
                    3. Perbarui <strong>hanya <code>running_mean</code> (μ) dan <code>running_var</code> (σ²)</strong> mengikuti statistik fitur citra Target!<br/>
                    <em>Analogi:</em> Otak pembaca pola kanker tetap sama, kita hanya mengganti "penggaris kalibrasi" agar sesuai dengan kondisi laboratorium baru.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="gloss-card" style="background:#F8FAFC;border-left:4px solid #0F4C81;">
            <div class="gloss-term">📐 Rumus Singkat di Dalam Setiap Lapisan BatchNorm</div>
            <div class="gloss-def">
                Untuk setiap nilai fitur hasil ekstraksi <code>x</code> pada suatu kanal:
                <strong>(1) Normalisasi pakai statistik:</strong> <code>x_norm = (x − μ) / √(σ² + ε)</code> &nbsp;→&nbsp;
                <strong>(2) Skala ulang pakai bobot terlatih:</strong> <code>y = γ · x_norm + β</code>.<br/>
                Pada <strong>AdaBN</strong>, yang diganti hanyalah <strong>μ</strong> dan <strong>σ²</strong> (statistik distribusi fitur dari citra target),
                sedangkan <strong>γ</strong>, <strong>β</strong>, dan seluruh bobot konvolusi <code>MobileViT-XS</code> tetap utuh dari E1.
                Inilah pula alasan mengapa saat <strong>GRL dimatikan (<code>E3, λ = 0</code>)</strong>, Macro-F1 tetap melonjak dari <strong>0,249 → 0,444</strong>:
                citra target yang ikut mengalir di <em>batch</em> pelatihan otomatis memperbarui <strong>μ</strong> dan <strong>σ²</strong> di semua lapisan <code>BatchNorm</code>!
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("#### 🔬 Bedah Sumber Kenaikan DANN: Efek AdaBN vs GRL (`λ = 0`) — Kontrol Pasca-Hoc Subbab 4.7.5")
    st.markdown(
        """
        <div class="verdict-box">
            <strong>💡 Mengapa Macro-F1 E3 (DANN) melonjak dari 0,249 ke 0,538?</strong><br/>
            Uji kontrol pasca-hoc pada <strong>Subbab 4.7.5 (Tabel L3.6)</strong> membuktikan bahwa kenaikan DANN berasal dari
            <strong>dua mekanisme berbeda</strong>: mayoritas berasal dari <strong>penyesuaian statistik BatchNorm terhadap citra target</strong>
            (bahkan ketika GRL dimatikan pada <code>λ = 0</code> atau lewat <strong>AdaBN</strong> tanpa latih ulang),
            sementara <strong>GRL aktif</strong> tetap memberi tambahan kenaikan sekunder yang signifikan.
        </div>
        """,
        unsafe_allow_html=True,
    )

    ab1, ab2, ab3 = st.columns(3)
    ab1.markdown(
        """
        <div class="kpi-card" style="border-left-color:#0284C7;">
            <div class="kpi-label">E3 (λ = 0) • GRL Dimatikan</div>
            <div class="kpi-value">0,444 ± 0,030</div>
            <div class="kpi-sub">Naik <strong>+0,196</strong> vs E1 (<em>p</em> = 0,0008). Menyumbang <strong>~67,7%</strong> kenaikan E3 hanya dari statistik <em>BatchNorm</em> bersama!</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    ab2.markdown(
        """
        <div class="kpi-card" style="border-left-color:#0F4C81;">
            <div class="kpi-label">E3 Penuh • GRL Diaktifkan</div>
            <div class="kpi-value">0,538 ± 0,013</div>
            <div class="kpi-sub">Tambahan signifikan <strong>+0,094</strong> vs λ = 0 (<em>p</em> = 0,0136; <strong>~32,3%</strong>). AUROC Normal naik <code>0,789 → 0,878</code> &amp; F1 ACA <code>0,287 → 0,408</code>.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    ab3.markdown(
        """
        <div class="kpi-card" style="border-left-color:#059669;">
            <div class="kpi-label">E1 + AdaBN Target Murni</div>
            <div class="kpi-value">0,561 ± 0,009</div>
            <div class="kpi-sub">Naik <strong>+0,312</strong> vs E1 <strong>tanpa melatih ulang bobot</strong>! Bahkan meraih <strong>AUROC ACA tertinggi (0,672</strong> vs 0,545 pada E3).</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.pyplot(charts.plot_dann_decomposition(), width="stretch")
    st.markdown(
        """
        <div class="chart-guide">
            <strong>Cara membaca grafik:</strong><br/>
            • <strong>E1 → E3 (λ = 0):</strong> Mematikan GRL tetap menaikkan Macro-F1 dari <strong>0,249 → 0,444</strong> (+0,196), membuktikan besarnya efek adaptasi statistik <em>BatchNorm</em> saat citra target ikut mengalir di pelatihan.<br/>
            • <strong>E3 (λ = 0) → E3 Penuh:</strong> Mengaktifkan GRL memberi dorongan lanjutan yang signifikan sebesar <strong>+0,094</strong> (<em>p</em> = 0,0136) hingga <strong>0,538</strong>.<br/>
            • <strong>AdaBN Mixed (0,508) &amp; AdaBN Target (0,561):</strong> Hanya memperbarui rata-rata &amp; varians <em>BatchNorm</em> pada bobot E1 tanpa melatih ulang — tidak berbeda signifikan dari E3 (masing-masing <em>p</em> = 0,545 dan <em>p</em> = 0,640), namun perlu dicatat bukan bukti kesetaraan formal (tanpa uji TOST).<br/>
            <em>Catatan Metodologis:</em> Seluruh uji kontrol ini bersifat <strong>pasca-hoc eksploratori</strong> (di luar dua keluarga koreksi Holm faktorial utama), dan proporsi 67,7% vs 32,3% bersifat <strong>sekuensial</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("#### ⚠️ 7 Batasan Penelitian Utama (Transparansi Akademik)")
    limitations = [
        ("1. Pergeseran Domain Multifaktor", "LC25000 dan LungHist700 berbeda institusi, pemindai, resolusi, rasio aspek, perbesaran, dan prior kelas."),
        ("2. Ukuran Sampel Target Kecil", "Hanya 45 pasien (13 pasien Normal); CI 95% lebar (±0,07–0,09) dan heterogen antar-rotasi pasien."),
        ("3. Asimetri Metode (UDA vs DG)", "DANN memanfaatkan citra target tanpa label dari 30 pasien adaptasi, sedangkan SN dan SA tidak memakai data target."),
        ("4. Mekanisme BatchNorm & Variasi Jadwal λ", "Efek BatchNorm sudah diurai secara eksploratori lewat kontrol AdaBN dan E3 (λ = 0) pada Subbab 4.7.5, namun belum diuji variasi jadwal λ maupun penggantian BatchNorm dengan GroupNorm/LayerNorm."),
        ("5. Satu Metode per Faktor", "Penelitian hanya menguji Macenko v4.1 (satu referensi), HED-light (satu rentang), dan satu arsitektur (MobileViT-XS)."),
        ("6. Kelas Adenocarcinoma (ACA) Belum Teratasi", "AUROC ACA hanya 0,55–0,58; kinerja terbaik (0,543) belum layak untuk penggunaan klinis."),
        ("7. Pengukuran Efisiensi GPU Tunggal", "Latensi resmi diukur pada GPU NVIDIA L4, belum pada perangkat edge atau seluler sungguhan."),
    ]
    for i in range(0, len(limitations), 2):
        lc1, lc2 = st.columns(2)
        for col, (title, body) in zip((lc1, lc2), limitations[i : i + 2]):
            col.markdown(
                f"""
                <div class="gloss-card">
                    <div class="gloss-term">{title}</div>
                    <div class="gloss-def">{body}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
