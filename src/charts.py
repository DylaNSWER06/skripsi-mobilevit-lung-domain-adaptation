"""charts.py - Grafik Matplotlib berbahasa Indonesia (format desimal koma)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CLASS_SHORT = ["ACA", "SCC", "Normal"]
CLASS_COLORS = ["#C0392B", "#D68910", "#1E8449"]
NON_DANN_COLOR = "#7F8C8D"
DANN_COLOR = "#1B4F72"
SOURCE_COLOR = "#2E86AB"


def fmt_id(val: float, digits: int = 3) -> str:
    """Format angka dengan koma desimal ala Bahasa Indonesia."""
    return f"{val:.{digits}f}".replace(".", ",")


def plot_scenario_probs(results: list[dict], true_short: str | None = None) -> plt.Figure:
    """Grafik batang terkelompok probabilitas ACA, SCC, dan Normal untuk skenario terpilih."""
    scenarios = [r["scenario"] + ("*" if r["dann"] else "") for r in results]
    x = np.arange(len(scenarios))
    w = 0.25

    fig, ax = plt.subplots(figsize=(max(7.2, 1.35 * len(results) + 1.8), 4.0))
    for k, (cls_name, col) in enumerate(zip(CLASS_SHORT, CLASS_COLORS)):
        vals = [r[f"prob_{cls_name}"] for r in results]
        bars = ax.bar(x + (k - 1) * w, vals, width=w, color=col, alpha=0.9, label=cls_name)
        for b, v in zip(bars, vals):
            if v >= 0.08:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + 0.018,
                    fmt_id(v, 2),
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    color="#1C2833",
                )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['scenario']}\n({r['label']})" for r in results], fontsize=8.5)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Probabilitas Prediksi (Softmax)", fontsize=9.5)
    title = "Perbandingan Probabilitas Kelas Lintas Skenario Model"
    if true_short:
        title += f"  |  Label Sebenarnya: {true_short}"
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10, color="#1B4F72")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(title="Kelas", ncol=3, loc="upper right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_source_vs_target(df_src: pd.DataFrame, df_tgt: pd.DataFrame) -> plt.Figure:
    """Pasangan batang Macro-F1 Source (LC25000) vs Target Inductive (LungHist700)."""
    sc_order = [f"E{i}" for i in range(1, 9)]
    s_map = df_src.set_index("scenario")["macro_f1_mean"].to_dict()
    t_map = df_tgt.set_index("scenario")["macro_f1_mean"].to_dict()

    s_vals = [s_map[s] for s in sc_order]
    t_vals = [t_map[s] for s in sc_order]

    x = np.arange(len(sc_order))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.2, 4.3))
    b1 = ax.bar(x - w / 2, s_vals, w, color="#95A5A6", label="Source (LC25000, n = 148)")
    t_colors = [DANN_COLOR if s in ("E3", "E4", "E6", "E8") else "#C0392B" for s in sc_order]
    b2 = ax.bar(x + w / 2, t_vals, w, color=t_colors, label="Target Inductive (LungHist700, 45 pasien)")

    for b, v in zip(b1, s_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, fmt_id(v, 3), ha="center", va="bottom", fontsize=7.5)
    for b, v in zip(b2, t_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, fmt_id(v, 3), ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(sc_order, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Macro-F1", fontsize=9.5)
    ax.set_title(
        "Perbandingan Kinerja Source vs Target Inductive (E1–E8)\nBiru tua = dengan DANN  |  Merah = tanpa DANN",
        fontsize=10.5,
        fontweight="bold",
        color="#1B4F72",
        pad=10,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, frameon=True, fontsize=8.3)
    fig.tight_layout()
    return fig


def plot_factorial_effects(df_tgt: pd.DataFrame) -> plt.Figure:
    """Grafik rata-rata Macro-F1 Target tanpa vs dengan masing-masing faktor (SN, SA, DANN)."""
    t = df_tgt.set_index("scenario")["macro_f1_mean"].to_dict()
    factors = [
        ("Normalisasi Stain\n(Macenko SN)", ["E1", "E3", "E5", "E6"], ["E2", "E4", "E7", "E8"], "p Holm = 0,466 (TS)"),
        ("Augmentasi Stain\n(HED-light SA)", ["E1", "E2", "E3", "E4"], ["E5", "E6", "E7", "E8"], "p Holm = 1,000 (TS)"),
        ("Adaptasi Domain\n(DANN)", ["E1", "E2", "E5", "E7"], ["E3", "E4", "E6", "E8"], "p Holm = 0,0014*"),
    ]
    without_vals = [float(np.mean([t[s] for s in off])) for _, off, _, _ in factors]
    with_vals = [float(np.mean([t[s] for s in on])) for _, _, on, _ in factors]
    diffs = [w - wo for w, wo in zip(with_vals, without_vals)]

    x = np.arange(len(factors))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    b1 = ax.bar(x - w / 2, without_vals, w, color="#BDC3C7", edgecolor="#5D6D7E", label="Tanpa Faktor")
    b2 = ax.bar(x + w / 2, with_vals, w, color=[NON_DANN_COLOR, NON_DANN_COLOR, DANN_COLOR], label="Dengan Faktor")

    for i, (bb1, bb2, wo, wi, d) in enumerate(zip(b1, b2, without_vals, with_vals, diffs)):
        ax.text(bb1.get_x() + bb1.get_width() / 2, wo + 0.012, fmt_id(wo, 3), ha="center", fontsize=8.5)
        ax.text(bb2.get_x() + bb2.get_width() / 2, wi + 0.012, fmt_id(wi, 3), ha="center", fontsize=8.5, fontweight="bold")
        sign = "+" if d >= 0 else "−"
        ax.text(
            x[i],
            max(wo, wi) + 0.068,
            f"Δ = {sign}{fmt_id(abs(d), 3)}\n{factors[i][3]}",
            ha="center",
            fontsize=8.0,
            color="#1B4F72" if i == 2 else "#566573",
            fontweight="bold" if i == 2 else "normal",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f[0] for f in factors], fontsize=9.2)
    ax.set_ylim(0, 0.68)
    ax.set_ylabel("Rata-rata Macro-F1 Target", fontsize=9.5)
    ax.set_title(
        "Efek Utama Faktorial 2×2×2 terhadap Macro-F1 Target (*signifikan Holm α = 0,05)",
        fontsize=10.3,
        fontweight="bold",
        color="#1B4F72",
        pad=10,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_confusion_e1_e3(df_cm: pd.DataFrame) -> plt.Figure:
    """Matriks konfusi E1 (Baseline) vs E3 (DANN) — membuang baris seed='sum' agar total = 691."""
    df = df_cm[df_cm["seed"].astype(str) != "sum"].copy()
    cls_order = ["adenocarcinoma", "squamous_cell_carcinoma", "normal"]
    labels = ["ACA", "SCC", "Normal"]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    for ax, sc, title in [
        (axes[0], "E1", "E1 — Baseline (Runtuh ke SCC)"),
        (axes[1], "E3", "E3 — DANN (Normal Pulih, ACA Lemah)"),
    ]:
        sub = df[df["scenario"] == sc]
        mat_pct = np.zeros((3, 3), dtype=np.float64)
        mat_cnt = np.zeros((3, 3), dtype=np.float64)
        for i, tc in enumerate(cls_order):
            for j, pc in enumerate(cls_order):
                cell = sub[(sub["true_class"] == tc) & (sub["pred_class"] == pc)]
                mat_pct[i, j] = float(cell["row_pct"].mean())
                mat_cnt[i, j] = float(cell["count"].mean())
        im = ax.imshow(mat_pct, vmin=0, vmax=100, cmap="Blues")
        for i in range(3):
            for j in range(3):
                pct = mat_pct[i, j]
                cnt = int(round(mat_cnt[i, j]))
                color = "white" if pct >= 55 else "#1C2833"
                ax.text(j, i, f"{fmt_id(pct, 1)}%\n({cnt})", ha="center", va="center", color=color, fontsize=9, fontweight="bold")
        ax.set_xticks(range(3))
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_yticks(range(3))
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Prediksi Model", fontsize=9)
        ax.set_ylabel("Label Sebenarnya", fontsize=9)
        ax.set_title(title, fontsize=10, fontweight="bold", color="#1B4F72", pad=8)
    fig.suptitle(
        "Matriks Konfusi Target Inductive (Rata-rata 3 Seed; Total n = 691 Citra)",
        fontsize=10.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return fig


def plot_magnification(df_mag: pd.DataFrame) -> plt.Figure:
    """Grafik perbandingan Macro-F1 target pada perbesaran 20x vs 40x."""
    sc_order = [f"E{i}" for i in range(1, 9)]
    m20 = df_mag[df_mag["magnification"] == "20x"].set_index("scenario")["macro_f1_mean"].to_dict()
    m40 = df_mag[df_mag["magnification"] == "40x"].set_index("scenario")["macro_f1_mean"].to_dict()

    x = np.arange(len(sc_order))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.8, 3.8))
    b1 = ax.bar(x - w / 2, [m20[s] for s in sc_order], w, color="#2980B9", label="Perbesaran 20×")
    b2 = ax.bar(x + w / 2, [m40[s] for s in sc_order], w, color="#16A085", label="Perbesaran 40×")

    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.012, fmt_id(h, 2), ha="center", fontsize=7.6)

    ax.set_xticks(x)
    ax.set_xticklabels(sc_order, fontsize=9.2, fontweight="bold")
    ax.set_ylim(0, 0.68)
    ax.set_ylabel("Macro-F1 Target Inductive", fontsize=9.5)
    ax.set_title("Ketahanan Kinerja per Perbesaran (20× vs 40× pada LungHist700)", fontsize=10.3, fontweight="bold", color="#1B4F72", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)
    fig.tight_layout()
    return fig
