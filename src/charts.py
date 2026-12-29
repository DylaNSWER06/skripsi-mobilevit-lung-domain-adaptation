"""charts.py - Grafik Matplotlib modern berbahasa Indonesia (format desimal koma)."""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

CLASS_SHORT = ["ACA", "SCC", "Normal"]
CLASS_COLORS = ["#DC2626", "#D97706", "#059669"]
NON_DANN_COLOR = "#94A3B8"
DANN_COLOR = "#0F4C81"
DANN_ACCENT = "#0284C7"
SOURCE_COLOR = "#CBD5E1"
FAIL_COLOR = "#E11D48"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"
GRID_COLOR = "#E2E8F0"


def fmt_id(val: float, digits: int = 3) -> str:
    """Format angka dengan koma desimal ala Bahasa Indonesia."""
    return f"{val:.{digits}f}".replace(".", ",")


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.grid(axis="y", linestyle="--", linewidth=0.8, color=GRID_COLOR, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=TEXT_MUTED, labelsize=8.8)


def plot_scenario_probs(results: list[dict], true_short: str | None = None) -> plt.Figure:
    """Grafik batang terkelompok probabilitas ACA, SCC, dan Normal untuk skenario terpilih."""
    scenarios = [r["scenario"] for r in results]
    x = np.arange(len(scenarios))
    w = 0.25

    fig, ax = plt.subplots(
        figsize=(max(7.6, 1.45 * len(results) + 1.8), 4.15),
        dpi=140,
        facecolor="#FFFFFF",
    )
    _style_ax(ax)

    for k, (cls_name, col) in enumerate(zip(CLASS_SHORT, CLASS_COLORS)):
        vals = [r[f"prob_{cls_name}"] * 100.0 for r in results]
        is_gt = true_short == cls_name
        lbl = f"{cls_name} ★ (Label Asli)" if is_gt else cls_name
        bars = ax.bar(
            x + (k - 1) * w,
            vals,
            width=w,
            color=col,
            alpha=0.95 if is_gt else 0.82,
            edgecolor="#0F172A" if is_gt else "none",
            linewidth=1.2 if is_gt else 0.0,
            label=lbl,
            zorder=3,
        )
        for b, v in zip(bars, vals):
            if v >= 6.0:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + 2.0,
                    f"{fmt_id(v, 1)}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold" if is_gt else "normal",
                    color=TEXT_DARK,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{r['scenario']}\n({r['label']})" for r in results],
        fontsize=8.6,
        fontweight="bold",
        color=TEXT_DARK,
    )
    ax.set_ylim(0, 118)
    ax.set_ylabel("Keyakinan Prediksi (%)", fontsize=9.5, fontweight="bold", color=TEXT_DARK)
    title = "Perbandingan Keyakinan Prediksi (ACA vs SCC vs Normal) per Skenario"
    if true_short:
        title += f"  •  Jawaban Benar: {true_short}"
    ax.set_title(title, fontsize=10.6, fontweight="bold", pad=12, color=DANN_COLOR)
    ax.legend(
        title="Kelas Prediksi",
        title_fontsize=8.5,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#E2E8F0",
        fontsize=8.4,
    )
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
    fig, ax = plt.subplots(figsize=(9.5, 4.4), dpi=140, facecolor="#FFFFFF")
    _style_ax(ax)

    b1 = ax.bar(
        x - w / 2,
        s_vals,
        w,
        color=SOURCE_COLOR,
        edgecolor="#94A3B8",
        linewidth=0.7,
        zorder=3,
    )
    t_colors = [DANN_COLOR if s in ("E3", "E4", "E6", "E8") else FAIL_COLOR for s in sc_order]
    b2 = ax.bar(x + w / 2, t_vals, w, color=t_colors, alpha=0.92, zorder=3)

    for b, v in zip(b1, s_vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.016,
            fmt_id(v, 3),
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=TEXT_MUTED,
        )
    for b, v in zip(b2, t_vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.016,
            fmt_id(v, 3),
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color=TEXT_DARK,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(sc_order, fontsize=9.6, fontweight="bold", color=TEXT_DARK)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Macro-F1 (0 – 1)", fontsize=9.5, fontweight="bold", color=TEXT_DARK)
    ax.set_title(
        "Perbandingan Kinerja Source (LC25000) vs Target Lintas Domain (LungHist700)",
        fontsize=10.8,
        fontweight="bold",
        color=DANN_COLOR,
        pad=12,
    )

    legend_handles = [
        Patch(facecolor=SOURCE_COLOR, edgecolor="#94A3B8", label="Source LC25000 (In-Domain)"),
        Patch(facecolor=FAIL_COLOR, label="Target Tanpa DANN (E1, E2, E5, E7)"),
        Patch(facecolor=DANN_COLOR, label="Target Dengan DANN (E3, E4, E6, E8)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=3,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#E2E8F0",
        fontsize=8.2,
    )
    fig.tight_layout()
    return fig


def plot_factorial_effects(df_tgt: pd.DataFrame) -> plt.Figure:
    """Grafik rata-rata Macro-F1 Target tanpa vs dengan masing-masing faktor (SN, SA, DANN)."""
    t = df_tgt.set_index("scenario")["macro_f1_mean"].to_dict()
    factors = [
        ("Normalisasi Stain\n(Macenko SN)", ["E1", "E3", "E5", "E6"], ["E2", "E4", "E7", "E8"], "p Holm = 0,466\n(Tidak Signifikan)"),
        ("Augmentasi Stain\n(HED-light SA)", ["E1", "E2", "E3", "E4"], ["E5", "E6", "E7", "E8"], "p Holm = 1,000\n(Tidak Signifikan)"),
        ("Adaptasi Domain\n(DANN)", ["E1", "E2", "E5", "E7"], ["E3", "E4", "E6", "E8"], "p Holm = 0,0014*\n(Signifikan)"),
    ]
    without_vals = [float(np.mean([t[s] for s in off])) for _, off, _, _ in factors]
    with_vals = [float(np.mean([t[s] for s in on])) for _, _, on, _ in factors]
    diffs = [w - wo for w, wo in zip(with_vals, without_vals)]

    x = np.arange(len(factors))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.2, 4.25), dpi=140, facecolor="#FFFFFF")
    _style_ax(ax)

    b1 = ax.bar(x - w / 2, without_vals, w, color="#CBD5E1", edgecolor="#94A3B8", label="Tanpa Faktor", zorder=3)
    b2 = ax.bar(x + w / 2, with_vals, w, color=[NON_DANN_COLOR, NON_DANN_COLOR, DANN_COLOR], label="Dengan Faktor", zorder=3)

    for i, (bb1, bb2, wo, wi, d) in enumerate(zip(b1, b2, without_vals, with_vals, diffs)):
        ax.text(bb1.get_x() + bb1.get_width() / 2, wo + 0.014, fmt_id(wo, 3), ha="center", fontsize=8.4, color=TEXT_MUTED)
        ax.text(bb2.get_x() + bb2.get_width() / 2, wi + 0.014, fmt_id(wi, 3), ha="center", fontsize=8.6, fontweight="bold", color=TEXT_DARK)
        sign = "+" if d >= 0 else "−"
        is_sig = i == 2
        ax.text(
            x[i],
            max(wo, wi) + 0.078,
            f"Δ = {sign}{fmt_id(abs(d), 3)}\n{factors[i][3]}",
            ha="center",
            va="center",
            fontsize=7.9,
            color="#FFFFFF" if is_sig else TEXT_MUTED,
            fontweight="bold" if is_sig else "normal",
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor=DANN_COLOR if is_sig else "#F1F5F9",
                edgecolor=DANN_COLOR if is_sig else "#CBD5E1",
                linewidth=0.9,
            ),
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f[0] for f in factors], fontsize=9.1, fontweight="bold", color=TEXT_DARK)
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("Rata-rata Macro-F1 Target", fontsize=9.4, fontweight="bold", color=TEXT_DARK)
    ax.set_title(
        "Efek Utama Faktorial 2×2×2 terhadap Macro-F1 Target",
        fontsize=10.4,
        fontweight="bold",
        color=DANN_COLOR,
        pad=12,
    )
    ax.legend(loc="upper left", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.4)
    fig.tight_layout()
    return fig


def plot_confusion_e1_e3(df_cm: pd.DataFrame) -> plt.Figure:
    """Matriks konfusi E1 (Baseline) vs E3 (DANN) — membuang baris seed='sum' agar total = 691."""
    df = df_cm[df_cm["seed"].astype(str) != "sum"].copy()
    cls_order = ["adenocarcinoma", "squamous_cell_carcinoma", "normal"]
    labels = ["ACA", "SCC", "Normal"]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.25), dpi=140, facecolor="#FFFFFF")
    for ax, sc, title in [
        (axes[0], "E1", "E1 — Baseline\n(99,7% Menebak SCC)"),
        (axes[1], "E3", "E3 — DANN\n(Normal Pulih, ACA Masih Sulit)"),
    ]:
        sub = df[df["scenario"] == sc]
        mat_pct = np.zeros((3, 3), dtype=np.float64)
        mat_cnt = np.zeros((3, 3), dtype=np.float64)
        for i, tc in enumerate(cls_order):
            for j, pc in enumerate(cls_order):
                cell = sub[(sub["true_class"] == tc) & (sub["pred_class"] == pc)]
                mat_pct[i, j] = float(cell["row_pct"].mean())
                mat_cnt[i, j] = float(cell["count"].mean())
        ax.imshow(mat_pct, vmin=0, vmax=100, cmap="Blues")
        for i in range(3):
            for j in range(3):
                pct = mat_pct[i, j]
                cnt = int(round(mat_cnt[i, j]))
                color = "white" if pct >= 52 else TEXT_DARK
                ax.text(
                    j,
                    i,
                    f"{fmt_id(pct, 1)}%\n({cnt})",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=9.2,
                    fontweight="bold",
                )
        ax.set_xticks(range(3))
        ax.set_xticklabels(labels, fontsize=9.2, fontweight="bold", color=TEXT_DARK)
        ax.set_yticks(range(3))
        ax.set_yticklabels(labels, fontsize=9.2, fontweight="bold", color=TEXT_DARK)
        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)
        ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=2.2)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.set_xlabel("Prediksi Model", fontsize=9.2, fontweight="bold", color=TEXT_MUTED)
        ax.set_ylabel("Label Sebenarnya", fontsize=9.2, fontweight="bold", color=TEXT_MUTED)
        ax.set_title(title, fontsize=9.8, fontweight="bold", color=DANN_COLOR, pad=8)

    fig.suptitle(
        "Matriks Konfusi Target Inductive (Rata-rata 3 Seed; n = 691 Citra)",
        fontsize=10.6,
        fontweight="bold",
        color=TEXT_DARK,
        y=1.01,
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
    fig, ax = plt.subplots(figsize=(9.0, 3.9), dpi=140, facecolor="#FFFFFF")
    _style_ax(ax)

    b1 = ax.bar(x - w / 2, [m20[s] for s in sc_order], w, color=DANN_ACCENT, label="Perbesaran 20×", zorder=3)
    b2 = ax.bar(x + w / 2, [m40[s] for s in sc_order], w, color="#0D9488", label="Perbesaran 40×", zorder=3)

    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2,
            h + 0.014,
            fmt_id(h, 2),
            ha="center",
            fontsize=7.8,
            fontweight="bold",
            color=TEXT_DARK,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(sc_order, fontsize=9.4, fontweight="bold", color=TEXT_DARK)
    ax.set_ylim(0, 0.70)
    ax.set_ylabel("Macro-F1 Target Inductive", fontsize=9.4, fontweight="bold", color=TEXT_DARK)
    ax.set_title(
        "Ketahanan Kinerja per Perbesaran Mikroskop (20× vs 40× pada LungHist700)",
        fontsize=10.5,
        fontweight="bold",
        color=DANN_COLOR,
        pad=12,
    )
    ax.legend(loc="upper left", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_dann_decomposition() -> plt.Figure:
    """Grafik kontrol pasca-hoc Subbab 4.7.5: E1 vs E3 (λ=0) vs E3 Penuh vs AdaBN."""
    labels = [
        "E1\n(Baseline)",
        "E3 (λ = 0)\nGRL Dimatikan",
        "E3 Penuh\n(GRL Aktif)",
        "E1 + AdaBN\n(Mixed)",
        "E1 + AdaBN\n(Target Murni)",
    ]
    means = [0.249, 0.444, 0.538, 0.508, 0.561]
    sds = [0.014, 0.030, 0.013, 0.023, 0.009]
    notes = [
        "Kolaps ke SCC",
        "+0,196 vs E1\n(~67,7% efek)",
        "+0,094 vs λ=0\n(~32,3% efek)",
        "+0,259 vs E1\n(tanpa latih ulang)",
        "+0,312 vs E1\n(AUROC ACA 0,672)",
    ]
    colors = [FAIL_COLOR, "#0284C7", DANN_COLOR, "#7C3AED", "#059669"]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.2, 4.35), dpi=140, facecolor="#FFFFFF")
    _style_ax(ax)

    bars = ax.bar(
        x,
        means,
        width=0.56,
        color=colors,
        alpha=0.92,
        yerr=sds,
        capsize=4,
        error_kw={"ecolor": "#334155", "elinewidth": 1.2},
        zorder=3,
    )

    for b, m, sd, note in zip(bars, means, sds, notes):
        ax.text(
            b.get_x() + b.get_width() / 2,
            m + sd + 0.018,
            f"{fmt_id(m, 3)}",
            ha="center",
            va="bottom",
            fontsize=9.4,
            fontweight="bold",
            color=TEXT_DARK,
        )
        ax.text(
            b.get_x() + b.get_width() / 2,
            m / 2,
            note,
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color="#FFFFFF",
        )

    ax.axhline(0.249, color=FAIL_COLOR, linestyle=":", linewidth=1.1, alpha=0.6, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8, fontweight="bold", color=TEXT_DARK)
    ax.set_ylim(0, 0.68)
    ax.set_ylabel("Macro-F1 Target Inductive (± SD)", fontsize=9.4, fontweight="bold", color=TEXT_DARK)
    ax.set_title(
        "Dekomposisi Sumber Kenaikan DANN: Efek BatchNorm (AdaBN & λ = 0) vs GRL\n"
        "(Kontrol Pasca-Hoc Eksploratori — Subbab 4.7.5 / Tabel L3.6)",
        fontsize=10.2,
        fontweight="bold",
        color=DANN_COLOR,
        pad=12,
    )
    fig.tight_layout()
    return fig


def plot_dataset_distribution() -> plt.Figure:
    """Perbandingan distribusi 3 kelas pada Source (LC25000, n=740) vs Target (LungHist700, n=691)."""
    classes = ["ACA\n(Adenocarcinoma)", "SCC\n(Squamous Cell)", "Normal\n(Paru Jinak)"]
    src_counts = [243, 248, 249]  # Total 740 citra unik berbasis group_id
    tgt_counts = [280, 260, 151]  # Total 691 citra (45 pasien)
    tgt_patients = [21, 21, 13]   # 9 pasien punya >1 kelas

    x = np.arange(len(classes))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.05), dpi=140, facecolor="#FFFFFF")

    # Panel kiri: Jumlah citra per kelas
    _style_ax(ax1)
    b1 = ax1.bar(x - w / 2, src_counts, w, color="#64748B", alpha=0.9, label="Source: LC25000 (740 citra unik)", zorder=3)
    b2 = ax1.bar(x + w / 2, tgt_counts, w, color="#0D9488", alpha=0.92, label="Target: LungHist700 (691 citra)", zorder=3)

    for b, v in zip(b1, src_counts):
        pct = v / sum(src_counts) * 100.0
        ax1.text(b.get_x() + b.get_width() / 2, v + 7, f"{v}\n({fmt_id(pct, 1)}%)", ha="center", va="bottom", fontsize=7.6, color=TEXT_MUTED, fontweight="bold")
    for b, v, p_n in zip(b2, tgt_counts, tgt_patients):
        pct = v / sum(tgt_counts) * 100.0
        ax1.text(b.get_x() + b.get_width() / 2, v + 7, f"{v}\n({fmt_id(pct, 1)}%)\n{p_n} psn", ha="center", va="bottom", fontsize=7.4, color=TEXT_DARK, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(classes, fontsize=8.4, fontweight="bold", color=TEXT_DARK)
    ax1.set_ylim(0, 355)
    ax1.set_ylabel("Jumlah Citra", fontsize=9.2, fontweight="bold", color=TEXT_DARK)
    ax1.set_title("Distribusi Kelas: Source vs Target", fontsize=10.0, fontweight="bold", color=DANN_COLOR, pad=10)
    ax1.legend(loc="upper right", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=7.8)

    # Panel kanan: Ringkasan penyaringan & pembagian data
    _style_ax(ax2)
    stages = [
        "LC25000\nAwal (3 kls)",
        "LC25000\nUnik (group_id)",
        "Train Pool\n(5-Fold CV)",
        "Held-out\nTest Source",
        "LungHist700\nTarget (45 psn)",
    ]
    vals = [15000, 740, 592, 148, 691]
    bar_cols = ["#CBD5E1", "#64748B", "#0284C7", "#0F4C81", "#0D9488"]
    # Gunakan skala log ringan agar 15.000 dan 148 sama-sama terbaca jelas
    xs = np.arange(len(stages))
    bars2 = ax2.bar(xs, vals, width=0.56, color=bar_cols, alpha=0.92, zorder=3)
    ax2.set_yscale("log")
    ax2.set_ylim(50, 45000)
    for b, v in zip(bars2, vals):
        lbl = f"{v:,}".replace(",", ".")
        ax2.text(b.get_x() + b.get_width() / 2, v * 1.18, lbl, ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=TEXT_DARK)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(stages, fontsize=7.8, fontweight="bold", color=TEXT_DARK)
    ax2.set_ylabel("Jumlah Citra (Skala Log)", fontsize=9.2, fontweight="bold", color=TEXT_DARK)
    ax2.set_title("Alur Penyaringan Anti-Leakage & Split Data", fontsize=10.0, fontweight="bold", color=DANN_COLOR, pad=10)

    fig.tight_layout()
    return fig


