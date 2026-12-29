"""validator.py - Gerbang validasi pra-inferensi untuk citra histopatologi H&E brightfield.

Memanfaatkan fisika Optical Density (Beer-Lambert) dari pipeline Macenko v4.1,
spektrum warna Hematoxylin-Eosin, profil pencahayaan brightfield, dan tekstur
mikroskopik untuk menolak citra non-histopatologi (foto umum, tangkapan layar,
X-ray/grayscale, diagram, dsb.) sebelum masuk ke inferensi MobileViT-XS.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src import macenko

# Ambang batas terkalibrasi terhadap LC25000 (source), LungHist700 (target 20x/40x),
# dan variasi stain H&E (pucat, gelap, kebiruan, kemerahan).
MIN_DIM_PX = 64
MAX_ASPECT_RATIO = 3.0
MIN_VALID_TISSUE_PCT = 2.0
MAX_OD_SUBSPACE_ERR = 0.28
MIN_REF_COSINE = 0.78
MIN_HE_HUE_RATIO = 0.72
MAX_NON_HE_RATIO = 0.12
MIN_RB_MINUS_G = 0.08
MIN_TISSUE_SAT = 0.12
MIN_BRIGHTFIELD_P95 = 0.52
MAX_DARK_RATIO = 0.10
MIN_TEXTURE = 0.012
MAX_FLAT_RATIO = 0.75


@dataclass
class ValidationCheck:
    name: str
    passed: bool
    value_str: str
    rule_str: str
    detail: str


@dataclass
class ValidationResult:
    is_valid: bool
    summary: str
    checks: list[ValidationCheck]
    failed_reasons: list[str]
    metrics: dict[str, float]


def _fmt_id(val: float, digits: int = 2) -> str:
    return f"{val:.{digits}f}".replace(".", ",")


def validate_he_histopathology(
    rgb_224: np.ndarray,
    orig_size: tuple[int, int],
    macenko_cache: tuple[dict, float, bool],
) -> ValidationResult:
    """Validasi apakah citra unggahan memenuhi karakteristik optik histopatologi H&E."""
    mac_res, _, mac_fb = macenko_cache
    orig_w, orig_h = int(orig_size[0]), int(orig_size[1])
    aspect = max(orig_w / max(1, orig_h), orig_h / max(1, orig_w))

    rgb_f = rgb_224.astype(np.float32) / 255.0
    r, g, b = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]
    mx = rgb_f.max(axis=2)
    mn = rgb_f.min(axis=2)
    diff = mx - mn
    sat = np.where(mx > 1e-6, diff / np.maximum(mx, 1e-6), 0.0)

    hue = np.zeros_like(mx)
    m_r = (diff > 1e-6) & (mx == r)
    m_g = (diff > 1e-6) & (mx == g)
    m_b = (diff > 1e-6) & (mx == b)
    hue[m_r] = (60.0 * ((g[m_r] - b[m_r]) / diff[m_r]) + 360.0) % 360.0
    hue[m_g] = (60.0 * ((b[m_g] - r[m_g]) / diff[m_g]) + 120.0) % 360.0
    hue[m_b] = (60.0 * ((r[m_b] - g[m_b]) / diff[m_b]) + 240.0) % 360.0

    mask = mac_res["mask"]
    valid_pct = float(mac_res["valid_pct"])
    cos_h = float(mac_res["cosH"])
    cos_e = float(mac_res["cosE"])
    min_cos = float("nan") if (np.isnan(cos_h) or np.isnan(cos_e)) else min(cos_h, cos_e)

    # Error proyeksi subruang 2D Optical Density H&E (Beer-Lambert)
    od, _ = macenko.od_v41(rgb_224)
    od_m = od[mask.reshape(-1)]
    if len(od_m) > 0:
        conc = np.linalg.lstsq(macenko.HE_REF, od_m.T, rcond=None)[0]
        conc_pos = np.clip(conc, 0.0, None)
        recon = (macenko.HE_REF @ conc_pos).T
        od_err = float(np.linalg.norm(od_m - recon) / max(1e-6, np.linalg.norm(od_m)))
    else:
        od_err = 1.0

    # Spektrum warna khas H&E (ungu-biru Hematoxylin & merah muda-magenta Eosin)
    colored_tissue = mask & (sat >= 0.08)
    n_colored = int(colored_tissue.sum())
    he_hue = ((hue >= 205.0) | (hue <= 20.0)) & colored_tissue
    he_ratio = float(he_hue.sum()) / max(1, n_colored) if n_colored > 0 else 0.0

    non_he_hue = ((hue > 30.0) & (hue < 200.0)) & (sat >= 0.15)
    non_he_ratio = float(non_he_hue.sum()) / float(rgb_224.shape[0] * rgb_224.shape[1])

    mean_sat = float(sat[mask].mean()) if mask.any() else 0.0
    rb_minus_g = float(((0.5 * (r + b) - g)[mask]).mean()) if mask.any() else 0.0

    # Profil pencahayaan brightfield mikroskop
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    p95_lum = float(np.percentile(lum, 95))
    dark_ratio = float((mx < 0.12).mean())

    # Tekstur mikroskopik (membedakan jaringan organik vs screenshot/gradien/vektor datar)
    gx = float(np.abs(np.diff(lum, axis=1)).mean())
    gy = float(np.abs(np.diff(lum, axis=0)).mean())
    tex = 0.5 * (gx + gy)

    arr_i16 = rgb_224.astype(np.int16)
    flat_x = float((np.abs(np.diff(arr_i16, axis=1)).max(axis=2) <= 1).mean())
    flat_y = float((np.abs(np.diff(arr_i16, axis=0)).max(axis=2) <= 1).mean())
    flat_ratio = 0.5 * (flat_x + flat_y)

    # 6 Pemeriksaan terstruktur
    c1_pass = (orig_w >= MIN_DIM_PX and orig_h >= MIN_DIM_PX and aspect <= MAX_ASPECT_RATIO)
    c1 = ValidationCheck(
        name="1. Dimensi & Proporsi Citra",
        passed=c1_pass,
        value_str=f"{orig_w}×{orig_h} px (rasio {_fmt_id(aspect, 2)}:1)",
        rule_str=f"≥ {MIN_DIM_PX}×{MIN_DIM_PX} px & rasio ≤ {_fmt_id(MAX_ASPECT_RATIO, 1)}:1",
        detail=(
            "Ukuran dan rasio aspek sesuai citra mikroskop."
            if c1_pass
            else "Resolusi terlalu kecil atau terlalu memanjang seperti banner/tangkapan layar."
        ),
    )

    c2_pass = (not mac_fb) and (valid_pct >= MIN_VALID_TISSUE_PCT)
    n_px_str = f"{mac_res['n_mask']:,}".replace(",", ".")
    c2 = ValidationCheck(
        name="2. Cakupan Jaringan Valid (Macenko)",
        passed=c2_pass,
        value_str=f"{_fmt_id(valid_pct, 1)}% ({n_px_str} px)",
        rule_str=f"≥ {_fmt_id(MIN_VALID_TISSUE_PCT, 1)}% & ≥ 1.000 px",
        detail=(
            "Terdeteksi cukup piksel jaringan untuk analisis pewarnaan."
            if c2_pass
            else "Piksel jaringan valid terlalu sedikit (citra tampak polos, kosong, atau terlalu pucat)."
        ),
    )

    c3_pass = (not np.isnan(min_cos)) and (min_cos >= MIN_REF_COSINE) and (od_err <= MAX_OD_SUBSPACE_ERR)
    cos_str = "N/A" if np.isnan(min_cos) else _fmt_id(min_cos, 2)
    c3 = ValidationCheck(
        name="3. Fisika Optik Beer-Lambert H&E",
        passed=c3_pass,
        value_str=f"Error OD {_fmt_id(od_err, 2)} | min cos {cos_str}",
        rule_str=f"Error ≤ {_fmt_id(MAX_OD_SUBSPACE_ERR, 2)} & cos ≥ {_fmt_id(MIN_REF_COSINE, 2)}",
        detail=(
            "Pola serapan optik selaras dengan dua pigmen standar Hematoxylin & Eosin."
            if c3_pass
            else "Profil serapan optik tidak cocok dengan hukum Beer-Lambert pewarnaan H&E (kemungkinan foto umum, X-ray, atau grafis)."
        ),
    )

    c4_pass = (
        (he_ratio >= MIN_HE_HUE_RATIO)
        and (non_he_ratio <= MAX_NON_HE_RATIO)
        and (mean_sat >= MIN_TISSUE_SAT)
        and (rb_minus_g >= MIN_RB_MINUS_G)
    )
    c4 = ValidationCheck(
        name="4. Palet Warna H&E (Ungu–Merah Muda)",
        passed=c4_pass,
        value_str=(
            f"H&E {_fmt_id(he_ratio * 100, 0)}% | Asing {_fmt_id(non_he_ratio * 100, 0)}% | "
            f"Sat {_fmt_id(mean_sat, 2)}"
        ),
        rule_str=(
            f"H&E ≥ {int(MIN_HE_HUE_RATIO * 100)}%, Asing ≤ {int(MAX_NON_HE_RATIO * 100)}%, "
            f"Sat ≥ {_fmt_id(MIN_TISSUE_SAT, 2)}"
        ),
        detail=(
            "Dominan spektrum ungu-biru (Hematoxylin) dan merah muda (Eosin) dengan penyerapan kanal hijau."
            if c4_pass
            else "Warna tidak sesuai pewarnaan H&E (terdeteksi citra hitam-putih/grayscale, atau dominan warna hijau/kuning/oranye/kulit/langit)."
        ),
    )

    c5_pass = (p95_lum >= MIN_BRIGHTFIELD_P95) and (dark_ratio <= MAX_DARK_RATIO)
    c5 = ValidationCheck(
        name="5. Pencahayaan Mikroskop Brightfield",
        passed=c5_pass,
        value_str=f"Terang P95 {_fmt_id(p95_lum, 2)} | Gelap {_fmt_id(dark_ratio * 100, 1)}%",
        rule_str=f"P95 ≥ {_fmt_id(MIN_BRIGHTFIELD_P95, 2)} & Gelap ≤ {int(MAX_DARK_RATIO * 100)}%",
        detail=(
            "Profil pencahayaan terang konsisten dengan mikroskop cahaya brightfield."
            if c5_pass
            else "Citra terlalu gelap atau berlatar hitam (tidak konsisten dengan mikroskop cahaya brightfield H&E)."
        ),
    )

    c6_pass = (tex >= MIN_TEXTURE) and (flat_ratio <= MAX_FLAT_RATIO)
    c6 = ValidationCheck(
        name="6. Tekstur Seluler Organik",
        passed=c6_pass,
        value_str=f"Tekstur {_fmt_id(tex, 3)} | Area datar {_fmt_id(flat_ratio * 100, 0)}%",
        rule_str=f"Tekstur ≥ {_fmt_id(MIN_TEXTURE, 3)} & Datar ≤ {int(MAX_FLAT_RATIO * 100)}%",
        detail=(
            "Memiliki variasi tekstur mikroskopik alami."
            if c6_pass
            else "Citra terlalu halus/datar seperti gradien warna, grafis vektor, atau tangkapan layar antarmuka."
        ),
    )

    checks = [c1, c2, c3, c4, c5, c6]
    failed_reasons = [f"{c.name}: {c.detail}" for c in checks if not c.passed]
    is_valid = len(failed_reasons) == 0

    if is_valid:
        summary = (
            "Citra lolos seluruh 6 pemeriksaan optik & tekstur histopatologi H&E brightfield "
            "dan layak diteruskan ke inferensi MobileViT-XS."
        )
    else:
        summary = (
            f"Citra tidak lolos {len(failed_reasons)} dari {len(checks)} pemeriksaan histopatologi H&E. "
            "Inferensi model diblokir otomatis agar tidak menghasilkan prediksi kanker paru palsu."
        )

    return ValidationResult(
        is_valid=is_valid,
        summary=summary,
        checks=checks,
        failed_reasons=failed_reasons,
        metrics={
            "valid_pct": valid_pct,
            "od_err": od_err,
            "min_cos": min_cos,
            "he_ratio": he_ratio,
            "non_he_ratio": non_he_ratio,
            "mean_sat": mean_sat,
            "rb_minus_g": rb_minus_g,
            "p95_lum": p95_lum,
            "dark_ratio": dark_ratio,
            "tex": tex,
            "flat_ratio": flat_ratio,
        },
    )
