"""macenko.py - Implementasi persis Macenko v4.1 (V2_mask_wb_m2_srcref) dari eksperimen V3.

Sumber acuan: Hasil_Eksperimen_V3/code/modules/macenko_v4.py
- Estimasi titik putih insiden I0 per citra (persentil-99 luminansi) dengan pengaman jaringan padat.
- Konversi RGB uint8 -> Optical Density (OD) skala logaritma natural.
- Masker piksel jaringan valid: ||OD||_2 > 0,25 * ln(10) (~0,575646).
- Dekomposisi eigen (EVD) matriks momen kedua OD tak-terpusat.
- Proyeksi sudut persentil 1%-99% dan pencocokan ke matriks referensi H&E LC25000 (310 citra latih).
- Rekonstruksi Beer-Lambert ke putih referensi I0 = 240.
"""
from __future__ import annotations

import numpy as np

PIPELINE_VERSION = "macenko_v4.1"
VARIANT = "V2_mask_wb_m2_srcref"

IO = 240.0
ALPHA = 1.0
MIN_VALID = 1000
MASK_THR_LN = 0.25 * float(np.log(10.0))  # ~0.575646

# Matriks referensi H&E murni dari median 310 citra latih source LC25000 train_pool
# (bukan test_source dan bukan LungHist700).
HE_REF_RAW = np.array(
    [[0.5980, 0.0062], [0.7865, 0.9767], [0.1545, 0.2143]],
    dtype=np.float64,
)
HE_REF = HE_REF_RAW / np.linalg.norm(HE_REF_RAW, axis=0)


def _canon(v: np.ndarray) -> np.ndarray:
    """Kanonikalisasi tanda vektor secara deterministik."""
    s = float(v.sum())
    if abs(s) < 1e-9:
        s = float(v[int(np.argmax(np.abs(v)))])
    return v if s >= 0.0 else -v


def cos_sum(he: np.ndarray) -> float:
    """Jumlah kemiripan kosinus vektor (H, E) terhadap HE_REF."""
    return float(he[:, 0] @ HE_REF[:, 0] + he[:, 1] @ HE_REF[:, 1])


def estimate_i0(a: np.ndarray) -> np.ndarray:
    """Estimasi titik putih insiden I0 per citra dari persentil-99 luminansi."""
    flat = a.reshape(-1, 3).astype(np.float64)
    lum = 0.299 * flat[:, 0] + 0.587 * flat[:, 1] + 0.114 * flat[:, 2]
    i0 = np.median(flat[lum >= np.percentile(lum, 99.0)], axis=0)
    lum_i0 = float(0.299 * i0[0] + 0.587 * i0[1] + 0.114 * i0[2])
    if lum_i0 < 190.0:
        # Pengaman agar stroma merah muda pada citra jaringan padat tidak dikira latar putih
        i0 = np.maximum(i0, np.array([205.0, 195.0, 205.0], dtype=np.float64))
    else:
        i0 = np.clip(i0, 185.0, 255.0)
    return i0


def od_v41(a: np.ndarray, i0: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Konversi RGB uint8 -> OD logaritma natural terkalibrasi titik putih I0."""
    if i0 is None:
        i0 = estimate_i0(a)
    flat = a.reshape(-1, 3).astype(np.float64)
    od = np.clip(-np.log((flat + 1.0) / (i0 + 1.0)), 0.0, None)
    return od, i0


def estimate_stain(od: np.ndarray, alpha: float = ALPHA) -> tuple[np.ndarray, np.ndarray, dict]:
    """Estimasi vektor H&E pada piksel mask jaringan via EVD momen kedua OD tak-terpusat."""
    mask = np.linalg.norm(od, axis=1) > MASK_THR_LN
    n_valid = int(mask.sum())
    if n_valid < MIN_VALID:
        raise ValueError(f"piksel mask valid {n_valid} < {MIN_VALID}")
    odh = od[mask]
    m2 = (odh.T @ odh) / float(len(odh))
    _, v = np.linalg.eigh(m2)
    b_second, b_top = v[:, 1], v[:, 2]
    basis = np.stack([_canon(b_second), _canon(b_top)], axis=1)
    xy = odh @ basis
    phi = np.arctan2(xy[:, 1], xy[:, 0])
    lo, hi = np.percentile(phi, [alpha, 100.0 - alpha])
    span = float(hi - lo)
    cand = [
        _canon(basis @ np.array([np.cos(ang), np.sin(ang)], dtype=np.float64))
        for ang in (lo, hi)
    ]
    cand = [c / np.linalg.norm(c) for c in cand]
    ca = float(cand[0] @ HE_REF[:, 0] + cand[1] @ HE_REF[:, 1])
    cb = float(cand[1] @ HE_REF[:, 0] + cand[0] @ HE_REF[:, 1])
    h_vec, e_vec = (cand[0], cand[1]) if ca >= cb else (cand[1], cand[0])
    he = np.stack([h_vec, e_vec], axis=1)
    cos = [float(h_vec @ HE_REF[:, 0]), float(e_vec @ HE_REF[:, 1])]
    flags = [
        f
        for f, cond in (("phi_wrap", span >= np.pi), ("low_ref_cosine", min(cos) < 0.7))
        if cond
    ]
    return he, mask, dict(n_valid=n_valid, phi_span=span, ref_cos=cos, flags=flags)


def normalize(a: np.ndarray, fb: dict | None = None, return_stains: bool = True) -> dict | None:
    """Jalankan normalisasi Macenko v4.1 pada array RGB uint8 [H, W, 3].

    Jika piksel jaringan valid < MIN_VALID dan tidak ada fallback, mengembalikan None
    (pada antarmuka demo, aplikasi akan memberi peringatan dan menggunakan fallback citra asli/HE_REF).
    """
    h, w, _ = a.shape
    od, i0 = od_v41(a)
    mask = np.linalg.norm(od, axis=1) > MASK_THR_LN
    n_mask = int(mask.sum())
    fallback = n_mask < MIN_VALID
    if not fallback:
        he, mask, info = estimate_stain(od)
    elif fb is None:
        return None
    else:
        he = fb["he"]
        info = dict(
            ref_cos=[float("nan"), float("nan")],
            phi_span=float("nan"),
            flags=["fallback_ref_he"],
        )
    conc = np.linalg.lstsq(he, od.T, rcond=None)[0]
    neg = float((conc[:, mask] < 0).any(0).mean() * 100.0) if n_mask else float("nan")
    conc = np.clip(conc, 0.0, None)
    out = (
        np.clip(np.round((IO * np.exp(-(HE_REF @ conc))).T), 0, 255)
        .astype(np.uint8)
        .reshape(h, w, 3)
    )
    res = dict(
        img=out,
        mask=mask.reshape(h, w),
        he=he,
        n_mask=n_mask,
        valid_pct=float(n_mask / (h * w) * 100.0),
        fallback=bool(fallback),
        neg_conc_pct=neg,
        cosH=float(info["ref_cos"][0]),
        cosE=float(info["ref_cos"][1]),
        phi_span=float(info["phi_span"]),
        flags=",".join(info["flags"]),
        i0=i0,
    )
    if return_stains:
        res["C_H"] = conc[0].reshape(h, w)
        res["C_E"] = conc[1].reshape(h, w)
        res["img_H"] = (
            np.clip(np.round((IO * np.exp(-np.outer(HE_REF[:, 0], conc[0]))).T), 0, 255)
            .astype(np.uint8)
            .reshape(h, w, 3)
        )
        res["img_E"] = (
            np.clip(np.round((IO * np.exp(-np.outer(HE_REF[:, 1], conc[1]))).T), 0, 255)
            .astype(np.uint8)
            .reshape(h, w, 3)
        )
    return res


def render_mask_overlay(rgb_224: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Visualisasi masker jaringan valid: jaringan tetap tajam, latar ditandai hijau-toska lembut."""
    out = rgb_224.astype(np.float32).copy()
    bg = ~mask
    tint = np.array([22.0, 160.0, 133.0], dtype=np.float32)
    out[bg] = 0.45 * out[bg] + 0.55 * tint
    return np.clip(out, 0, 255).astype(np.uint8)
