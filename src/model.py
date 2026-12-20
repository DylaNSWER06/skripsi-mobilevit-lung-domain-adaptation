"""model.py - Definisi MobileViT-XS (+DANN), pemuatan checkpoint V3, dan pipeline inferensi CPU."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image

from src import macenko

IMG_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

CLASS_NAMES = ["adenocarcinoma", "squamous_cell_carcinoma", "normal"]
CLASS_SHORT = ["ACA", "SCC", "Normal"]
CLASS_FULL_ID = [
    "Adenocarcinoma (ACA)",
    "Squamous Cell Carcinoma (SCC)",
    "Normal (Jaringan Paru Jinak)",
]
CLASS_COLORS = {
    "ACA": "#C0392B",
    "SCC": "#D68910",
    "Normal": "#1E8449",
}

# Ringkasan resmi Bab IV (table_bab4_main.csv) dari 240 run eksperimen V3
SCENARIO_INFO: dict[str, dict] = {
    "E1": {
        "name": "Baseline (Tanpa SN/SA/DANN)",
        "short": "Baseline",
        "sn": False,
        "sa": False,
        "dann": False,
        "src_f1": 0.957,
        "tgt_f1": 0.249,
        "p_holm_vs_e1": None,
        "sig": False,
    },
    "E2": {
        "name": "Macenko SN v4.1",
        "short": "SN",
        "sn": True,
        "sa": False,
        "dann": False,
        "src_f1": 0.959,
        "tgt_f1": 0.249,
        "p_holm_vs_e1": 1.0000,
        "sig": False,
    },
    "E3": {
        "name": "DANN (Adaptasi Adversarial)",
        "short": "DANN",
        "sn": False,
        "sa": False,
        "dann": True,
        "src_f1": 0.958,
        "tgt_f1": 0.538,
        "p_holm_vs_e1": 0.0042,
        "sig": True,
    },
    "E4": {
        "name": "Macenko SN + DANN",
        "short": "SN + DANN",
        "sn": True,
        "sa": False,
        "dann": True,
        "src_f1": 0.952,
        "tgt_f1": 0.475,
        "p_holm_vs_e1": 0.0090,
        "sig": True,
    },
    "E5": {
        "name": "Augmentasi Stain (HED-light)",
        "short": "SA",
        "sn": False,
        "sa": True,
        "dann": False,
        "src_f1": 0.959,
        "tgt_f1": 0.255,
        "p_holm_vs_e1": 0.5321,
        "sig": False,
    },
    "E6": {
        "name": "HED-light SA + DANN",
        "short": "SA + DANN",
        "sn": False,
        "sa": True,
        "dann": True,
        "src_f1": 0.957,
        "tgt_f1": 0.543,
        "p_holm_vs_e1": 0.0042,
        "sig": True,
    },
    "E7": {
        "name": "Macenko SN + HED-light SA",
        "short": "SN + SA",
        "sn": True,
        "sa": True,
        "dann": False,
        "src_f1": 0.961,
        "tgt_f1": 0.247,
        "p_holm_vs_e1": 1.0000,
        "sig": False,
    },
    "E8": {
        "name": "SN + SA + DANN (Lengkap)",
        "short": "SN + SA + DANN",
        "sn": True,
        "sa": True,
        "dann": True,
        "src_f1": 0.951,
        "tgt_f1": 0.463,
        "p_holm_vs_e1": 0.0152,
        "sig": True,
    },
}

DEFAULT_FOCUS_SCENARIOS = ["E1", "E2", "E3", "E6"]
ALL_SCENARIOS = [f"E{i}" for i in range(1, 9)]


class MobileViTDANN(nn.Module):
    """Arsitektur persis seperti v3_common.MobileViTDANN.

    Saat inferensi, metode forward() hanya menjalankan backbone MobileViT-XS
    (fitur GAP 384-D) diikuti label_classifier (Linear 384 -> 3).
    Kepala domain_classifier TIDAK ikut dijalankan saat inferensi.
    """

    def __init__(
        self,
        dann: bool,
        pretrained: bool = False,
        num_classes: int = 3,
        name: str = "mobilevit_xs",
    ):
        super().__init__()
        self.backbone = timm.create_model(name, pretrained=pretrained, num_classes=0)
        self.feature_dim = self.backbone.num_features
        assert self.feature_dim == 384, f"fitur GAP {self.feature_dim} != 384"
        self.label_classifier = nn.Linear(self.feature_dim, num_classes)
        self.domain_classifier = (
            nn.Sequential(
                nn.Linear(self.feature_dim, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(128, 1),
            )
            if dann
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.label_classifier(self.backbone(x))


def load_models_manifest(models_dir: Path) -> dict:
    p = models_dir / "models_manifest.json"
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def load_scenario_model(
    scenario_code: str, models_dir: Path, device: str = "cpu"
) -> tuple[MobileViTDANN, dict]:
    """Muat bobot checkpoint V3 (<models_dir>/<Ex>.pt) dalam mode eval()."""
    ckpt_path = models_dir / f"{scenario_code}.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {ckpt_path}")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    dann_flag = bool(ck.get("dann", SCENARIO_INFO[scenario_code]["dann"]))
    model = MobileViTDANN(dann=dann_flag, pretrained=False, num_classes=3, name="mobilevit_xs")
    model.load_state_dict(ck["state_dict"])
    model.eval()
    model.to(torch.device(device))
    meta = {k: v for k, v in ck.items() if k != "state_dict"}
    return model, meta


def resize_to_224(pil_img: Image.Image) -> np.ndarray:
    """Konversi ke RGB dan resize bilinear ke 224x224 uint8 (identik pipeline V3)."""
    rgb = pil_img.convert("RGB")
    if rgb.size != (IMG_SIZE, IMG_SIZE):
        rgb = rgb.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.asarray(rgb, dtype=np.uint8).copy()


def preprocess_to_tensor(arr_hwc_u8: np.ndarray, device: str = "cpu") -> torch.Tensor:
    """Konversi uint8 [224,224,3] -> tensor float ternormalisasi ImageNet [1,3,224,224]."""
    x = arr_hwc_u8.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    x = np.ascontiguousarray(x.transpose(2, 0, 1))
    return torch.from_numpy(x).unsqueeze(0).to(torch.device(device))


def compute_macenko_result(rgb_224: np.ndarray) -> tuple[dict, float, bool]:
    """Jalankan Macenko v4.1 pada citra 224x224 dan ukur latensinya (ms).

    Jika piksel jaringan valid < MIN_VALID (misalnya citra hampir putih polos),
    gunakan fallback matriks HE_REF agar antarmuka tetap berjalan dan beri penanda.
    """
    t0 = time.perf_counter()
    res = macenko.normalize(rgb_224, fb=None, return_stains=True)
    used_fallback = False
    if res is None:
        res = macenko.normalize(rgb_224, fb={"he": macenko.HE_REF}, return_stains=True)
        used_fallback = True
    macenko_ms = (time.perf_counter() - t0) * 1000.0
    return res, macenko_ms, used_fallback


def run_single_inference(
    rgb_224: np.ndarray,
    scenario_code: str,
    model: MobileViTDANN,
    macenko_cache: tuple[dict, float, bool] | None = None,
    device: str = "cpu",
) -> dict:
    """Jalankan satu inferensi end-to-end sesuai protokol skenario E1-E8."""
    info = SCENARIO_INFO[scenario_code]
    mac_ms = 0.0
    mac_fallback = False
    proc_img = rgb_224

    if info["sn"]:
        if macenko_cache is None:
            mac_res, mac_ms, mac_fallback = compute_macenko_result(rgb_224)
        else:
            mac_res, mac_ms, mac_fallback = macenko_cache
        proc_img = mac_res["img"]

    t0 = time.perf_counter()
    x = preprocess_to_tensor(proc_img, device=device)
    with torch.inference_mode():
        logits = model(x)
        probs = torch.softmax(logits.float(), dim=1).squeeze(0).cpu().numpy()
    model_ms = (time.perf_counter() - t0) * 1000.0

    pred_idx = int(np.argmax(probs))
    return {
        "scenario": scenario_code,
        "label": info["short"],
        "sn": info["sn"],
        "sa": info["sa"],
        "dann": info["dann"],
        "pred_idx": pred_idx,
        "pred_short": CLASS_SHORT[pred_idx],
        "pred_full": CLASS_FULL_ID[pred_idx],
        "confidence": float(probs[pred_idx]),
        "probs": [float(p) for p in probs],
        "prob_ACA": float(probs[0]),
        "prob_SCC": float(probs[1]),
        "prob_Normal": float(probs[2]),
        "macenko_ms": float(mac_ms),
        "model_ms": float(model_ms),
        "total_ms": float(mac_ms + model_ms),
        "mac_fallback": bool(mac_fallback),
        "processed_img": proc_img,
    }
