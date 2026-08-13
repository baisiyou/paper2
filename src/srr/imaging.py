"""Export imaging as a frozen feature map: handcrafted 2D or frozen encoder.

This module never fine-tunes a pixel model. BUS/MRI pixels are a feature
source for SRR, not a training objective.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Literal

import numpy as np
import pandas as pd


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def list_images(root: Path) -> list[Path]:
    root = Path(root)
    if root.is_file():
        return [root]
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def read_gray(path: Path, size: int | None = 256) -> np.ndarray:
    from PIL import Image

    im = Image.open(path).convert("L")
    if size:
        im = im.resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float64)
    if arr.max() > 1.5:
        arr = arr / 255.0
    return arr


def _otsu_mask(img: np.ndarray) -> np.ndarray:
    x = np.clip(img, 0, 1)
    hist, edges = np.histogram(x.ravel(), bins=64, range=(0, 1))
    w1 = np.cumsum(hist)
    w2 = w1[-1] - w1
    csum = np.cumsum(hist * (edges[:-1] + edges[1:]) / 2)
    m1 = csum / np.clip(w1, 1, None)
    m2 = (csum[-1] - csum) / np.clip(w2, 1, None)
    sigma = w1[:-1] * w2[:-1] * (m1[:-1] - m2[:-1]) ** 2
    t = edges[int(np.argmax(sigma)) + 1]
    return x >= t


def _glcm_stats(img: np.ndarray, levels: int = 8) -> dict:
    q = np.clip((img * (levels - 1)).astype(int), 0, levels - 1)
    acc = np.zeros((levels, levels), dtype=np.float64)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = q[max(dy, 0) : q.shape[0] + min(dy, 0), max(dx, 0) : q.shape[1] + min(dx, 0)]
        b = q[max(-dy, 0) : q.shape[0] + min(-dy, 0), max(-dx, 0) : q.shape[1] + min(-dx, 0)]
        if a.size == 0 or b.size == 0:
            continue
        acc += np.histogram2d(a.ravel(), b.ravel(), bins=levels, range=[[0, levels], [0, levels]])[0]
    p = acc / max(acc.sum(), 1.0)
    i = np.arange(levels)
    ii, jj = np.meshgrid(i, i, indexing="ij")
    contrast = float((p * (ii - jj) ** 2).sum())
    homogeneity = float((p / (1.0 + np.abs(ii - jj))).sum())
    energy = float((p**2).sum())
    mu_i = (p.sum(axis=1) * i).sum()
    mu_j = (p.sum(axis=0) * i).sum()
    sig_i = np.sqrt(((i - mu_i) ** 2 * p.sum(axis=1)).sum())
    sig_j = np.sqrt(((i - mu_j) ** 2 * p.sum(axis=0)).sum())
    corr = float(((ii - mu_i) * (jj - mu_j) * p).sum() / max(sig_i * sig_j, 1e-9))
    return {
        "glcm_contrast": contrast,
        "glcm_homogeneity": homogeneity,
        "glcm_energy": energy,
        "glcm_correlation": corr,
    }


def extract_handcrafted(path: Path, size: int = 256) -> dict:
    """Shape / intensity / texture features from a single 2D BUS or MRI slice."""
    img = read_gray(path, size=size)
    flat = img.ravel()
    gy, gx = np.gradient(img)
    gmag = np.hypot(gx, gy)
    mask = _otsu_mask(img)
    ys, xs = np.where(mask)
    area = float(mask.mean())
    if len(xs) >= 5:
        cx, cy = xs.mean(), ys.mean()
        cov = np.cov(np.vstack([xs - cx, ys - cy]))
        eig = np.sort(np.linalg.eigvalsh(cov))[::-1]
        ecc = float(np.sqrt(max(1.0 - eig[1] / max(eig[0], 1e-9), 0.0)))
        peri = float(
            np.abs(np.diff(mask.astype(int), axis=0)).sum()
            + np.abs(np.diff(mask.astype(int), axis=1)).sum()
        ) / (size * 2)
        circ = float(4 * np.pi * mask.sum() / max(peri * size * 2, 1e-6) ** 2)
    else:
        ecc, peri, circ = 0.0, 0.0, 0.0
    feats = {
        "int_mean": float(flat.mean()),
        "int_std": float(flat.std()),
        "int_p10": float(np.quantile(flat, 0.10)),
        "int_p90": float(np.quantile(flat, 0.90)),
        "int_skew": float(((flat - flat.mean()) ** 3).mean() / max(flat.std() ** 3, 1e-12)),
        "int_kurt": float(((flat - flat.mean()) ** 4).mean() / max(flat.std() ** 4, 1e-12)),
        "int_energy": float((flat**2).mean()),
        "grad_mean": float(gmag.mean()),
        "grad_std": float(gmag.std()),
        "shape_area": area,
        "shape_eccentricity": ecc,
        "shape_perimeter": peri,
        "shape_circularity": circ,
    }
    feats.update(_glcm_stats(img))
    return feats


def extract_frozen_encoder(
    path: Path,
    backbone: str = "efficientnet_b0",
    size: int = 224,
    device: str | None = None,
) -> dict:
    """ImageNet-frozen encoder. Weights are not updated."""
    import torch
    from PIL import Image
    from torchvision import models, transforms

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    weights_map = {
        "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
        "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    }
    if backbone not in weights_map:
        raise ValueError(f"unsupported frozen backbone: {backbone}")
    ctor, weights = weights_map[backbone]
    net = ctor(weights=weights)
    if backbone.startswith("efficientnet"):
        net.classifier = torch.nn.Identity()
    else:
        net.fc = torch.nn.Identity()
    net.eval().to(device)
    tfm = transforms.Compose(
        [
            transforms.Resize(size),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    im = Image.open(path).convert("RGB")
    x = tfm(im).unsqueeze(0).to(device)
    with torch.no_grad():
        z = net(x).squeeze(0).float().cpu().numpy()
    return {f"enc_{i:04d}": float(v) for i, v in enumerate(z)}


def export_directory(
    images_dir: Path,
    mode: Literal["handcrafted", "frozen"] = "handcrafted",
    id_from: Literal["stem", "parent_stem"] = "stem",
    backbone: str = "efficientnet_b0",
    size: int | None = None,
) -> pd.DataFrame:
    paths = list_images(images_dir)
    if not paths:
        raise FileNotFoundError(f"no images under {images_dir}")
    rows = []
    for p in paths:
        pid = p.stem if id_from == "stem" else p.parent.name
        if mode == "handcrafted":
            feats = extract_handcrafted(p, size=size or 256)
        elif mode == "frozen":
            feats = extract_frozen_encoder(p, backbone=backbone, size=size or 224)
        else:
            raise ValueError(mode)
        rows.append({"patient_id": pid, "image_path": str(p), **feats})
    return pd.DataFrame(rows)


def aggregate_patient_mean(frame: pd.DataFrame, id_col: str = "patient_id") -> pd.DataFrame:
    """One row per patient: mean over views/slices. Pixels never enter SRR."""
    num = frame.select_dtypes(include=[np.number]).columns.tolist()
    out = frame.groupby(id_col, as_index=False)[num].mean()
    return out
