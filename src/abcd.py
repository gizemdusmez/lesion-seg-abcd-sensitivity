"""Dermoskopik lezyonlar için ABCD özellik çıkarımı."""

import argparse
from typing import Dict, Tuple

import cv2
import numpy as np

try:
    from . import config
    from .data_loader import load_dataset
except ImportError:
    import config
    from data_loader import load_dataset


def _to_binary(mask: np.ndarray) -> np.ndarray:
    """Maskeyi 0/1 uint8 biçimine dönüştürür."""
    if mask.size == 0:
        return np.zeros_like(mask, dtype=np.uint8)
    threshold = 127 if mask.max() > 1 else 0
    return (mask > threshold).astype(np.uint8)


def _empty_result() -> Dict[str, float]:
    """Boş veya dejenere maske için NaN doldurulmuş ABCD sözlüğü döndürür."""
    nan = float("nan")
    result: Dict[str, float] = {
        "A1": nan,
        "A2": nan,
        "A_mean": nan,
        "B_irregularity": nan,
        "B_compactness": nan,
        "C_count": nan,
    }
    for color_name in config.DERMOSCOPIC_COLOR_CENTERS:
        result[f"color_{color_name}"] = nan
    result["D_equiv"] = nan
    result["D_feret_max"] = nan
    return result


def _compute_asymmetry(mask_bin: np.ndarray) -> Tuple[float, float, float]:
    """Maskeyi ağırlık merkezine taşıyıp ana eksenlere hizalar ve 2 eksende asimetri ölçer."""
    m = cv2.moments(mask_bin, binaryImage=True)
    area = m["m00"]
    if area <= 0:
        nan = float("nan")
        return nan, nan, nan

    cx = m["m10"] / area
    cy = m["m01"] / area

    # İkinci merkezî momentlerden ana eksen açısı (radyan)
    theta = 0.5 * np.arctan2(2.0 * m["mu11"], m["mu20"] - m["mu02"])
    angle_deg = float(np.degrees(theta))

    # Döndürme sırasında kırpma olmaması için kare tuval ve tek sayılı merkez piksel
    ys, xs = np.nonzero(mask_bin)
    max_r = int(np.ceil(np.hypot(xs - cx, ys - cy).max()))
    half = max_r + 2
    side = 2 * half + 1

    rot = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    rot[0, 2] += half - cx
    rot[1, 2] += half - cy
    aligned = cv2.warpAffine(
        mask_bin, rot, (side, side), flags=cv2.INTER_NEAREST, borderValue=0
    )

    total = float(aligned.sum())
    if total <= 0:
        nan = float("nan")
        return nan, nan, nan

    flip_h = cv2.flip(aligned, 1)  # dikey eksen etrafında katlama (sol-sağ)
    flip_v = cv2.flip(aligned, 0)  # yatay eksen etrafında katlama (üst-alt)

    a1 = float(np.sum(np.logical_xor(aligned > 0, flip_h > 0))) / total
    a2 = float(np.sum(np.logical_xor(aligned > 0, flip_v > 0))) / total
    return a1, a2, (a1 + a2) / 2.0


def _compute_border_and_diameter(contour: np.ndarray) -> Tuple[float, float, float, float]:
    """Konturdan B (düzensizlik, kompaktlık) ve D (eşdeğer çap, maks. Feret) hesaplar."""
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, closed=True))

    if area <= 0 or perimeter <= 0:
        nan = float("nan")
        return nan, nan, nan, nan

    irregularity = (perimeter ** 2) / (4.0 * np.pi * area)
    compactness = (4.0 * np.pi * area) / (perimeter ** 2)
    equiv_diam = float(np.sqrt(4.0 * area / np.pi))

    # Maksimum Feret çapı dışbükey kabuk (convex hull) köşeleri üzerinde bulunur
    hull = cv2.convexHull(contour).reshape(-1, 2).astype(np.float64)
    if len(hull) < 2:
        feret_max = 0.0
    else:
        deltas = hull[:, np.newaxis, :] - hull[np.newaxis, :, :]
        feret_max = float(np.sqrt(np.max(np.sum(deltas * deltas, axis=2))))

    return irregularity, compactness, equiv_diam, feret_max


def _compute_color(image_bgr: np.ndarray, mask_bin: np.ndarray) -> Tuple[int, Dict[str, float]]:
    """Lezyon içi pikselleri 6 RGB merkezine atayıp renk sayısı ve oranlarını döndürür."""
    names = list(config.DERMOSCOPIC_COLOR_CENTERS.keys())
    centers = np.array(
        [config.DERMOSCOPIC_COLOR_CENTERS[n] for n in names], dtype=np.float32
    )

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pixels = image_rgb[mask_bin > 0].astype(np.float32)

    diff = pixels[:, np.newaxis, :] - centers[np.newaxis, :, :]
    nearest_idx = np.argmin(np.sum(diff * diff, axis=2), axis=1)
    counts = np.bincount(nearest_idx, minlength=len(names))
    ratios_arr = counts / float(len(pixels))

    c_count = int(np.sum(ratios_arr > config.COLOR_RATIO_THRESHOLD))
    ratios = {f"color_{name}": float(r) for name, r in zip(names, ratios_arr)}
    return c_count, ratios


def compute_abcd(image_bgr: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    """BGR görüntü ve ikili maske üzerinden ABCD özelliklerini hesaplar."""
    mask_bin = _to_binary(mask)
    if not np.any(mask_bin):
        return _empty_result()

    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return _empty_result()
    largest_contour = max(contours, key=cv2.contourArea)

    a1, a2, a_mean = _compute_asymmetry(mask_bin)
    b_irreg, b_comp, d_equiv, d_feret = _compute_border_and_diameter(largest_contour)
    c_count, color_ratios = _compute_color(image_bgr, mask_bin)

    return {
        "A1": a1,
        "A2": a2,
        "A_mean": a_mean,
        "B_irregularity": b_irreg,
        "B_compactness": b_comp,
        "C_count": c_count,
        **color_ratios,
        "D_equiv": d_equiv,
        "D_feret_max": d_feret,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Uzman maskeleriyle ABCD demo hesabı.")
    parser.add_argument("--dataset", default="ph2", choices=["ph2", "isic2017"])
    parser.add_argument("--n", type=int, default=3, help="Gösterilecek örnek sayısı.")
    args = parser.parse_args()

    for sample_id, img, gt_mask in load_dataset(args.dataset, limit=args.n):
        feats = compute_abcd(img, gt_mask)
        print(
            f"{sample_id} | A_mean={feats['A_mean']:.3f} | "
            f"B_irreg={feats['B_irregularity']:.3f} | C={feats['C_count']} | "
            f"D_eq={feats['D_equiv']:.1f}px D_feret={feats['D_feret_max']:.1f}px"
        )
