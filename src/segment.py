"""Klasik görüntü işleme ile dermoskopik lezyon segmentasyonu."""

import argparse
from pathlib import Path

import cv2
import numpy as np

try:
    from . import config
    from .data_loader import load_dataset
    from .preprocess import preprocess_image, remove_hair
except ImportError:
    import config
    from data_loader import load_dataset
    from preprocess import preprocess_image, remove_hair


def _sticker_exclude_mask(image_bgr: np.ndarray) -> np.ndarray:
    """Renkli etiketler hem doygun (S yüksek) hem parlaktır (V yüksek).
    Lezyonlar da doygun olabilir ama koyudur; V şartı lezyonu korur. True=dışla."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    return (hsv[:, :, 1] > config.STICKER_SAT_THRESHOLD) & (hsv[:, :, 2] > config.STICKER_VAL_THRESHOLD)


def _vignette_exclude_mask(image_bgr: np.ndarray) -> np.ndarray:
    """Köşelere bağlı çok koyu çerçeve/vinyet bölgelerini (True=dışla) döndürür."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    dark = (gray < config.VIGNETTE_THRESHOLD).astype(np.uint8)

    _, labels = cv2.connectedComponents(dark, connectivity=8)
    corners = [(0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)]
    corner_labels = {int(labels[y, x]) for y, x in corners if labels[y, x] != 0}

    vignette = np.isin(labels, list(corner_labels)).astype(np.uint8)
    if config.VIGNETTE_DILATE_SIZE > 0 and np.any(vignette):
        k = config.VIGNETTE_DILATE_SIZE
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        vignette = cv2.dilate(vignette, kernel, iterations=1)

    return vignette.astype(bool)


def _fill_holes(mask_255: np.ndarray) -> np.ndarray:
    """İkili maskedeki iç delikleri (0/255 uint8) flood-fill ile doldurur."""
    h, w = mask_255.shape
    padded = np.pad(mask_255, 1, mode="constant", constant_values=0)
    ff_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(padded, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(padded[1:-1, 1:-1])
    return cv2.bitwise_or(mask_255, holes)


def _select_central_component(mask_255: np.ndarray) -> np.ndarray:
    """Merkeze en yakın ve yeterince büyük bağlı bileşeni (0/1 uint8) seçer."""
    h, w = mask_255.shape
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask_255, connectivity=8
    )

    min_area = config.MIN_COMPONENT_AREA_RATIO * h * w
    center = np.array([w / 2.0, h / 2.0])

    best_label = None
    best_dist = float("inf")
    for label in range(1, num_labels):
        if stats[label, cv2.CC_STAT_AREA] < min_area:
            continue
        dist = float(np.linalg.norm(centroids[label] - center))
        if dist < best_dist:
            best_dist = dist
            best_label = label

    if best_label is None:
        return np.zeros((h, w), dtype=np.uint8)
    return (labels == best_label).astype(np.uint8)


def segment_lesion(image_bgr: np.ndarray) -> np.ndarray:
    """Ön işlenmiş BGR görüntüden lezyon maskesi (0/1 uint8) üretir."""
    h, w = image_bgr.shape[:2]

    # 1. Renkli etiket maskesi ve 2. Köşe/vinyet maskesi
    exclude = _sticker_exclude_mask(image_bgr) | _vignette_exclude_mask(image_bgr)
    valid_mask = ~exclude
    if not np.any(valid_mask):
        return np.zeros((h, w), dtype=np.uint8)

    # 3. Mavi kanalda Gaussian blur + yalnızca geçerli piksellerde Otsu
    blue = image_bgr[:, :, 0]
    k_blur = config.BLUR_KERNEL_SIZE
    blue_blur = cv2.GaussianBlur(blue, (k_blur, k_blur), 0)

    valid_pixels = blue_blur[valid_mask].reshape(-1, 1)
    otsu_thresh, _ = cv2.threshold(
        valid_pixels, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    _, binary = cv2.threshold(blue_blur, otsu_thresh, 255, cv2.THRESH_BINARY_INV)
    binary[exclude] = 0

    # 4. Morfoloji: açma, kapama, delik doldurma
    open_k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (config.MORPH_OPEN_KERNEL_SIZE, config.MORPH_OPEN_KERNEL_SIZE),
    )
    close_k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (config.MORPH_CLOSE_KERNEL_SIZE, config.MORPH_CLOSE_KERNEL_SIZE),
    )
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_k)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_k)
    cleaned = _fill_holes(cleaned)

    # 5. Merkeze en yakın ve yeterince büyük bileşen
    return _select_central_component(cleaned)


def run_segmentation(dataset: str, input_mode: str) -> Path:
    """Veri setindeki tüm örnekleri segmente edip maskeleri PNG olarak kaydeder."""
    out_dir = config.MASKS_DIR / f"{dataset}_{input_mode}"
    out_dir.mkdir(parents=True, exist_ok=True)

    prep_fn = remove_hair if input_mode == "hairless" else preprocess_image
    samples = load_dataset(dataset)

    for sample_id, image_bgr, _ in samples:
        prepped = prep_fn(image_bgr)
        mask_bin = segment_lesion(prepped)
        cv2.imwrite(str(out_dir / f"{sample_id}.png"), mask_bin * 255)

    print(f"{len(samples)} maske kaydedildi: {out_dir}")
    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lezyon segmentasyonu.")
    parser.add_argument(
        "--dataset",
        default="ph2",
        choices=["ph2", "isic2017"],
        help="Veri seti adı.",
    )
    parser.add_argument(
        "--input",
        dest="input_mode",
        default="hairless",
        choices=["hairless", "clahe"],
        help="Ön işleme girdisi.",
    )
    args = parser.parse_args()
    run_segmentation(args.dataset, args.input_mode)
