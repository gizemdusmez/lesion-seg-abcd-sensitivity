"""PH2 ve ISIC2017 veri setlerini yükleyen yardımcı modül."""

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    from . import config
except ImportError:
    import config

Sample = Tuple[str, np.ndarray, np.ndarray]


def _resize_pair(
    image: np.ndarray, mask: np.ndarray, max_side: Optional[int]
) -> Tuple[np.ndarray, np.ndarray]:
    """Uzun kenar max_side değerini aşıyorsa görüntü ve maskeyi oranlı küçültür."""
    h, w = image.shape[:2]
    if max_side is None or max(h, w) <= max_side:
        return image, mask

    scale = max_side / float(max(h, w))
    new_size = (int(round(w * scale)), int(round(h * scale)))
    image_rs = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
    mask_rs = cv2.resize(mask, new_size, interpolation=cv2.INTER_NEAREST)
    return image_rs, mask_rs


def _read_sample(
    sample_id: str, img_path: Path, mask_path: Path, max_side: Optional[int]
) -> Sample:
    """Tek bir görüntü-maske çiftini okuyup 0/1 uint8 maskeye dönüştürür."""
    image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Görüntü okunamadı: {img_path}")

    mask_raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask_raw is None:
        raise FileNotFoundError(f"Maske okunamadı: {mask_path}")

    threshold = 127 if mask_raw.max() > 1 else 0
    mask_bin = (mask_raw > threshold).astype(np.uint8)
    image, mask_bin = _resize_pair(image, mask_bin, max_side)
    return sample_id, image, mask_bin


def _iter_ph2_paths() -> List[Tuple[str, Path, Path]]:
    """PH2 alt klasörlerindeki (id, görüntü, maske) yollarını döndürür."""
    pairs: List[Tuple[str, Path, Path]] = []
    for sample_dir in sorted(config.PH2_IMG_DIR.iterdir()):
        if not sample_dir.is_dir():
            continue
        sample_id = sample_dir.name
        img_path = sample_dir / f"{sample_id}_Dermoscopic_Image" / f"{sample_id}.bmp"
        mask_path = sample_dir / f"{sample_id}_lesion" / f"{sample_id}_lesion.bmp"
        if img_path.exists() and mask_path.exists():
            pairs.append((sample_id, img_path, mask_path))
    return pairs


def _iter_isic2017_paths() -> List[Tuple[str, Path, Path]]:
    """ISIC2017 (id, görüntü, maske) yollarını döndürür; superpixels dosyalarını atlar."""
    pairs: List[Tuple[str, Path, Path]] = []
    for img_path in sorted(config.ISIC_IMG_DIR.glob("*.jpg")):
        if img_path.name.endswith("_superpixels.png"):
            continue
        sample_id = img_path.stem
        mask_path = config.ISIC_MASK_DIR / f"{sample_id}_segmentation.png"
        if mask_path.exists():
            pairs.append((sample_id, img_path, mask_path))
    return pairs


def load_dataset(name: str, limit: Optional[int] = None) -> List[Sample]:
    """Verilen veri setini [(id, image_bgr, mask_bin)] olarak yükler.

    Args:
        name: "ph2" veya "isic2017" (büyük/küçük harf duyarsız).
        limit: İsteğe bağlı en fazla yüklenecek örnek sayısı.

    Returns:
        (örnek_id, BGR uint8 görüntü, 0/1 uint8 maske) tuple listesi.
    """
    key = name.strip().lower()
    if key == "ph2":
        pairs = _iter_ph2_paths()
        max_side = None
    elif key == "isic2017":
        pairs = _iter_isic2017_paths()
        max_side = config.MAX_SIDE
    else:
        raise ValueError(f"Bilinmeyen veri seti: '{name}'. Geçerli seçenekler: ph2, isic2017")

    if limit is not None:
        pairs = pairs[:limit]

    return [
        _read_sample(sample_id, img_path, mask_path, max_side)
        for sample_id, img_path, mask_path in pairs
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Veri seti yükleme testi.")
    parser.add_argument("--dataset", default="ph2", choices=["ph2", "isic2017"])
    args = parser.parse_args()

    samples = load_dataset(args.dataset)
    print(f"{args.dataset}: {len(samples)} örnek yüklendi.")
    if samples:
        sid, img, mask = samples[0]
        print(
            f"İlk örnek: {sid} | görüntü={img.shape} {img.dtype} | "
            f"maske={mask.shape} {mask.dtype} benzersiz={np.unique(mask).tolist()}"
        )
