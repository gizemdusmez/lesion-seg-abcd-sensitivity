"""Ön işleme: DullRazor kıl giderme ve LAB L kanalı CLAHE kontrast iyileştirme."""

import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np

try:
    from . import config
    from .data_loader import load_dataset
except ImportError:
    import config
    from data_loader import load_dataset


def remove_hair(image_bgr: np.ndarray) -> np.ndarray:
    """DullRazor yöntemiyle (blackhat + eşikleme + inpaint) kılları temizler."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    ksize = config.DULLRAZOR_KERNEL_SIZE
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (ksize, ksize))

    # Koyu ve ince kıl yapılarını blackhat ile vurgula
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, hair_mask = cv2.threshold(
        blackhat, config.DULLRAZOR_THRESHOLD, 255, cv2.THRESH_BINARY
    )

    return cv2.inpaint(
        image_bgr, hair_mask, config.DULLRAZOR_INPAINT_RADIUS, cv2.INPAINT_TELEA
    )


def apply_clahe(image_bgr: np.ndarray) -> np.ndarray:
    """LAB renk uzayında yalnızca L (parlaklık) kanalına CLAHE uygular."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=config.CLAHE_CLIP_LIMIT,
        tileGridSize=config.CLAHE_TILE_GRID_SIZE,
    )
    l_clahe = clahe.apply(l_ch)

    merged = cv2.merge((l_clahe, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def preprocess_image(image_bgr: np.ndarray) -> np.ndarray:
    """Tam ön işleme hattı: önce kıl giderme, ardından CLAHE."""
    return apply_clahe(remove_hair(image_bgr))


def _save_demo(datasets: List[str], n_samples: int, out_path: Path) -> None:
    """Her veri setinden n_samples örnek için orijinal | kılsız | CLAHE kaydeder."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for ds_name in datasets:
        for sample_id, image_bgr, _ in load_dataset(ds_name, limit=n_samples):
            hairless = remove_hair(image_bgr)
            enhanced = apply_clahe(hairless)
            rows.append((f"{ds_name.upper()} - {sample_id}", image_bgr, hairless, enhanced))

    if not rows:
        raise RuntimeError("Görselleştirilecek örnek bulunamadı.")

    fig, axes = plt.subplots(len(rows), 3, figsize=(12, 3.6 * len(rows)))
    if len(rows) == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ["Orijinal", "Kılsız (DullRazor)", "CLAHE"]
    for row_idx, (label, orig, hairless, enhanced) in enumerate(rows):
        for col_idx, img_bgr in enumerate((orig, hairless, enhanced)):
            ax = axes[row_idx, col_idx]
            ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=12)
            if col_idx == 0:
                ax.set_ylabel(label, fontsize=10)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(out_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DullRazor + CLAHE ön işleme demosu.")
    parser.add_argument(
        "--dataset",
        default="both",
        choices=["ph2", "isic2017", "both"],
        help="Görselleştirilecek veri seti.",
    )
    parser.add_argument("--n", type=int, default=3, help="Veri seti başına örnek sayısı.")
    args = parser.parse_args()

    selected = ["ph2", "isic2017"] if args.dataset == "both" else [args.dataset]
    output_file = config.FIGURES_DIR / "preprocess_demo.png"
    _save_demo(selected, args.n, output_file)
    print(f"Kaydedildi: {output_file}")
