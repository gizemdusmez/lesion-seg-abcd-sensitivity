"""PH2 ve ISIC 2017 veri setleri için keşifsel veri analizi (EDA)."""

from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

try:
    from . import config
    from .data_loader import _iter_isic2017_paths, _iter_ph2_paths, _resize_pair
    from .segment import _vignette_exclude_mask
except ImportError:
    import config
    from data_loader import _iter_isic2017_paths, _iter_ph2_paths, _resize_pair
    from segment import _vignette_exclude_mask

DATASETS = ("ph2", "isic2017")
DATASET_LABELS = {"ph2": "PH2", "isic2017": "ISIC 2017"}
DATASET_COLORS = {"ph2": "#1f77b4", "isic2017": "#e67e22"}
METRICS_FOR_CORR = (
    ("area_ratio", "Alan oranı"),
    ("contrast_blue", "Kontrast (mavi)"),
    ("hair_density", "Kıl yoğunluğu"),
    ("touches_border", "Kenara değme"),
)


def _hair_density(image_bgr: np.ndarray) -> float:
    """DullRazor kıl maskesindeki (blackhat + eşikleme) piksel oranını döndürür."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    ksize = config.DULLRAZOR_KERNEL_SIZE
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (ksize, ksize))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, hair_mask = cv2.threshold(
        blackhat, config.DULLRAZOR_THRESHOLD, 255, cv2.THRESH_BINARY
    )
    return float(np.mean(hair_mask > 0))


def _blue_contrast(image_bgr: np.ndarray, mask_bin: np.ndarray) -> float:
    """Mavi kanalda (cilt ort. - lezyon ort.) / cilt ort. (vinyet köşeleri hariç)."""
    blue = image_bgr[:, :, 0].astype(np.float64)
    vignette = _vignette_exclude_mask(image_bgr)
    lesion_pixels = blue[mask_bin > 0]
    skin_pixels = blue[(mask_bin == 0) & (~vignette)]

    if lesion_pixels.size == 0 or skin_pixels.size == 0:
        return float("nan")
    skin_mean = float(np.mean(skin_pixels))
    if skin_mean <= 0:
        return float("nan")
    return float((skin_mean - float(np.mean(lesion_pixels))) / skin_mean)


def _touches_border(mask_bin: np.ndarray) -> int:
    """Lezyon maskesi görüntü kenarlarından en az birine değiyorsa 1 döndürür."""
    return int(
        np.any(mask_bin[0, :])
        or np.any(mask_bin[-1, :])
        or np.any(mask_bin[:, 0])
        or np.any(mask_bin[:, -1])
    )


def _analyze_dataset(dataset: str) -> pd.DataFrame:
    """Bir veri setinin tüm görüntüleri için EDA özelliklerini çıkarıp Dice ile birleştirir."""
    if dataset == "ph2":
        pairs = _iter_ph2_paths()
        max_side = None
    else:
        pairs = _iter_isic2017_paths()
        max_side = config.MAX_SIDE

    rows: List[Dict] = []
    for sample_id, img_path, mask_path in pairs:
        img_raw = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        mask_raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if img_raw is None or mask_raw is None:
            continue

        orig_h, orig_w = img_raw.shape[:2]
        thresh = 127 if mask_raw.max() > 1 else 0
        mask_raw_bin = (mask_raw > thresh).astype(np.uint8)

        # DullRazor çekirdek boyutu MAX_SIDE ölçeğine göre ayarlıdır
        img_proc, mask_proc = _resize_pair(img_raw, mask_raw_bin, max_side)

        rows.append(
            {
                "dataset": dataset,
                "id": sample_id,
                "width": orig_w,
                "height": orig_h,
                "area_ratio": float(np.mean(mask_raw_bin > 0)),
                "contrast_blue": _blue_contrast(img_proc, mask_proc),
                "hair_density": _hair_density(img_proc),
                "touches_border": _touches_border(mask_raw_bin),
            }
        )

    df = pd.DataFrame(rows)
    metrics_path = config.RESULTS_DIR / f"{dataset}_clahe_seg_metrics.csv"
    if metrics_path.exists():
        seg_df = pd.read_csv(metrics_path)[["id", "dice"]]
        df = df.merge(seg_df, on="id", how="left")
    else:
        print(f"Uyarı: {metrics_path} bulunamadı; Dice sütunu NaN olacak.")
        df["dice"] = float("nan")
    return df


def _print_summary(df: pd.DataFrame) -> None:
    """Veri seti bazlı EDA özet tablosunu ve Dice Spearman korelasyonlarını yazdırır."""
    num_cols = ("width", "height", "area_ratio", "contrast_blue", "hair_density", "dice")
    for ds in DATASETS:
        sub = df[df["dataset"] == ds]
        print(f"\n=== {DATASET_LABELS[ds]} Özeti (n={len(sub)}) ===")
        for col in num_cols:
            vals = sub[col].dropna().to_numpy(dtype=np.float64)
            if vals.size == 0:
                continue
            print(
                f"  {col:15s}: {np.mean(vals):8.4f} ± {np.std(vals):8.4f} "
                f"(medyan: {np.median(vals):8.4f})"
            )
        tb_count = int(sub["touches_border"].sum())
        print(
            f"  {'touches_border':15s}: {tb_count}/{len(sub)} "
            f"(%{100.0 * tb_count / len(sub):.1f})"
        )

    print("\n=== Dice ile Spearman Korelasyonları (CLAHE) ===")
    print(f"{'Veri Seti':10s} {'Özellik':17s} | {'Spearman ρ':>11s} {'p':>11s} {'n':>4s}")
    print("-" * 62)
    for ds in DATASETS:
        sub = df[df["dataset"] == ds]
        for col, label in METRICS_FOR_CORR:
            pair = sub[[col, "dice"]].dropna()
            if len(pair) < 3:
                continue
            rho, pval = spearmanr(pair[col], pair["dice"])
            print(
                f"{DATASET_LABELS[ds]:10s} {label:17s} | "
                f"{rho:11.4f} {pval:11.2e} {len(pair):4d}"
            )


def _plot_eda(df: pd.DataFrame, out_path: Path) -> None:
    """2×2 EDA figürü: alan/kontrast histogramları ve Dice saçılım grafikleri."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # 1. Alan oranı histogramı
    ax = axes[0, 0]
    for ds in DATASETS:
        vals = df[df["dataset"] == ds]["area_ratio"].dropna()
        ax.hist(
            vals,
            bins=20,
            alpha=0.55,
            color=DATASET_COLORS[ds],
            edgecolor="white",
            label=f"{DATASET_LABELS[ds]} (med={vals.median():.2f})",
        )
    ax.set_xlabel("Lezyon Alan Oranı")
    ax.set_ylabel("Görüntü Sayısı")
    ax.set_title("Lezyon Alan Oranı Dağılımı")
    ax.legend(frameon=False)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)

    # 2. Kontrast histogramı
    ax = axes[0, 1]
    for ds in DATASETS:
        vals = df[df["dataset"] == ds]["contrast_blue"].dropna()
        ax.hist(
            vals,
            bins=20,
            alpha=0.55,
            color=DATASET_COLORS[ds],
            edgecolor="white",
            label=f"{DATASET_LABELS[ds]} (med={vals.median():.2f})",
        )
    ax.set_xlabel("Mavi Kanal Kontrastı")
    ax.set_ylabel("Görüntü Sayısı")
    ax.set_title("Lezyon–Cilt Kontrast Dağılımı")
    ax.legend(frameon=False)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)

    # 3. Dice vs kontrast saçılımı
    for ax, col, xlabel, title in (
        (axes[1, 0], "contrast_blue", "Mavi Kanal Kontrastı", "Dice vs Lezyon–Cilt Kontrastı"),
        (axes[1, 1], "hair_density", "Kıl Yoğunluğu (piksel oranı)", "Dice vs Kıl Yoğunluğu"),
    ):
        annot_lines = []
        for ds in DATASETS:
            pair = df[df["dataset"] == ds][[col, "dice"]].dropna()
            rho, _ = spearmanr(pair[col], pair["dice"]) if len(pair) >= 3 else (float("nan"), float("nan"))
            annot_lines.append(f"{DATASET_LABELS[ds]}: ρ = {rho:.3f}")
            ax.scatter(
                pair[col],
                pair["dice"],
                s=22,
                alpha=0.55,
                color=DATASET_COLORS[ds],
                edgecolors="none",
                label=DATASET_LABELS[ds],
            )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Dice (CLAHE)")
        ax.set_ylim(-0.02, 1.03)
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.text(
            0.03,
            0.05,
            "\n".join(annot_lines),
            transform=ax.transAxes,
            va="bottom",
            ha="left",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.9),
        )

    fig.suptitle("Keşifsel Veri Analizi (EDA): PH2 vs ISIC 2017", fontsize=13.5, y=1.01)
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"\nKaydedildi: {out_path}")


def main() -> None:
    """Her iki veri seti için EDA çalıştırıp results/eda.csv ve figures/eda.png üretir."""
    frames = [_analyze_dataset(ds) for ds in DATASETS]
    df = pd.concat(frames, ignore_index=True)

    out_csv = config.RESULTS_DIR / "eda.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, float_format="%.6f")

    _print_summary(df)
    print(f"\nKaydedildi: {out_csv}")
    _plot_eda(df, config.FIGURES_DIR / "eda.png")


if __name__ == "__main__":
    main()
