"""Segmentasyon maskelerini uzman maskeleriyle karşılaştırıp metrikleri kaydeder."""

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from . import config
    from .data_loader import Sample, load_dataset
except ImportError:
    import config
    from data_loader import Sample, load_dataset

METRICS = ("dice", "jaccard", "sensitivity", "specificity", "accuracy")
DATASETS = ("ph2", "isic2017")
INPUT_MODES = ("hairless", "clahe")


def compute_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray) -> Dict[str, float]:
    """İkili (0/1) tahmin ve uzman maskesi için 5 segmentasyon metriği hesaplar."""
    if pred_bin.shape != gt_bin.shape:
        raise ValueError(f"Maske boyutları uyuşmuyor: pred={pred_bin.shape}, gt={gt_bin.shape}")

    pred = pred_bin.astype(bool)
    gt = gt_bin.astype(bool)

    tp = float(np.sum(pred & gt))
    tn = float(np.sum(~pred & ~gt))
    fp = float(np.sum(pred & ~gt))
    fn = float(np.sum(~pred & gt))

    dice_den = 2.0 * tp + fp + fn
    jac_den = tp + fp + fn
    sens_den = tp + fn
    spec_den = tn + fp
    total = tp + tn + fp + fn

    return {
        "dice": (2.0 * tp / dice_den) if dice_den > 0 else 1.0,
        "jaccard": (tp / jac_den) if jac_den > 0 else 1.0,
        "sensitivity": (tp / sens_den) if sens_den > 0 else (1.0 if fp == 0 else 0.0),
        "specificity": (tn / spec_den) if spec_den > 0 else (1.0 if fn == 0 else 0.0),
        "accuracy": ((tp + tn) / total) if total > 0 else 0.0,
    }


def _read_binary_mask(path: Path) -> np.ndarray:
    """PNG maskeyi okuyup 0/1 uint8 diziye dönüştürür."""
    raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise FileNotFoundError(f"Maske okunamadı: {path}")
    threshold = 127 if raw.max() > 1 else 0
    return (raw > threshold).astype(np.uint8)


def _summarize(rows: List[Dict[str, float]]) -> Dict[str, float]:
    """Her metrik için ortalama, std ve medyan değerlerini döndürür."""
    summary: Dict[str, float] = {"n": len(rows)}
    for m in METRICS:
        vals = np.array([r[m] for r in rows], dtype=np.float64)
        summary[f"{m}_mean"] = float(np.mean(vals))
        summary[f"{m}_std"] = float(np.std(vals))
        summary[f"{m}_median"] = float(np.median(vals))
    return summary


def _print_stats(label: str, summary: Dict[str, float]) -> None:
    """Tek bir kombinasyonun ortalama ± std ve medyan sonuçlarını yazdırır."""
    print(f"\n[{label}] (n={int(summary['n'])})")
    for m in METRICS:
        print(
            f"  {m:11s}: {summary[f'{m}_mean']:.4f} ± {summary[f'{m}_std']:.4f} "
            f"(medyan: {summary[f'{m}_median']:.4f})"
        )


def _write_csv(path: Path, fieldnames: List[str], rows: List[Dict]) -> None:
    """Sözlük listesini CSV dosyasına yazar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            formatted = {
                k: f"{v:.6f}" if isinstance(v, float) else v
                for k, v in row.items()
            }
            writer.writerow(formatted)


def evaluate_combination(
    dataset: str, input_mode: str, samples: Optional[List[Sample]] = None
) -> Tuple[Dict[str, float], Path]:
    """Bir (dataset, input) kombinasyonunu değerlendirip CSV'ye kaydeder."""
    mask_dir = config.MASKS_DIR / f"{dataset}_{input_mode}"
    if not mask_dir.is_dir():
        raise FileNotFoundError(
            f"Maske klasörü bulunamadı: {mask_dir} "
            f"(önce python src/segment.py --dataset {dataset} --input {input_mode} çalıştırın)"
        )

    if samples is None:
        samples = load_dataset(dataset)

    rows: List[Dict] = []
    missing = 0
    for sample_id, _, gt_mask in samples:
        pred_path = mask_dir / f"{sample_id}.png"
        if not pred_path.exists():
            missing += 1
            continue
        pred_mask = _read_binary_mask(pred_path)
        scores = compute_metrics(pred_mask, gt_mask)
        rows.append({"id": sample_id, **scores})

    if missing:
        print(f"Uyarı [{dataset}_{input_mode}]: {missing} eksik maske atlandı.")
    if not rows:
        raise RuntimeError(f"Eşleşen maske bulunamadı: {mask_dir}")

    out_csv = config.RESULTS_DIR / f"{dataset}_{input_mode}_seg_metrics.csv"
    _write_csv(out_csv, ["id", *METRICS], rows)

    summary = _summarize(rows)
    _print_stats(f"{dataset}_{input_mode}", summary)
    print(f"  Kaydedildi: {out_csv}")
    return summary, out_csv


def evaluate_all() -> Path:
    """4 kombinasyonu (ph2/isic2017 × hairless/clahe) tek tabloda özetler."""
    summary_rows: List[Dict] = []
    for ds in DATASETS:
        samples = load_dataset(ds)
        for inp in INPUT_MODES:
            try:
                stats, _ = evaluate_combination(ds, inp, samples=samples)
            except FileNotFoundError as exc:
                print(f"Atlandı [{ds}_{inp}]: {exc}")
                continue
            summary_rows.append({"dataset": ds, "input": inp, **stats})

    if not summary_rows:
        raise RuntimeError("Hiçbir kombinasyon için maske klasörü bulunamadı.")

    stat_cols = [
        f"{m}_{s}" for m in METRICS for s in ("mean", "std", "median")
    ]
    summary_csv = config.RESULTS_DIR / "seg_summary.csv"
    _write_csv(summary_csv, ["dataset", "input", "n", *stat_cols], summary_rows)

    print("\n=== Özet Tablo ===")
    header = (
        f"{'dataset':8s} {'input':8s} {'n':>4s} | "
        f"{'Dice (ort±std / med)':>22s} | {'Jaccard':>15s} | "
        f"{'Sens':>15s} | {'Spec':>15s} | {'Acc':>15s}"
    )
    print(header)
    print("-" * len(header))
    for r in summary_rows:
        print(
            f"{r['dataset']:8s} {r['input']:8s} {int(r['n']):4d} | "
            f"{r['dice_mean']:.4f}±{r['dice_std']:.4f}/{r['dice_median']:.4f} | "
            f"{r['jaccard_mean']:.4f}±{r['jaccard_std']:.4f} | "
            f"{r['sensitivity_mean']:.4f}±{r['sensitivity_std']:.4f} | "
            f"{r['specificity_mean']:.4f}±{r['specificity_std']:.4f} | "
            f"{r['accuracy_mean']:.4f}±{r['accuracy_std']:.4f}"
        )
    print(f"\nKaydedildi: {summary_csv}")
    return summary_csv


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Segmentasyon değerlendirme.")
    parser.add_argument(
        "--dataset", default="ph2", choices=list(DATASETS), help="Veri seti adı."
    )
    parser.add_argument(
        "--input",
        dest="input_mode",
        default="hairless",
        choices=list(INPUT_MODES),
        help="Ön işleme girdisi.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Tüm 4 kombinasyonu (ph2/isic2017 × hairless/clahe) özetle.",
    )
    args = parser.parse_args()

    if args.all:
        evaluate_all()
    else:
        evaluate_combination(args.dataset, args.input_mode)
