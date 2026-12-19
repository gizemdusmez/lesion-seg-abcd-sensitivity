"""Segmentasyon hatasının (Dice) ABCD sapmasına (ΔABCD) duyarlılık analizi."""

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

try:
    from . import config
    from .abcd import compute_abcd
    from .data_loader import load_dataset
    from .evaluate import _read_binary_mask, compute_metrics
except ImportError:
    import config
    from abcd import compute_abcd
    from data_loader import load_dataset
    from evaluate import _read_binary_mask, compute_metrics

DATASETS = ("ph2", "isic2017")
INPUT_MODES = ("hairless", "clahe")
DICE_GROUPS = ("iyi", "orta", "kötü", "başarısız")
CORE_FEATURES = (
    ("A", "A_mean"),
    ("B", "B_irregularity"),
    ("C", "C_count"),
    ("D", "D_equiv"),
)
EXTRA_RAW_FEATURES = (
    "A1",
    "A2",
    "B_irregularity",
    "B_compactness",
    "C_count",
    *(f"color_{c}" for c in config.DERMOSCOPIC_COLOR_CENTERS),
    "D_equiv",
    "D_feret_max",
)


def _dice_group(dice: float) -> str:
    """Dice skorunu iyi / orta / kötü / başarısız grubuna atar."""
    if dice >= config.DICE_GOOD_THRESHOLD:
        return "iyi"
    if dice >= config.DICE_MEDIUM_THRESHOLD:
        return "orta"
    if dice >= config.DICE_FAIL_THRESHOLD:
        return "kötü"
    return "başarısız"


def _abs_and_rel_pct(pred_val: float, gt_val: float) -> Tuple[float, float]:
    """Mutlak fark ve göreli % sapma hesaplar (gt=0 veya NaN ise NaN)."""
    if np.isnan(pred_val) or np.isnan(gt_val):
        return float("nan"), float("nan")
    abs_diff = abs(pred_val - gt_val)
    rel_pct = (100.0 * abs_diff / abs(gt_val)) if abs(gt_val) > 0 else float("nan")
    return float(abs_diff), float(rel_pct)


def _rank_average(arr: np.ndarray) -> np.ndarray:
    """Eşit değerlere ortalama sıra atar (tie-aware rank)."""
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(len(arr), dtype=np.float64)
    i = 0
    while i < len(arr):
        j = i + 1
        while j < len(arr) and sorted_vals[j] == sorted_vals[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """NaN değerleri çift bazlı eleyerek Spearman (rho, p) döndürür."""
    valid = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[valid], y[valid]
    if len(xv) < 3:
        return float("nan"), float("nan")

    try:
        from scipy.stats import spearmanr

        rho, pval = spearmanr(xv, yv)
        return float(rho), float(pval)
    except ImportError:
        rx = _rank_average(xv)
        ry = _rank_average(yv)
        rx -= np.mean(rx)
        ry -= np.mean(ry)
        denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
        rho = float(np.sum(rx * ry) / denom) if denom > 0 else float("nan")
        return rho, float("nan")


def _write_csv(path: Path, fieldnames: List[str], rows: List[Dict]) -> None:
    """Sözlük listesini CSV dosyasına yazar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            formatted = {
                k: (f"{v:.6f}" if isinstance(v, float) and np.isfinite(v) else ("" if isinstance(v, float) else v))
                for k, v in row.items()
            }
            writer.writerow(formatted)


def _print_group_table(label: str, rows: List[Dict]) -> None:
    """Dice grupları için ortalama ve MEDYAN göreli % sapma tablosunu yazdırır."""
    print(f"\n[{label}] Dice Gruplarına Göre Göreli Sapma (%) — ortalama / medyan")
    header = f"{'Grup':10s} {'n':>4s} | " + " | ".join(f"{'Δ' + sh + ' ort/med':>17s}" for sh, _ in CORE_FEATURES)
    print(header)
    print("-" * len(header))

    for group in DICE_GROUPS:
        subset = [r for r in rows if r["dice_group"] == group]
        cells = []
        for short, _ in CORE_FEATURES:
            vals = np.array([r[f"d{short}_rel_pct"] for r in subset], dtype=np.float64)
            valid = vals[np.isfinite(vals)]
            cells.append(
                f"{np.mean(valid):7.2f} /{np.median(valid):7.2f}" if len(valid) > 0 else f"{'-':>17s}"
            )
        print(f"{group:10s} {len(subset):4d} | " + " | ".join(cells))


def _print_spearman_table(label: str, rows: List[Dict], title: str = "tüm örnekler") -> None:
    """Her Δ (mutlak ve göreli %) ile Dice arasındaki Spearman korelasyonunu yazdırır."""
    dice_arr = np.array([r["dice"] for r in rows], dtype=np.float64)
    print(f"\n[{label}] Dice ile Spearman Korelasyonu ({title}, n={len(rows)})")
    print(f"{'Özellik':14s} | {'ρ (mutlak)':>12s} {'p':>10s} | {'ρ (göreli %)':>12s} {'p':>10s}")
    print("-" * 68)

    for short, _ in CORE_FEATURES:
        abs_arr = np.array([r[f"d{short}_abs"] for r in rows], dtype=np.float64)
        rel_arr = np.array([r[f"d{short}_rel_pct"] for r in rows], dtype=np.float64)
        rho_a, p_a = _spearman_corr(dice_arr, abs_arr)
        rho_r, p_r = _spearman_corr(dice_arr, rel_arr)

        pa_str = f"{p_a:.3e}" if np.isfinite(p_a) else "n/a"
        pr_str = f"{p_r:.3e}" if np.isfinite(p_r) else "n/a"
        ra_str = f"{rho_a:12.4f}" if np.isfinite(rho_a) else f"{'nan':>12s}"
        rr_str = f"{rho_r:12.4f}" if np.isfinite(rho_r) else f"{'nan':>12s}"
        print(f"Δ{short:13s} | {ra_str} {pa_str:>10s} | {rr_str} {pr_str:>10s}")


def analyze_dataset(dataset: str, input_mode: str) -> Path:
    """Tek bir veri seti için ABCD duyarlılık analizini çalıştırır ve CSV'ye kaydeder."""
    mask_dir = config.MASKS_DIR / f"{dataset}_{input_mode}"
    if not mask_dir.is_dir():
        raise FileNotFoundError(
            f"Maske klasörü bulunamadı: {mask_dir} "
            f"(önce python src/segment.py --dataset {dataset} --input {input_mode} çalıştırın)"
        )

    samples = load_dataset(dataset)
    rows: List[Dict] = []
    missing = 0

    for sample_id, image_bgr, gt_mask in samples:
        pred_path = mask_dir / f"{sample_id}.png"
        if not pred_path.exists():
            missing += 1
            continue

        pred_mask = _read_binary_mask(pred_path)
        dice = compute_metrics(pred_mask, gt_mask)["dice"]
        gt_abcd = compute_abcd(image_bgr, gt_mask)
        pred_abcd = compute_abcd(image_bgr, pred_mask)

        row: Dict = {
            "id": sample_id,
            "dice": float(dice),
            "dice_group": _dice_group(float(dice)),
        }
        for short, key in CORE_FEATURES:
            gt_val = float(gt_abcd[key])
            pred_val = float(pred_abcd[key])
            abs_d, rel_d = _abs_and_rel_pct(pred_val, gt_val)
            row[f"{short}_gt"] = gt_val
            row[f"{short}_pred"] = pred_val
            row[f"d{short}_abs"] = abs_d
            row[f"d{short}_rel_pct"] = rel_d
        for key in EXTRA_RAW_FEATURES:
            row[f"{key}_gt"] = float(gt_abcd[key])
            row[f"{key}_pred"] = float(pred_abcd[key])
        rows.append(row)

    if missing:
        print(f"Uyarı [{dataset}_{input_mode}]: {missing} eksik maske atlandı.")
    if not rows:
        raise RuntimeError(f"Eşleşen maske bulunamadı: {mask_dir}")

    fieldnames = ["id", "dice", "dice_group"]
    for short, _ in CORE_FEATURES:
        fieldnames.extend([f"{short}_gt", f"{short}_pred", f"d{short}_abs", f"d{short}_rel_pct"])
    for key in EXTRA_RAW_FEATURES:
        fieldnames.extend([f"{key}_gt", f"{key}_pred"])

    out_csv = config.RESULTS_DIR / f"{dataset}_abcd.csv"
    _write_csv(out_csv, fieldnames, rows)

    label = f"{dataset}_{input_mode}"
    _print_group_table(label, rows)
    _print_spearman_table(label, rows)
    kept = [r for r in rows if r["dice"] >= config.DICE_FAIL_THRESHOLD]
    _print_spearman_table(label, kept, f"başarısızlar hariç, Dice ≥ {config.DICE_FAIL_THRESHOLD}")
    print(f"\nKaydedildi: {out_csv}")
    return out_csv


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ABCD duyarlılık analizi.")
    parser.add_argument(
        "--dataset", default="ph2", choices=list(DATASETS), help="Veri seti adı."
    )
    parser.add_argument(
        "--input",
        dest="input_mode",
        default="clahe",
        choices=list(INPUT_MODES),
        help="Segmentasyon girdisi (varsayılan: clahe).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Her iki veri seti (ph2 ve isic2017) için çalıştır.",
    )
    args = parser.parse_args()

    targets = DATASETS if args.all else (args.dataset,)
    for ds in targets:
        analyze_dataset(ds, args.input_mode)
