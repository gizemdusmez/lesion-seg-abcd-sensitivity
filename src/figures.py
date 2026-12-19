"""Rapor ve README için tüm görselleştirmeleri figures/ altına üretir."""

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

try:
    from . import config
    from .data_loader import _iter_isic2017_paths, _iter_ph2_paths, _read_sample, load_dataset
    from .evaluate import _read_binary_mask
    from .preprocess import apply_clahe, remove_hair
    from .segment import (
        _fill_holes,
        _select_central_component,
        _sticker_exclude_mask,
        _vignette_exclude_mask,
    )
    from .sensitivity import DICE_GROUPS, _spearman_corr
except ImportError:
    import config
    from data_loader import _iter_isic2017_paths, _iter_ph2_paths, _read_sample, load_dataset
    from evaluate import _read_binary_mask
    from preprocess import apply_clahe, remove_hair
    from segment import (
        _fill_holes,
        _select_central_component,
        _sticker_exclude_mask,
        _vignette_exclude_mask,
    )
    from sensitivity import DICE_GROUPS, _spearman_corr

DATASETS = ("ph2", "isic2017")
DATASET_LABELS = {"ph2": "PH2", "isic2017": "ISIC 2017"}
DATASET_COLORS = {"ph2": "#1f77b4", "isic2017": "#e67e22"}
INPUT_LABELS = {"hairless": "Kılsız (DullRazor)", "clahe": "Kılsız + CLAHE"}
INPUT_COLORS = {"hairless": "#4c72b0", "clahe": "#dd8452"}
DELTA_FEATURES = (
    ("dA_rel_pct", "ΔA"),
    ("dB_rel_pct", "ΔB"),
    ("dC_rel_pct", "ΔC"),
    ("dD_rel_pct", "ΔD"),
)
LOG_ZERO_FLOOR = 0.1


def _setup_style() -> None:
    """Okunaklı ve tutarlı matplotlib stilini ayarlar."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save_fig(fig: plt.Figure, filename: str) -> Path:
    """Figürü config.FIGURE_DPI ile figures/ klasörüne kaydedip kapatır."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.FIGURES_DIR / filename
    fig.savefig(out_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Kaydedildi: {out_path}")
    return out_path


def _parse_float(val: str) -> float:
    """CSV metnini float veya NaN'a dönüştürür."""
    val = (val or "").strip()
    return float(val) if val else float("nan")


def _read_abcd_csv(dataset: str) -> List[Dict]:
    """results/{dataset}_abcd.csv dosyasını okur."""
    path = config.RESULTS_DIR / f"{dataset}_abcd.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Bulunamadı: {path} (önce python src/sensitivity.py --dataset {dataset} çalıştırın)"
        )
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            row: Dict = {"id": raw["id"], "dice_group": raw["dice_group"]}
            row["dice"] = _parse_float(raw["dice"])
            for col, _ in DELTA_FEATURES:
                row[col] = _parse_float(raw[col])
            rows.append(row)
    return rows


def _read_seg_summary() -> List[Dict]:
    """results/seg_summary.csv dosyasını okur."""
    path = config.RESULTS_DIR / "seg_summary.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Bulunamadı: {path} (önce python src/evaluate.py --all çalıştırın)"
        )
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            rows.append(
                {
                    "dataset": raw["dataset"],
                    "input": raw["input"],
                    "dice_mean": _parse_float(raw["dice_mean"]),
                    "dice_std": _parse_float(raw["dice_std"]),
                }
            )
    return rows


def _load_samples_by_ids(dataset: str, target_ids: List[str]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Tüm veri setini yüklemeden yalnızca istenen ID'lere ait örnekleri okur."""
    if dataset == "ph2":
        pairs = _iter_ph2_paths()
        max_side: Optional[int] = None
    else:
        pairs = _iter_isic2017_paths()
        max_side = config.MAX_SIDE

    wanted = set(target_ids)
    loaded: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for sample_id, img_path, mask_path in pairs:
        if sample_id in wanted:
            _, img, mask = _read_sample(sample_id, img_path, mask_path, max_side)
            loaded[sample_id] = (img, mask)
    return loaded


def _draw_contour_overlay(
    image_bgr: np.ndarray, mask_bin: np.ndarray, color_bgr: Tuple[int, int, int], thickness: int = 2
) -> np.ndarray:
    """Görüntü üzerine maske dış konturunu çizer."""
    out = image_bgr.copy()
    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        cv2.drawContours(out, contours, -1, color_bgr, thickness)
    return out


def make_pipeline_figure() -> Path:
    """1. Tek PH2 görüntüsünde adım adım segmentasyon akışını çizer."""
    samples = load_dataset("ph2", limit=1)
    if not samples:
        raise RuntimeError("PH2 veri setinde örnek bulunamadı.")
    sample_id, orig, _ = samples[0]

    hairless = remove_hair(orig)
    enhanced = apply_clahe(hairless)

    exclude = _sticker_exclude_mask(enhanced) | _vignette_exclude_mask(enhanced)
    valid_mask = ~exclude
    blue = enhanced[:, :, 0]
    k_blur = config.BLUR_KERNEL_SIZE
    blue_blur = cv2.GaussianBlur(blue, (k_blur, k_blur), 0)
    otsu_thresh, _ = cv2.threshold(
        blue_blur[valid_mask].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    _, otsu_mask = cv2.threshold(blue_blur, otsu_thresh, 255, cv2.THRESH_BINARY_INV)
    otsu_mask[exclude] = 0

    open_k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (config.MORPH_OPEN_KERNEL_SIZE, config.MORPH_OPEN_KERNEL_SIZE)
    )
    close_k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (config.MORPH_CLOSE_KERNEL_SIZE, config.MORPH_CLOSE_KERNEL_SIZE)
    )
    morph = cv2.morphologyEx(otsu_mask, cv2.MORPH_OPEN, open_k)
    morph = cv2.morphologyEx(morph, cv2.MORPH_CLOSE, close_k)
    morph = _fill_holes(morph)

    final_mask = _select_central_component(morph)
    contour_img = _draw_contour_overlay(orig, final_mask, (0, 255, 0), thickness=2)

    panels = [
        ("1. Orijinal", orig, False),
        ("2. Kılsız (DullRazor)", hairless, False),
        ("3. CLAHE (LAB L)", enhanced, False),
        ("4. Otsu Eşikleme", otsu_mask, True),
        ("5. Morfoloji + Doldurma", morph, True),
        ("6. Sonuç (Kontur)", contour_img, False),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13, 8.2))
    for ax, (title, img, is_gray) in zip(axes.flat, panels):
        if is_gray:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(f"Segmentasyon Akışı — PH2 ({sample_id})", fontsize=14, y=0.99)
    plt.tight_layout()
    return _save_fig(fig, "pipeline.png")


def make_examples_figure(abcd_data: Dict[str, List[Dict]], input_mode: str) -> Path:
    """2. Her veri setinden 1 iyi ve 1 kötü örnek (kontur karşılaştırması) çizer."""
    fig, axes = plt.subplots(4, 2, figsize=(8.5, 14.5))

    row_idx = 0
    for ds in DATASETS:
        rows = [r for r in abcd_data[ds] if np.isfinite(r["dice"])]
        if not rows:
            continue
        good = max(rows, key=lambda r: r["dice"])
        bad = min(rows, key=lambda r: r["dice"])
        loaded = _load_samples_by_ids(ds, [good["id"], bad["id"]])
        mask_dir = config.MASKS_DIR / f"{ds}_{input_mode}"

        for tag, rec in (("İyi", good), ("Kötü", bad)):
            if rec["id"] not in loaded:
                continue
            orig_bgr, gt_mask = loaded[rec["id"]]
            pred_path = mask_dir / f"{rec['id']}.png"
            pred_mask = _read_binary_mask(pred_path) if pred_path.exists() else np.zeros_like(gt_mask)

            overlay = _draw_contour_overlay(orig_bgr, gt_mask, (0, 0, 255), thickness=2)
            overlay = _draw_contour_overlay(overlay, pred_mask, (0, 255, 0), thickness=2)

            ax_orig, ax_cmp = axes[row_idx, 0], axes[row_idx, 1]
            ax_orig.imshow(cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB))
            ax_orig.set_ylabel(f"{DATASET_LABELS[ds]} — {tag}\n({rec['id']})", fontsize=10)
            ax_orig.set_xticks([])
            ax_orig.set_yticks([])

            ax_cmp.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
            ax_cmp.set_title(f"Dice = {rec['dice']:.3f}", fontsize=11)
            ax_cmp.set_xticks([])
            ax_cmp.set_yticks([])
            if row_idx == 0:
                ax_orig.set_title("Orijinal", fontsize=11)
            row_idx += 1

    legend_items = [
        Line2D([0], [0], color="#00cc00", lw=2.5, label="Tahmin Maskesi"),
        Line2D([0], [0], color="#dd0000", lw=2.5, label="Uzman Maskesi"),
    ]
    fig.legend(handles=legend_items, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.01))
    plt.tight_layout(rect=(0, 0, 1, 0.98))
    return _save_fig(fig, "examples.png")


def make_sensitivity_scatter_figure(abcd_data: Dict[str, List[Dict]]) -> Path:
    """3. Dice vs göreli ΔA/ΔB/ΔC/ΔD (log ölçek) 2×2 saçılım grafiği çizer."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9))

    for ax, (col, label) in zip(axes.flat, DELTA_FEATURES):
        annot_lines: List[str] = []
        for ds in DATASETS:
            rows = abcd_data[ds]
            dice = np.array([r["dice"] for r in rows], dtype=np.float64)
            rel = np.array([r[col] for r in rows], dtype=np.float64)

            rho, _ = _spearman_corr(dice, rel)
            rho_str = f"{rho:.3f}" if np.isfinite(rho) else "n/a"
            annot_lines.append(f"{DATASET_LABELS[ds]}: ρ = {rho_str}")

            valid = np.isfinite(dice) & np.isfinite(rel)
            y_plot = np.where(rel[valid] > 0, rel[valid], LOG_ZERO_FLOOR)
            ax.scatter(
                dice[valid],
                y_plot,
                s=22,
                alpha=0.55,
                color=DATASET_COLORS[ds],
                edgecolors="none",
                label=DATASET_LABELS[ds],
            )

        ax.set_yscale("log")
        ax.set_xlim(-0.02, 1.03)
        ax.set_ylim(bottom=LOG_ZERO_FLOOR * 0.7)
        ax.set_title(f"Dice vs Göreli {label} (%)")
        ax.set_xlabel("Dice")
        ax.set_ylabel(f"Göreli {label} Sapması (%)")
        ax.grid(True, which="major", linestyle="--", alpha=0.35)
        ax.text(
            0.03,
            0.95,
            "\n".join(annot_lines),
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.9),
        )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.98))
    fig.suptitle(
        f"Segmentasyon Hatasının ABCD Sapmasına Etkisi (0% değerler {LOG_ZERO_FLOOR} çizgisinde)",
        fontsize=13,
        y=1.02,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.94))
    return _save_fig(fig, "sensitivity_scatter.png")


def make_group_bars_figure(abcd_data: Dict[str, List[Dict]]) -> Path:
    """4. iyi/orta/kötü Dice grupları için ΔA–ΔD ortalama göreli sapma çubuklarını çizer."""
    group_titles = {
        "iyi": f"İyi (Dice ≥ {config.DICE_GOOD_THRESHOLD:.2f})",
        "orta": f"Orta ({config.DICE_MEDIUM_THRESHOLD:.2f} ≤ Dice < {config.DICE_GOOD_THRESHOLD:.2f})",
        "kötü": f"Kötü (Dice < {config.DICE_MEDIUM_THRESHOLD:.2f})",
    }
    x = np.arange(len(DELTA_FEATURES))
    width = 0.36

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True)
    for ax, group in zip(axes, DICE_GROUPS):
        for idx, ds in enumerate(DATASETS):
            subset = [r for r in abcd_data[ds] if r["dice_group"] == group]
            means = []
            for col, _ in DELTA_FEATURES:
                vals = np.array([r[col] for r in subset], dtype=np.float64)
                valid = vals[np.isfinite(vals)]
                means.append(float(np.mean(valid)) if len(valid) > 0 else 0.0)

            offset = (idx - 0.5) * width
            bars = ax.bar(
                x + offset,
                means,
                width=width,
                color=DATASET_COLORS[ds],
                label=DATASET_LABELS[ds],
            )
            for bar, val in zip(bars, means):
                if val > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        val,
                        f"{val:.0f}",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )

        ax.set_xticks(x)
        ax.set_xticklabels([label for _, label in DELTA_FEATURES])
        ax.set_title(group_titles[group])
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)

    axes[0].set_ylabel("Ortalama Göreli Sapma (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.96))
    fig.suptitle("Dice Gruplarına Göre Ortalama Göreli ABCD Sapmaları", fontsize=13, y=1.02)
    plt.tight_layout(rect=(0, 0, 1, 0.90))
    return _save_fig(fig, "group_bars.png")


def make_dice_hist_figure(abcd_data: Dict[str, List[Dict]]) -> Path:
    """5. PH2 ve ISIC 2017 Dice dağılım histogramını çizer."""
    bins = np.linspace(0.0, 1.0, 21)
    fig, ax = plt.subplots(figsize=(8.5, 5))

    for ds in DATASETS:
        vals = np.array([r["dice"] for r in abcd_data[ds]], dtype=np.float64)
        valid = vals[np.isfinite(vals)]
        med = float(np.median(valid)) if len(valid) > 0 else float("nan")
        ax.hist(
            valid,
            bins=bins,
            alpha=0.55,
            color=DATASET_COLORS[ds],
            edgecolor="white",
            label=f"{DATASET_LABELS[ds]} (n={len(valid)}, medyan={med:.3f})",
        )

    ax.axvline(config.DICE_MEDIUM_THRESHOLD, color="#555555", linestyle="--", lw=1.2)
    ax.axvline(config.DICE_GOOD_THRESHOLD, color="#555555", linestyle="--", lw=1.2)
    ylim_top = ax.get_ylim()[1]
    ax.text(config.DICE_MEDIUM_THRESHOLD, ylim_top * 0.96, "0.70", ha="right", va="top", fontsize=9, color="#444444")
    ax.text(config.DICE_GOOD_THRESHOLD, ylim_top * 0.96, "0.85", ha="right", va="top", fontsize=9, color="#444444")

    ax.set_xlabel("Dice Benzerlik Katsayısı")
    ax.set_ylabel("Görüntü Sayısı")
    ax.set_title("Dice Dağılımı: PH2 vs ISIC 2017")
    ax.legend(frameon=False)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    return _save_fig(fig, "dice_hist.png")


def make_ablation_figure() -> Path:
    """6. seg_summary.csv dosyasından hairless vs clahe Dice çubuklarını çizer."""
    summary_rows = _read_seg_summary()
    lookup = {(r["dataset"], r["input"]): (r["dice_mean"], r["dice_std"]) for r in summary_rows}

    x = np.arange(len(DATASETS))
    width = 0.34
    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    for idx, inp in enumerate(("hairless", "clahe")):
        means = [lookup.get((ds, inp), (0.0, 0.0))[0] for ds in DATASETS]
        stds = [lookup.get((ds, inp), (0.0, 0.0))[1] for ds in DATASETS]
        offset = (idx - 0.5) * width
        bars = ax.bar(
            x + offset,
            means,
            width=width,
            yerr=stds,
            capsize=5,
            color=INPUT_COLORS[inp],
            label=INPUT_LABELS[inp],
        )
        for bar, mean, std in zip(bars, means, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(mean + std + 0.02, 1.02),
                f"{mean:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_LABELS[ds] for ds in DATASETS])
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Ortalama Dice (± std)")
    ax.set_title("Ön İşleme Ablasyonu: Kılsız vs Kılsız + CLAHE")
    ax.legend(frameon=False)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    return _save_fig(fig, "ablation.png")


def generate_all(input_mode: str) -> None:
    """Tüm 6 rapor figürünü sırayla üretir."""
    _setup_style()

    try:
        make_pipeline_figure()
    except Exception as exc:
        print(f"Atlandı [pipeline.png]: {exc}")

    abcd_data: Dict[str, List[Dict]] = {}
    for ds in DATASETS:
        try:
            abcd_data[ds] = _read_abcd_csv(ds)
        except FileNotFoundError as exc:
            print(f"Uyarı: {exc}")

    if len(abcd_data) == len(DATASETS):
        for fn, name in (
            (lambda: make_examples_figure(abcd_data, input_mode), "examples.png"),
            (lambda: make_sensitivity_scatter_figure(abcd_data), "sensitivity_scatter.png"),
            (lambda: make_group_bars_figure(abcd_data), "group_bars.png"),
            (lambda: make_dice_hist_figure(abcd_data), "dice_hist.png"),
        ):
            try:
                fn()
            except Exception as exc:
                print(f"Atlandı [{name}]: {exc}")
    else:
        print("Atlandı [examples/scatter/group_bars/dice_hist]: her iki *_abcd.csv gerekli.")

    try:
        make_ablation_figure()
    except Exception as exc:
        print(f"Atlandı [ablation.png]: {exc}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rapor görsellerini (figures/) üretir.")
    parser.add_argument(
        "--input",
        dest="input_mode",
        default="clahe",
        choices=["hairless", "clahe"],
        help="examples.png için kullanılacak maske girdisi (varsayılan: clahe).",
    )
    args = parser.parse_args()
    generate_all(args.input_mode)
