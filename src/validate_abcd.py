"""PH2 klinik Asymmetry ve Colors etiketleriyle ABCD özellik doğrulaması."""

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr

try:
    from . import config
except ImportError:
    import config

COLOR_CODE_MAP = {
    1: "white",
    2: "red",
    3: "light_brown",
    4: "dark_brown",
    5: "blue_gray",
    6: "black",
}
COLOR_TR_LABELS = {
    "white": "Beyaz",
    "red": "Kırmızı",
    "light_brown": "Açık Kahve",
    "dark_brown": "Koyu Kahve",
    "blue_gray": "Mavi-Gri",
    "black": "Siyah",
}
ASYM_LABELS = {
    0: "0: Simetrik",
    1: "1: Tek eksen",
    2: "2: İki eksen",
}
MASK_TYPES = (("gt", "Uzman Maskesi", "#1f77b4"), ("pred", "Tahmin Maskesi", "#e67e22"))


def load_ph2_clinical_abcd(path: Path = config.PH2_LABELS_FILE) -> pd.DataFrame:
    """PH2_dataset.txt içinden Asymmetry (0/1/2) ve Colors (1..6) etiketlerini ayrıştırır."""
    if not path.exists():
        raise FileNotFoundError(f"Etiket dosyası bulunamadı: {path}")

    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped.startswith("||"):
                continue
            parts = [p.strip() for p in stripped.split("||")]
            if len(parts) < 6 or not parts[1].startswith("IMD"):
                continue

            sample_id = parts[1]
            criteria = [c.strip() for c in parts[4].split("|")]
            if not criteria or criteria[0] not in {"0", "1", "2"}:
                continue
            asymmetry = int(criteria[0])

            color_codes = {int(tok) for tok in parts[5].split() if tok.isdigit() and int(tok) in COLOR_CODE_MAP}
            row: Dict = {
                "id": sample_id,
                "expert_asymmetry": asymmetry,
                "expert_color_count": len(color_codes),
            }
            for code, cname in COLOR_CODE_MAP.items():
                row[f"expert_has_{cname}"] = int(code in color_codes)
            rows.append(row)

    return pd.DataFrame(rows)


def _validate_all(df: pd.DataFrame) -> pd.DataFrame:
    """Uzman (_gt) ve tahmin (_pred) maske özellikleri için A ve C doğrulama metriklerini hesaplar."""
    records: List[Dict] = []

    for suffix, label, _ in MASK_TYPES:
        # --- A: Asimetri ---
        a_col = f"A_{suffix}"
        sub_a = df[["expert_asymmetry", a_col]].dropna()
        rho_a, p_rho_a = spearmanr(sub_a["expert_asymmetry"], sub_a[a_col])
        groups = [
            sub_a[sub_a["expert_asymmetry"] == cls][a_col].to_numpy()
            for cls in (0, 1, 2)
        ]
        kw_stat, kw_p = kruskal(*groups)

        records.append(
            {
                "section": "A",
                "mask_type": suffix,
                "metric": "spearman_rho",
                "value": float(rho_a),
                "p_value": float(p_rho_a),
                "n": len(sub_a),
            }
        )
        records.append(
            {
                "section": "A",
                "mask_type": suffix,
                "metric": "kruskal_H",
                "value": float(kw_stat),
                "p_value": float(kw_p),
                "n": len(sub_a),
            }
        )
        for cls, vals in zip((0, 1, 2), groups):
            records.append(
                {
                    "section": "A",
                    "mask_type": suffix,
                    "metric": f"class_{cls}_median",
                    "value": float(np.median(vals)),
                    "p_value": float("nan"),
                    "n": len(vals),
                }
            )

        # --- C: Renk sayısı ---
        c_col = f"C_{suffix}"
        sub_c = df[["expert_color_count", c_col]].dropna()
        pred_c = np.rint(sub_c[c_col].to_numpy(dtype=np.float64)).astype(int)
        exp_c = sub_c["expert_color_count"].to_numpy(dtype=int)

        rho_c, p_rho_c = spearmanr(exp_c, pred_c)
        exact_acc = float(np.mean(pred_c == exp_c))
        within1_acc = float(np.mean(np.abs(pred_c - exp_c) <= 1))

        records.extend(
            [
                {
                    "section": "C_count",
                    "mask_type": suffix,
                    "metric": "spearman_rho",
                    "value": float(rho_c),
                    "p_value": float(p_rho_c),
                    "n": len(sub_c),
                },
                {
                    "section": "C_count",
                    "mask_type": suffix,
                    "metric": "exact_match",
                    "value": exact_acc,
                    "p_value": float("nan"),
                    "n": len(sub_c),
                },
                {
                    "section": "C_count",
                    "mask_type": suffix,
                    "metric": "within_1_match",
                    "value": within1_acc,
                    "p_value": float("nan"),
                    "n": len(sub_c),
                },
            ]
        )

        # --- C: Renk bazlı var/yok uyumu (accuracy) ---
        for cname in COLOR_CODE_MAP.values():
            ratio_col = f"color_{cname}_{suffix}"
            exp_col = f"expert_has_{cname}"
            sub_col = df[[exp_col, ratio_col]].dropna()
            pred_has = (sub_col[ratio_col].to_numpy(dtype=np.float64) > config.COLOR_RATIO_THRESHOLD).astype(int)
            exp_has = sub_col[exp_col].to_numpy(dtype=int)
            acc = float(np.mean(pred_has == exp_has))
            records.append(
                {
                    "section": "C_color",
                    "mask_type": suffix,
                    "metric": f"acc_{cname}",
                    "value": acc,
                    "p_value": float("nan"),
                    "n": len(sub_col),
                }
            )

    return pd.DataFrame(records)


def _print_summary(res_df: pd.DataFrame) -> None:
    """Doğrulama metriklerini okunaklı terminal tabloları olarak yazdırır."""
    print("\n=== A: Asimetri Doğrulaması (A_mean vs Uzman Asymmetry 0/1/2) ===")
    print(f"{'Maske':15s} {'n':>4s} | {'Spearman ρ':>11s} {'p':>10s} | {'Kruskal H':>10s} {'p':>10s} | {'Med(0/1/2)':>19s}")
    print("-" * 92)
    for suffix, label, _ in MASK_TYPES:
        s = res_df[(res_df["section"] == "A") & (res_df["mask_type"] == suffix)].set_index("metric")
        meds = f"{s.loc['class_0_median','value']:.3f}/{s.loc['class_1_median','value']:.3f}/{s.loc['class_2_median','value']:.3f}"
        print(
            f"{label:15s} {int(s.loc['spearman_rho','n']):4d} | "
            f"{s.loc['spearman_rho','value']:11.4f} {s.loc['spearman_rho','p_value']:10.2e} | "
            f"{s.loc['kruskal_H','value']:10.3f} {s.loc['kruskal_H','p_value']:10.2e} | "
            f"{meds:>19s}"
        )

    print("\n=== C: Renk Sayısı Doğrulaması (C_count vs Uzman Renk Sayısı) ===")
    print(f"{'Maske':15s} {'n':>4s} | {'Spearman ρ':>11s} {'p':>10s} | {'Tam Eşl. (%)':>13s} | {'±1 Eşl. (%)':>12s}")
    print("-" * 78)
    for suffix, label, _ in MASK_TYPES:
        s = res_df[(res_df["section"] == "C_count") & (res_df["mask_type"] == suffix)].set_index("metric")
        print(
            f"{label:15s} {int(s.loc['spearman_rho','n']):4d} | "
            f"{s.loc['spearman_rho','value']:11.4f} {s.loc['spearman_rho','p_value']:10.2e} | "
            f"{100*s.loc['exact_match','value']:13.1f} | "
            f"{100*s.loc['within_1_match','value']:12.1f}"
        )

    print("\n=== C: Renk Bazlı Var/Yok Uyumu (Accuracy %) ===")
    print(f"{'Renk':14s} | {'Uzman Maskesi':>14s} | {'Tahmin Maskesi':>14s}")
    print("-" * 48)
    for cname in COLOR_CODE_MAP.values():
        m_name = f"acc_{cname}"
        gt_acc = float(
            res_df[(res_df["section"] == "C_color") & (res_df["mask_type"] == "gt") & (res_df["metric"] == m_name)]["value"].iloc[0]
        )
        pr_acc = float(
            res_df[(res_df["section"] == "C_color") & (res_df["mask_type"] == "pred") & (res_df["metric"] == m_name)]["value"].iloc[0]
        )
        print(f"{COLOR_TR_LABELS[cname]:14s} | {100*gt_acc:13.1f}% | {100*pr_acc:13.1f}%")


def _plot_validation(df: pd.DataFrame, res_df: pd.DataFrame, out_path: Path) -> None:
    """2×2 doğrulama grafiği: A boxplotları, C_count uyumu ve renk bazlı accuracy."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2))

    # Üst satır: A_mean boxplot (gt ve pred)
    for ax, (suffix, label, color) in zip(axes[0], MASK_TYPES):
        a_col = f"A_{suffix}"
        sub = df[["expert_asymmetry", a_col]].dropna()
        data = [sub[sub["expert_asymmetry"] == cls][a_col].to_numpy() for cls in (0, 1, 2)]
        bp = ax.boxplot(data, tick_labels=[ASYM_LABELS[c] for c in (0, 1, 2)], patch_artist=True)
        for patch in bp["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.65)

        s = res_df[(res_df["section"] == "A") & (res_df["mask_type"] == suffix)].set_index("metric")
        rho = s.loc["spearman_rho", "value"]
        kw_p = s.loc["kruskal_H", "p_value"]
        ax.set_title(f"Asimetri ({label})")
        ax.set_ylabel("A_mean")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.text(
            0.03,
            0.95,
            f"Spearman ρ = {rho:.3f}\nKruskal-Wallis p = {kw_p:.2e}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.9),
        )

    # Alt sol: C_count tam ve ±1 eşleşme
    ax_c = axes[1, 0]
    match_metrics = [("exact_match", "Tam Eşleşme"), ("within_1_match", "±1 Eşleşme")]
    x = np.arange(len(match_metrics))
    w = 0.34
    rho_lines = []
    for idx, (suffix, label, color) in enumerate(MASK_TYPES):
        s = res_df[(res_df["section"] == "C_count") & (res_df["mask_type"] == suffix)].set_index("metric")
        vals = [100.0 * s.loc[m, "value"] for m, _ in match_metrics]
        rho_lines.append(f"{label}: ρ = {s.loc['spearman_rho', 'value']:.3f}")
        bars = ax_c.bar(x + (idx - 0.5) * w, vals, width=w, color=color, label=label)
        for bar, val in zip(bars, vals):
            ax_c.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([lbl for _, lbl in match_metrics])
    ax_c.set_ylim(0, 112)
    ax_c.set_ylabel("Oran (%)")
    ax_c.set_title("Renk Sayısı (C_count) Eşleşmesi")
    ax_c.legend(frameon=False, loc="upper left")
    ax_c.text(
        0.97,
        0.95,
        "\n".join(rho_lines),
        transform=ax_c.transAxes,
        va="top",
        ha="right",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.9),
    )
    ax_c.grid(True, axis="y", linestyle="--", alpha=0.35)

    # Alt sağ: renk bazlı var/yok accuracy
    ax_col = axes[1, 1]
    cnames = list(COLOR_CODE_MAP.values())
    xc = np.arange(len(cnames))
    for idx, (suffix, label, color) in enumerate(MASK_TYPES):
        s = res_df[(res_df["section"] == "C_color") & (res_df["mask_type"] == suffix)].set_index("metric")
        vals = [100.0 * s.loc[f"acc_{c}", "value"] for c in cnames]
        bars = ax_col.bar(xc + (idx - 0.5) * w, vals, width=w, color=color, label=label)
        for bar, val in zip(bars, vals):
            ax_col.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.2,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax_col.set_xticks(xc)
    ax_col.set_xticklabels([COLOR_TR_LABELS[c] for c in cnames], rotation=20, ha="right")
    ax_col.set_ylim(0, 112)
    ax_col.set_ylabel("Accuracy (%)")
    ax_col.set_title("Renk Bazlı Var/Yok Uyumu")
    ax_col.grid(True, axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("PH2 Klinik Etiketlerle ABCD Doğrulaması (A ve C)", fontsize=14, y=1.01)
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"\nKaydedildi: {out_path}")


def main() -> None:
    """PH2 klinik etiket doğrulamasını çalıştırıp CSV, tablo ve grafik üretir."""
    abcd_path = config.RESULTS_DIR / "ph2_abcd.csv"
    if not abcd_path.exists():
        raise FileNotFoundError(
            f"Bulunamadı: {abcd_path} (önce python src/sensitivity.py --dataset ph2 çalıştırın)"
        )

    clinical_df = load_ph2_clinical_abcd()
    abcd_df = pd.read_csv(abcd_path)
    merged = abcd_df.merge(clinical_df, on="id", how="inner")

    asym_counts = merged["expert_asymmetry"].value_counts().sort_index().to_dict()
    print(f"Birleştirilen PH2 örneği: {len(merged)} | Uzman Asymmetry dağılımı: {asym_counts}")

    res_df = _validate_all(merged)
    out_csv = config.RESULTS_DIR / "abcd_validation.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_csv, index=False, float_format="%.6f")

    _print_summary(res_df)
    print(f"\nKaydedildi: {out_csv}")
    _plot_validation(merged, res_df, config.FIGURES_DIR / "abcd_validation.png")


if __name__ == "__main__":
    main()
