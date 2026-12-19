"""ABCD özellikleriyle PH2 sınıflandırma (uzman vs tahmin maskesi)."""

import csv
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from scipy.stats import wilcoxon
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from . import config
except ImportError:
    import config

LABEL_NAMES = {0: "Common Nevus", 1: "Atypical Nevus", 2: "Melanoma"}
BASE_FEATURES = [
    "A1",
    "A2",
    "B_irregularity",
    "B_compactness",
    "C_count",
    *(f"color_{c}" for c in config.DERMOSCOPIC_COLOR_CENTERS),
    "D_equiv",
]
RANDOM_STATE = 42


def load_ph2_labels(path: Path = config.PH2_LABELS_FILE) -> pd.DataFrame:
    """PH2_dataset.txt dosyasından (id, label, label_name) tablosunu okur."""
    if not path.exists():
        raise FileNotFoundError(f"Etiket dosyası bulunamadı: {path}")

    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip().startswith("||"):
                continue
            parts = [p.strip() for p in line.split("||")]
            if len(parts) < 4 or not parts[1].startswith("IMD"):
                continue
            if parts[3] not in {"0", "1", "2"}:
                continue
            label = int(parts[3])
            rows.append({"id": parts[1], "label": label, "label_name": LABEL_NAMES[label]})
    return pd.DataFrame(rows)


def _build_models() -> Dict[str, Pipeline]:
    """Ölçekleme/eksik-değer doldurma içeren klasik sınıflandırıcıları döndürür."""
    return {
        "LogisticRegression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)),
            ]
        ),
    }


def _evaluate_tasks(df: pd.DataFrame) -> pd.DataFrame:
    """2 görev × 2 model × 2 özellik seti için 5-katlı tabakalı CV çalıştırır."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    feature_sets = {
        "uzman": [f"{c}_gt" for c in BASE_FEATURES],
        "tahmin": [f"{c}_pred" for c in BASE_FEATURES],
    }
    tasks = {
        "binary": (df["label"] == 2).astype(int).to_numpy(),
        "multiclass": df["label"].astype(int).to_numpy(),
    }

    missing_cols = [
        col for cols in feature_sets.values() for col in cols if col not in df.columns
    ]
    if missing_cols:
        raise KeyError(
            f"ph2_abcd.csv içinde eksik sütunlar: {missing_cols}. "
            "Önce python src/sensitivity.py --dataset ph2 çalıştırın."
        )

    for fs_name, cols in feature_sets.items():
        n_na = int(df[cols].isna().sum().sum())
        if n_na:
            print(f"Not [{fs_name}]: {n_na} NaN hücre katman içi medyan ile dolduruldu.")

    results: List[Dict] = []
    for task_name, y in tasks.items():
        scoring = ["accuracy", "f1_macro"]
        if task_name == "binary":
            scoring.append("roc_auc")

        for fs_name, cols in feature_sets.items():
            X = df[cols].to_numpy(dtype=np.float64)
            for model_name, pipeline in _build_models().items():
                scores = cross_validate(pipeline, X, y, cv=cv, scoring=scoring, n_jobs=1)
                row = {
                    "task": task_name,
                    "model": model_name,
                    "feature_set": fs_name,
                    "n": len(y),
                    "accuracy_mean": float(np.mean(scores["test_accuracy"])),
                    "accuracy_std": float(np.std(scores["test_accuracy"])),
                    "macro_f1_mean": float(np.mean(scores["test_f1_macro"])),
                    "macro_f1_std": float(np.std(scores["test_f1_macro"])),
                    "auc_mean": (
                        float(np.mean(scores["test_roc_auc"]))
                        if task_name == "binary"
                        else float("nan")
                    ),
                    "auc_std": (
                        float(np.std(scores["test_roc_auc"]))
                        if task_name == "binary"
                        else float("nan")
                    ),
                }
                results.append(row)

    return pd.DataFrame(results)


def _print_table(res_df: pd.DataFrame) -> None:
    """Sınıflandırma sonuçlarını okunaklı ortalama±std tablosu olarak yazdırır."""
    header = (
        f"{'Görev':11s} {'Model':19s} {'Özellik':8s} {'n':>4s} | "
        f"{'Accuracy':>15s} | {'Macro-F1':>15s} | {'ROC-AUC':>15s}"
    )
    print("\n" + header)
    print("-" * len(header))
    for _, r in res_df.iterrows():
        auc_str = (
            f"{r['auc_mean']:.3f} ± {r['auc_std']:.3f}"
            if np.isfinite(r["auc_mean"])
            else f"{'-':>13s}"
        )
        print(
            f"{r['task']:11s} {r['model']:19s} {r['feature_set']:8s} {int(r['n']):4d} | "
            f"{r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f} | "
            f"{r['macro_f1_mean']:.3f} ± {r['macro_f1_std']:.3f} | "
            f"{auc_str:>15s}"
        )


def _plot_results(res_df: pd.DataFrame, out_path: Path) -> None:
    """Uzman vs tahmin maskesi özellikleriyle AUC (ikili) ve F1 (3 sınıf) çubukları."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    models = ["LogisticRegression", "RandomForest"]
    feature_sets = [("uzman", "Uzman Maskesi", "#1f77b4"), ("tahmin", "Tahmin Maskesi", "#e67e22")]
    panels = [
        ("binary", "auc_mean", "auc_std", "İkili Görev: Melanom vs Diğer", "ROC-AUC"),
        ("multiclass", "macro_f1_mean", "macro_f1_std", "3 Sınıf: Common / Atypical / Melanoma", "Macro-F1"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    x = np.arange(len(models))
    width = 0.34

    for ax, (task, mean_col, std_col, title, ylabel) in zip(axes, panels):
        sub = res_df[res_df["task"] == task]
        for idx, (fs_key, fs_label, color) in enumerate(feature_sets):
            means = [
                float(sub[(sub["model"] == m) & (sub["feature_set"] == fs_key)][mean_col].iloc[0])
                for m in models
            ]
            stds = [
                float(sub[(sub["model"] == m) & (sub["feature_set"] == fs_key)][std_col].iloc[0])
                for m in models
            ]
            bars = ax.bar(
                x + (idx - 0.5) * width,
                means,
                width=width,
                yerr=stds,
                capsize=5,
                color=color,
                label=fs_label,
            )
            for bar, mean, std in zip(bars, means, stds):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    min(mean + std + 0.02, 1.03),
                    f"{mean:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )

        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_ylim(0.0, 1.1)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.97))
    fig.suptitle("PH2 Sınıflandırma: Uzman vs Tahmin Maskesi ABCD Özellikleri", fontsize=13, y=1.03)
    plt.tight_layout(rect=(0, 0, 1, 0.91))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Kaydedildi: {out_path}")


def _compute_binary_rf_importance(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """İkili görevde 5-katlı CV üzerinden RandomForest özellik önemlerini hesaplar."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    y = (df["label"] == 2).astype(int).to_numpy()
    feature_sets = {
        "uzman": [f"{c}_gt" for c in BASE_FEATURES],
        "tahmin": [f"{c}_pred" for c in BASE_FEATURES],
    }

    importances: Dict[str, pd.DataFrame] = {}
    for fs_name, cols in feature_sets.items():
        X = df[cols].to_numpy(dtype=np.float64)
        fold_imps = []
        for train_idx, _ in cv.split(X, y):
            rf = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("clf", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)),
                ]
            )
            rf.fit(X[train_idx], y[train_idx])
            fold_imps.append(rf.named_steps["clf"].feature_importances_)

        imp_arr = np.vstack(fold_imps)
        imp_df = (
            pd.DataFrame(
                {
                    "feature": BASE_FEATURES,
                    "importance_mean": imp_arr.mean(axis=0),
                    "importance_std": imp_arr.std(axis=0),
                }
            )
            .sort_values("importance_mean", ascending=False)
            .reset_index(drop=True)
        )
        importances[fs_name] = imp_df

        print(f"\n[RandomForest - İkili Görev | {fs_name}] İlk 5 Özellik:")
        for _, r in imp_df.head(5).iterrows():
            print(f"  {r['feature']:18s}: {r['importance_mean']:.4f} ± {r['importance_std']:.4f}")

    return importances


def _plot_feature_importance(importances: Dict[str, pd.DataFrame], out_path: Path) -> None:
    """Uzman vs tahmin RF feature importance değerlerini yan yana çubuk grafik çizer."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharex=True)
    panels = [
        ("uzman", "Uzman Maskesi", "#1f77b4"),
        ("tahmin", "Tahmin Maskesi", "#e67e22"),
    ]

    for ax, (fs_key, title, color) in zip(axes, panels):
        imp_df = importances[fs_key]
        y = np.arange(len(imp_df))
        ax.barh(
            y,
            imp_df["importance_mean"],
            xerr=imp_df["importance_std"],
            capsize=3,
            color=color,
            alpha=0.9,
        )
        ax.set_yticks(y)
        ax.set_yticklabels(imp_df["feature"])
        ax.invert_yaxis()
        ax.set_xlabel("Özellik Önemi (5-kat CV ort. ± std)")
        ax.set_title(title)
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)
        for idx, row in imp_df.iterrows():
            ax.text(
                row["importance_mean"] + row["importance_std"] + 0.005,
                idx,
                f"{row['importance_mean']:.3f}",
                va="center",
                ha="left",
                fontsize=8.5,
            )

    max_x = max(
        float((df["importance_mean"] + df["importance_std"]).max())
        for df in importances.values()
    )
    axes[0].set_xlim(0.0, max_x + 0.06)
    fig.suptitle("RandomForest Özellik Önemleri (İkili Görev: Melanom vs Diğer)", fontsize=13, y=1.02)
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Kaydedildi: {out_path}")


def _fs_cols(suffix: str) -> List[str]:
    """Özellik sütun adları (suffix: gt | pred)."""
    return [f"{c}_{suffix}" for c in BASE_FEATURES]


def _cross_scenario(df: pd.DataFrame) -> pd.DataFrame:
    """Çapraz senaryo: gt→gt, pred→pred ve gt-eğit/pred-test; katlar bazında AUC & F1."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scenarios = {"gt→gt": ("gt", "gt"), "pred→pred": ("pred", "pred"), "gt→pred": ("gt", "pred")}
    tasks = {
        "binary": (df["label"] == 2).astype(int).to_numpy(),
        "multiclass": df["label"].astype(int).to_numpy(),
    }
    X = {k: df[_fs_cols(k)].to_numpy(dtype=np.float64) for k in ("gt", "pred")}

    rows: List[Dict] = []
    for task, y in tasks.items():
        for model_name in _build_models():
            for fold, (tr, te) in enumerate(cv.split(X["gt"], y)):
                for sc, (train_fs, test_fs) in scenarios.items():
                    model = _build_models()[model_name]
                    model.fit(X[train_fs][tr], y[tr])
                    pred = model.predict(X[test_fs][te])
                    auc = float("nan")
                    if task == "binary":
                        auc = roc_auc_score(y[te], model.predict_proba(X[test_fs][te])[:, 1])
                    rows.append(
                        {
                            "task": task, "model": model_name, "scenario": sc, "fold": fold,
                            "auc": auc, "f1": f1_score(y[te], pred, average="macro"),
                        }
                    )
    return pd.DataFrame(rows)


def _print_cross_scenario(folds: pd.DataFrame) -> None:
    """Senaryo özet tablosu + gt→gt / pred→pred Wilcoxon (katlar bazında eşleşmiş)."""
    summ = folds.groupby(["task", "model", "scenario"], sort=False)[["auc", "f1"]].agg(["mean", "std"])
    print("\nÇapraz senaryo (5-kat CV, ort ± std)")
    print(f"{'Görev':11s} {'Model':19s} {'Senaryo':10s} | {'AUC':>15s} | {'Macro-F1':>15s}")
    print("-" * 80)
    for (task, model, sc), r in summ.iterrows():
        auc = f"{r[('auc','mean')]:.3f} ± {r[('auc','std')]:.3f}" if task == "binary" else "-"
        print(f"{task:11s} {model:19s} {sc:10s} | {auc:>15s} | {r[('f1','mean')]:.3f} ± {r[('f1','std')]:.3f}")

    print("\nWilcoxon (uzman→uzman vs tahmin→tahmin, katlar bazında eşleşmiş, n=5 kat)")
    print(f"{'Görev':11s} {'Model':19s} {'Metrik':8s} | {'Δ(gt−pred)':>11s} {'p':>8s}")
    print("-" * 66)
    for (task, model), g in folds.groupby(["task", "model"], sort=False):
        for metric in ("auc", "f1"):
            if metric == "auc" and task != "binary":
                continue
            a = g[g.scenario == "gt→gt"].sort_values("fold")[metric].to_numpy()
            b = g[g.scenario == "pred→pred"].sort_values("fold")[metric].to_numpy()
            diff = a - b
            p = float("nan") if np.allclose(diff, 0) else wilcoxon(a, b).pvalue
            print(f"{task:11s} {model:19s} {metric:8s} | {diff.mean():11.4f} {p:8.4f}")
    print("Not: n=5 katta iki-yönlü Wilcoxon'un asgari olası p değeri 0.0625'tir.")


def _permutation_importance_rf(df: pd.DataFrame) -> None:
    """İkili görevde RF için test katlarında permutation importance (AUC, n_repeats=30)."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    y = (df["label"] == 2).astype(int).to_numpy()
    for fs in ("gt", "pred"):
        X = df[_fs_cols(fs)].to_numpy(dtype=np.float64)
        imps = []
        for tr, te in cv.split(X, y):
            rf = _build_models()["RandomForest"].fit(X[tr], y[tr])
            r = permutation_importance(
                rf, X[te], y[te], scoring="roc_auc", n_repeats=30, random_state=RANDOM_STATE
            )
            imps.append(r.importances_mean)
        arr = np.vstack(imps)
        order = np.argsort(-arr.mean(axis=0))[:5]
        print(f"\n[RF permutation importance (ΔAUC) | {'uzman' if fs == 'gt' else 'tahmin'}] İlk 5:")
        for i in order:
            print(f"  {BASE_FEATURES[i]:18s}: {arr[:, i].mean():.4f} ± {arr[:, i].std():.4f}")


def main() -> None:
    """PH2 ABCD özellikleriyle sınıflandırma deneyini çalıştırıp sonuçları kaydeder."""
    abcd_path = config.RESULTS_DIR / "ph2_abcd.csv"
    if not abcd_path.exists():
        raise FileNotFoundError(
            f"Bulunamadı: {abcd_path} (önce python src/sensitivity.py --dataset ph2 çalıştırın)"
        )

    labels_df = load_ph2_labels()
    abcd_df = pd.read_csv(abcd_path)
    merged = abcd_df.merge(labels_df, on="id", how="inner")

    counts = merged["label_name"].value_counts().to_dict()
    print(f"Birleştirilen PH2 örneği: {len(merged)} | Dağılım: {counts}")

    res_df = _evaluate_tasks(merged)
    out_csv = config.RESULTS_DIR / "classification.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_csv, index=False, float_format="%.6f")

    _print_table(res_df)
    print(f"\nKaydedildi: {out_csv}")
    _plot_results(res_df, config.FIGURES_DIR / "classification.png")

    importances = _compute_binary_rf_importance(merged)
    _plot_feature_importance(importances, config.FIGURES_DIR / "feature_importance.png")

    folds = _cross_scenario(merged)
    folds.to_csv(config.RESULTS_DIR / "classification_cross.csv", index=False, float_format="%.6f")
    _print_cross_scenario(folds)
    _permutation_importance_rf(merged)


if __name__ == "__main__":
    main()
