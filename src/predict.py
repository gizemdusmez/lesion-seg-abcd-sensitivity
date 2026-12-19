"""Tek bir dermoskopik görüntü için uçtan uca tahmin ve görselleştirme aracı."""

import argparse
from pathlib import Path
from typing import Dict

import cv2
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

try:
    from . import config
    from .abcd import compute_abcd
    from .classify import BASE_FEATURES, RANDOM_STATE, load_ph2_labels
    from .preprocess import apply_clahe, remove_hair
    from .segment import segment_lesion
except ImportError:
    import config
    from abcd import compute_abcd
    from classify import BASE_FEATURES, RANDOM_STATE, load_ph2_labels
    from preprocess import apply_clahe, remove_hair
    from segment import segment_lesion

DISCLAIMER = "Bu bir araştırma prototipidir, tıbbi teşhis aracı değildir."


def _resize_image(image_bgr: np.ndarray, max_side: int = config.MAX_SIDE) -> np.ndarray:
    """Uzun kenar max_side değerini aşıyorsa görüntüyü oranlı küçültür."""
    h, w = image_bgr.shape[:2]
    if max(h, w) <= max_side:
        return image_bgr
    scale = max_side / float(max(h, w))
    new_size = (int(round(w * scale)), int(round(h * scale)))
    return cv2.resize(image_bgr, new_size, interpolation=cv2.INTER_AREA)


def train_and_save_model(model_path: Path = config.RF_BINARY_MODEL_PATH) -> Pipeline:
    """Tüm PH2 tahmin özellikleriyle ikili RandomForest modelini eğitip kaydeder."""
    abcd_path = config.RESULTS_DIR / "ph2_abcd.csv"
    if not abcd_path.exists():
        raise FileNotFoundError(
            f"Bulunamadı: {abcd_path} (önce python src/sensitivity.py --dataset ph2 çalıştırın)"
        )

    labels_df = load_ph2_labels()
    abcd_df = pd.read_csv(abcd_path)
    merged = abcd_df.merge(labels_df, on="id", how="inner")

    feature_cols = [f"{col}_pred" for col in BASE_FEATURES]
    missing_cols = [col for col in feature_cols if col not in merged.columns]
    if missing_cols:
        raise KeyError(
            f"ph2_abcd.csv içinde eksik sütunlar: {missing_cols}. "
            "Önce python src/sensitivity.py --dataset ph2 çalıştırın."
        )

    X = merged[feature_cols].to_numpy(dtype=np.float64)
    y = (merged["label"] == 2).astype(int).to_numpy()

    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)),
        ]
    )
    pipeline.fit(X, y)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    print(f"Model eğitildi ve kaydedildi: {model_path} (n={len(y)})")
    return pipeline


def load_or_train_model(model_path: Path = config.RF_BINARY_MODEL_PATH) -> Pipeline:
    """Kayıtlı modeli yükler; yoksa tüm PH2 verisiyle otomatik eğitir."""
    if model_path.exists():
        return joblib.load(model_path)
    print(f"Kayıtlı model bulunamadı ({model_path}), otomatik eğitiliyor...")
    return train_and_save_model(model_path)


def _save_prediction_figure(
    image_bgr: np.ndarray,
    mask_bin: np.ndarray,
    melanoma_prob: float,
    image_name: str,
    out_path: Path,
) -> Path:
    """Orijinal | kontur | maske panellerini uyarı metniyle PNG olarak kaydeder."""
    contour_img = image_bgr.copy()
    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        cv2.drawContours(contour_img, contours, -1, (0, 255, 0), 2)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7))
    axes[0].imshow(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Orijinal")
    axes[1].imshow(cv2.cvtColor(contour_img, cv2.COLOR_BGR2RGB))
    axes[1].set_title("Segmentasyon Konturu")
    axes[2].imshow(mask_bin, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("Maske")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"{image_name}  |  Melanom olasılığı (RF): %{melanoma_prob * 100:.1f}",
        fontsize=13,
        y=0.98,
    )
    fig.text(
        0.5,
        0.02,
        DISCLAIMER,
        ha="center",
        va="bottom",
        fontsize=10,
        color="#a93226",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fdedec", edgecolor="#e6b0aa"),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(rect=(0, 0.08, 1, 0.93))
    fig.savefig(out_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _print_report(image_name: str, feats: Dict[str, float], melanoma_prob: float) -> None:
    """ABCD değerlerini, melanom olasılığını ve uyarıyı terminale yazdırır."""
    print(f"\n=== Tahmin Özeti: {image_name} ===")
    print(f"A (A1 / A2 / ort.) : {feats['A1']:.3f} / {feats['A2']:.3f} / {feats['A_mean']:.3f}")
    print(
        f"B (düzensiz / komp.): {feats['B_irregularity']:.3f} / {feats['B_compactness']:.3f}"
    )
    print(f"C (renk sayısı)    : {int(feats['C_count']) if np.isfinite(feats['C_count']) else 'nan'}")
    for color_name in config.DERMOSCOPIC_COLOR_CENTERS:
        val = feats[f"color_{color_name}"]
        print(f"  - {color_name:14s}: %{val * 100:.1f}" if np.isfinite(val) else f"  - {color_name:14s}: nan")
    print(
        f"D (eşdeğer / Feret): {feats['D_equiv']:.1f} px / {feats['D_feret_max']:.1f} px"
    )
    print(f"\nMelanom olasılığı (RandomForest): %{melanoma_prob * 100:.1f}")
    print(f"\nUYARI: {DISCLAIMER}")


def predict_image(
    image_path: Path, model_path: Path = config.RF_BINARY_MODEL_PATH
) -> Path:
    """Tek bir görüntüde tam akışı çalıştırıp sonuç grafiği ve özeti üretir."""
    if not image_path.exists():
        raise FileNotFoundError(f"Görüntü bulunamadı: {image_path}")

    raw_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if raw_bgr is None:
        raise ValueError(f"Görüntü okunamadı: {image_path}")

    image_bgr = _resize_image(raw_bgr)
    hairless = remove_hair(image_bgr)
    enhanced = apply_clahe(hairless)
    mask_bin = segment_lesion(enhanced)
    if not np.any(mask_bin):
        print("Uyarı: Segmentasyon boş maske üretti; özellikler medyan ile doldurulacak.")

    # ABCD özellikleri eğitim setiyle tutarlı olması için orijinal görüntüden çıkarılır
    feats = compute_abcd(image_bgr, mask_bin)
    X = np.array([[feats[col] for col in BASE_FEATURES]], dtype=np.float64)

    model = load_or_train_model(model_path)
    melanoma_prob = float(model.predict_proba(X)[0, 1])

    _print_report(image_path.name, feats, melanoma_prob)
    out_path = config.RESULTS_DIR / f"predict_{image_path.stem}.png"
    _save_prediction_figure(image_bgr, mask_bin, melanoma_prob, image_path.name, out_path)
    print(f"Kaydedildi: {out_path}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=f"Tek görüntü tahmin prototipi. {DISCLAIMER}"
    )
    parser.add_argument(
        "--image",
        required=True,
        type=Path,
        help="Tahmin yapılacak dermoskopik görüntü yolu.",
    )
    parser.add_argument(
        "--model",
        default=config.RF_BINARY_MODEL_PATH,
        type=Path,
        help="Kayıtlı RandomForest model yolu (varsayılan: models/rf_binary.joblib).",
    )
    args = parser.parse_args()
    predict_image(args.image, args.model)
