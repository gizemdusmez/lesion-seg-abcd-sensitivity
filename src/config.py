"""Proje genelindeki yollar ve klasik görüntü işleme parametreleri."""

from pathlib import Path

# Dizin yolları
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
FIGURES_DIR = ROOT_DIR / "figures"
RESULTS_DIR = ROOT_DIR / "results"
MASKS_DIR = RESULTS_DIR / "masks"
MODELS_DIR = ROOT_DIR / "models"
RF_BINARY_MODEL_PATH = MODELS_DIR / "rf_binary.joblib"

# PH2 veri seti yolları (klasör adında boşluk vardır)
PH2_IMG_DIR = DATA_DIR / "PH2" / "PH2Dataset" / "PH2 Dataset images"
PH2_LABELS_FILE = DATA_DIR / "PH2" / "PH2Dataset" / "PH2_dataset.txt"

# ISIC 2017 validation veri seti yolları
ISIC_DIR = DATA_DIR / "ISIC2017"
ISIC_IMG_DIR = ISIC_DIR / "ISIC-2017_Validation_Data"
ISIC_MASK_DIR = ISIC_DIR / "ISIC-2017_Validation_Part1_GroundTruth"

# Yeniden boyutlandırma (ISIC görüntüleri yüksek çözünürlüklü)
MAX_SIDE = 768

# DullRazor kıl giderme parametreleri
DULLRAZOR_KERNEL_SIZE = 17
DULLRAZOR_THRESHOLD = 10
DULLRAZOR_INPAINT_RADIUS = 3

# CLAHE parametreleri (LAB L kanalı)
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)

# Segmentasyon parametreleri
STICKER_SAT_THRESHOLD = 120
STICKER_VAL_THRESHOLD = 170
VIGNETTE_THRESHOLD = 30
VIGNETTE_DILATE_SIZE = 5
BLUR_KERNEL_SIZE = 5
MORPH_OPEN_KERNEL_SIZE = 5
MORPH_CLOSE_KERNEL_SIZE = 11
MIN_COMPONENT_AREA_RATIO = 0.005

# ABCD - Renk (C) parametreleri: 6 dermoskopik renk merkezi (RGB) ve oran eşiği
DERMOSCOPIC_COLOR_CENTERS = {
    "white": (255, 255, 255),
    "red": (204, 51, 51),
    "light_brown": (153, 102, 51),
    "dark_brown": (102, 51, 0),
    "blue_gray": (102, 128, 153),
    "black": (0, 0, 0),
}
COLOR_RATIO_THRESHOLD = 0.05

# Duyarlılık analizi Dice grupları
DICE_GOOD_THRESHOLD = 0.85
DICE_MEDIUM_THRESHOLD = 0.70
DICE_FAIL_THRESHOLD = 0.3  # altı: başarısız segmentasyon

# Görselleştirme
FIGURE_DPI = 150
