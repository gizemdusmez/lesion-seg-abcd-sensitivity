# Dermoscopic Lesion Segmentation & ABCD Sensitivity Analysis

This project implements a classical, deep-learning-free image processing pipeline (DullRazor hair removal, LAB CLAHE, artifact masking, Otsu thresholding, morphology, and central component selection) to segment dermoscopic skin lesions using Python and OpenCV. It extracts ABCD features from both predicted and ground-truth masks to quantify how segmentation error (Dice) propagates into deviations in asymmetry, border irregularity, color count, and diameter (ΔABCD).

## Pipeline

![Segmentation Pipeline](figures/pipeline.png)

## Qualitative Examples

![Good and Bad Segmentation Examples](figures/examples.png)

## Results

### Segmentation Performance (`results/seg_summary.csv`)

| Dataset | Input | n | Dice (Mean ± Std) | Dice (Median) | Jaccard (Mean ± Std) | Sensitivity | Specificity | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PH2 | hairless | 200 | 0.628 ± 0.332 | 0.760 | 0.536 ± 0.328 | 0.569 | 0.960 | 0.851 |
| PH2 | clahe | 200 | 0.665 ± 0.295 | 0.790 | 0.564 ± 0.299 | 0.585 | 0.966 | 0.859 |
| ISIC 2017 | hairless | 150 | 0.688 ± 0.310 | 0.830 | 0.597 ± 0.312 | 0.791 | 0.892 | 0.850 |
| ISIC 2017 | clahe | 150 | 0.696 ± 0.284 | 0.828 | 0.597 ± 0.291 | 0.766 | 0.914 | 0.866 |

### ABCD Sensitivity (Spearman ρ with Dice)

Lower Dice scores correspond to larger deviations in ABCD features (negative correlation).

| Feature | PH2 (ρ) | ISIC 2017 (ρ) |
| :--- | :---: | :---: |
| **D** (Equivalent diameter) | -0.95 | -0.92 |
| **A** (Mean asymmetry) | -0.70 | -0.64 |
| **B** (Border irregularity) | -0.54 | -0.67 |
| **C** (Dermoscopic color count) | -0.32 | -0.27 |

![Mean Relative ABCD Deviation by Dice Group](figures/group_bars.png)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run the pipeline in order:

```bash
# 1. Preprocessing demo (DullRazor + CLAHE)
python src/preprocess.py

# 2. Segmentation (hairless and clahe ablation)
python src/segment.py --dataset ph2 --input hairless
python src/segment.py --dataset ph2 --input clahe
python src/segment.py --dataset isic2017 --input hairless
python src/segment.py --dataset isic2017 --input clahe

# 3. Segmentation evaluation and summary table
python src/evaluate.py --all

# 4. ABCD sensitivity analysis (default: --input clahe)
python src/sensitivity.py --all

# 5. Generate report figures
python src/figures.py
```

## Datasets

Place the datasets under `data/` (ignored by git):

- **PH2** (200 images): [PH2 Dataset on Kaggle](https://www.kaggle.com/datasets/athina123/ph2dataset)
  - Images: `data/PH2/PH2Dataset/PH2 Dataset images/IMDxxx/IMDxxx_Dermoscopic_Image/IMDxxx.bmp`
  - Masks: `data/PH2/PH2Dataset/PH2 Dataset images/IMDxxx/IMDxxx_lesion/IMDxxx_lesion.bmp`
- **ISIC 2017 Validation** (150 images): [ISIC 2017 Challenge Data](https://challenge.isic-archive.com/data/#2017) (Part 1: Lesion Segmentation)
  - Images: `data/ISIC2017/ISIC-2017_Validation_Data/ISIC_xxxxxxx.jpg` (`*_superpixels.png` skipped)
  - Masks: `data/ISIC2017/ISIC-2017_Validation_Part1_GroundTruth/ISIC_xxxxxxx_segmentation.png`

## Project Structure

```text
lesion-seg-abcd-sensitivity/
├── src/
│   ├── config.py        # Paths and processing parameters
│   ├── data_loader.py   # PH2 & ISIC 2017 loader with aspect-preserving resize
│   ├── preprocess.py    # DullRazor hair removal and LAB L-channel CLAHE
│   ├── segment.py       # Artifact masking, Otsu thresholding, morphology, component selection
│   ├── abcd.py          # ABCD feature extraction (A, B, C, D)
│   ├── evaluate.py      # Dice, Jaccard, sensitivity, specificity, accuracy & summary CSV
│   ├── sensitivity.py   # ΔABCD vs Dice analysis, grouping, and Spearman correlation
│   └── figures.py       # Report figure generation (300 dpi)
├── figures/             # Generated plots (pipeline, examples, scatter, bars, histogram, ablation)
├── results/             # Output masks and CSV tables
└── data/                # Local datasets (gitignored)
```

## References

1. Lee, T., Ng, V., Gallagher, R., Coldman, A., & McLean, D. (1997). *DullRazor: A software approach to hair removal from images*. Computers in Biology and Medicine, 27(6), 533–543.
2. Otsu, N. (1979). *A threshold selection method from gray-level histograms*. IEEE Transactions on Systems, Man, and Cybernetics, 9(1), 62–66.
3. Stolz, W., Riemann, A., Cognetta, A. B., et al. (1994). *ABCD rule of dermatoscopy: A new practical method for early recognition of malignant melanoma*. European Journal of Dermatology, 4(7), 521–527.
4. Mendonça, T., Ferreira, P. M., Marques, J. S., Marcal, A. R., & Rozeira, J. (2013). *PH2 — A dermoscopic image database for research and benchmarking*. IEEE EMBC.
5. Codella, N. C. F., Gutman, D., Celebi, M. E., et al. (2018). *Skin lesion analysis toward melanoma detection: A challenge at the 2017 International Symposium on Biomedical Imaging (ISBI)*. IEEE ISBI.
