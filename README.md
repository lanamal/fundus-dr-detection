<div align="center">

<img src="assets/logo.png" alt="Team FOVELUM Logo" width="300"/>

# Deep-Learning Based Detection of Diabetic Retinopathy from Retinal Fundus Images

**Team FOVELUM** · Faculty of Electrical Engineering, University of Sarajevo (2026/2027)  
*Department of Computer Science and Informatics*

[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github)](https://github.com/lanamal/fundus-dr-detection)
[![Google Drive](https://img.shields.io/badge/Google%20Drive-Checkpoints%20%26%20Data-4285F4?style=for-the-badge&logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/1PoMoTYy81WVv12QbulgGrLRlXQ7QCWL0?usp=sharing)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)

---

| Course | Supervisors | Authors |
| :--- | :--- | :--- |
| **Methods & Practical Applications of AI**<br>*(Metode i primjena vještačke inteligencije)* | Doc. dr Kenan Šehić<br>Vanr. prof. dr Amra Delić Halilović | Naida Hasović<br>Lana Malinov<br>Emir Memić<br>Alem Memić |

</div>

## Table of Contents
- [Overview](#overview)
- [Project Poster](#project-poster)
- [Key Features & Methodology](#key-features--methodology)
- [Repository Structure](#repository-structure)
- [Datasets & Data Integrity](#datasets--data-integrity)
- [Key Experimental Results](#key-experimental-results)
- [Visual Results & Grad-CAM Explainability](#visual-results--grad-cam-explainability)
- [Core Modules & Pipeline Artifacts](#core-modules--pipeline-artifacts)
- [Installation & Usage](#installation--usage)
- [Benchmark Environment & Reproducibility](#benchmark-environment--reproducibility)
- [Troubleshooting & Known Limitations](#troubleshooting--known-limitations)
- [Future Work](#future-work)
- [Conclusion](#conclusion)
- [License](#license)

## Overview

This repository contains the modular, reproducible PyTorch pipeline developed for automated **5-class Diabetic Retinopathy (DR) grading** on the International Clinical Diabetic Retinopathy (ICDR) scale (`0 - No DR`, `1 - Mild`, `2 - Moderate`, `3 - Severe`, `4 - Proliferative DR`) as well as binary **referable DR** screening (`classes 2-4`).

Following an 8-week research and engineering plan, the project systematically evaluates:
1. **Cross-architecture benchmarks** across CNN and Vision Transformer backbones (`EfficientNet-B0`, `ResNet50`, `Swin-Tiny`) under a unified training protocol (weighted cross-entropy loss, cosine annealing, early stopping on validation QWK, multi-seed ensembles).
2. **Input resolution and preprocessing ablations** (`224×224`, `384×384`, `512×512`; automated retinal border cropping, CLAHE, and Ben Graham contrast enhancement).
3. **Zero-shot out-of-domain generalization** on the independent clinical **Messidor-2** dataset without fine-tuning.
4. **Post-hoc probability calibration & operating threshold optimization** using Temperature Scaling and Youden's $J$ statistic.
5. **Quantitative error analysis & visual explainability** via **Grad-CAM** saliency maps.

*(All trained model checkpoints, preprocessed datasets, and supplementary project materials are archived in the [Google Drive Archive](https://drive.google.com/drive/folders/1PoMoTYy81WVv12QbulgGrLRlXQ7QCWL0?usp=sharing).)*

**Demo:** [watch on Google Drive](https://drive.google.com/drive/folders/1yZxKaKFn-iJG5e_wT4AlpNxNcih-YVX1?usp=sharing). The Streamlit app is included in `app.py`, see [Installation & Usage](#installation--usage).


## Project Poster

<p align="center"><img src="assets/posterFovelum.png" alt="FOVELUM Project Poster" width="850"/></p>

---

## Key Features & Methodology

- **Unified Multi-Backbone Benchmarking:** Fair comparison across CNN (`EfficientNet-B0`, `ResNet50`) and Vision Transformer (`Swin-Tiny`) architectures.
- **Preprocessing & Resolution Ablations:** Systematic study of image resolution and contrast/cropping pipelines (`Border Crop`, `CLAHE`, `Ben Graham`).
- **Deduplicated Validation & Ensembling:** Deduplicated splits, multi-seed runs, and bootstrap confidence intervals.
- **External Zero-Shot Evaluation:** Domain-shift assessment on **Messidor-2** without target-domain fine-tuning.
- **Clinical Calibration & Thresholding:** Temperature Scaling (ECE) and operating threshold selection on validation data only.
- **Interactive Demo:** Streamlit app with the 3-seed ensemble, calibration toggle, adjustable referable threshold and Grad-CAM overlay.
- **Error & Explainability Suite:** Adjacent-grade error breakdown, missed referable case analysis, and ensemble Grad-CAM heatmaps.

---

## Repository Structure

```text
fundus-dr-detection/
├── app.py                    # Streamlit demo (DDR 512×512 ensemble + Grad-CAM)
├── assets/                   # Icon, logo and poster
├── configs/                  # YAML experiment configurations (APTOS & DDR backbones, resolutions, filters)
├── notebooks/                # Exploratory Data Analysis (EDA) & Google Colab training/evaluation notebooks
├── scripts/                  # Data preparation (DDR border cropping, OCT extraction) & helper utilities
├── splits/                   # Deduplicated train/val/test CSV splits (kaggle_splits.csv, ddr_splits.csv)
├── src/                      # Modular PyTorch package (data, models, preprocessing, train, eval, utils)
├── results/                  # Internal evaluation metrics, training curves & confusion matrices
├── results_external/         # Messidor-2 external evaluation, calibration & error analysis CSVs/plots
├── results_gradcam/          # Grad-CAM visualizations for correct & misclassified Messidor-2 samples
├── run_experiment.py         # Single-seed training and test evaluation entry point
├── run_multiseed.py          # Multi-seed training & bootstrap CI evaluation (APTOS)
├── run_week6.py              # Automated DDR architecture, resolution & preprocessing ablation runner
├── summarize_week5.py        # APTOS multi-seed summary & bootstrap CI
├── summarize_week6.py        # DDR ablation summary
├── evaluate_external.py      # Zero-shot external evaluation on Messidor-2
├── calibrate_threshold.py    # Temperature scaling (ECE) & operating threshold selection
├── make_week7_figures.py     # Generation of external evaluation, calibration & ROC plots
├── error_analysis.py         # Quantitative error breakdown across DDR test and Messidor-2
├── gradcam_messidor.py       # Ensemble Grad-CAM heatmap generation on Messidor-2
└── requirements.txt          # Python dependencies
```

*(Individual weekly milestones are preserved in separate `feature/week*` branches for full auditability.)*

---

## Datasets & Data Integrity

| Dataset | Role | Cleaned Images | Split & Preparation Details |
| :--- | :--- | :---: | :--- |
| **Kaggle APTOS 2019** (`224×224`) | Initial baseline & multi-seed benchmark | 3,473 | Stratified 70 / 15 / 15 split (`seed=42`, 2,431 / 521 / 521); MD5 & pHash (`d=0`) deduplicated |
| **DDR** | Primary training & ablation dataset | 12,422 | Predefined split: 6,216 train / 2,484 val / 3,722 test; ungradable class removed, MD5 deduplicated, active retina border-cropped (`39.1%` black borders removed) |
| **Messidor-2** | Independent external test set | 1,744 | 1,748 total images from 874 patients captured with a **Topcon TRC NW6** camera across 3 French hospitals; 1,744 gradable images (`512×512`) used for 100% zero-shot external evaluation |

---

## Key Experimental Results

### 1. Multi-Seed Baseline Comparison on Kaggle APTOS (`224×224`, 5 Seeds)
Evaluated on the independent APTOS test split (`521` images) across 5 seeds (`42, 123, 456, 789, 1024`):

| Model | Seeds | QWK (mean ± std) | QWK 95% CI (bootstrap) | Macro F1 (mean ± std) | Accuracy | Referable Sens. | Referable Spec. | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Swin-Tiny** | 5 | **0.8978 ± 0.0107** | **[0.8591; 0.9244]** | 0.6668 ± 0.0220 | 0.8096 ± 0.0181 | 0.8673 ± 0.0470 | **0.9724 ± 0.0189** | **0.9888 ± 0.0030** |
| **EfficientNet-B0** | 5 | 0.8758 ± 0.0161 | [0.8255; 0.9142] | **0.6688 ± 0.0317** | **0.8180 ± 0.0237** | **0.9029 ± 0.0083** | 0.9448 ± 0.0143 | 0.9809 ± 0.0026 |
| **ResNet50** | 5 | 0.8742 ± 0.0154 | [0.8288; 0.9074] | 0.6281 ± 0.0155 | 0.7831 ± 0.0159 | 0.8257 ± 0.0231 | 0.9674 ± 0.0101 | 0.9821 ± 0.0043 |

### 2. Architecture, Resolution & Preprocessing Ablation on DDR Test Set (`3,722` Images, 3 Seeds)
Increasing input resolution from `224×224` to `512×512` proved to be the most decisive factor for preserving subtle microvascular lesions (microaneurysms and dot hemorrhages), increasing QWK by **+0.1362** while cutting inter-seed variance nearly threefold. The 3-seed **EfficientNet-B0 (`512×512`)** ensemble achieves a QWK of **0.850** on the DDR test set (per-seed mean `0.8424 ± 0.0031`):

| Experiment | Backbone | Resolution | Preprocessing | QWK (mean ± std) | Macro F1 | Accuracy | Referable Sens. | Referable Spec. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `effnet_b0_ddr_512` | **EfficientNet-B0** | **512×512** | Border Crop | **0.8424 ± 0.0031** | **0.6687 ± 0.0087** | **0.8139 ± 0.0046** | **0.7676 ± 0.0076** | **0.9623 ± 0.0036** |
| `effnet_b0_ddr_384` | EfficientNet-B0 | 384×384 | Border Crop | 0.8085 ± 0.0063 | 0.6131 ± 0.0090 | 0.7732 ± 0.0110 | 0.7252 ± 0.0140 | 0.9573 ± 0.0035 |
| `resnet50_ddr_224` | ResNet50 | 224×224 | Border Crop | 0.7178 ± 0.0149 | 0.5018 ± 0.0065 | 0.6725 ± 0.0093 | 0.5818 ± 0.0160 | 0.9608 ± 0.0010 |
| `effnet_b0_ddr_224_clahe` | EfficientNet-B0 | 224×224 | CLAHE | 0.7145 ± 0.0114 | 0.5137 ± 0.0084 | 0.6964 ± 0.0122 | 0.6081 ± 0.0119 | 0.9456 ± 0.0047 |
| `effnet_b0_ddr_224` | EfficientNet-B0 | 224×224 | Border Crop | 0.7062 ± 0.0088 | 0.5092 ± 0.0378 | 0.6884 ± 0.0278 | 0.5994 ± 0.0010 | 0.9472 ± 0.0121 |
| `effnet_b0_ddr_224_ben_graham` | EfficientNet-B0 | 224×224 | Ben Graham | 0.7008 ± 0.0182 | 0.4940 ± 0.0311 | 0.6556 ± 0.0368 | 0.5629 ± 0.0479 | 0.9485 ± 0.0139 |
| `swin_tiny_ddr_224` | Swin-Tiny | 224×224 | Border Crop | 0.5547 ± 0.2678 | 0.3634 ± 0.1908 | 0.5687 ± 0.0879 | 0.4538 ± 0.1914 | 0.9438 ± 0.0283 |

### 3. Zero-Shot External Evaluation on Messidor-2 (`1,744` Images)
Without any domain adaptation or fine-tuning, the 3-seed ensemble of **EfficientNet-B0 (`512×512`)** trained on DDR achieved the highest generalization across all 10 evaluated configurations:

| Training Set / Model | Resolution | QWK (mean ± std) | Ensemble QWK [95% CI] | Macro F1 | Accuracy | Ref. Sens. | Ref. Spec. | Ref. ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DDR, EfficientNet-B0** | **512×512** | **0.6996 ± 0.0213** | **0.7271 [0.6965; 0.7571]** | **0.5274** | **0.6967** | **0.7943** | **0.9301** | **0.9248** |
| DDR, EfficientNet-B0 | 384×384 | 0.6190 ± 0.0535 | 0.6608 [0.6265; 0.6931] | 0.4974 | 0.6514 | 0.8403 | 0.8570 | 0.9235 |
| DDR, EfficientNet-B0 (Ben Graham) | 224×224 | 0.5187 ± 0.0562 | 0.5864 [0.5498; 0.6213] | 0.4089 | 0.6256 | 0.7418 | 0.8601 | 0.8709 |
| DDR, Swin-Tiny | 224×224 | 0.3693 ± 0.2633 | 0.5630 [0.5210; 0.6034] | 0.4084 | 0.6261 | 0.5799 | 0.9138 | 0.8265 |
| DDR, EfficientNet-B0 | 224×224 | 0.5052 ± 0.0227 | 0.5412 [0.5039; 0.5797] | 0.4021 | 0.5711 | 0.7440 | 0.8438 | 0.8672 |
| DDR, ResNet50 | 224×224 | 0.5038 ± 0.0258 | 0.5392 [0.4967; 0.5778] | 0.4128 | 0.5556 | 0.6499 | 0.8671 | 0.8451 |
| APTOS, EfficientNet-B0 | 224×224 | 0.4954 ± 0.0205 | 0.5194 [0.4707; 0.5641] | 0.3520 | 0.6101 | 0.3829 | 0.9782 | 0.8088 |
| DDR, EfficientNet-B0 (CLAHE) | 224×224 | 0.4700 ± 0.0268 | 0.5188 [0.4805; 0.5584] | 0.4115 | 0.5791 | 0.7615 | 0.7949 | 0.8566 |
| APTOS, Swin-Tiny | 224×224 | 0.4824 ± 0.0294 | 0.5007 [0.4442; 0.5489] | 0.3633 | 0.6135 | 0.3326 | 0.9806 | 0.7886 |
| APTOS, ResNet50 | 224×224 | 0.4012 ± 0.0420 | 0.4012 [0.3447; 0.4504] | 0.3417 | 0.5981 | 0.2867 | 0.9821 | 0.7923 |

### 4. Calibration, Operating Threshold & Error Analysis (`DDR EfficientNet-B0 512×512`)
- **Temperature Scaling (T = 1.525):** Learned on DDR validation, cutting Expected Calibration Error (ECE) roughly in half across all datasets (`0.040 → 0.019` on DDR val, `0.079 → 0.035` on DDR test, and `0.143 → 0.069` on Messidor-2).
- **Youden Operating Threshold (t = 0.385):** Selected strictly on DDR validation (`P(class 2-4) >= 0.385`), yielding **81.0% sensitivity / 95.5% specificity** on DDR test and **81.2% sensitivity / 90.1% specificity** on Messidor-2.
- **Adjacent-Stage Error Structure:** `79.2%` of misclassifications on Messidor-2 occur between adjacent severity grades, and `92 of 94` missed referable cases (argmax predictions) are `Moderate (2)` cases predicted as `Mild (1)` or `No DR (0)`; no `Severe (3)` case on Messidor-2 was missed. At the operating threshold `t = 0.385`, `84 of 86` missed referable cases are `Moderate (2)`.

---

## Visual Results & Grad-CAM Explainability

| DDR Resolution Ablation (`results/`) | Confusion Matrix on Messidor-2 (`results_external/`) |
| :---: | :---: |
| ![DDR Resolution Ablation](results/week6_ablation_resolution.png) | ![Messidor-2 Confusion Matrix](results_external/messidor_ddr_effnet_b0_ddr_512_ensemble_cm.png) |

| ROC Curve & Youden Threshold (`results_external/`) | Grad-CAM Saliency Maps (`results_gradcam/`) |
| :---: | :---: |
| ![ROC Curve Referable DR](results_external/fig_week7_roc_referable.png) | ![Grad-CAM Referable DR](results_gradcam/gradcam_3to2.png) |

---

## Core Modules & Pipeline Artifacts

- **Configurations & Splits (`configs/`, `splits/`):** Reproducible YAML setups and deduplicated train/val/test CSV splits.
- **Training & Ablation Runners (`run_experiment.py`, `run_multiseed.py`, `run_week6.py`):** Single-seed, multi-seed, and DDR resolution/preprocessing entry points.
- **External Validation & Calibration (`evaluate_external.py`, `calibrate_threshold.py`, `make_week7_figures.py`):** Zero-shot Messidor-2 evaluation ([Kaggle copy](https://www.kaggle.com/datasets/mariaherrerot/messidor2preprocess)), temperature scaling, ROC/threshold plots.
- **Diagnostics & Explainability (`error_analysis.py`, `gradcam_messidor.py`):** Error breakdowns and ensemble Grad-CAM outputs.

---

## Installation & Usage

### Setup

```bash
git clone https://github.com/lanamal/fundus-dr-detection.git
cd fundus-dr-detection
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For GPU training, install the PyTorch build that matches your CUDA version.

### Run the Streamlit demo

1. Download the three checkpoints from the [Google Drive archive](https://drive.google.com/drive/folders/1C6PuW6lBhstDh7-G6iwy3hrQfqTTyWNo?usp=sharing) into a `checkpoints/` folder in the repository root:
   - `effnet_b0_ddr_512_seed42_best.pth`
   - `effnet_b0_ddr_512_seed123_best.pth`
   - `effnet_b0_ddr_512_seed456_best.pth`
2. From the repository root, run:

```bash
streamlit run app.py
```

Upload a fundus photograph (JPG/PNG). The OCT examples are not distributed because they originate from patient data; authorised users can place them locally in `data/oct_crops/` (ignored by git).

### Data preparation and training

```bash
python scripts/prepare_ddr.py --raw_dir <DDR_RAW> --out_dir <DDR_512>
python run_multiseed.py --config configs/effnet_b0_kaggle.yaml --data_dir <APTOS>
python run_multiseed.py --config configs/resnet50_kaggle.yaml --data_dir <APTOS>
python run_multiseed.py --config configs/swin_tiny_kaggle.yaml --data_dir <APTOS>
python summarize_week5.py
python run_week6.py --data_dir <DDR_512>
python summarize_week6.py
```

### External evaluation, calibration and analysis

```bash
python evaluate_external.py --mode messidor --images_dir <MESSIDOR> --labels_csv <MESSIDOR_CSV>
python calibrate_threshold.py --ddr_dir <DDR_512> --messidor_dir <MESSIDOR> --messidor_csv <MESSIDOR_CSV>
python make_week7_figures.py --messidor_csv <MESSIDOR_CSV>
python error_analysis.py
python gradcam_messidor.py --images_dir <MESSIDOR>
```

---

## Benchmark Environment & Reproducibility

- **Hardware:** Google Colab (Tesla T4) for the first APTOS baseline; NVIDIA RTX 4050 (6 GB) for DDR training; Intel Core Ultra 7 255U (CPU) for external evaluation and Grad-CAM.
- **Deterministic & Statistical Controls:** Deduplicated dataset splits, multi-seed evaluation, bootstrap 95% CI, and validation-only temperature/threshold fitting.
- **Archived Artifacts:** Model checkpoints and datasets are stored in the [Google Drive Archive](https://drive.google.com/drive/folders/1PoMoTYy81WVv12QbulgGrLRlXQ7QCWL0?usp=sharing).

---

## Troubleshooting & Known Limitations

- **Domain Shift & Calibration Drift:** Zero-shot transfer from DDR to Messidor-2 lowers raw QWK and increases pre-calibration ECE (`0.143`), mitigated via temperature scaling (`T = 1.525`).
- **Messidor-2 Subset Heterogeneity:** Exploratory analysis by filename pattern shows that the `IM*.JPG` subset (`687` images) accounts for nearly all false positives (`76 of 90`) and `0→2` errors (`58 of 60`), compared to `2005*_PP.png` (`1,057` images).
- **Local Images (Poliklinika Svjetlost):** The `10` images received from Poliklinika Svjetlost (`5` patients) are **OCT printouts** (*Optopol REVO* 3D surface renders) rather than fundus photographs, so they could only be inspected qualitatively and not used for training or quantitative evaluation.
- **Borderline Referable Cases:** Missed referable screenings are predominantly borderline `Moderate (2)` cases rather than `Severe (3)` cases.
- **Memory & Resolution Trade-Offs:** `512×512` inputs deliver the strongest QWK and stability, but require higher VRAM and longer training times than `224×224`.
- **Research Prototype & Regulatory Notice:** This system is a research prototype and does not replace ophthalmologist examination. Demographic bias (age, sex, ethnicity) has not been evaluated, and clinical deployment would require formal clinical validation and regulatory compliance (including medical device regulations and the EU AI Act).

---

## Future Work

- Acquisition of a local fundus dataset with ophthalmologist grading for clinical validation in Bosnia and Herzegovina.
- Patient-level splitting and bootstrap confidence intervals, warmup phase for Swin-Tiny, more seeds, and evaluation of RETFound with stronger compute.
- Subgroup fairness, acquisition-device sensitivity analysis, and clinician-in-the-loop review workflows.

---

## Conclusion

Across internal benchmarks and zero-shot external validation on Messidor-2, **EfficientNet-B0 at `512×512` with retinal border cropping** provides the strongest internal performance and cross-domain generalization (DDR test ensemble QWK `0.850`, per-seed mean `0.842`; Messidor-2 ensemble QWK `0.727`, ROC-AUC `0.925`), while post-hoc temperature scaling and Youden thresholding (`t = 0.385`) yield `81.2%` sensitivity and `90.1%` specificity on Messidor-2.

---

## License

- **Code:** MIT License (see [LICENSE](LICENSE)).
- **Datasets:** Not redistributed here. DDR is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.en):
  T. Li et al., *Diagnostic assessment of deep learning algorithms for diabetic retinopathy screening*, Information Sciences, vol. 501, pp. 511–522, 2019, doi: [10.1016/j.ins.2019.06.011](https://doi.org/10.1016/j.ins.2019.06.011).
  APTOS 2019 and Messidor-2 are used under the terms of their respective sources.
- **Trained weights and DDR-derived files** ([checkpoints](https://drive.google.com/drive/folders/1C6PuW6lBhstDh7-G6iwy3hrQfqTTyWNo?usp=sharing), [`splits/ddr_splits.csv`](splits/ddr_splits.csv)): for non-commercial, academic use only, under CC BY-NC-SA 4.0.
- **Clinical images** from Poliklinika Svjetlost are not included.
