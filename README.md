# 🌲 Forest Guardian AI
### Autonomous Wildfire Neural Detection & Multi-Architecture Benchmarking Suite

[![Python](https://img.shields.io/badge/Python-3.13.14-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21.0-orange.svg)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-3.15.1-red.svg)](https://keras.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.67.0-brightgreen.svg)](https://streamlit.io/)

Forest Guardian AI is an end-to-end computer vision and deep learning system designed for aerial and ground-level wildfire detection. The suite implements, rigorously audits, and benchmarks five distinct convolutional architectures across discriminative accuracy, safety-critical Fire Recall, confidence calibration, decision threshold tuning, and CPU edge inference latency.

---

## 🔬 System Environment & Dependencies

- **Operating System:** Windows / Linux / macOS
- **Python:** `3.13.14`
- **Deep Learning Frameworks:** `TensorFlow 2.21.0` / `Keras 3.15.1`
- **Key Libraries:** `streamlit`, `pillow 13.0.0`, `scikit-learn 1.9.1`, `scipy 1.18.1`, `numpy 2.5.5`, `pandas 3.1.1`, `matplotlib 3.11.2`, `imagehash 4.3.2`, `psutil 7.2.2`

---

## 🧠 Neural Architectures (M1 – M5)

| Model ID | Architecture Name | File | Description & Topology |
| :--- | :--- | :--- | :--- |
| **M1** | Custom 4-Layer CNN | `custom_cnn_model.h5` | 4-layer Conv2D + MaxPooling2D + Dropout trained from scratch as reference baseline (179,777 parameters, 2.10 MB). |
| **M2** | MobileNetV2 Baseline | `mobilenet_model.h5` | Pretrained ImageNet MobileNetV2 feature extractor with frozen backbone + GlobalAveragePooling + Dense head (2,259,265 parameters, 8.98 MB). |
| **M3** | ResNet50 | `resnet_model.h5` | Deep 50-layer residual transfer learning network fine-tuned for high precision (23,718,913 parameters, 91.87 MB). |
| **M4** | MobileNetV2 Fine-Tuned | `models/m4_mobilenet_ft_seed42.keras` | 2-stage fine-tuned MobileNetV2: Stage 1 trains classification head with Adam(1e-3); Stage 2 unfreezes top 30 layers with Adam(1e-5) while keeping all BatchNorm layers frozen (1,512,001 trainable parameters, 20.73 MB). |
| **M5** | MobileNetV2 + CBAM | `models/m5_mobilenet_cbam_seed42.keras` | MobileNetV2 augmented with a Convolutional Block Attention Module (`CBAMBlock`: Channel + Spatial Attention) inserted directly after `out_relu`, followed by identical 2-stage fine-tuning (1,923,139 trainable parameters, 25.45 MB). |

---

## 🏆 Test Set Benchmark Results ($N = 1,077$)

Evaluated on the untouched test split (542 Fire, 535 Non-Fire) with default decision threshold $\tau = 0.50$ ($y_{\text{true}} = 1$ for Fire, $0$ for Non-Fire; derived fire probability $p_{\text{fire}} = 1.0 - p_{\text{non\_fire}}$):

| Model | Accuracy [95% CI] | Fire Precision | Fire Recall [95% CI] | Fire F1 | Specificity | ROC-AUC | PR-AUC | False Negatives (FN) | False Positives (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1 (Custom CNN)** | 0.9378 [0.922, 0.951] | 0.9594 | 0.9151 [0.889, 0.936] | 0.9367 | 0.9607 | 0.9810 | 0.9806 | 46 | 21 |
| **M2 (MobileNetV2)** | 0.9759 [0.965, 0.984] | 0.9760 | 0.9760 [0.959, 0.986] | 0.9760 | 0.9757 | 0.9975 | 0.9977 | 13 | 13 |
| **M3 (ResNet50)** | **0.9796** [0.969, 0.987] | 0.9815 | 0.9779 [0.962, 0.987] | 0.9797 | 0.9813 | **0.9982** | 0.9982 | 12 | 10 |
| **M4 (MobileNetV2 FT)** | **0.9796** [0.969, 0.987] | **0.9833** | 0.9760 [0.959, 0.986] | **0.9796** | **0.9832** | 0.9976 | 0.9979 | 13 | **9** |
| **M5 (MobileNetV2 CBAM)** | 0.9777 [0.967, 0.985] | 0.9692 | **0.9871** [0.974, 0.994] | 0.9781 | 0.9682 | 0.9981 | **0.9983** | **7** | 17 |

> **Key Finding:** In wildfire detection, missing an active fire (False Negative) carries catastrophic risk compared to a false alarm. Incorporating the **CBAM attention module in M5** increased Fire Recall from **97.60% to 98.71%**, cutting False Negatives almost in half (**from 13 down to 7**).

---

## 🎚️ Operational Threshold Analysis (E6)

Decision thresholds were swept across $[0.10, 0.90]$ (step 0.05) **strictly on validation data** to select the operating point maximizing Fire Recall subject to a False-Alarm Rate constraint ($\text{FAR} \le 0.05$). The chosen threshold was then evaluated **once** on the untouched test set:

| Model | Val Optimal Threshold ($\tau^*$) | Val Fire Recall | Val FAR | Test Fire Recall | Test Precision | Test FAR | Test FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M4 (`mobilenet_ft`)** | **0.15** | 0.9464 | 0.0338 | 0.9889 | 0.9487 | 0.0542 | **6** |
| **M5 (`mobilenet_cbam`)** | **0.20** | 0.9500 | 0.0414 | 0.9889 | 0.9306 | 0.0748 | **6** |

---

## 🧪 Statistical Significance Testing (E10)

Pairwise model differences on the untouched test set evaluated via McNemar's paired test and a 2,000-resample paired bootstrap test for ROC-AUC difference:

| Comparison | Accuracy Difference | McNemar Test Type | McNemar $p$-value | ROC-AUC Difference | Bootstrap AUC $p$-value |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **M1 vs M2** | +0.0381 | Continuity-corrected $\chi^2$ | **0.000001** | +0.016457 | **0.000000** |
| **M2 vs M3** | +0.0037 | Exact Binomial | 0.541256 | +0.000645 | 0.298699 |
| **M2 vs M4** | +0.0037 | Exact Binomial | 0.343750 | +0.000121 | 0.671831 |
| **M4 vs M5** | -0.0019 | Exact Binomial | 0.803619 | +0.000441 | 0.176714 |
| **M3 vs M5** | -0.0019 | Exact Binomial | 0.838820 | -0.000083 | 0.890828 |

---

## ⚡ Hardware Efficiency Benchmark (E9)

Benchmarked on single-core CPU execution (5 warmup passes, 50 single-image trials, batch size 32 for throughput):

| Model | File Size (MB) | Total Parameters | Peak Process RAM (MB) | Mean Single-Image Latency (ms) | Throughput (img/s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **M1 (Custom CNN)** | 2.10 MB | 179,777 | 412.7 MB | 13.4 ms | 217.4 |
| **M2 (MobileNetV2)** | 8.98 MB | 2,259,265 | 1026.1 MB | 179.6 ms | 59.6 |
| **M3 (ResNet50)** | 91.87 MB | 23,718,913 | 3458.5 MB | 234.0 ms | 27.4 |
| **M4 (MobileNetV2 FT)** | 20.73 MB | 2,259,265 | 5463.4 MB | 185.6 ms | 58.5 |
| **M5 (MobileNetV2 CBAM)** | 25.45 MB | 2,670,403 | 5472.1 MB | 201.0 ms | 62.0 |

---

## 🚀 Execution & Reproducibility Sequence

Execute the pipeline in sequential order:

```bash
# 1. Dataset Cleaning & pHash Near-Duplicate Audit
python prepare_dataset.py
python step1_data_and_baselines.py

# 2. Sequential Two-Stage Training of M4 and M5 (Seed 42)
python step2_train_m4_m5.py --seed 42

# 3. Comprehensive Statistical Evaluation, Threshold Calibration & Grad-CAM
python step3_eval_stats_gradcam.py

# 4. Launch Interactive Cyber-Forest Streamlit Web Suite
streamlit run app.py
```

---

## 📁 Artifacts & Generated Files Directory

```
forest_guardian_ai/
├── models/
│   ├── m4_mobilenet_ft_seed42.keras       # Serialized M4 model weights
│   └── m5_mobilenet_cbam_seed42.keras     # Serialized M5 model weights
├── results/
│   ├── predictions/                       # Val & Test probability prediction CSVs
│   │   ├── m1_test_preds.csv ... m5_test_preds.csv
│   │   └── m1_val_preds.csv  ... m5_val_preds.csv
│   ├── tables/
│   │   ├── split_manifest.csv             # Full image metadata manifest
│   │   ├── phash_report.json              # Pairwise near-duplicate report
│   │   ├── full_metrics_seed42.csv        # Comprehensive test set metrics
│   │   ├── threshold_analysis.csv         # E6 threshold sweep & test evaluation
│   │   ├── statistical_tests.csv          # E10 McNemar & bootstrap AUC tests
│   │   └── efficiency_benchmark.csv       # E9 CPU latency & throughput table
│   └── graphs/
│       ├── roc_pr_curves.png              # Side-by-side ROC and PR curves (300 DPI)
│       ├── threshold_curve.png            # FAR vs Recall operating curves (300 DPI)
│       ├── confusion_matrices_m4_m5.png   # M4 vs M5 confusion matrices (300 DPI)
│       ├── efficiency_vs_recall.png       # Latency vs Recall trade-off (300 DPI)
│       └── gradcam_m4_vs_m5.png           # 4-case Grad-CAM interpretability grid (300 DPI)
├── app.py                                 # Interactive Streamlit Web Application
├── step1_data_and_baselines.py            # Step 1 script
├── step2_train_m4_m5.py                   # Step 2 script
└── step3_eval_stats_gradcam.py            # Step 3 script
```
