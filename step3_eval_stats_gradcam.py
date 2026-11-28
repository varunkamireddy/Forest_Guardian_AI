import os
import sys
import gc
import time
import math
import numpy as np
import pandas as pd
from PIL import Image

import psutil
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, roc_curve, precision_recall_curve
)

import tensorflow as tf
import keras
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess

# Import CBAMBlock so M5 loads cleanly
from step2_train_m4_m5 import CBAMBlock


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
def wilson_score_interval(k, n, confidence=0.95):
    """Calculate Wilson score confidence interval for a binomial proportion."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    z2 = z * z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    margin = (z / denom) * math.sqrt((p * (1 - p) / n) + (z2 / (4 * n * n)))
    low = max(0.0, center - margin)
    high = min(1.0, center + margin)
    return low, high


def run_pipeline():
    print("=" * 80)
    print("STEP 3: COMPREHENSIVE EVALUATION, STATISTICAL TESTS & GRAD-CAM")
    print("=" * 80)

    tables_dir = os.path.join("results", "tables")
    graphs_dir = os.path.join("results", "graphs")
    preds_dir = os.path.join("results", "predictions")
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(graphs_dir, exist_ok=True)

    # Model identifiers and filepaths
    models_meta = [
        {"id": "M1", "name": "Custom CNN", "pred_prefix": "m1", "file": "custom_cnn_model.h5"},
        {"id": "M2", "name": "MobileNetV2", "pred_prefix": "m2", "file": "mobilenet_model.h5"},
        {"id": "M3", "name": "ResNet50", "pred_prefix": "m3", "file": "resnet_model.h5"},
        {"id": "M4", "name": "MobileNetV2 FT", "pred_prefix": "m4", "file": "models/m4_mobilenet_ft_seed42.keras"},
        {"id": "M5", "name": "MobileNetV2 CBAM", "pred_prefix": "m5", "file": "models/m5_mobilenet_cbam_seed42.keras"},
    ]

    # Load test and validation prediction CSVs
    test_preds = {}
    val_preds = {}
    for m in models_meta:
        mid = m["id"]
        pref = m["pred_prefix"]
        test_csv = os.path.join(preds_dir, f"{pref}_test_preds.csv")
        val_csv = os.path.join(preds_dir, f"{pref}_val_preds.csv")

        if not os.path.exists(test_csv):
            raise FileNotFoundError(f"Missing test predictions: {test_csv}")
        if not os.path.exists(val_csv):
            raise FileNotFoundError(f"Missing val predictions: {val_csv}")

        tdf = pd.read_csv(test_csv)
        vdf = pd.read_csv(val_csv)
        test_preds[mid] = tdf
        val_preds[mid] = vdf

    # Common ground truth labels
    y_test = test_preds["M1"]["y_true_fire"].values.astype(int)
    n_test = len(y_test)
    n_test_fire = int(np.sum(y_test == 1))
    n_test_nonfire = int(np.sum(y_test == 0))

    # =========================================================================
    # 1. FULL METRICS TABLE (M1–M5 on Test Set)
    # =========================================================================
    print("\n[1/6] Computing Full Metrics Table on Test Set...")
    metrics_records = []

    for m in models_meta:
        mid = m["id"]
        mname = m["name"]
        p_fire = test_preds[mid]["p_fire"].values.astype(float)
        y_pred = (p_fire >= 0.5).astype(int)

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
        rec = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        roc_auc = float(roc_auc_score(y_test, p_fire))
        pr_auc = float(average_precision_score(y_test, p_fire))
        bal_acc = float(balanced_accuracy_score(y_test, y_pred))
        brier = float(brier_score_loss(y_test, p_fire))

        acc_low, acc_high = wilson_score_interval(tp + tn, n_test)
        rec_low, rec_high = wilson_score_interval(tp, tp + fn)

        record = {
            "Model": f"{mid} ({mname})",
            "Accuracy": round(acc, 4),
            "Acc_95CI_low": round(acc_low, 4),
            "Acc_95CI_high": round(acc_high, 4),
            "Acc_95CI": f"[{acc_low:.4f}, {acc_high:.4f}]",
            "Fire_Precision": round(prec, 4),
            "Fire_Recall": round(rec, 4),
            "Recall_95CI_low": round(rec_low, 4),
            "Recall_95CI_high": round(rec_high, 4),
            "Recall_95CI": f"[{rec_low:.4f}, {rec_high:.4f}]",
            "Fire_F1": round(f1, 4),
            "Specificity": round(spec, 4),
            "ROC_AUC": round(roc_auc, 4),
            "PR_AUC": round(pr_auc, 4),
            "Balanced_Accuracy": round(bal_acc, 4),
            "Brier_Score": round(brier, 4),
            "FN": int(fn),
            "FP": int(fp)
        }
        metrics_records.append(record)

    full_metrics_df = pd.DataFrame(metrics_records)
    full_metrics_path = os.path.join(tables_dir, "full_metrics_seed42.csv")
    full_metrics_df.to_csv(full_metrics_path, index=False)
    print(f"Saved Full Metrics Table to: {full_metrics_path}")

    # =========================================================================
    # 2. THRESHOLD ANALYSIS — E6 (Validation Sweep -> Single Test Eval)
    # =========================================================================
    print("\n[2/6] Running E6 Threshold Analysis on M4 & M5...")
    thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)
    th_records = []
    optimal_thresholds = {}

    for mid in ["M4", "M5"]:
        vdf = val_preds[mid]
        tdf = test_preds[mid]
        y_val = vdf["y_true_fire"].values.astype(int)
        p_val = vdf["p_fire"].values.astype(float)
        p_test = tdf["p_fire"].values.astype(float)

        best_th = None
        best_rec = -1.0
        best_far = 1.0

        for th in thresholds:
            y_pred_val = (p_val >= th).astype(int)
            rec_val = float(recall_score(y_val, y_pred_val, pos_label=1, zero_division=0))
            prec_val = float(precision_score(y_val, y_pred_val, pos_label=1, zero_division=0))
            f1_val = float(f1_score(y_val, y_pred_val, pos_label=1, zero_division=0))
            far_val = float(np.mean(y_pred_val[y_val == 0] == 1))

            th_records.append({
                "Model": mid,
                "Split": "Validation",
                "Threshold": th,
                "Fire_Recall": round(rec_val, 4),
                "Fire_Precision": round(prec_val, 4),
                "Fire_F1": round(f1_val, 4),
                "FAR": round(far_val, 4),
                "FAR_le_005": far_val <= 0.05
            })

            # Maximize Recall subject to FAR <= 0.05
            if far_val <= 0.05:
                if rec_val > best_rec or (rec_val == best_rec and far_val < best_far):
                    best_rec = rec_val
                    best_far = far_val
                    best_th = th

        # Evaluate selected optimal threshold once on TEST set
        y_pred_test_opt = (p_test >= best_th).astype(int)
        test_rec = float(recall_score(y_test, y_pred_test_opt, pos_label=1, zero_division=0))
        test_prec = float(precision_score(y_test, y_pred_test_opt, pos_label=1, zero_division=0))
        test_f1 = float(f1_score(y_test, y_pred_test_opt, pos_label=1, zero_division=0))
        test_far = float(np.mean(y_pred_test_opt[y_test == 0] == 1))
        test_fn = int(np.sum((y_test == 1) & (y_pred_test_opt == 0)))
        test_fp = int(np.sum((y_test == 0) & (y_pred_test_opt == 1)))

        optimal_thresholds[mid] = {
            "optimal_threshold": best_th,
            "val_recall": best_rec,
            "val_far": best_far,
            "test_recall": test_rec,
            "test_precision": test_prec,
            "test_f1": test_f1,
            "test_far": test_far,
            "test_fn": test_fn,
            "test_fp": test_fp
        }

        th_records.append({
            "Model": mid,
            "Split": "TEST_OPTIMAL_EVAL",
            "Threshold": best_th,
            "Fire_Recall": round(test_rec, 4),
            "Fire_Precision": round(test_prec, 4),
            "Fire_F1": round(test_f1, 4),
            "FAR": round(test_far, 4),
            "FAR_le_005": test_far <= 0.05
        })

    th_df = pd.DataFrame(th_records)
    th_csv_path = os.path.join(tables_dir, "threshold_analysis.csv")
    th_df.to_csv(th_csv_path, index=False)
    print(f"Saved Threshold Analysis CSV to: {th_csv_path}")

    # Plot Threshold Curves
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    for idx, mid in enumerate(["M4", "M5"]):
        ax = axes[idx]
        sub = th_df[(th_df["Model"] == mid) & (th_df["Split"] == "Validation")]
        ax.plot(sub["Threshold"], sub["Fire_Recall"], marker="o", color="#d62728", label="Fire Recall (Val)", linewidth=2)
        ax.plot(sub["Threshold"], sub["FAR"], marker="s", color="#1f77b4", label="False-Alarm Rate (FAR)", linewidth=2)
        ax.plot(sub["Threshold"], sub["Fire_F1"], marker="^", color="#2ca02c", linestyle="--", label="Fire F1 (Val)", alpha=0.7)
        ax.axhline(0.05, color="darkorange", linestyle=":", linewidth=1.8, label="Max Acceptable FAR (0.05)")

        opt_th = optimal_thresholds[mid]["optimal_threshold"]
        opt_rec = optimal_thresholds[mid]["val_recall"]
        ax.axvline(opt_th, color="purple", linestyle="--", alpha=0.8, label=f"Selected $\\tau^*={opt_th:.2f}$")
        ax.scatter([opt_th], [opt_rec], color="purple", s=100, zorder=5)

        ax.set_title(f"{mid} Validation Threshold Operating Curves", fontsize=13, fontweight="bold")
        ax.set_xlabel("Decision Threshold (\\tau)", fontsize=11)
        ax.set_ylabel("Metric Value", fontsize=11)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="lower left", fontsize=9)

    plt.tight_layout()
    th_plot_path = os.path.join(graphs_dir, "threshold_curve.png")
    plt.savefig(th_plot_path, dpi=300)
    plt.close()
    print(f"Saved Threshold Curve plot to: {th_plot_path}")

    # =========================================================================
    # 3. STATISTICAL TESTS — E10 (McNemar & 2,000-Resample Paired Bootstrap)
    # =========================================================================
    print("\n[3/6] Running Statistical Tests (McNemar & Paired Bootstrap AUC)...")
    comp_pairs = [
        ("M1", "M2"),
        ("M2", "M3"),
        ("M2", "M4"),
        ("M4", "M5"),
        ("M3", "M5")
    ]

    stat_records = []
    np.random.seed(42)

    for ma, mb in comp_pairs:
        p_a = test_preds[ma]["p_fire"].values.astype(float)
        p_b = test_preds[mb]["p_fire"].values.astype(float)
        pred_a = (p_a >= 0.5).astype(int)
        pred_b = (p_b >= 0.5).astype(int)

        acc_a = float(accuracy_score(y_test, pred_a))
        acc_b = float(accuracy_score(y_test, pred_b))
        acc_diff = acc_b - acc_a

        # McNemar's test contingency
        correct_a = (pred_a == y_test)
        correct_b = (pred_b == y_test)
        b = int(np.sum(correct_a & ~correct_b))  # A correct, B wrong
        c = int(np.sum(~correct_a & correct_b))  # A wrong, B correct
        disc = b + c

        if disc < 25:
            mcnemar_type = "Exact Binomial"
            p_val_mcnemar = float(stats.binomtest(b, disc, 0.5).pvalue)
            stat_mcnemar = float(disc)
        else:
            mcnemar_type = "Chi-squared (continuity corrected)"
            stat_mcnemar = float(((abs(b - c) - 1) ** 2) / disc)
            p_val_mcnemar = float(stats.chi2.sf(stat_mcnemar, df=1))

        # ROC-AUC Paired Bootstrap (2,000 resamples)
        auc_a = float(roc_auc_score(y_test, p_a))
        auc_b = float(roc_auc_score(y_test, p_b))
        auc_diff = auc_b - auc_a

        n_samples = len(y_test)
        boot_diffs = []
        for _ in range(2000):
            idx = np.random.choice(n_samples, n_samples, replace=True)
            if len(np.unique(y_test[idx])) < 2:
                continue
            b_auc_a = roc_auc_score(y_test[idx], p_a[idx])
            b_auc_b = roc_auc_score(y_test[idx], p_b[idx])
            boot_diffs.append(b_auc_b - b_auc_a)

        boot_diffs = np.array(boot_diffs)
        se_auc = float(np.std(boot_diffs))
        ci_low = float(np.percentile(boot_diffs, 2.5))
        ci_high = float(np.percentile(boot_diffs, 97.5))
        z_auc = auc_diff / (se_auc + 1e-12)
        p_val_auc = float(2.0 * (1.0 - stats.norm.cdf(abs(z_auc))))

        stat_records.append({
            "Comparison": f"{ma} vs {mb}",
            "Model_A": ma,
            "Model_B": mb,
            "Acc_A": round(acc_a, 4),
            "Acc_B": round(acc_b, 4),
            "Acc_Diff": round(acc_diff, 4),
            "McNemar_b": b,
            "McNemar_c": c,
            "Discordant_Pairs": disc,
            "McNemar_Test_Type": mcnemar_type,
            "McNemar_Stat": round(stat_mcnemar, 4),
            "McNemar_p_value": p_val_mcnemar,
            "AUC_A": round(auc_a, 4),
            "AUC_B": round(auc_b, 4),
            "AUC_Diff": round(auc_diff, 6),
            "Bootstrap_AUC_SE": round(se_auc, 6),
            "Bootstrap_AUC_95CI_low": round(ci_low, 6),
            "Bootstrap_AUC_95CI_high": round(ci_high, 6),
            "Bootstrap_AUC_p_value": p_val_auc
        })

    stat_df = pd.DataFrame(stat_records)
    stat_csv_path = os.path.join(tables_dir, "statistical_tests.csv")
    stat_df.to_csv(stat_csv_path, index=False)
    print(f"Saved Statistical Tests Table to: {stat_csv_path}")

    # =========================================================================
    # 4. EFFICIENCY BENCHMARK — E9 (Params, Latency, Throughput, Memory)
    # =========================================================================
    print("\n[4/6] Running E9 Efficiency Benchmark on CPU...")
    process = psutil.Process()
    eff_records = []

    for m in models_meta:
        mid = m["id"]
        mname = m["name"]
        mpath = m["file"]

        gc.collect()
        file_size_mb = round(os.path.getsize(mpath) / (1024 * 1024), 2)
        
        # Load model and measure RAM
        model = keras.models.load_model(mpath)
        ram_mb = round(process.memory_info().rss / (1024 * 1024), 1)

        total_p = int(model.count_params())
        trainable_p = int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))

        # Synthetic inputs
        raw_single = np.random.uniform(0, 255, (1, 224, 224, 3)).astype(np.float32)
        raw_batch = np.random.uniform(0, 255, (32, 224, 224, 3)).astype(np.float32)

        if mid in ["M2", "M4", "M5"]:
            inp_single = mobilenet_preprocess(raw_single.copy())
            inp_batch = mobilenet_preprocess(raw_batch.copy())
        elif mid == "M3":
            inp_single = resnet_preprocess(raw_single.copy())
            inp_batch = resnet_preprocess(raw_batch.copy())
        else:
            inp_single = raw_single
            inp_batch = raw_batch

        # Warm-up (5 passes)
        for _ in range(5):
            _ = model(inp_single, training=False)

        # 50 single-image inferences
        latencies_ms = []
        for _ in range(50):
            t0 = time.perf_counter()
            _ = model(inp_single, training=False)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        # Throughput batch_size=32 (10 batches = 320 imgs)
        for _ in range(2):
            _ = model(inp_batch, training=False)
        t0_th = time.perf_counter()
        n_batches = 10
        for _ in range(n_batches):
            _ = model(inp_batch, training=False)
        t_batch_total = time.perf_counter() - t0_th
        throughput_imgs = (32 * n_batches) / t_batch_total

        # Recall from metrics
        rec_val = [r["Fire_Recall"] for r in metrics_records if r["Model"].startswith(mid)][0]

        eff_records.append({
            "Model": f"{mid} ({mname})",
            "Model_ID": mid,
            "Total_Params": total_p,
            "Trainable_Params": trainable_p,
            "File_Size_MB": file_size_mb,
            "Peak_RAM_MB": ram_mb,
            "Mean_Latency_ms": round(float(np.mean(latencies_ms)), 2),
            "Median_Latency_ms": round(float(np.median(latencies_ms)), 2),
            "Throughput_img_s": round(float(throughput_imgs), 1),
            "Fire_Recall": rec_val
        })

        del model
        gc.collect()

    eff_df = pd.DataFrame(eff_records)
    eff_csv_path = os.path.join(tables_dir, "efficiency_benchmark.csv")
    eff_df.to_csv(eff_csv_path, index=False)
    print(f"Saved Efficiency Benchmark Table to: {eff_csv_path}")

    # Plot Efficiency vs Recall
    plt.figure(figsize=(9, 6), dpi=300)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    for i, r in eff_df.iterrows():
        plt.scatter(r["Mean_Latency_ms"], r["Fire_Recall"], color=colors[i], s=140, edgecolors="black", zorder=4)
        offset_x = 5
        offset_y = 0.002 if i % 2 == 0 else -0.004
        plt.annotate(
            f"{r['Model_ID']}: {r['Fire_Recall']*100:.1f}%\n({r['Mean_Latency_ms']:.1f}ms)",
            (r["Mean_Latency_ms"], r["Fire_Recall"]),
            textcoords="offset points",
            xytext=(offset_x, offset_y * 1000),
            fontsize=9,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor=colors[i], alpha=0.15)
        )

    plt.title("Efficiency vs. Fire Recall Trade-Off (CPU Benchmark)", fontsize=13, fontweight="bold")
    plt.xlabel("Mean Single-Image Latency (ms)", fontsize=11)
    plt.ylabel("Fire Recall on Test Set", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    eff_plot_path = os.path.join(graphs_dir, "efficiency_vs_recall.png")
    plt.savefig(eff_plot_path, dpi=300)
    plt.close()
    print(f"Saved Efficiency vs Recall Plot to: {eff_plot_path}")

    # =========================================================================
    # 5. ROC & PR CURVES AND CONFUSION MATRICES
    # =========================================================================
    print("\n[5/6] Generating ROC/PR Curves and Confusion Matrices...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300)

    # ROC Curves
    ax_roc = axes[0]
    for i, m in enumerate(models_meta):
        mid = m["id"]
        mname = m["name"]
        p_fire = test_preds[mid]["p_fire"].values.astype(float)
        fpr, tpr, _ = roc_curve(y_test, p_fire)
        auc = roc_auc_score(y_test, p_fire)
        ax_roc.plot(fpr, tpr, color=colors[i], label=f"{mid} ({mname}) AUC = {auc:.4f}", linewidth=2)

    ax_roc.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random Chance (AUC = 0.5000)")
    ax_roc.set_title("Receiver Operating Characteristic (ROC) Curves", fontsize=12, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=10)
    ax_roc.set_ylabel("True Positive Rate (Fire Recall)", fontsize=10)
    ax_roc.legend(loc="lower right", fontsize=8.5)
    ax_roc.grid(True, linestyle="--", alpha=0.5)

    # PR Curves
    ax_pr = axes[1]
    baseline_pr = n_test_fire / n_test
    for i, m in enumerate(models_meta):
        mid = m["id"]
        mname = m["name"]
        p_fire = test_preds[mid]["p_fire"].values.astype(float)
        prec_curve, rec_curve, _ = precision_recall_curve(y_test, p_fire)
        pr_auc = average_precision_score(y_test, p_fire)
        ax_pr.plot(rec_curve, prec_curve, color=colors[i], label=f"{mid} ({mname}) PR-AUC = {pr_auc:.4f}", linewidth=2)

    ax_pr.axhline(baseline_pr, color="gray", linestyle="--", label=f"No Skill Baseline (P = {baseline_pr:.4f})")
    ax_pr.set_title("Precision-Recall (PR) Curves", fontsize=12, fontweight="bold")
    ax_pr.set_xlabel("Recall (Sensitivity)", fontsize=10)
    ax_pr.set_ylabel("Precision (PPV)", fontsize=10)
    ax_pr.legend(loc="lower left", fontsize=8.5)
    ax_pr.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    roc_pr_plot_path = os.path.join(graphs_dir, "roc_pr_curves.png")
    plt.savefig(roc_pr_plot_path, dpi=300)
    plt.close()
    print(f"Saved ROC & PR curves to: {roc_pr_plot_path}")

    # Confusion Matrices for M4 and M5
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
    for idx, mid in enumerate(["M4", "M5"]):
        ax = axes[idx]
        p_fire = test_preds[mid]["p_fire"].values.astype(float)
        y_pred = (p_fire >= 0.5).astype(int)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        
        # Display heatmap
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        classes = ["Non-Fire (0)", "Fire (1)"]
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(classes, fontsize=10)
        ax.set_yticklabels(classes, fontsize=10)
        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.set_ylabel("True Label", fontsize=11)

        m_title = "MobileNetV2 FT (M4)" if mid == "M4" else "MobileNetV2 CBAM (M5)"
        fn_count = cm[1, 0]
        ax.set_title(f"{m_title}\n[FN = {fn_count}]", fontsize=12, fontweight="bold")

        thresh = cm.max() / 2.0
        for r_i in range(cm.shape[0]):
            for c_j in range(cm.shape[1]):
                val = cm[r_i, c_j]
                pct = val / np.sum(cm[r_i, :]) * 100.0
                text_color = "white" if val > thresh else "black"
                ax.text(c_j, r_i, f"{val}\n({pct:.1f}%)", ha="center", va="center", color=text_color, fontsize=11, fontweight="bold")

    plt.tight_layout()
    cm_plot_path = os.path.join(graphs_dir, "confusion_matrices_m4_m5.png")
    plt.savefig(cm_plot_path, dpi=300)
    plt.close()
    print(f"Saved Confusion Matrices to: {cm_plot_path}")

    # =========================================================================
    # 6. GRAD-CAM VISUALIZATION — E8 (M4 vs M5 Overlays)
    # =========================================================================
    print("\n[6/6] Computing Grad-CAM Visualizations (M4 vs M5)...")
    m4_model = keras.models.load_model("models/m4_mobilenet_ft_seed42.keras")
    m5_model = keras.models.load_model("models/m5_mobilenet_cbam_seed42.keras")

    # Grad-CAM helper for M4 & M5
    def compute_gradcam(img_path, model, target_layer_type="m4"):
        raw_pil = Image.open(img_path).convert("RGB").resize((224, 224))
        raw_arr = np.array(raw_pil, dtype=np.float32)
        prep_arr = mobilenet_preprocess(raw_arr.copy())
        tensor = tf.expand_dims(prep_arr, axis=0)

        if target_layer_type == "m4":
            base = model.get_layer("mobilenetv2_1.00_224")
            gap = model.get_layer("global_avg_pool")
            drop = model.get_layer("dropout_head")
            dense = model.get_layer("fire_output")

            with tf.GradientTape() as tape:
                feats = base(tensor, training=False)
                tape.watch(feats)
                h = gap(feats)
                h = drop(h, training=False)
                preds = dense(h)
                fire_score = 1.0 - preds
            grads = tape.gradient(fire_score, feats)
        else:
            base = model.get_layer("mobilenetv2_1.00_224")
            cbam = model.get_layer("cbam_block")
            gap = model.get_layer("global_avg_pool")
            drop = model.get_layer("dropout_head")
            dense = model.get_layer("fire_output")

            with tf.GradientTape() as tape:
                base_out = base(tensor, training=False)
                feats = cbam(base_out)
                tape.watch(feats)
                h = gap(feats)
                h = drop(h, training=False)
                preds = dense(h)
                fire_score = 1.0 - preds
            grads = tape.gradient(fire_score, feats)

        p_fire = float(fire_score[0][0])
        weights = tf.reduce_mean(grads, axis=(1, 2))[0]
        cam = tf.reduce_sum(tf.multiply(weights, feats[0]), axis=-1)
        cam = tf.maximum(cam, 0.0)
        max_cam = tf.reduce_max(cam)
        if max_cam > 0:
            cam = cam / max_cam
        cam_arr = cam.numpy()

        cam_resized = Image.fromarray(np.uint8(255 * cam_arr)).resize((224, 224), Image.Resampling.BILINEAR)
        cam_norm = np.array(cam_resized, dtype=np.float32) / 255.0

        cmap = matplotlib.colormaps["jet"]
        heatmap_rgb = cmap(cam_norm)[:, :, :3]
        overlay = np.clip(0.55 * (raw_arr / 255.0) + 0.45 * heatmap_rgb, 0.0, 1.0)
        return raw_arr / 255.0, overlay, p_fire

    # 4 Selected Test Images:
    # 1 TP: F_1004.jpg (both high confidence fire)
    # 1 TN: NF_1011.jpg (both low fire score)
    # 1 FP: NF_1746.jpg (false alarm in both)
    # 1 FN: F_1023.jpg (missed by M4 [0.31] but caught by M5 [0.78])
    selected_cases = [
        {
            "category": "True Positive (TP)",
            "path": "processed_data/test/Fire/F_1004.jpg",
            "ground_truth": "Fire (1)"
        },
        {
            "category": "True Negative (TN)",
            "path": "processed_data/test/Non-Fire/NF_1011.jpg",
            "ground_truth": "Non-Fire (0)"
        },
        {
            "category": "False Positive (FP - False Alarm)",
            "path": "processed_data/test/Non-Fire/NF_1746.jpg",
            "ground_truth": "Non-Fire (0)"
        },
        {
            "category": "False Negative Recovery (M4 Missed -> M5 Caught)",
            "path": "processed_data/test/Fire/F_1023.jpg",
            "ground_truth": "Fire (1)"
        }
    ]

    fig, axes = plt.subplots(4, 3, figsize=(13, 16), dpi=300)

    for row_idx, case in enumerate(selected_cases):
        img_p = case["path"]
        gt = case["ground_truth"]
        cat = case["category"]

        orig_img, m4_overlay, p4 = compute_gradcam(img_p, m4_model, "m4")
        _, m5_overlay, p5 = compute_gradcam(img_p, m5_model, "m5")

        pred4_lbl = "Fire" if p4 >= 0.5 else "Non-Fire"
        pred5_lbl = "Fire" if p5 >= 0.5 else "Non-Fire"

        # Column 1: Original
        axes[row_idx, 0].imshow(orig_img)
        axes[row_idx, 0].set_title(f"{cat}\nGround Truth: {gt}", fontsize=10, fontweight="bold")
        axes[row_idx, 0].axis("off")

        # Column 2: M4
        axes[row_idx, 1].imshow(m4_overlay)
        axes[row_idx, 1].set_title(f"M4 (MobileNetV2 FT)\nPred: {pred4_lbl} (p_fire={p4:.3f})", fontsize=10)
        axes[row_idx, 1].axis("off")

        # Column 3: M5
        axes[row_idx, 2].imshow(m5_overlay)
        axes[row_idx, 2].set_title(f"M5 (MobileNetV2 CBAM)\nPred: {pred5_lbl} (p_fire={p5:.3f})", fontsize=10, fontweight="bold")
        axes[row_idx, 2].axis("off")

    plt.tight_layout()
    gradcam_plot_path = os.path.join(graphs_dir, "gradcam_m4_vs_m5.png")
    plt.savefig(gradcam_plot_path, dpi=300)
    plt.close()
    print(f"Saved Grad-CAM visualizations to: {gradcam_plot_path}")

    # =========================================================================
    # COMPACT TERMINAL SUMMARY
    # =========================================================================
    print("\n" + "=" * 90)
    print("COMPACT TERMINAL SUMMARY")
    print("=" * 90)

    print("\n1. FULL TEST SET METRICS TABLE (M1–M5, Seed 42):")
    print("-" * 90)
    f_fmt = "{:<20} | {:<8} | {:<8} | {:<8} | {:<8} | {:<8} | {:<8} | {:<4} | {:<4}"
    print(f_fmt.format("Model", "Accuracy", "Fire Rec", "Fire F1", "Spec", "ROC-AUC", "PR-AUC", "FN", "FP"))
    print("-" * 90)
    for r in metrics_records:
        print(f_fmt.format(
            r["Model"],
            f"{r['Accuracy']:.4f}",
            f"{r['Fire_Recall']:.4f}",
            f"{r['Fire_F1']:.4f}",
            f"{r['Specificity']:.4f}",
            f"{r['ROC_AUC']:.4f}",
            f"{r['PR_AUC']:.4f}",
            r["FN"],
            r["FP"]
        ))
    print("-" * 90)

    print("\n2. E6 OPTIMAL OPERATING THRESHOLDS (Val-Selected -> Single Test Evaluation):")
    print("-" * 90)
    print(f"{'Model':<8} | {'Opt Th':<8} | {'Val Recall':<12} | {'Val FAR':<10} | {'Test Recall':<12} | {'Test Prec':<10} | {'Test FAR':<10} | {'Test FN'}")
    print("-" * 90)
    for mid in ["M4", "M5"]:
        o = optimal_thresholds[mid]
        print(f"{mid:<8} | {o['optimal_threshold']:<8.2f} | {o['val_recall']:<12.4f} | {o['val_far']:<10.4f} | {o['test_recall']:<12.4f} | {o['test_precision']:<10.4f} | {o['test_far']:<10.4f} | {o['test_fn']}")
    print("-" * 90)

    print("\n3. E10 STATISTICAL TESTS (Pairwise Comparisons on Test Predictions):")
    print("-" * 90)
    print(f"{'Comparison':<12} | {'Acc Diff':<10} | {'McNemar Type':<32} | {'McNemar p':<12} | {'AUC Diff':<10} | {'Bootstrap AUC p'}")
    print("-" * 90)
    for s in stat_records:
        print(f"{s['Comparison']:<12} | {s['Acc_Diff']:<+10.4f} | {s['McNemar_Test_Type']:<32} | {s['McNemar_p_value']:<12.6f} | {s['AUC_Diff']:<+10.6f} | {s['Bootstrap_AUC_p_value']:<12.6f}")
    print("-" * 90)

    print("\n4. E9 EFFICIENCY BENCHMARK TABLE (CPU Single Core):")
    print("-" * 90)
    print(f"{'Model':<20} | {'Size (MB)':<10} | {'Total Params':<14} | {'RAM (MB)':<10} | {'Latency Mean':<14} | {'Throughput (img/s)'}")
    print("-" * 90)
    for e in eff_records:
        print(f"{e['Model']:<20} | {e['File_Size_MB']:<10.2f} | {e['Total_Params']:<14,d} | {e['Peak_RAM_MB']:<10.1f} | {e['Mean_Latency_ms']:<14.2f} | {e['Throughput_img_s']:<10.1f}")
    print("-" * 90)
    print("=" * 90)
    print("Step 3 pipeline completed successfully.\n")


if __name__ == "__main__":
    run_pipeline()
