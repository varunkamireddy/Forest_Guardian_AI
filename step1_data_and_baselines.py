import os
import sys
import json
import time
import shutil
from collections import Counter

# Ensure ImageHash is installed
try:
    import imagehash
except ImportError:
    import subprocess
    print("ImageHash not found. Installing ImageHash...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "ImageHash"])
    import imagehash

from PIL import Image
import numpy as np
import pandas as pd
import scipy.spatial.distance as dist

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score, confusion_matrix


def run_pipeline():
    processed_dir = "processed_data"
    splits = ["train", "val", "test"]
    class_folders = ["Fire", "Non-Fire"]
    
    # Verify dataset directories
    for s in splits:
        for c in class_folders:
            p = os.path.join(processed_dir, s, c)
            if not os.path.exists(p):
                raise FileNotFoundError(f"Required dataset directory missing: {p}")

    # Output directories
    tables_dir = os.path.join("results", "tables")
    predictions_dir = os.path.join("results", "predictions")
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(predictions_dir, exist_ok=True)

    print("=" * 70)
    print("STEP 1: DATA INTEGRITY, pHash ANALYSIS & BASELINE EVALUATION")
    print("=" * 70)

    # =========================================================================
    # PART 1: pHash Near-Duplicate Check & Split Manifest
    # =========================================================================
    print("\n[PART 1] Scanning cleaned splits, computing pHash & building manifest...")
    manifest_records = []
    hash_vectors = []
    image_metadata = []

    formats_counter = Counter()
    min_w, max_w = float("inf"), 0
    min_h, max_h = float("inf"), 0

    t0_scan = time.time()
    for split in splits:
        for cls_folder in class_folders:
            # fire = 0, nofire = 1
            label_str = "fire" if cls_folder == "Fire" else "nofire"
            folder_path = os.path.join(processed_dir, split, cls_folder)
            filenames = sorted(os.listdir(folder_path))

            for fname in filenames:
                fp = os.path.join(folder_path, fname).replace("\\", "/")
                with Image.open(fp) as img:
                    w, h = img.size
                    img_fmt = img.format or "JPEG"
                    ph = imagehash.phash(img)
                    h_vec = ph.hash.flatten().astype(np.float32)

                formats_counter[img_fmt] += 1
                if w < min_w: min_w = w
                if w > max_w: max_w = w
                if h < min_h: min_h = h
                if h > max_h: max_h = h

                record = {
                    "filepath": fp,
                    "split": split,
                    "label": label_str,
                    "width": w,
                    "height": h,
                    "format": img_fmt
                }
                manifest_records.append(record)
                image_metadata.append(record)
                hash_vectors.append(h_vec)

    t_scan_elapsed = time.time() - t0_scan
    print(f"Scanned {len(manifest_records)} images across train, val, test in {t_scan_elapsed:.2f}s.")

    # Save split manifest
    manifest_df = pd.DataFrame(manifest_records)
    manifest_csv_path = os.path.join(tables_dir, "split_manifest.csv")
    manifest_df.to_csv(manifest_csv_path, index=False)
    print(f"Saved split manifest to: {manifest_csv_path}")

    # Compute pairwise Hamming distances (cityblock distance between 64-bit boolean vectors)
    print("Computing pairwise pHash Hamming distances...")
    t0_dist = time.time()
    H = np.array(hash_vectors, dtype=np.float32)
    D = dist.cdist(H, H, metric="cityblock")
    t_dist_elapsed = time.time() - t0_dist
    print(f"Computed pairwise distance matrix in {t_dist_elapsed:.2f}s.")

    # Flag pairs with Hamming distance <= 6 (upper triangle, i < j)
    i_indices, j_indices = np.where(np.triu(D <= 6, k=1))
    
    within_split_pairs = []
    cross_split_pairs = []

    for i, j in zip(i_indices, j_indices):
        d = int(D[i, j])
        pair_info = {
            "image1": image_metadata[i]["filepath"],
            "split1": image_metadata[i]["split"],
            "label1": image_metadata[i]["label"],
            "image2": image_metadata[j]["filepath"],
            "split2": image_metadata[j]["split"],
            "label2": image_metadata[j]["label"],
            "hamming_distance": d
        }
        if image_metadata[i]["split"] == image_metadata[j]["split"]:
            within_split_pairs.append(pair_info)
        else:
            cross_split_pairs.append(pair_info)

    total_images_count = int(len(manifest_records))
    split_counts = {str(k): int(v) for k, v in manifest_df["split"].value_counts().items()}
    
    phash_report = {
        "total_counts": {
            "total_images": total_images_count,
            "train_images": int(split_counts.get("train", 0)),
            "val_images": int(split_counts.get("val", 0)),
            "test_images": int(split_counts.get("test", 0)),
            "total_flagged_pairs": int(len(i_indices)),
            "within_split_pairs": int(len(within_split_pairs)),
            "cross_split_pairs": int(len(cross_split_pairs))
        },
        "within_split_pairs": within_split_pairs,
        "cross_split_pairs": cross_split_pairs
    }

    phash_report_path = os.path.join(tables_dir, "phash_report.json")
    with open(phash_report_path, "w") as f:
        json.dump(phash_report, f, indent=2)
    print(f"Saved pHash report to: {phash_report_path}")

    # =========================================================================
    # PART 2: Export Verified Baseline Predictions (M1, M2, M3)
    # =========================================================================
    print("\n[PART 2] Loading baseline models & exporting verified predictions...")

    models_config = [
        {
            "id": "m1",
            "model_name": "custom_cnn",
            "file": "custom_cnn_model.h5",
            "preprocess": None  # Internal Rescaling(1./255)
        },
        {
            "id": "m2",
            "model_name": "mobilenet",
            "file": "mobilenet_model.h5",
            "preprocess": mobilenet_preprocess
        },
        {
            "id": "m3",
            "model_name": "resnet",
            "file": "resnet_model.h5",
            "preprocess": resnet_preprocess
        }
    ]

    # Model evaluation metrics storage
    test_metrics_summary = {}

    for cfg in models_config:
        model_file = cfg["file"]
        model_name = cfg["model_name"]
        model_id = cfg["id"]

        if not os.path.exists(model_file):
            raise FileNotFoundError(f"Model file '{model_file}' not found.")

        print(f"\n--- Loading and Evaluating {model_name} ({model_file}) ---")
        model = load_model(model_file)

        for eval_split in ["val", "test"]:
            split_dir = os.path.join(processed_dir, eval_split)
            # Load dataset with shuffle=False matching verify_models.py and training pipelines
            ds = tf.keras.utils.image_dataset_from_directory(
                split_dir,
                class_names=["Fire", "Non-Fire"],
                label_mode="binary",
                batch_size=32,
                image_size=(224, 224),
                shuffle=False
            )

            file_paths = [p.replace("\\", "/") for p in ds.file_paths]
            
            # Ground truth: Keras label 0 = Fire, 1 = Non-Fire
            # User specification: y_true_fire = 1 for fire, 0 for nofire
            y_keras = np.concatenate([y.numpy() for _, y in ds], axis=0).flatten().astype(int)
            y_true_fire = (y_keras == 0).astype(int)

            # Preprocessing
            if cfg["preprocess"] is not None:
                ds_prep = ds.map(lambda x, y: (cfg["preprocess"](x), y))
            else:
                ds_prep = ds

            # Inference
            raw_preds = model.predict(ds_prep, verbose=0).flatten()
            p_non_fire = raw_preds.astype(float)
            p_fire = (1.0 - p_non_fire).astype(float)

            # Build prediction dataframe
            pred_df = pd.DataFrame({
                "filepath": file_paths,
                "y_true_fire": y_true_fire,
                "p_non_fire": p_non_fire,
                "p_fire": p_fire
            })

            # Save predictions CSVs
            # Save standard name: {model}_val_preds.csv / {model}_test_preds.csv
            pred_path = os.path.join(predictions_dir, f"{model_name}_{eval_split}_preds.csv")
            pred_df.to_csv(pred_path, index=False)

            # Also save alias {id}_{eval_split}_preds.csv (e.g., m1_val_preds.csv)
            alias_path = os.path.join(predictions_dir, f"{model_id}_{eval_split}_preds.csv")
            pred_df.to_csv(alias_path, index=False)

            print(f"Saved {eval_split} predictions to: {pred_path} (and {alias_path})")

            # If test split, calculate benchmark metrics
            if eval_split == "test":
                y_pred_fire = (p_fire >= 0.5).astype(int)
                acc = float(accuracy_score(y_true_fire, y_pred_fire))
                rec = float(recall_score(y_true_fire, y_pred_fire, pos_label=1))
                f1 = float(f1_score(y_true_fire, y_pred_fire, pos_label=1))
                auc = float(roc_auc_score(y_true_fire, p_fire))
                
                # False Negatives: True Fire (1) predicted as Non-Fire (0)
                cm = confusion_matrix(y_true_fire, y_pred_fire, labels=[0, 1])
                fn = int(cm[1, 0])

                test_metrics_summary[model_id] = {
                    "name": model_name,
                    "accuracy": acc,
                    "fire_recall": rec,
                    "fire_f1": f1,
                    "roc_auc": auc,
                    "fn_count": fn
                }

    # =========================================================================
    # COMPACT TERMINAL SUMMARY
    # =========================================================================
    print("\n" + "=" * 70)
    print("COMPACT TERMINAL SUMMARY")
    print("=" * 70)

    print("\n1. pHash NEAR-DUPLICATE COUNTS (Hamming Distance <= 6):")
    print(f"   • Total Images Scanned:     {total_images_count}")
    print(f"   • Total Flagged Pairs:      {len(i_indices)}")
    print(f"   • Within-Split Pairs:       {len(within_split_pairs)}")
    print(f"   • Cross-Split Pairs:        {len(cross_split_pairs)}")

    print("\n2. IMAGE FORMATS & RESOLUTION RANGE:")
    fmt_str = ", ".join([f"{k}: {v}" for k, v in formats_counter.items()])
    print(f"   • Image Formats:            {fmt_str}")
    print(f"   • Resolution Width Range:   {min_w} px to {max_w} px")
    print(f"   • Resolution Height Range:  {min_h} px to {max_h} px")

    print("\n3. BASELINE MODEL PERFORMANCE ON TEST SET (Ground Truth: Fire = 1):")
    print("-" * 70)
    print(f"{'Model':<18} | {'Accuracy':<10} | {'Fire Recall':<12} | {'Fire F1':<10} | {'ROC-AUC':<10} | {'FN Count':<8}")
    print("-" * 70)
    for mid in ["m1", "m2", "m3"]:
        m = test_metrics_summary[mid]
        label = f"{mid.upper()} ({m['name']})"
        print(f"{label:<18} | {m['accuracy']:<10.4f} | {m['fire_recall']:<12.4f} | {m['fire_f1']:<10.4f} | {m['roc_auc']:<10.4f} | {m['fn_count']:<8}")
    print("-" * 70)
    print("=" * 70)
    print("Pipeline completed successfully.\n")


if __name__ == "__main__":
    run_pipeline()
