import os
import sys
import json
import time
import random
import platform
import argparse
import numpy as np
import pandas as pd

# Argument parsing
parser = argparse.ArgumentParser(description="Train M4 (MobileNetV2 FT) and M5 (MobileNetV2 CBAM)")
parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
args = parser.parse_args()
SEED = args.seed

# Set reproducibility seeds across Python, NumPy, TensorFlow, Keras
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

import tensorflow as tf
tf.random.set_seed(SEED)

import keras
from keras import layers, models, optimizers, callbacks, ops
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score, confusion_matrix

keras.utils.set_random_seed(SEED)


# =============================================================================
# 1. CUSTOM LAYER: CBAMBlock (Channel & Spatial Attention)
# =============================================================================
@keras.saving.register_keras_serializable(package="ForestGuardian")
class CBAMBlock(layers.Layer):
    """
    Convolutional Block Attention Module (CBAM)
    Compatible with Keras 3 using keras.ops exclusively (no raw tf.* calls inside graph).
    """
    def __init__(self, ratio=8, **kwargs):
        super().__init__(**kwargs)
        self.ratio = ratio

    def build(self, input_shape):
        channels = int(input_shape[-1])
        reduced_channels = max(1, channels // self.ratio)

        # Channel Attention layers
        self.avg_pool = layers.GlobalAveragePooling2D(keepdims=True)
        self.max_pool = layers.GlobalMaxPooling2D(keepdims=True)
        self.mlp_1 = layers.Dense(reduced_channels, activation="relu", use_bias=True)
        self.mlp_2 = layers.Dense(channels, use_bias=True)

        # Spatial Attention layer
        self.spatial_conv = layers.Conv2D(
            1, kernel_size=7, padding="same", activation="sigmoid", use_bias=False
        )
        super().build(input_shape)

    def call(self, inputs):
        # 1. Channel Attention
        avg_p = self.avg_pool(inputs)
        max_p = self.max_pool(inputs)
        mlp_avg = self.mlp_2(self.mlp_1(avg_p))
        mlp_max = self.mlp_2(self.mlp_1(max_p))
        channel_att = ops.sigmoid(ops.add(mlp_avg, mlp_max))
        x = ops.multiply(inputs, channel_att)

        # 2. Spatial Attention
        avg_s = ops.mean(x, axis=-1, keepdims=True)
        max_s = ops.max(x, axis=-1, keepdims=True)
        concat = ops.concatenate([avg_s, max_s], axis=-1)
        spatial_att = self.spatial_conv(concat)
        out = ops.multiply(x, spatial_att)
        return out

    def get_config(self):
        config = super().get_config()
        config.update({"ratio": self.ratio})
        return config


# =============================================================================
# MODEL BUILDERS
# =============================================================================
def build_m4_model():
    """M4: MobileNetV2 with transfer learning and fine-tuning."""
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )
    base_model.trainable = False

    inputs = layers.Input(shape=(224, 224, 3), name="input_image")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.2, name="dropout_head")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="fire_output")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="m4_mobilenet_ft")
    return model, base_model


def build_m5_model():
    """M5: MobileNetV2 with CBAM attention module after out_relu."""
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )
    base_model.trainable = False

    inputs = layers.Input(shape=(224, 224, 3), name="input_image")
    x = base_model(inputs, training=False)
    x = CBAMBlock(ratio=8, name="cbam_block")(x)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.2, name="dropout_head")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="fire_output")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="m5_mobilenet_cbam")
    return model, base_model


def unfreeze_top_30_layers(base_model):
    """Unfreeze top 30 layers of base_model while keeping all BatchNormalization layers frozen."""
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    for layer in base_model.layers[-30:]:
        if isinstance(layer, (layers.BatchNormalization, tf.keras.layers.BatchNormalization)):
            layer.trainable = False
        else:
            layer.trainable = True


def count_parameters(model):
    total = sum(int(ops.size(w)) for w in model.weights)
    trainable = sum(int(ops.size(w)) for w in model.trainable_weights)
    return total, trainable


# =============================================================================
# MAIN TRAINING PIPELINE
# =============================================================================
def main():
    print("=" * 75)
    print("STEP 2: TRAINING M4 (MobileNetV2 FT) & M5 (MobileNetV2 CBAM)")
    print(f"Random Seed: {SEED}")
    print("=" * 75)

    # Directories
    processed_dir = "processed_data"
    train_dir = os.path.join(processed_dir, "train")
    val_dir = os.path.join(processed_dir, "val")
    test_dir = os.path.join(processed_dir, "test")

    models_dir = "models"
    tables_dir = os.path.join("results", "tables")
    predictions_dir = os.path.join("results", "predictions")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(predictions_dir, exist_ok=True)

    # Calculate class weights from training set ONLY (0 = Fire, 1 = Non-Fire)
    train_fire = len(os.listdir(os.path.join(train_dir, "Fire")))
    train_non_fire = len(os.listdir(os.path.join(train_dir, "Non-Fire")))
    total_train = train_fire + train_non_fire
    weight_for_0 = total_train / (2.0 * train_fire)
    weight_for_1 = total_train / (2.0 * train_non_fire)
    class_weight = {0: weight_for_0, 1: weight_for_1}

    print("\nDataset & Class Weights:")
    print(f"  • Train: Fire = {train_fire}, Non-Fire = {train_non_fire} (Total: {total_train})")
    print(f"  • Class Weight 0 (Fire):     {weight_for_0:.4f}")
    print(f"  • Class Weight 1 (Non-Fire): {weight_for_1:.4f}")

    # Data pipeline
    IMG_SIZE = (224, 224)
    BATCH_SIZE = 32
    CLASS_NAMES = ["Fire", "Non-Fire"]

    print("\nLoading datasets with tf.keras.utils.image_dataset_from_directory...")
    train_ds_raw = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        color_mode="rgb",
        batch_size=BATCH_SIZE,
        image_size=IMG_SIZE,
        shuffle=True,
        seed=SEED
    )

    val_ds_raw = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        color_mode="rgb",
        batch_size=BATCH_SIZE,
        image_size=IMG_SIZE,
        shuffle=False
    )

    test_ds_raw = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        color_mode="rgb",
        batch_size=BATCH_SIZE,
        image_size=IMG_SIZE,
        shuffle=False
    )

    # Capture filepaths and ground truth labels (Fire=1, Non-Fire=0)
    val_file_paths = [p.replace("\\", "/") for p in val_ds_raw.file_paths]
    val_keras_labels = np.concatenate([y.numpy() for _, y in val_ds_raw], axis=0).flatten().astype(int)
    val_y_true_fire = (val_keras_labels == 0).astype(int)

    test_file_paths = [p.replace("\\", "/") for p in test_ds_raw.file_paths]
    test_keras_labels = np.concatenate([y.numpy() for _, y in test_ds_raw], axis=0).flatten().astype(int)
    test_y_true_fire = (test_keras_labels == 0).astype(int)

    # Preprocess inputs with mobilenet_v2.preprocess_input
    train_ds = train_ds_raw.map(lambda x, y: (preprocess_input(x), y)).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds_raw.map(lambda x, y: (preprocess_input(x), y)).prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds_raw.map(lambda x, y: (preprocess_input(x), y)).prefetch(tf.data.AUTOTUNE)

    # Hardware info
    gpus = tf.config.list_physical_devices("GPU")
    gpu_desc = tf.test.gpu_device_name() if gpus else "None (CPU)"
    cpu_desc = platform.processor() or platform.machine()

    # Training container
    models_to_train = [
        ("m4", "mobilenet_ft", build_m4_model),
        ("m5", "mobilenet_cbam", build_m5_model)
    ]

    all_run_info = {}
    summary_results = {}

    for model_id, model_name, builder_func in models_to_train:
        print("\n" + "=" * 75)
        print(f"TRAINING {model_id.upper()} ({model_name.upper()})")
        print("=" * 75)

        t_start_model = time.time()
        model, base_model = builder_func()

        # ---------------------------------------------------------------------
        # STAGE 1: Train classification head (Frozen Base)
        # ---------------------------------------------------------------------
        print(f"\n[{model_id.upper()} - STAGE 1] Compiling Adam(lr=1e-3), Frozen MobileNetV2...")
        model.compile(
            optimizer=optimizers.Adam(learning_rate=1e-3),
            loss="binary_crossentropy",
            metrics=["accuracy"]
        )

        stage1_csv_path = os.path.join(tables_dir, f"{model_id}_stage1_history_seed{SEED}.csv")
        stage1_csv_alias = os.path.join(tables_dir, f"{model_id}_stage1_history.csv")
        cb_stage1 = [
            callbacks.EarlyStopping(
                monitor="val_loss",
                patience=3,
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=2,
                verbose=1
            ),
            callbacks.CSVLogger(
                filename=stage1_csv_path,
                separator=",",
                append=False
            )
        ]

        print(f"Starting Stage 1 training (max 15 epochs)...")
        hist1 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=15,
            class_weight=class_weight,
            callbacks=cb_stage1,
            verbose=1
        )
        # Also copy alias
        pd.read_csv(stage1_csv_path).to_csv(stage1_csv_alias, index=False)
        best_epoch_s1 = int(np.argmin(hist1.history["val_loss"]) + 1)
        best_val_loss_s1 = float(np.min(hist1.history["val_loss"]))
        print(f"Stage 1 completed. Best Epoch: {best_epoch_s1} (val_loss: {best_val_loss_s1:.4f})")

        # ---------------------------------------------------------------------
        # STAGE 2: Fine-Tuning Top 30 Layers (Frozen BatchNormalization)
        # ---------------------------------------------------------------------
        print(f"\n[{model_id.upper()} - STAGE 2] Unfreezing top 30 layers (BN frozen), Adam(lr=1e-5)...")
        unfreeze_top_30_layers(base_model)

        model.compile(
            optimizer=optimizers.Adam(learning_rate=1e-5),
            loss="binary_crossentropy",
            metrics=["accuracy"]
        )

        total_p_s2, trainable_p_s2 = count_parameters(model)
        print(f"Stage 2 Parameter Count: Total = {total_p_s2:,} | Trainable = {trainable_p_s2:,}")

        stage2_csv_path = os.path.join(tables_dir, f"{model_id}_stage2_history_seed{SEED}.csv")
        stage2_csv_alias = os.path.join(tables_dir, f"{model_id}_stage2_history.csv")
        cb_stage2 = [
            callbacks.EarlyStopping(
                monitor="val_loss",
                patience=3,
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=2,
                verbose=1
            ),
            callbacks.CSVLogger(
                filename=stage2_csv_path,
                separator=",",
                append=False
            )
        ]

        print(f"Starting Stage 2 training (max 15 epochs)...")
        hist2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=15,
            class_weight=class_weight,
            callbacks=cb_stage2,
            verbose=1
        )
        pd.read_csv(stage2_csv_path).to_csv(stage2_csv_alias, index=False)
        best_epoch_s2 = int(np.argmin(hist2.history["val_loss"]) + 1)
        best_val_loss_s2 = float(np.min(hist2.history["val_loss"]))
        print(f"Stage 2 completed. Best Epoch: {best_epoch_s2} (val_loss: {best_val_loss_s2:.4f})")

        t_model_total = time.time() - t_start_model

        # ---------------------------------------------------------------------
        # SAVE MODEL
        # ---------------------------------------------------------------------
        model_save_path = os.path.join(models_dir, f"{model_id}_{model_name}_seed{SEED}.keras")
        model.save(model_save_path)
        file_size_mb = round(os.path.getsize(model_save_path) / (1024 * 1024), 2)
        print(f"Saved {model_id.upper()} model to: {model_save_path} ({file_size_mb} MB)")

        # ---------------------------------------------------------------------
        # EVALUATION & PREDICTIONS EXPORT
        # ---------------------------------------------------------------------
        print(f"\nEvaluating {model_id.upper()} on Validation & Test sets...")

        # Val Predictions
        val_preds_raw = model.predict(val_ds, verbose=0).flatten().astype(float)
        val_p_non_fire = val_preds_raw
        val_p_fire = 1.0 - val_p_non_fire

        val_df = pd.DataFrame({
            "filepath": val_file_paths,
            "y_true_fire": val_y_true_fire,
            "p_non_fire": val_p_non_fire,
            "p_fire": val_p_fire
        })
        val_csv_seed = os.path.join(predictions_dir, f"{model_id}_val_preds_seed{SEED}.csv")
        val_csv_main = os.path.join(predictions_dir, f"{model_id}_val_preds.csv")
        val_csv_full = os.path.join(predictions_dir, f"{model_name}_val_preds.csv")
        val_df.to_csv(val_csv_seed, index=False)
        val_df.to_csv(val_csv_main, index=False)
        val_df.to_csv(val_csv_full, index=False)

        # Test Predictions & Metrics
        test_preds_raw = model.predict(test_ds, verbose=0).flatten().astype(float)
        test_p_non_fire = test_preds_raw
        test_p_fire = 1.0 - test_p_non_fire

        test_df = pd.DataFrame({
            "filepath": test_file_paths,
            "y_true_fire": test_y_true_fire,
            "p_non_fire": test_p_non_fire,
            "p_fire": test_p_fire
        })
        test_csv_seed = os.path.join(predictions_dir, f"{model_id}_test_preds_seed{SEED}.csv")
        test_csv_main = os.path.join(predictions_dir, f"{model_id}_test_preds.csv")
        test_csv_full = os.path.join(predictions_dir, f"{model_name}_test_preds.csv")
        test_df.to_csv(test_csv_seed, index=False)
        test_df.to_csv(test_csv_main, index=False)
        test_df.to_csv(test_csv_full, index=False)

        # Calculate Test Metrics
        y_pred_fire = (test_p_fire >= 0.5).astype(int)
        acc = float(accuracy_score(test_y_true_fire, y_pred_fire))
        rec = float(recall_score(test_y_true_fire, y_pred_fire, pos_label=1))
        f1 = float(f1_score(test_y_true_fire, y_pred_fire, pos_label=1))
        auc = float(roc_auc_score(test_y_true_fire, test_p_fire))
        cm = confusion_matrix(test_y_true_fire, y_pred_fire, labels=[0, 1])
        fn = int(cm[1, 0])

        summary_results[model_id] = {
            "name": model_name,
            "total_params": total_p_s2,
            "trainable_params": trainable_p_s2,
            "train_time_sec": round(t_model_total, 2),
            "test_acc": acc,
            "fire_recall": rec,
            "fire_f1": f1,
            "roc_auc": auc,
            "fn_count": fn
        }

        all_run_info[model_id] = {
            "model_name": model_name,
            "total_params_stage2": total_p_s2,
            "trainable_params_stage2": trainable_p_s2,
            "best_epoch_stage1": best_epoch_s1,
            "best_epoch_stage2": best_epoch_s2,
            "best_epoch": best_epoch_s2,
            "best_val_loss_stage1": best_val_loss_s1,
            "best_val_loss_stage2": best_val_loss_s2,
            "training_time_sec": round(t_model_total, 2),
            "file_size_mb": file_size_mb,
            "saved_model_path": model_save_path.replace("\\", "/")
        }

    # -------------------------------------------------------------------------
    # SAVE RUN INFO JSON
    # -------------------------------------------------------------------------
    run_info_file = os.path.join(tables_dir, f"m4_m5_run_info_seed{SEED}.json")
    complete_run_info = {
        "seed": SEED,
        "environment": {
            "python_version": sys.version.split()[0],
            "tensorflow_version": tf.__version__,
            "keras_version": keras.__version__,
            "cpu_architecture": cpu_desc,
            "gpu_device": gpu_desc,
            "gpu_available": len(gpus) > 0
        },
        "models": all_run_info
    }
    with open(run_info_file, "w") as f:
        json.dump(complete_run_info, f, indent=2)
    print(f"\nSaved run info JSON to: {run_info_file}")

    # -------------------------------------------------------------------------
    # PRINT COMPACT TERMINAL SUMMARY
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("COMPACT TERMINAL SUMMARY")
    print("=" * 80)
    print("HARDWARE & FRAMEWORK VERSIONS:")
    print(f"  • Python:     {sys.version.split()[0]}")
    print(f"  • TensorFlow: {tf.__version__}")
    print(f"  • Keras:      {keras.__version__}")
    print(f"  • Hardware:   CPU ({cpu_desc}) | GPU: {gpu_desc}")
    print(f"  • Seed:       {SEED}")

    print("\nMODEL PERFORMANCE & ARCHITECTURE SUMMARY (Test Set, Ground Truth: Fire = 1):")
    print("-" * 88)
    headers = f"{'Model':<20} | {'Total Params':<12} | {'Trainable':<10} | {'Time (s)':<8} | {'Test Acc':<8} | {'Fire Rec':<8} | {'Fire F1':<8} | {'ROC-AUC':<8} | {'FN'}"
    print(headers)
    print("-" * 88)
    for mid in ["m4", "m5"]:
        res = summary_results[mid]
        label = f"{mid.upper()} ({res['name']})"
        row = (
            f"{label:<20} | "
            f"{res['total_params']:<12,d} | "
            f"{res['trainable_params']:<10,d} | "
            f"{res['train_time_sec']:<8.1f} | "
            f"{res['test_acc']:<8.4f} | "
            f"{res['fire_recall']:<8.4f} | "
            f"{res['fire_f1']:<8.4f} | "
            f"{res['roc_auc']:<8.4f} | "
            f"{res['fn_count']}"
        )
        print(row)
    print("-" * 88)
    print("=" * 80)
    print("Step 2 pipeline completed successfully.\n")


if __name__ == "__main__":
    main()
