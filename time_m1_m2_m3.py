import os
import random
import time
import numpy as np

# 1. Set reproducibility seeds
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

import tensorflow as tf
tf.random.set_seed(SEED)

from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input as resnet_preprocess

def main():
    processed_dir = "processed_data"
    train_dir = os.path.join(processed_dir, "train")
    val_dir = os.path.join(processed_dir, "val")

    # Error handling for directories
    for path, name in [(train_dir, "Train"), (val_dir, "Validation")]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"{name} directory does not exist at '{path}'.")

    # Count images & dynamic class weights
    def count_images(dir_path):
        fire_cnt = len(os.listdir(os.path.join(dir_path, "Fire")))
        non_fire_cnt = len(os.listdir(os.path.join(dir_path, "Non-Fire")))
        return fire_cnt, non_fire_cnt

    train_fire, train_non_fire = count_images(train_dir)
    total_train = train_fire + train_non_fire
    weight_for_0 = total_train / (2.0 * train_fire)
    weight_for_1 = total_train / (2.0 * train_non_fire)
    class_weight = {0: weight_for_0, 1: weight_for_1}

    IMG_SIZE = (224, 224)
    BATCH_SIZE = 32
    CLASS_NAMES = ["Fire", "Non-Fire"]

    print("=" * 70)
    print("TIMING BENCHMARK: M1 (Custom CNN), M2 (MobileNetV2), M3 (ResNet50)")
    print(f"Seed: {SEED} | Batch Size: {BATCH_SIZE} | Train images: {total_train}")
    print("=" * 70)

    # -------------------------------------------------------------
    # 1. Base Datasets
    # -------------------------------------------------------------
    def get_raw_datasets():
        tr_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            labels='inferred',
            label_mode='binary',
            class_names=CLASS_NAMES,
            color_mode='rgb',
            batch_size=BATCH_SIZE,
            image_size=IMG_SIZE,
            shuffle=True,
            seed=SEED
        )
        v_ds = tf.keras.utils.image_dataset_from_directory(
            val_dir,
            labels='inferred',
            label_mode='binary',
            class_names=CLASS_NAMES,
            color_mode='rgb',
            batch_size=BATCH_SIZE,
            image_size=IMG_SIZE,
            shuffle=False
        )
        return tr_ds, v_ds

    results = []

    # -------------------------------------------------------------
    # M1: Custom CNN (5 Epochs)
    # -------------------------------------------------------------
    print("\n>>> Setting up M1: Custom CNN...")
    train_ds, val_ds = get_raw_datasets()
    train_ds_m1 = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds_m1 = val_ds.prefetch(tf.data.AUTOTUNE)

    m1 = models.Sequential([
        layers.Input(shape=(224, 224, 3)),
        layers.Rescaling(1./255),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')
    ], name="Custom_CNN_Forest_Guardian")

    m1.compile(
        optimizer=optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    epochs_m1 = 5
    print(f"Training M1 for {epochs_m1} epochs...")
    t0 = time.perf_counter()
    m1.fit(
        train_ds_m1,
        validation_data=val_ds_m1,
        epochs=epochs_m1,
        class_weight=class_weight,
        verbose=1
    )
    t1 = time.perf_counter()
    time_m1 = t1 - t0
    avg_m1 = time_m1 / epochs_m1
    results.append({
        "Model": "M1 (Custom CNN)",
        "Epochs": epochs_m1,
        "Total Time (s)": time_m1,
        "Avg Time / Epoch (s)": avg_m1
    })
    print(f"--> M1 Finished: Total={time_m1:.2f}s | Avg={avg_m1:.2f}s/epoch")

    # -------------------------------------------------------------
    # M2: Frozen MobileNetV2 (8 Epochs)
    # -------------------------------------------------------------
    print("\n>>> Setting up M2: Frozen MobileNetV2...")
    train_ds, val_ds = get_raw_datasets()
    train_ds_m2 = train_ds.map(lambda x, y: (mobilenet_preprocess(x), y)).prefetch(tf.data.AUTOTUNE)
    val_ds_m2 = val_ds.map(lambda x, y: (mobilenet_preprocess(x), y)).prefetch(tf.data.AUTOTUNE)

    base_mobilenet = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )
    base_mobilenet.trainable = False

    inputs_m2 = layers.Input(shape=(224, 224, 3))
    x2 = base_mobilenet(inputs_m2, training=False)
    x2 = layers.GlobalAveragePooling2D()(x2)
    x2 = layers.Dropout(0.2)(x2)
    outputs_m2 = layers.Dense(1, activation="sigmoid")(x2)

    m2 = models.Model(inputs=inputs_m2, outputs=outputs_m2, name="MobileNetV2_Forest_Guardian")
    m2.compile(
        optimizer=optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    epochs_m2 = 8
    print(f"Training M2 for {epochs_m2} epochs...")
    t0 = time.perf_counter()
    m2.fit(
        train_ds_m2,
        validation_data=val_ds_m2,
        epochs=epochs_m2,
        class_weight=class_weight,
        verbose=1
    )
    t1 = time.perf_counter()
    time_m2 = t1 - t0
    avg_m2 = time_m2 / epochs_m2
    results.append({
        "Model": "M2 (Frozen MobileNetV2)",
        "Epochs": epochs_m2,
        "Total Time (s)": time_m2,
        "Avg Time / Epoch (s)": avg_m2
    })
    print(f"--> M2 Finished: Total={time_m2:.2f}s | Avg={avg_m2:.2f}s/epoch")

    # -------------------------------------------------------------
    # M3: Frozen ResNet50 (4 Epochs)
    # -------------------------------------------------------------
    print("\n>>> Setting up M3: Frozen ResNet50...")
    train_ds, val_ds = get_raw_datasets()
    train_ds_m3 = train_ds.map(lambda x, y: (resnet_preprocess(x), y)).prefetch(tf.data.AUTOTUNE)
    val_ds_m3 = val_ds.map(lambda x, y: (resnet_preprocess(x), y)).prefetch(tf.data.AUTOTUNE)

    base_resnet = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )
    base_resnet.trainable = False

    inputs_m3 = layers.Input(shape=(224, 224, 3))
    x3 = base_resnet(inputs_m3, training=False)
    x3 = layers.GlobalAveragePooling2D()(x3)
    x3 = layers.Dense(64, activation="relu")(x3)
    x3 = layers.Dropout(0.5)(x3)
    outputs_m3 = layers.Dense(1, activation="sigmoid")(x3)

    m3 = models.Model(inputs=inputs_m3, outputs=outputs_m3, name="ResNet50_Forest_Guardian")
    m3.compile(
        optimizer=optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    epochs_m3 = 4
    print(f"Training M3 for {epochs_m3} epochs...")
    t0 = time.perf_counter()
    m3.fit(
        train_ds_m3,
        validation_data=val_ds_m3,
        epochs=epochs_m3,
        class_weight=class_weight,
        verbose=1
    )
    t1 = time.perf_counter()
    time_m3 = t1 - t0
    avg_m3 = time_m3 / epochs_m3
    results.append({
        "Model": "M3 (Frozen ResNet50)",
        "Epochs": epochs_m3,
        "Total Time (s)": time_m3,
        "Avg Time / Epoch (s)": avg_m3
    })
    print(f"--> M3 Finished: Total={time_m3:.2f}s | Avg={avg_m3:.2f}s/epoch")

    # -------------------------------------------------------------
    # Summary Table
    # -------------------------------------------------------------
    print("\n" + "=" * 70)
    print("TRAINING TIME SUMMARY")
    print("=" * 70)
    header = f"{'Model':<26} | {'Epochs':<8} | {'Total Time (s)':<16} | {'Avg Time / Epoch (s)':<20}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['Model']:<26} | {r['Epochs']:<8} | {r['Total Time (s)']:<16.2f} | {r['Avg Time / Epoch (s)']:<20.2f}")
    print("=" * 70)

if __name__ == "__main__":
    main()
