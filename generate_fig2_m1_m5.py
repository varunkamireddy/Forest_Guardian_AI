import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure Type 42 fonts for PDF vector master (IEEE / Nature / ACM publication standard)
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica', 'sans-serif']
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.size'] = 9

def main():
    # 1. Paths to saved training histories
    path_m1 = "custom_cnn_history.csv"
    path_m2 = "mobilenet_history.csv"
    path_m3 = "resnet_history.csv"
    
    path_m4_s1 = "results/tables/m4_stage1_history_seed42.csv"
    path_m4_s2 = "results/tables/m4_stage2_history_seed42.csv"
    path_m5_s1 = "results/tables/m5_stage1_history_seed42.csv"
    path_m5_s2 = "results/tables/m5_stage2_history_seed42.csv"

    # Fallback to general history files if seed-specific paths differ
    if not os.path.exists(path_m4_s1): path_m4_s1 = "results/tables/m4_stage1_history.csv"
    if not os.path.exists(path_m4_s2): path_m4_s2 = "results/tables/m4_stage2_history.csv"
    if not os.path.exists(path_m5_s1): path_m5_s1 = "results/tables/m5_stage1_history.csv"
    if not os.path.exists(path_m5_s2): path_m5_s2 = "results/tables/m5_stage2_history.csv"

    # 2. Load DataFrames
    df_m1 = pd.read_csv(path_m1)
    df_m2 = pd.read_csv(path_m2)
    df_m3 = pd.read_csv(path_m3)

    df_m4_s1 = pd.read_csv(path_m4_s1)
    df_m4_s2 = pd.read_csv(path_m4_s2)
    df_m5_s1 = pd.read_csv(path_m5_s1)
    df_m5_s2 = pd.read_csv(path_m5_s2)

    # Print exact epoch counts loaded
    print("=" * 64)
    print("LOADED TRAINING HISTORIES:")
    print(f"  M1 (Custom CNN):          {len(df_m1)} epochs")
    print(f"  M2 (MobileNetV2 Frozen):  {len(df_m2)} epochs")
    print(f"  M3 (ResNet50 Frozen):     {len(df_m3)} epochs")
    print(f"  M4 Stage 1:               {len(df_m4_s1)} epochs")
    print(f"  M4 Stage 2:               {len(df_m4_s2)} epochs  (Total M4: {len(df_m4_s1) + len(df_m4_s2)} epochs)")
    print(f"  M5 Stage 1:               {len(df_m5_s1)} epochs")
    print(f"  M5 Stage 2:               {len(df_m5_s2)} epochs  (Total M5: {len(df_m5_s1) + len(df_m5_s2)} epochs)")
    print("=" * 64)

    # Concatenate M4 and M5 Stage 1 and Stage 2
    m4_combined_train = list(df_m4_s1['accuracy'] * 100) + list(df_m4_s2['accuracy'] * 100)
    m4_combined_val = list(df_m4_s1['val_accuracy'] * 100) + list(df_m4_s2['val_accuracy'] * 100)
    m4_epochs = np.arange(1, len(m4_combined_train) + 1)
    m4_s1_len = len(df_m4_s1)

    m5_combined_train = list(df_m5_s1['accuracy'] * 100) + list(df_m5_s2['accuracy'] * 100)
    m5_combined_val = list(df_m5_s1['val_accuracy'] * 100) + list(df_m5_s2['val_accuracy'] * 100)
    m5_epochs = np.arange(1, len(m5_combined_train) + 1)
    m5_s1_len = len(df_m5_s1)

    # 3. Create Figure & Subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), constrained_layout=True)

    # Clean color palette
    c_m1 = "#475569"  # Slate
    c_m2 = "#0891B2"  # Teal / Cyan
    c_m3 = "#2563EB"  # Royal Blue
    c_m4 = "#EA580C"  # Warm Orange
    c_m5 = "#059669"  # Emerald Green

    # -------------------------------------------------------------
    # Panel (a): Baselines (M1–M3)
    # -------------------------------------------------------------
    # M1
    ep_m1 = np.arange(1, len(df_m1) + 1)
    ax1.plot(ep_m1, df_m1['accuracy'] * 100, color=c_m1, linestyle='-', marker='o', markersize=4.5, linewidth=1.5, label='M1 Train (Custom CNN)')
    ax1.plot(ep_m1, df_m1['val_accuracy'] * 100, color=c_m1, linestyle='--', marker='s', markersize=4.5, linewidth=1.4, label='M1 Val')

    # M2
    ep_m2 = np.arange(1, len(df_m2) + 1)
    ax1.plot(ep_m2, df_m2['accuracy'] * 100, color=c_m2, linestyle='-', marker='o', markersize=4.5, linewidth=1.5, label='M2 Train (MobileNetV2)')
    ax1.plot(ep_m2, df_m2['val_accuracy'] * 100, color=c_m2, linestyle='--', marker='s', markersize=4.5, linewidth=1.4, label='M2 Val')

    # M3
    ep_m3 = np.arange(1, len(df_m3) + 1)
    ax1.plot(ep_m3, df_m3['accuracy'] * 100, color=c_m3, linestyle='-', marker='o', markersize=4.5, linewidth=1.5, label='M3 Train (ResNet50)')
    ax1.plot(ep_m3, df_m3['val_accuracy'] * 100, color=c_m3, linestyle='--', marker='s', markersize=4.5, linewidth=1.4, label='M3 Val')

    # Restored Best Epoch Stars (M1: Ep 2, M2: Ep 5, M3: Ep 1)
    star_m1_y = df_m1.loc[1, 'val_accuracy'] * 100
    star_m2_y = df_m2.loc[4, 'val_accuracy'] * 100
    star_m3_y = df_m3.loc[0, 'val_accuracy'] * 100

    ax1.plot(2, star_m1_y, marker='*', markersize=12, color=c_m1, markeredgecolor='black', markeredgewidth=0.8, zorder=5)
    ax1.plot(5, star_m2_y, marker='*', markersize=12, color=c_m2, markeredgecolor='black', markeredgewidth=0.8, zorder=5)
    ax1.plot(1, star_m3_y, marker='*', markersize=12, color=c_m3, markeredgecolor='black', markeredgewidth=0.8, zorder=5)

    # Star entry in legend
    ax1.plot([], [], marker='*', markersize=10, color='gold', markeredgecolor='black', linestyle='None', label='Restored Best Epoch')

    ax1.set_title('(a) Baselines (M1–M3)', fontsize=11, fontweight='bold', pad=10)
    ax1.set_xlabel('Epoch', fontsize=9.5)
    ax1.set_ylabel('Accuracy (%)', fontsize=9.5)
    ax1.set_ylim(80, 101)
    ax1.set_xlim(0.5, 8.5)
    ax1.set_xticks(range(1, 9))
    ax1.grid(True, axis='y', linestyle='--', alpha=0.5, color='#CBD5E1')
    ax1.set_axisbelow(True)

    # Clean legend at bottom right
    ax1.legend(loc='lower right', fontsize=7.8, frameon=True, framealpha=0.92, facecolor='white', edgecolor='#E2E8F0', ncol=2, columnspacing=0.8)

    # -------------------------------------------------------------
    # Panel (b): Fine-Tuning & CBAM (M4–M5)
    # -------------------------------------------------------------
    # M4
    ax2.plot(m4_epochs, m4_combined_train, color=c_m4, linestyle='-', marker='o', markersize=4.5, linewidth=1.5, label='M4 Train (MobileNetV2 FT)')
    ax2.plot(m4_epochs, m4_combined_val, color=c_m4, linestyle='--', marker='s', markersize=4.5, linewidth=1.4, label='M4 Val')

    # M5
    ax2.plot(m5_epochs, m5_combined_train, color=c_m5, linestyle='-', marker='o', markersize=4.5, linewidth=1.5, label='M5 Train (MobileNetV2 + CBAM)')
    ax2.plot(m5_epochs, m5_combined_val, color=c_m5, linestyle='--', marker='s', markersize=4.5, linewidth=1.4, label='M5 Val')

    # Stage 1 -> Stage 2 Boundaries
    # M5 transition at 4.5; M4 transition at 6.5
    ax2.axvline(x=m5_s1_len + 0.5, color='#64748B', linestyle='--', linewidth=1.2, zorder=2)
    ax2.text(4.35, 89.0, 'M5 Stage 2\n(LR=1e-5)', fontsize=8, color='#047857', rotation=0, verticalalignment='center', horizontalalignment='right')

    ax2.axvline(x=m4_s1_len + 0.5, color='#94A3B8', linestyle='--', linewidth=1.2, zorder=2)
    ax2.text(6.65, 89.0, 'M4 Stage 2\n(LR=1e-5)', fontsize=8, color='#C2410C', rotation=0, verticalalignment='center', horizontalalignment='left')

    ax2.set_title('(b) Fine-Tuning & CBAM (M4–M5)', fontsize=11, fontweight='bold', pad=10)
    ax2.set_xlabel('Combined Sequential Epochs', fontsize=9.5)
    ax2.set_ylabel('Accuracy (%)', fontsize=9.5)
    ax2.set_ylim(80, 101)
    ax2.set_xlim(0.5, 10.5)
    ax2.set_xticks(range(1, 11))
    ax2.grid(True, axis='y', linestyle='--', alpha=0.5, color='#CBD5E1')
    ax2.set_axisbelow(True)

    # Clean legend at bottom right
    ax2.legend(loc='lower right', fontsize=7.8, frameon=True, framealpha=0.92, facecolor='white', edgecolor='#E2E8F0', ncol=1)

    # 4. Save Figures
    os.makedirs("results/graphs", exist_ok=True)
    out_png = "results/graphs/fig2_training_curves_m1_m5.png"
    out_pdf = "results/graphs/fig2_training_curves_m1_m5.pdf"

    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    print("\nSaved publication-grade figures successfully:")
    print(f"  [1] PNG (600 DPI): {out_png} ({os.path.getsize(out_png) / 1024:.1f} KB)")
    print(f"  [2] PDF (Vector):   {out_pdf} ({os.path.getsize(out_pdf) / 1024:.1f} KB)")

if __name__ == "__main__":
    main()
