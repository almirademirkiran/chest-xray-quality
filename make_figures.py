"""Rapordaki (İngilizce) grafikleri kayıtlı Colab sonuçlarından yeniden çizer.

Kullanım: python make_figures.py <sonuç klasörü> <çıktı klasörü>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, roc_auc_score, roc_curve

src, out = Path(sys.argv[1]), Path(sys.argv[2])
S = pd.read_csv(src / "summary_mean_std.csv", dtype={"level": str})
R = pd.read_csv(src / "results_per_seed.csv", dtype={"level": str})
levels = {"blur": ["0.5", "1.0", "1.5", "2.0"], "noise": ["0.02", "0.05", "0.08", "0.12"],
          "jpeg": ["75", "50", "25", "10"]}
names = {"blur": "Gaussian blur (sigma)", "noise": "Gaussian noise (std)", "jpeg": "JPEG (quality)"}

for metric, label in (("auc", "ROC-AUC"), ("recall", "Degraded recall")):
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.9), sharey=True)
    for ax, (kind, lv) in zip(axes, levels.items()):
        for m, mk in (("A", "o"), ("B", "s")):
            p = S[(S.model == m) & (S.corruption == kind)].set_index("level").loc[lv]
            ax.errorbar(range(4), p[f"{metric}_mean"], yerr=p[f"{metric}_std"], marker=mk,
                        capsize=3, label=f"Model {m}")
        ax.set_xticks(range(4), lv)
        ax.set(title=names[kind], ylim=(-0.04, 1.05))
    axes[0].set_ylabel(label)
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(out / f"{metric}_by_severity.png", dpi=200)
    plt.close()


def jpeg_all(m):
    return R[(R.model == m) & (R.seed == 42) & (R.corruption == "jpeg") & (R.level == "all")].iloc[0]


def find_scores(m):
    """Model ve seed 42 skor dosyasını AUC değerinden bulur."""
    target = jpeg_all(m).auc
    for f in src.glob("scores*.npz"):
        z = np.load(f)
        y = np.r_[np.zeros(len(z["reference"])), np.ones(len(z["jpeg|all"]))]
        s = np.r_[z["reference"], z["jpeg|all"]]
        if abs(roc_auc_score(y, s) - target) < 1e-9:
            return y, s
    raise FileNotFoundError(m)


fig, axes = plt.subplots(1, 3, figsize=(11, 3))
for ax, m in zip(axes, "AB"):
    r = jpeg_all(m)
    ConfusionMatrixDisplay(np.array([[r.TN, r.FP], [r.FN, r.TP]]),
                           display_labels=["reference", "degraded"]).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Model {m}, JPEG (seed 42)")
    y, s = find_scores(m)
    fpr, tpr, _ = roc_curve(y, s)
    axes[2].plot(fpr, tpr, label=f"Model {m} (AUC={r.auc:.3f})")
axes[2].plot([0, 1], [0, 1], "k--", lw=1)
axes[2].set(title="ROC, unseen JPEG", xlabel="false positive rate", ylabel="true positive rate")
axes[2].legend()
plt.tight_layout()
plt.savefig(out / "jpeg_confusion_roc.png", dpi=200)
plt.close()

# Eğitim eğrileri (seed 42 geçmiş dosyaları: A = history(5).csv, B = history(1).csv)
fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
for ax, m, f in zip(axes, "AB", ("history(5).csv", "history(1).csv")):
    h = pd.read_csv(src / f)
    ax.plot(h.epoch, h.train_loss, marker=".", label="train")
    ax.plot(h.epoch, h.val_loss, marker=".", label="validation")
    ax.set(title=f"Model {m} (seed 42)", xlabel="epoch", ylabel="loss")
    ax.legend()
plt.tight_layout()
plt.savefig(out / "training_curves.png", dpi=200)
