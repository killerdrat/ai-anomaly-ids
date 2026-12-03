"""Метрики и графики."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)

COLORS = {"PCA (baseline)": "#8c8c8c", "Isolation Forest": "#2a7ab9", "Autoencoder": "#d9622b"}
plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight", "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})


def metrics(y, scores, thr):
    pred = (scores >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": thr,
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "fpr": fp / (fp + tn),
        "roc_auc": roc_auc_score(y, scores),
        "pr_auc": average_precision_score(y, scores),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def recall_by_category(cats, scores, thr):
    df = pd.DataFrame({"cat": cats, "det": scores >= thr})
    return df.groupby("cat")["det"].agg(["mean", "size"]).rename(columns={"mean": "detection_rate", "size": "n"})


def plot_roc_pr(results, y, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    for name, s in results.items():
        fpr, tpr, _ = roc_curve(y, s)
        p, r, _ = precision_recall_curve(y, s)
        c = COLORS.get(name)
        ax[0].plot(fpr, tpr, color=c, label=f"{name} (AUC={roc_auc_score(y, s):.3f})")
        ax[1].plot(r, p, color=c, label=f"{name} (AP={average_precision_score(y, s):.3f})")
    ax[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    ax[0].set(xlabel="Доля ложных тревог (FPR)", ylabel="Доля обнаруженных атак (TPR)", title="ROC-кривые")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision–Recall")
    for a in ax:
        a.legend(loc="lower right", fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def plot_confusion(m, name, path):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}".replace(",", " "), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
    ax.set_xticks([0, 1], ["Норма", "Аномалия"])
    ax.set_yticks([0, 1], ["Норма", "Атака"])
    ax.set(xlabel="Предсказание", ylabel="Истина", title=f"{name}\nпорог: FPR≈{m['fpr']:.1%} ")
    fig.savefig(path)
    plt.close(fig)


def plot_score_hist(scores, y, name, thr, path):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    lo, hi = np.quantile(scores, [0.001, 0.999])
    bins = np.linspace(lo, hi, 80)
    ax.hist(scores[y == 0], bins=bins, alpha=0.6, density=True, label="Норма", color="#2a7ab9")
    ax.hist(scores[y == 1], bins=bins, alpha=0.6, density=True, label="Атака", color="#d9622b")
    ax.axvline(thr, color="k", ls="--", lw=1, label="Порог")
    ax.set(xlabel="Оценка аномальности", ylabel="Плотность", title=f"Распределение оценок: {name}")
    if name != "Isolation Forest":
        ax.set_xscale("symlog", linthresh=0.1)
    ax.legend()
    fig.savefig(path)
    plt.close(fig)


def plot_category_recall(tables, path):
    df = pd.DataFrame({n: t["detection_rate"] for n, t in tables.items()})
    order = df.mean(axis=1).sort_values().index
    df = df.loc[order]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    h = 0.8 / df.shape[1]
    for i, col in enumerate(df.columns):
        ax.barh(np.arange(len(df)) + i * h, df[col], height=h, label=col, color=COLORS.get(col))
    ax.set_yticks(np.arange(len(df)) + h * (df.shape[1] - 1) / 2, df.index)
    ax.set(xlabel="Доля помеченных как аномалия", xlim=(0, 1),
           title="Обнаружение по категориям (для Normal — это доля ложных тревог)")
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(path)
    plt.close(fig)
