"""Performans metrikleri ve grafikler (TÜBİTAK İş Paketi 5).

Hesaplanan metrikler: Doğruluk (Accuracy), Kesinlik (Precision), Duyarlılık
(Recall / Detection Rate), Özgüllük (Specificity), F1 skoru, ROC-AUC,
Yanlış Pozitif Oranı (FPR), Yanlış Negatif Oranı (FNR), tahmin süresi.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,  # noqa: E402
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)

# Tez grafikleriyle (scripts.tez_grafikleri) aynı yumuşak pastel tonlar
PASTEL_METRIK = {"accuracy": "#8dd3c7", "precision": "#80b1d3", "recall": "#fdb462",
                 "f1": "#fb8072", "roc_auc": "#bebada"}

# İsteğe bağlı model renkleri (varsayılan çizimde kullanılmaz; tüm matrisler pastel mavi)
MODEL_RENK = {"logistic_regression": "#8dd3c7", "mlp": "#fb8072", "decision_tree": "#b3de69",
              "random_forest": "#80b1d3", "xgboost": "#fdb462", "lightgbm": "#bebada",
              "cnn_lstm": "#fccde5", "ensemble": "#bc80bd"}


def model_rengi(key: str) -> str:
    return MODEL_RENK.get(key, "#80b1d3")


def _koyu(renk: str, oran: float) -> tuple:
    """Rengi siyahla karıştırıp koyulaştırır (oran 0 → aynı renk)."""
    r, g, b = matplotlib.colors.to_rgb(renk)
    return (r * (1 - oran), g * (1 - oran), b * (1 - oran))


def _yazi_rengi(rgba) -> str:
    """Hücre rengine göre okunaklı yazı rengi (koyu zeminde beyaz)."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.55 else "#1f2937"


METRIC_LABELS_TR = {
    "accuracy": "Doğruluk",
    "precision": "Kesinlik",
    "recall": "Duyarlılık",
    "specificity": "Özgüllük",
    "f1": "F1 Skoru",
    "roc_auc": "ROC-AUC",
    "fpr": "Yanlış Pozitif Oranı",
    "fnr": "Yanlış Negatif Oranı",
}


def compute_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> dict:
    n_classes = proba.shape[1]
    if n_classes == 2:
        y_pred = (proba[:, 1] >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        m = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
            "fnr": fn / (fn + tp) if (fn + tp) else 0.0,
            "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        }
        try:
            m["roc_auc"] = roc_auc_score(y_true, proba[:, 1])
        except ValueError:
            m["roc_auc"] = float("nan")
    else:
        y_pred = proba.argmax(axis=1)
        cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
        fp = cm.sum(axis=0) - np.diag(cm)
        fn = cm.sum(axis=1) - np.diag(cm)
        tp = np.diag(cm)
        tn = cm.sum() - (fp + fn + tp)
        with np.errstate(divide="ignore", invalid="ignore"):
            spec = np.nan_to_num(tn / (tn + fp))
            fpr = np.nan_to_num(fp / (fp + tn))
            fnr = np.nan_to_num(fn / (fn + tp))
        m = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
            "specificity": float(spec.mean()),
            "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
            "fpr": float(fpr.mean()),
            "fnr": float(fnr.mean()),
        }
        try:
            m["roc_auc"] = roc_auc_score(y_true, proba, multi_class="ovr", average="macro",
                                         labels=list(range(n_classes)))
        except ValueError:
            m["roc_auc"] = float("nan")
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in m.items()}


def text_report(y_true, proba, class_names, threshold=0.5) -> str:
    y_pred = (proba[:, 1] >= threshold).astype(int) if proba.shape[1] == 2 else proba.argmax(1)
    return classification_report(y_true, y_pred, labels=list(range(len(class_names))),
                                 target_names=class_names, digits=4, zero_division=0)


# ---------------------------------------------------------------------------
# Grafikler
# ---------------------------------------------------------------------------
def plot_confusion(y_true, proba, class_names, path: Path, title: str, threshold=0.5,
                   color: str | None = None):
    y_pred = (proba[:, 1] >= threshold).astype(int) if proba.shape[1] == 2 else proba.argmax(1)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    size = max(4.5, 0.7 * len(class_names) + 2)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    pastel = matplotlib.colors.LinearSegmentedColormap.from_list(
        "pastel", ["#ffffff", "#cfe3f1", "#80b1d3", "#4f86b0"] if color is None
        else ["#ffffff", matplotlib.colors.to_rgb(color), _koyu(color, 0.18)])
    im = ax.imshow(cmn, cmap=pastel, vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:,}\n{cmn[i, j]:.1%}", ha="center", va="center", fontsize=7,
                    color=_yazi_rengi(pastel(cmn[i, j])))
    ax.set_xlabel("Tahmin edilen")
    ax.set_ylabel("Gerçek")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_roc(results: dict[str, tuple[np.ndarray, np.ndarray]], path: Path,
             colors: dict[str, str] | None = None):
    """results: {model_adı: (y_true, proba_pozitif)} — ikili sınıflandırma için.
    colors: {model_adı: renk}; pastel renk çizgide görünür olsun diye biraz koyulaştırılır."""
    colors = colors or {}
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (y, p) in results.items():
        fpr, tpr, _ = roc_curve(y, p)
        kw = {"color": _koyu(colors[name], 0.15)} if name in colors else {}
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={roc_auc_score(y, p):.4f})", **kw)
    ax.plot([0, 1], [0, 1], "--", color="#9ca3af", lw=1)
    ax.set_xlabel("Yanlış Pozitif Oranı")
    ax.set_ylabel("Doğru Pozitif Oranı")
    ax.set_title("ROC Eğrileri")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_comparison(table: list[dict], path: Path):
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    names = [r["model"] for r in table]
    x = np.arange(len(names))
    w = 0.16
    fig, ax = plt.subplots(figsize=(max(7, 1.4 * len(names)), 4.5))
    for i, k in enumerate(keys):
        ax.bar(x + (i - 2) * w, [r.get(k, 0) for r in table], w, label=METRIC_LABELS_TR[k],
               color=PASTEL_METRIK[k], edgecolor="white", linewidth=0.6)
    ax.set_xticks(x, names, rotation=15, ha="right")
    lo = min(min(r.get(k, 1) for k in keys) for r in table)
    ax.set_ylim(max(0.0, lo - 0.05), 1.0)
    ax.set_title("Model Karşılaştırması (test seti)")
    ax.legend(fontsize=8, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.32))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_history(history: dict, path: Path, title="CNN-LSTM Eğitim Süreci"):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, label in [(axes[0], "loss", "Kayıp"), (axes[1], "accuracy", "Doğruluk")]:
        ax.plot(history.get(key, []), label="Eğitim")
        if f"val_{key}" in history:
            ax.plot(history[f"val_{key}"], label="Doğrulama")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_feature_importance(importances: np.ndarray, names: list[str], path: Path,
                            title: str, top: int = 20, color: str = "#80b1d3"):
    idx = np.argsort(importances)[::-1][:top][::-1]
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(idx) + 1.2))
    ax.barh([names[i].replace("num__", "").replace("cat__", "") for i in idx], importances[idx],
            color=color, edgecolor=_koyu(color, 0.25), linewidth=0.6)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
