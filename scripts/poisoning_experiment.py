"""Veri zehirlenmesi (poisoning) dayanıklılık deneyi.

TÜBİTAK önerisinde hedeflenen "makine öğrenmesi zehirlenme saldırılarına karşı
dayanıklılık" özelliğini ölçmek için hazırlanmıştır. Jagielski vd. (2018)
eğitim verisine kötü niyetli örnekler eklenmesinin modeli nasıl bozduğunu
gösterir. Bu deneyde:

  1. Eğitimdeki SALDIRI örneklerinin %0, 10, 20, 30, 40'ı kasıtlı olarak "Normal"
     diye etiketlenir (hedefli label-flipping saldırısı).
  2. Savunmasız model ile k-NN tabanlı "etiket temizleme" savunması uygulanmış
     model karşılaştırılır. Savunma, komşularının büyük çoğunluğu farklı
     etikete sahip olan (şüpheli) örnekleri eğitimden çıkarır. Bu yaklaşım,
     Jagielski vd.'nin TRIM yönteminde olduğu gibi "aykırı/şüpheli noktaları
     dışarıda bırakarak eğitme" fikrine dayanır.

    python -m scripts.poisoning_experiment --dataset synthetic
"""
from __future__ import annotations

import argparse
import csv
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

from ids.config import load_config, resolve  # noqa: E402
from ids.data import load_dataset  # noqa: E402
from ids.preprocess import Preprocessor  # noqa: E402


def flip_labels(y, rate, rng, targeted=True):
    """targeted=True: saldırgan, kendi saldırı örneklerini "Normal" gösterir (daha zararlı)."""
    y = y.copy()
    pool = np.flatnonzero(y == 1) if targeted else np.arange(len(y))
    idx = rng.choice(pool, int(rate * len(pool)), replace=False)
    y[idx] = 1 - y[idx]
    return y


def knn_sanitize(X, y, k=10, agree=0.3):
    """Komşularının en az (1-agree) oranı farklı etiketliyse örneği at."""
    nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=-1).fit(X)
    _, ind = nn.kneighbors(X)
    same = (y[ind[:, 1:]] == y[:, None]).mean(axis=1)
    keep = same >= agree
    return X[keep], y[keep], int((~keep).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--max-train", type=int, default=40000)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    if a.dataset:
        cfg["dataset"]["name"] = a.dataset
    b = load_dataset(cfg)
    rng = np.random.default_rng(42)
    sel = rng.choice(len(b.X_train), min(a.max_train, len(b.X_train)), replace=False)
    pre = Preprocessor(b.categorical_cols)
    Xtr = pre.fit_transform(b.X_train.iloc[sel])
    ytr = b.y_train_bin[sel]
    Xte, yte = pre.transform(b.X_test), b.y_test_bin

    out = resolve(cfg["app"]["artifacts_dir"]) / "experiments"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for rate in [0.0, 0.10, 0.20, 0.30, 0.40]:
        yp = flip_labels(ytr, rate, rng)
        for defended in (False, True):
            X_, y_, removed = (knn_sanitize(Xtr, yp) if defended else (Xtr, yp, 0))
            clf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42).fit(X_, y_)
            pred = clf.predict(Xte)
            r = {"poison_rate": rate, "defense": "kNN temizleme" if defended else "yok",
                 "removed": removed, "accuracy": round(accuracy_score(yte, pred), 4),
                 "f1": round(f1_score(yte, pred), 4)}
            rows.append(r)
            print(r)

    with open(out / "poisoning_results.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(6, 4))
    for d, style in [("yok", "o--"), ("kNN temizleme", "s-")]:
        pts = [r for r in rows if r["defense"] == d]
        ax.plot([r["poison_rate"] * 100 for r in pts], [r["f1"] for r in pts], style,
                label=f"Savunma: {d}")
    ax.set_xlabel("\"Normal\" olarak etiketlenmiş saldırı örneği oranı (%)")
    ax.set_ylabel("Test F1 skoru")
    ax.set_title("Zehirlenme saldırısına dayanıklılık (Random Forest)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "poisoning_results.png", dpi=130)
    print(f"Sonuçlar: {out}")


if __name__ == "__main__":
    main()
