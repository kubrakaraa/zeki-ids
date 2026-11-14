"""Gri Kurt Optimizasyonu (GWO) ile özellik seçimi ve karşılaştırma deneyi.

1) UNSW-NB15'in 42 ham özelliği üzerinde ikili GWO ile en iyi özellik alt kümesini arar
   (seçim yalnızca eğitim/doğrulama verisiyle yapılır, test setine dokunulmaz).
2) Seçilen modelleri hem TÜM özelliklerle hem de GWO'NUN SEÇTİĞİ özelliklerle eğitip
   test setinde karşılaştırır (doğruluk, kesinlik, duyarlılık, F1, ROC-AUC, süreler).

Sonuçlar: artifacts/feature_selection/
    gwo_<görev>.json        seçilen / çıkarılan özellikler, uygunluk değerleri
    yakinsama_<görev>.png   GWO yakınsama eğrisi (tur başına en iyi uygunluk)
    karsilastirma_<görev>.csv / .png   tüm özellikler vs GWO karşılaştırması
    ozet_<görev>.txt        tez için kısa metin özeti

Kullanım:
    python -m scripts.gwo_secim                         # varsayılan: 10 kurt × 30 tur, ikili görev
    python -m scripts.gwo_secim --wolves 8 --iter 15    # daha hızlı deneme
    python -m scripts.gwo_secim --include-cnn --cnn-epochs 5   # karşılaştırmaya CNN-LSTM de eklensin (uzun)
    python -m scripts.gwo_secim --only-compare          # seçimi tekrar yapma, kayıtlı sonucu kullan
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ids.config import load_config, resolve  # noqa: E402
from ids.data import load_dataset  # noqa: E402
from ids.feature_selection import gwo_feature_selection, subset_bundle  # noqa: E402
from ids.metrics import compute_metrics  # noqa: E402
from ids.models import build_model, is_available  # noqa: E402
from ids.training import prepare_data  # noqa: E402

log = logging.getLogger("gwo")
DEFAULT_MODELS = ["logistic_regression", "decision_tree", "random_forest", "xgboost", "lightgbm", "mlp"]
METRICS = [("accuracy", "Doğruluk"), ("precision", "Kesinlik"), ("recall", "Duyarlılık"),
           ("f1", "F1"), ("roc_auc", "ROC-AUC")]


def plot_convergence(curve: list[float], path, title: str):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(range(1, len(curve) + 1), curve, marker="o", ms=3, color="#2563eb")
    ax.set_xlabel("Tur (iterasyon)")
    ax.set_ylabel("En iyi uygunluk (küçük = iyi)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_compare(rows: list[dict], path, title: str):
    models = list(dict.fromkeys(r["model"] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(models))
    w = 0.38
    for ax, key, label in [(axes[0], "accuracy", "Doğruluk"), (axes[1], "f1", "F1-skoru")]:
        for j, (fs, color) in enumerate([("Tüm özellikler", "#94a3b8"), ("GWO", "#2563eb")]):
            vals = [next((r[key] for r in rows if r["model"] == m and r["features"] == fs), 0)
                    for m in models]
            ax.bar(x + (j - 0.5) * w, vals, w, label=fs, color=color)
        ax.set_xticks(x, models, rotation=15, ha="right")
        lo = min(r[key] for r in rows)
        ax.set_ylim(max(0.0, lo - 0.05), 1.0)
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def train_and_score(cfg, bundle, task, name, params, label):
    data = prepare_data(cfg, task, bundle=bundle)
    model = build_model(name, len(data.class_names), params)
    t = time.time()
    model.fit(data.X_tr, data.y_tr, data.X_val, data.y_val)
    train_s = time.time() - t
    t = time.time()
    proba = model.predict_proba(data.X_te)
    pred_ms = (time.time() - t) / len(data.X_te) * 1000
    m = compute_metrics(data.y_te, proba, threshold=float(cfg["detection"].get("threshold", 0.5)))
    row = {"model": model.display_name, "features": label,
           "n_raw_features": bundle.X_train.shape[1], "n_model_features": data.X_tr.shape[1],
           "train_seconds": round(train_s, 2), "predict_ms_per_sample": round(pred_ms, 4)}
    row.update({k: round(float(m[k]), 4) for k, _ in METRICS if k in m})
    log.info("%-26s %-15s Doğruluk=%.4f F1=%.4f (eğitim %.1f sn)",
             row["model"], label, row["accuracy"], row["f1"], train_s)
    return row


def main():
    ap = argparse.ArgumentParser(description="GWO ile özellik seçimi ve karşılaştırma")
    ap.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    ap.add_argument("--wolves", type=int, default=None, help="kurt (aday çözüm) sayısı")
    ap.add_argument("--iter", type=int, default=None, help="tur (iterasyon) sayısı")
    ap.add_argument("--samples", type=int, default=None, help="seçimde kullanılacak eğitim örneği")
    ap.add_argument("--models", nargs="*", default=None, help=f"karşılaştırılacak modeller ({' '.join(DEFAULT_MODELS)})")
    ap.add_argument("--include-cnn", action="store_true", help="karşılaştırmaya CNN-LSTM'i ekle (uzun sürer)")
    ap.add_argument("--cnn-epochs", type=int, default=5)
    ap.add_argument("--only-compare", action="store_true", help="kayıtlı GWO sonucunu kullan")
    ap.add_argument("--no-compare", action="store_true", help="sadece özellik seçimi yap")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")

    cfg = load_config()
    fs = cfg.setdefault("feature_selection", {})
    if a.wolves:
        fs["wolves"] = a.wolves
    if a.iter:
        fs["iterations"] = a.iter
    if a.samples:
        fs["train_samples"] = a.samples
    out = resolve(cfg["app"]["artifacts_dir"]) / "feature_selection"
    out.mkdir(parents=True, exist_ok=True)
    jpath = out / f"gwo_{a.task}.json"

    bundle = load_dataset(cfg)
    print(bundle.summary())

    # 1) GWO ile özellik seçimi
    if a.only_compare and jpath.exists():
        result = json.loads(jpath.read_text(encoding="utf-8"))
        print(f"\nKayıtlı GWO sonucu kullanılıyor: {jpath}")
    else:
        for f in out.glob(f"*_{a.task}.*"):     # önceki denemenin sonuçlarını sil
            f.unlink(missing_ok=True)
        print("\n=== 1) Gri Kurt Optimizasyonu ile özellik seçimi ===")
        result = gwo_feature_selection(bundle, cfg, task=a.task)
        jpath.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        plot_convergence(result["convergence"], out / f"yakinsama_{a.task}.png",
                         f"GWO yakınsama eğrisi ({result['settings']['wolves']} kurt × "
                         f"{result['settings']['iterations']} tur)")
    print(f"\nSeçilen özellik sayısı : {result['n_features_selected']} / {result['n_features_total']}")
    print("Seçilen özellikler    : " + ", ".join(result["selected_features"]))
    print("Çıkarılan özellikler  : " + ", ".join(result["removed_features"]))
    hata = "1 − F1" if result.get("metric", "accuracy") == "f1" else "hata oranı"
    print(f"Doğrulama ({hata:<10}): tüm özellikler {result['val_error_all_features']:.4f} | "
          f"GWO {result['val_error_selected']:.4f}   (süre {result['seconds']} sn)")
    if a.no_compare:
        return

    # 2) Tüm özellikler vs GWO karşılaştırması (test seti)
    print("\n=== 2) Karşılaştırma: tüm özellikler vs GWO'nun seçtiği özellikler (test seti) ===")
    names = a.models or list(DEFAULT_MODELS)
    if a.include_cnn and "cnn_lstm" not in names:
        names.append("cnn_lstm")
    sub = subset_bundle(bundle, result["selected_features"])
    rows = []
    for name in names:
        if not is_available(name):
            log.warning("%s atlandı: kütüphane kurulu değil", name)
            continue
        params = copy.deepcopy(cfg.get("models", {}).get(name, {}))
        if name == "cnn_lstm":
            params["epochs"] = a.cnn_epochs
        rows.append(train_and_score(cfg, bundle, a.task, name, params, "Tüm özellikler"))
        rows.append(train_and_score(cfg, sub, a.task, name, params, "GWO"))

    cols = ["model", "features", "n_raw_features", "n_model_features"] + [k for k, _ in METRICS] + \
           ["train_seconds", "predict_ms_per_sample"]
    with open(out / f"karsilastirma_{a.task}.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    plot_compare(rows, out / f"karsilastirma_{a.task}.png",
                 f"Tüm özellikler ({result['n_features_total']}) vs GWO ({result['n_features_selected']})")

    # 3) Tablo + tez için kısa özet
    lines = [f"GWO özellik seçimi ({a.task}) — {result['n_features_total']} ham özellikten "
             f"{result['n_features_selected']} tanesi seçildi.",
             "Seçilen: " + ", ".join(result["selected_features"]), "",
             f"{'Model':<26}{'Özellik':<16}{'Doğruluk':>9}{'Kesinlik':>9}{'Duyarlılık':>11}"
             f"{'F1':>8}{'AUC':>8}{'Eğitim(sn)':>11}"]
    for r in rows:
        lines.append(f"{r['model']:<26}{r['features']:<16}{r['accuracy']:>9.4f}{r['precision']:>9.4f}"
                     f"{r['recall']:>11.4f}{r['f1']:>8.4f}{r.get('roc_auc', float('nan')):>8.4f}"
                     f"{r['train_seconds']:>11.1f}")
    text = "\n".join(lines)
    (out / f"ozet_{a.task}.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"\nSonuçlar kaydedildi: {out}")


if __name__ == "__main__":
    main()
