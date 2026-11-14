"""İstatistiksel analiz — TÜBİTAK İş Paketi 5.

"Modellerin güvenilirliği ve genellenebilirliği istatistiksel analiz yöntemleriyle
test edilecektir" maddesini karşılar. Üç analiz yapar:

A) Tekrarlı deney: Her model farklı rastgele tohumlarla (eğitim/doğrulama ayrımı,
   SMOTE ve model başlangıcı değişir) N kez eğitilir; test setindeki metriklerin
   ortalama ± standart sapması ve %95 güven aralığı (t-dağılımı) raporlanır.
B) McNemar testi: Aynı test örnekleri üzerinde iki modelin hataları arasındaki farkın
   istatistiksel olarak anlamlı olup olmadığını sınar (p < 0,05 → anlamlı fark).
C) Bootstrap güven aralığı: Daha önce eğitilmiş (artifacts) modeller — CNN-LSTM ve
   Ensemble dahil — için test setinden 1000 kez yeniden örnekleme yapılarak doğruluk
   ve F1'in %95 güven aralığı hesaplanır.

Kullanım:
    python -m scripts.statistical_analysis                      # 5 tekrar, ağaç modelleri
    python -m scripts.statistical_analysis --runs 10
    python -m scripts.statistical_analysis --include-cnn --cnn-epochs 5   # CNN-LSTM de tekrarlansın (uzun)
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import logging
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from ids.config import load_config, resolve  # noqa: E402
from ids.data import load_dataset  # noqa: E402
from ids.metrics import compute_metrics  # noqa: E402
from ids.models import MODEL_CLASSES, build_model, is_available, load_model  # noqa: E402
from ids.preprocess import Preprocessor  # noqa: E402
from ids.training import artifacts_dir, prepare_data  # noqa: E402

log = logging.getLogger("istatistik")
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "fpr"]


def mcnemar(y, pred_a, pred_b) -> tuple[int, int, float, float]:
    """Süreklilik düzeltmeli McNemar testi. b: A doğru/B yanlış, c: A yanlış/B doğru."""
    a_ok, b_ok = pred_a == y, pred_b == y
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    if b + c == 0:
        return b, c, 0.0, 1.0
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return b, c, float(stat), float(stats.chi2.sf(stat, 1))


def bootstrap_ci(y, pred, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    correct = (pred == y)
    tp = (pred == 1) & (y == 1)
    fp = (pred == 1) & (y == 0)
    fn = (pred == 0) & (y == 1)
    accs, f1s = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        accs[i] = correct[idx].mean()
        t, p, f = tp[idx].sum(), fp[idx].sum(), fn[idx].sum()
        f1s[i] = 2 * t / (2 * t + p + f) if (2 * t + p + f) else 0.0
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))  # noqa: E731
    return q(accs), q(f1s)


def main():
    ap = argparse.ArgumentParser(description="İstatistiksel analiz (İP5)")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--models", nargs="*", default=["logistic_regression", "decision_tree", "random_forest",
                                                    "xgboost", "lightgbm", "mlp"])
    ap.add_argument("--include-cnn", action="store_true", help="CNN-LSTM'i de tekrarla (uzun sürer)")
    ap.add_argument("--cnn-epochs", type=int, default=5)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--split", choices=["official", "random"], default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")

    cfg = load_config()
    if a.dataset:
        cfg["dataset"]["name"] = a.dataset
    if a.split:
        cfg["dataset"]["unsw_split"] = a.split
    task = "binary"
    out = resolve(cfg["app"]["artifacts_dir"]) / "statistics" / artifacts_dir(cfg, task).name
    out.mkdir(parents=True, exist_ok=True)
    models = [m for m in a.models if is_available(m)]
    if a.include_cnn and is_available("cnn_lstm"):
        models.append("cnn_lstm")

    log.info("Veri yükleniyor...")
    bundle = load_dataset(cfg)
    y_test = bundle.y_test_bin

    # ---------------------------------------------------------------- A
    rows, preds0 = [], {}
    for run in range(a.runs):
        seed = 42 + run
        d = prepare_data(cfg, task, seed=seed, bundle=bundle)
        for name in models:
            params = {**cfg["models"].get(name, {}), "random_state": seed}
            if name == "cnn_lstm":
                params["epochs"] = a.cnn_epochs
            m = build_model(name, 2, params)
            t = time.time()
            m.fit(d.X_tr, d.y_tr, d.X_val, d.y_val)
            proba = m.predict_proba(d.X_te)
            r = compute_metrics(d.y_te, proba)
            rows.append({"model": m.display_name, "key": name, "run": run + 1, "seed": seed,
                         **{k: r[k] for k in METRICS}, "train_seconds": round(time.time() - t, 2)})
            if run == 0:
                preds0[m.display_name] = (proba[:, 1] >= 0.5).astype(int)
            log.info("Tekrar %d/%d  %-26s Acc=%.4f F1=%.4f", run + 1, a.runs, m.display_name,
                     r["accuracy"], r["f1"])
    df = pd.DataFrame(rows)
    df.to_csv(out / "repeated_runs.csv", index=False, encoding="utf-8-sig")

    summ = []
    for name, g in df.groupby("model", sort=False):
        row = {"model": name, "n": len(g)}
        for k in METRICS:
            mean, sd = g[k].mean(), g[k].std(ddof=1) if len(g) > 1 else 0.0
            h = stats.t.ppf(0.975, len(g) - 1) * sd / np.sqrt(len(g)) if len(g) > 1 else 0.0
            row.update({f"{k}_mean": mean, f"{k}_std": sd, f"{k}_ci_low": mean - h, f"{k}_ci_high": mean + h})
        summ.append(row)
    summ = pd.DataFrame(summ).sort_values("f1_mean", ascending=False)
    summ.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")

    # ---------------------------------------------------------------- B
    mc = []
    for (n1, p1), (n2, p2) in itertools.combinations(preds0.items(), 2):
        b, c, st, p = mcnemar(y_test, p1, p2)
        mc.append({"model_a": n1, "model_b": n2, "a_dogru_b_yanlis": b, "a_yanlis_b_dogru": c,
                   "chi2": round(st, 3), "p_value": p, "anlamli_fark": p < 0.05})

    # ---------------------------------------------------------------- C
    boot = []
    art = artifacts_dir(cfg, task)
    if (art / "preprocessor.joblib").exists():
        pre = Preprocessor.load(art / "preprocessor.joblib")
        X_te = pre.transform(bundle.X_test)
        saved_preds = {}
        for key in MODEL_CLASSES:
            if not (art / key / "meta.json").exists():
                continue
            try:
                m = load_model(art / key)
            except Exception as e:
                log.warning("%s yüklenemedi: %s", key, e)
                continue
            pred = (m.predict_proba(X_te)[:, 1] >= 0.5).astype(int)
            saved_preds[m.display_name] = pred
            (al, ah), (fl, fh) = bootstrap_ci(y_test, pred, a.bootstrap)
            boot.append({"model": m.display_name, "accuracy": float((pred == y_test).mean()),
                         "acc_ci_low": al, "acc_ci_high": ah, "f1_ci_low": fl, "f1_ci_high": fh})
            log.info("Bootstrap %-26s Acc=%.4f  %%95 GA [%.4f, %.4f]", m.display_name,
                     boot[-1]["accuracy"], al, ah)
        # Eğitilmiş modeller arasında McNemar (CNN-LSTM dahil)
        for (n1, p1), (n2, p2) in itertools.combinations(saved_preds.items(), 2):
            b, c, st, p = mcnemar(y_test, p1, p2)
            mc.append({"model_a": n1 + " *", "model_b": n2 + " *", "a_dogru_b_yanlis": b,
                       "a_yanlis_b_dogru": c, "chi2": round(st, 3), "p_value": p,
                       "anlamli_fark": p < 0.05})
    pd.DataFrame(mc).to_csv(out / "mcnemar.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(boot).to_csv(out / "bootstrap_ci.csv", index=False, encoding="utf-8-sig")

    # ---------------------------------------------------------------- grafik
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, k, lbl in [(axes[0], "accuracy", "Doğruluk"), (axes[1], "f1", "F1 skoru")]:
        names = list(df["model"].unique())
        ax.boxplot([df[df.model == n][k] for n in names], tick_labels=names)
        ax.set_title(f"{lbl} — {a.runs} tekrar")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "repeated_runs_boxplot.png", dpi=130)
    plt.close(fig)

    info = {"dataset": bundle.name, "runs": a.runs, "models": models, "bootstrap": a.bootstrap,
            "created": time.strftime("%Y-%m-%d %H:%M")}
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 96)
    print(f"A) {a.runs} tekrarlı deney — ortalama ± std  [%95 güven aralığı]")
    for _, r in summ.iterrows():
        print(f"  {r['model']:<26} Doğruluk {r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f} "
              f"[{r['accuracy_ci_low']:.4f}, {r['accuracy_ci_high']:.4f}]   "
              f"F1 {r['f1_mean']:.4f} ± {r['f1_std']:.4f}   AUC {r['roc_auc_mean']:.4f}")
    print("\nB) McNemar testi (p < 0,05 → iki model arasındaki fark istatistiksel olarak anlamlı)")
    for r in mc:
        print(f"  {r['model_a']:<28} vs {r['model_b']:<28} χ²={r['chi2']:>9}  p={r['p_value']:.2e}  "
              f"{'ANLAMLI' if r['anlamli_fark'] else 'anlamlı değil'}")
    if boot:
        print("\nC) Bootstrap %95 güven aralıkları (eğitilmiş modeller, * = artifacts)")
        for r in boot:
            print(f"  {r['model']:<26} Doğruluk {r['accuracy']:.4f} [{r['acc_ci_low']:.4f}, "
                  f"{r['acc_ci_high']:.4f}]  F1 [{r['f1_ci_low']:.4f}, {r['f1_ci_high']:.4f}]")
    print(f"\nSonuçlar: {out}")


if __name__ == "__main__":
    main()
