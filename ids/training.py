"""Uçtan uca eğitim ve değerlendirme hattı (İş Paketi 1, 2 ve 5)."""
from __future__ import annotations

import csv
import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from . import metrics as M
from .config import resolve
from .data import NORMAL, load_dataset
from .models import build_model, is_available, load_model
from .preprocess import Preprocessor, balance_with_smote

log = logging.getLogger(__name__)

BASELINE_MODELS = ["logistic_regression", "mlp"]
BASE_MODELS = BASELINE_MODELS + ["decision_tree", "random_forest", "xgboost", "lightgbm", "cnn_lstm"]

# TÜBİTAK çalışma takvimindeki başarı ölçütleri
TARGET_ACCURACY = 0.90
TARGET_AUC = 0.95


def artifacts_dir(cfg: dict, task: str) -> Path:
    """Sonuç klasörü. Rastgele bölme sonuçları ayrı klasöre yazılır ki resmi
    ayrımın sonuçları (ve arayüzün kullandığı modeller) üzerine yazılmasın."""
    name = task
    if cfg["dataset"]["name"] == "unsw_nb15" and cfg["dataset"].get("unsw_split") == "random":
        name = f"{task}_rastgele"
    return resolve(cfg["app"]["artifacts_dir"]) / name


@dataclass
class PreparedData:
    X_tr: np.ndarray
    y_tr: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_te: np.ndarray
    y_te: np.ndarray
    pre: Preprocessor
    class_names: list
    bundle: object


def prepare_data(cfg: dict, task: str, seed: int | None = None, bundle=None) -> PreparedData:
    """Veri yükleme + etiketleme + eğitim/doğrulama ayrımı + ön işleme + SMOTE.

    Eğitim betiği ve istatistiksel analiz betiği aynı adımları bu fonksiyonla yapar.
    """
    pp_cfg = cfg["preprocess"]
    rs = int(seed if seed is not None else pp_cfg.get("random_state", 42))
    bundle = bundle or load_dataset(cfg)
    pre = Preprocessor(bundle.categorical_cols, scaler=pp_cfg.get("scaler", "minmax"),
                       log_transform=pp_cfg.get("log_transform", True),
                       onehot_min_frequency=int(pp_cfg.get("onehot_min_frequency", 50)))
    if task == "binary":
        y_all, y_test = bundle.y_train_bin, bundle.y_test_bin
        class_names = [NORMAL, "Saldırı"]
        pre.fit_labels(bundle.y_train_cat.where(bundle.y_train_cat == NORMAL, "Saldırı"))
    else:
        y_all = pre.fit_labels(bundle.y_train_cat)
        y_test = pre.encode_labels(bundle.y_test_cat)
        class_names = list(pre.label_encoder.classes_)
    idx = np.arange(len(y_all))
    tr_idx, val_idx = train_test_split(idx, test_size=float(pp_cfg.get("val_size", 0.15)),
                                       stratify=y_all, random_state=rs)
    X_tr = pre.fit_transform(bundle.X_train.iloc[tr_idx])
    X_val = pre.transform(bundle.X_train.iloc[val_idx])
    X_te = pre.transform(bundle.X_test)
    y_tr, y_val = y_all[tr_idx], y_all[val_idx]
    if pp_cfg.get("smote", True):
        X_tr, y_tr = balance_with_smote(X_tr, y_tr, random_state=rs)
    return PreparedData(X_tr, y_tr, X_val, y_val, X_te, y_test, pre, class_names, bundle)


def tune_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Doğrulama verisinde doğruluğu en yüksek yapan karar eşiği (test setine dokunulmaz)."""
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    acc = [((p_val >= t).astype(int) == y_val).mean() for t in grid]
    return float(grid[int(np.argmax(acc))])


def run_training(cfg: dict, only: list[str] | None = None, task: str | None = None) -> list[dict]:
    task = task or cfg.get("task", "binary")
    out = artifacts_dir(cfg, task)
    rep = out / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    pp_cfg = cfg["preprocess"]

    # 1-2) Veri, ayrım, ön işleme ------------------------------------------
    t0 = time.time()
    d = prepare_data(cfg, task)
    bundle, pre, class_names = d.bundle, d.pre, d.class_names
    log.info("\n%s", bundle.summary())
    (rep / "dataset_summary.txt").write_text(bundle.summary(), encoding="utf-8")
    X_tr, y_tr, X_val, y_val, X_te, y_test = d.X_tr, d.y_tr, d.X_val, d.y_val, d.X_te, d.y_te
    n_classes = len(class_names)
    pre.save(out / "preprocessor.joblib")
    log.info("Hazırlık tamamlandı (%.1f sn). Eğitim matrisi: %s", time.time() - t0, X_tr.shape)

    # 3) Modeller ------------------------------------------------------------
    mcfg = cfg["models"]
    wanted = only or [m for m in BASE_MODELS + ["ensemble"] if mcfg.get(m, {}).get("enabled")]
    trained: dict = {}
    results: list[dict] = []
    roc_data: dict = {}

    def evaluate(name, model, train_sec):
        t = time.time()
        proba = model.predict_proba(X_te)
        pred_ms = (time.time() - t) / len(X_te) * 1000
        thr = float(cfg["detection"].get("threshold", 0.5))
        m = M.compute_metrics(y_test, proba, threshold=thr)
        m.update(model=model.display_name, key=name, train_seconds=round(train_sec, 2),
                 predict_ms_per_sample=round(pred_ms, 4))
        if n_classes == 2:
            # Eşik, DOĞRULAMA verisinde seçilir; test seti yalnızca raporlamada kullanılır
            t_best = tune_threshold(y_val, model.predict_proba(X_val)[:, 1])
            mt = M.compute_metrics(y_test, proba, threshold=t_best)
            m.update(tuned_threshold=t_best, tuned_accuracy=mt["accuracy"], tuned_f1=mt["f1"],
                     tuned_precision=mt["precision"], tuned_recall=mt["recall"], tuned_fpr=mt["fpr"])
        results.append(m)
        (rep / f"classification_report_{name}.txt").write_text(
            M.text_report(y_test, proba, class_names, thr), encoding="utf-8")
        M.plot_confusion(y_test, proba, class_names, rep / f"confusion_{name}.png",
                         f"Karışıklık Matrisi — {model.display_name}", thr)
        if n_classes == 2:
            roc_data[model.display_name] = (y_test, proba[:, 1])
        log.info("%-28s Acc=%.4f  F1=%.4f  AUC=%.4f  (eğitim %.1f sn)",
                 model.display_name, m["accuracy"], m["f1"], m["roc_auc"], train_sec)

    for name in [w for w in wanted if w != "ensemble"]:
        if not is_available(name):
            log.warning("%s atlandı: gerekli kütüphane kurulu değil", name)
            continue
        model = build_model(name, n_classes, mcfg.get(name, {}))
        log.info("Eğitiliyor: %s", model.display_name)
        t = time.time()
        model.fit(X_tr, y_tr, X_val, y_val)
        train_sec = time.time() - t
        model.save(out / name)
        trained[name] = model
        evaluate(name, model, train_sec)
        if hasattr(model, "feature_importances") and model.feature_importances() is not None:
            M.plot_feature_importance(model.feature_importances(), pre.output_feature_names,
                                      rep / f"importance_{name}.png",
                                      f"Özellik Önemi — {model.display_name}")
        if model.history:
            M.plot_history(model.history, rep / f"history_{name}.png")

    if "ensemble" in wanted:
        from .models.ensemble import EnsembleModel
        members = {}
        for mname in mcfg.get("ensemble", {}).get("members", []):
            if mname in trained:
                members[mname] = trained[mname]
            elif (out / mname / "meta.json").exists():
                members[mname] = load_model(out / mname)
        if len(members) < 2 and len(trained) >= 2:
            log.warning("Ensemble üyeleri eksik; bu çalıştırmada eğitilen tüm modeller kullanılacak")
            members = dict(trained)
        if len(members) >= 2:
            ens = EnsembleModel(n_classes, members)
            t = time.time()
            ens.fit(X_tr, y_tr, X_val, y_val)
            ens.save(out / "ensemble")
            evaluate("ensemble", ens, time.time() - t)
        else:
            log.warning("Ensemble için en az 2 eğitilmiş üye gerekir; atlandı")

    # 4) Raporlar ------------------------------------------------------------
    if results:
        keep = None if only else {m for m in BASE_MODELS + ["ensemble"] if mcfg.get(m, {}).get("enabled")}
        _write_reports(rep, results, roc_data, n_classes, keep=keep)
        if keep is not None:      # kapatılan / kaldırılan modellerin eski kayıtlarını temizle
            import shutil
            for d in [p for p in out.iterdir() if (p / "meta.json").exists()]:
                if d.name not in keep:
                    shutil.rmtree(d, ignore_errors=True)
                    for f in rep.glob(f"*_{d.name}.*"):
                        f.unlink(missing_ok=True)
    run_info = {
        "dataset": bundle.name, "task": task, "class_names": class_names,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "n_train": int(len(y_tr)), "n_val": int(len(y_val)), "n_test": int(len(y_test)),
        "n_features_raw": len(pre.feature_cols), "n_features_model": int(X_te.shape[1]),
        "smote": bool(pp_cfg.get("smote", True)),
        "models": [r["key"] for r in results],
    }
    # Önceki çalıştırmada eğitilmiş modelleri koru
    old = out / "run_info.json"
    if old.exists() and only:
        prev = json.loads(old.read_text(encoding="utf-8"))
        run_info["models"] = sorted(set(prev.get("models", [])) | set(run_info["models"]))
    old.write_text(json.dumps(run_info, indent=2, ensure_ascii=False), encoding="utf-8")
    _record_in_db(cfg, bundle.name, task, results)
    return results


def _write_reports(rep: Path, results: list[dict], roc_data: dict, n_classes: int,
                   keep: set | None = None):
    # Önceki sonuçlarla birleştir (sadece bazı modeller yeniden eğitildiyse);
    # keep verilirse yapılandırmada kapatılan modellerin eski satırları atılır
    path = rep / "metrics.json"
    merged = {}
    if path.exists():
        merged = {r["key"]: r for r in json.loads(path.read_text(encoding="utf-8"))}
    if keep is not None:
        merged = {k: v for k, v in merged.items() if k in keep}
    merged.update({r["key"]: r for r in results})
    table = sorted(merged.values(), key=lambda r: r["f1"], reverse=True)
    for r in table:
        r["meets_targets"] = bool(r["accuracy"] >= TARGET_ACCURACY and r["roc_auc"] >= TARGET_AUC)
        if "tuned_accuracy" in r:
            r["meets_targets_tuned"] = bool(r["tuned_accuracy"] >= TARGET_ACCURACY
                                            and r["roc_auc"] >= TARGET_AUC)
    path.write_text(json.dumps(table, indent=2, ensure_ascii=False), encoding="utf-8")

    cols = ["model", "accuracy", "precision", "recall", "specificity", "f1", "roc_auc",
            "fpr", "fnr", "train_seconds", "predict_ms_per_sample", "meets_targets",
            "tuned_threshold", "tuned_accuracy", "tuned_f1", "tuned_fpr", "meets_targets_tuned"]
    with open(rep / "comparison.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in table:
            w.writerow({k: (round(r[k], 4) if isinstance(r.get(k), float) else r.get(k))
                        for k in cols})
    M.plot_comparison(table, rep / "comparison.png")
    if n_classes == 2 and roc_data:
        M.plot_roc(roc_data, rep / "roc_curves.png")

    print("\n" + "=" * 92)
    print(f"{'Model':<28}{'Doğruluk':>10}{'Kesinlik':>10}{'Duyarlılık':>11}{'F1':>9}"
          f"{'ROC-AUC':>9}{'FPR':>8}  Hedef")
    print("-" * 92)
    for r in table:
        ok = "✓" if r["meets_targets"] else "✗"
        print(f"{r['model']:<28}{r['accuracy']:>10.4f}{r['precision']:>10.4f}{r['recall']:>11.4f}"
              f"{r['f1']:>9.4f}{r['roc_auc']:>9.4f}{r['fpr']:>8.4f}  {ok}")
    print("=" * 92)
    if any("tuned_accuracy" in r for r in table):
        print("Doğrulama verisiyle ayarlanmış eşik ile (test seti kullanılmadan seçildi):")
        for r in table:
            if "tuned_accuracy" in r:
                ok = "✓" if r.get("meets_targets_tuned") else "✗"
                print(f"  {r['model']:<26} eşik={r['tuned_threshold']:.2f}  Doğruluk={r['tuned_accuracy']:.4f}"
                      f"  F1={r['tuned_f1']:.4f}  FPR={r['tuned_fpr']:.4f}  {ok}")
        print("-" * 92)
    print(f"Hedef (TÜBİTAK takvimi): Doğruluk ≥ {TARGET_ACCURACY:.0%}, ROC-AUC ≥ {TARGET_AUC}")
    print(f"Raporlar: {rep}\n")


def _record_in_db(cfg, dataset_name, task, results):
    try:
        from .db import Database
        db = Database(resolve(cfg["app"]["db_path"]))
        for r in results:
            db.add_model_run(r["key"], r["model"], dataset_name, task, r)
    except Exception as e:  # veritabanı opsiyonel
        log.warning("Model sonuçları veritabanına yazılamadı: %s", e)
