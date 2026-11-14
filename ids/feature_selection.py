"""Gri Kurt Optimizasyonu (Grey Wolf Optimizer, GWO) ile özellik seçimi.

Kaynaklar:
    * Mirjalili, S., Mirjalili, S. M. ve Lewis, A. (2014). Grey Wolf Optimizer.
      Advances in Engineering Software, 69, 46–61.  (orijinal GWO)
    * Emary, E., Zawbaa, H. M. ve Hassanien, A. E. (2016). Binary grey wolf
      optimization approaches for feature selection. Neurocomputing, 172, 371–381.
      (ikili / binary GWO — burada kullanılan sigmoid aktarım yaklaşımı)
    * Almomani, O. (2020). A Feature Selection Model for Network Intrusion Detection
      System Based on PSO, GWO, FFA and GA Algorithms. Symmetry, 12(6), 1046.
      (UNSW-NB15 üzerinde GWO ile özellik seçimi)

Fikir:
    Her kurt, ham özellik sayısı uzunluğunda bir 0/1 vektörüdür (1 = özellik seçildi).
    Sürünün en iyi üç kurdu alfa (α), beta (β) ve delta (δ) liderlerdir; diğer kurtlar
    her turda bu üç liderin konumuna doğru hareket eder. Sürekli konum, sigmoid aktarım
    fonksiyonuyla olasılığa çevrilip 0/1'e yuvarlanır (ikili GWO).

    Uygunluk (fitness) — küçük olan daha iyi:
        f = w · hata + (1 − w) · (seçilen_özellik / toplam_özellik)
    Hata, seçilen özelliklerle eğitilen hızlı bir sınıflandırıcının DOĞRULAMA
    verisindeki hatasıdır: metric="f1" ise 1 − F1 (kesinlik ve duyarlılığı birlikte
    gözetir, varsayılan), metric="accuracy" ise 1 − doğruluk. Test setine seçim
    sırasında hiç dokunulmaz.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from .data import NORMAL, DatasetBundle
from .models import build_model, is_available
from .preprocess import Preprocessor

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# İkili Gri Kurt Optimizasyonu (genel algoritma — herhangi bir uygunluk fonksiyonuyla çalışır)
# ---------------------------------------------------------------------------
@dataclass
class GWOResult:
    mask: np.ndarray                       # en iyi özellik alt kümesi (0/1)
    fitness: float                         # alfa kurdun uygunluk değeri
    curve: list[float] = field(default_factory=list)   # tur başına en iyi uygunluk
    evaluations: int = 0                   # hesaplanan farklı alt küme sayısı
    seconds: float = 0.0


class BinaryGWO:
    """İkili Gri Kurt Optimizasyonu (Emary vd., 2016 — sigmoid aktarımlı sürüm)."""

    def __init__(self, n_features: int, fitness_fn, n_wolves: int = 10, n_iter: int = 30,
                 seed: int = 42, min_features: int = 1):
        if n_features < 1:
            raise ValueError("En az bir özellik gerekli")
        self.n = int(n_features)
        self.fitness_fn = fitness_fn
        self.n_wolves = max(int(n_wolves), 3)          # α, β, δ için en az 3 kurt
        self.n_iter = max(int(n_iter), 1)
        self.rng = np.random.default_rng(seed)
        self.min_features = max(1, min(int(min_features), self.n))
        self._cache: dict[bytes, float] = {}

    # Sürekli konum → 0/1 (sigmoid aktarım fonksiyonu, Emary vd. 2016)
    def _binarize(self, x: np.ndarray) -> np.ndarray:
        prob = 1.0 / (1.0 + np.exp(-10.0 * (x - 0.5)))
        mask = (self.rng.random(x.shape) < prob).astype(np.int8)
        return self._repair(mask)

    def _repair(self, mask: np.ndarray) -> np.ndarray:
        """Hiç (ya da çok az) özellik seçilmemişse rastgele özellik ekler."""
        k = int(mask.sum())
        if k < self.min_features:
            off = np.flatnonzero(mask == 0)
            add = self.rng.choice(off, size=self.min_features - k, replace=False)
            mask = mask.copy()
            mask[add] = 1
        return mask

    def _evaluate(self, mask: np.ndarray) -> float:
        key = mask.tobytes()
        if key not in self._cache:                    # aynı alt küme tekrar eğitilmez
            self._cache[key] = float(self.fitness_fn(mask))
        return self._cache[key]

    def run(self, callback=None) -> GWOResult:
        t0 = time.time()
        # Başlangıç: her kurt rastgele bir özellik alt kümesi
        pos = self.rng.random((self.n_wolves, self.n))
        masks = np.array([self._repair((p > 0.5).astype(np.int8)) for p in pos])
        pos = masks.astype(float)
        fit = np.array([self._evaluate(m) for m in masks])
        curve: list[float] = []

        for it in range(self.n_iter):
            order = np.argsort(fit)
            leaders = pos[order[:3]].copy()          # α, β, δ
            a = 2.0 - 2.0 * it / max(self.n_iter - 1, 1)   # 2 → 0 (keşiften sömürüye)

            new_pos = np.empty_like(pos)
            for i in range(self.n_wolves):
                x = np.zeros(self.n)
                for leader in leaders:                 # avın etrafını sarma
                    r1, r2 = self.rng.random(self.n), self.rng.random(self.n)
                    A = 2.0 * a * r1 - a
                    C = 2.0 * r2
                    D = np.abs(C * leader - pos[i])
                    x += leader - A * D
                new_pos[i] = x / 3.0                   # X = (X1 + X2 + X3) / 3
            masks = np.array([self._binarize(p) for p in new_pos])
            pos = masks.astype(float)
            fit = np.array([self._evaluate(m) for m in masks])

            # Liderler kaybolmasın: önceki α, β, δ en kötü kurtların yerine korunur (elitizm)
            worst = np.argsort(fit)[-3:]
            for w, leader in zip(worst, leaders):
                lf = self._evaluate(leader.astype(np.int8))
                if lf < fit[w]:
                    pos[w], fit[w] = leader, lf

            best = int(np.argmin(fit))
            curve.append(float(fit[best]))
            log.info("GWO tur %d/%d: en iyi uygunluk %.4f (%d özellik)",
                     it + 1, self.n_iter, fit[best], int(pos[best].sum()))
            if callback:
                callback(it + 1, float(fit[best]), pos[best].astype(np.int8))

        best = int(np.argmin(fit))
        return GWOResult(mask=pos[best].astype(np.int8), fitness=float(fit[best]), curve=curve,
                         evaluations=len(self._cache), seconds=round(time.time() - t0, 1))


# ---------------------------------------------------------------------------
# Veri setine uygulama: ham sütunlar üzerinde (One-Hot öncesi) özellik seçimi
# ---------------------------------------------------------------------------
def subset_bundle(bundle: DatasetBundle, columns: list[str]) -> DatasetBundle:
    """Sadece verilen ham sütunları içeren yeni bir veri paketi döndürür."""
    cols = [c for c in bundle.X_train.columns if c in set(columns)]
    return DatasetBundle(bundle.name, bundle.X_train[cols], bundle.y_train_cat,
                         bundle.X_test[cols], bundle.y_test_cat,
                         [c for c in bundle.categorical_cols if c in cols], bundle.meta_cols)


def _stratified_sample(idx: np.ndarray, y: np.ndarray, n: int, rs: int) -> np.ndarray:
    if n <= 0 or n >= len(idx):
        return idx
    keep, _ = train_test_split(idx, train_size=n, stratify=y[idx], random_state=rs)
    return np.sort(keep)


def gwo_feature_selection(bundle: DatasetBundle, cfg: dict, task: str = "binary",
                          callback=None) -> dict:
    """UNSW-NB15 ham özellikleri üzerinde ikili GWO ile özellik seçimi yapar.

    Seçim yalnızca EĞİTİM setinin içinden ayrılan eğitim/doğrulama parçalarıyla yapılır;
    test seti kullanılmaz. Hız için tabakalı alt örnek ve hızlı bir sınıflandırıcı kullanılır.
    """
    fs = cfg.get("feature_selection", {})
    pp = cfg["preprocess"]
    rs = int(fs.get("random_state", pp.get("random_state", 42)))
    w = float(fs.get("error_weight", 0.99))
    metric = str(fs.get("metric", "f1")).lower()
    model_name = fs.get("fitness_model", "lightgbm")
    if not is_available(model_name):
        log.warning("%s kurulu değil; uygunluk modeli olarak decision_tree kullanılıyor", model_name)
        model_name = "decision_tree"
    model_params = dict(cfg.get("models", {}).get(model_name, {}))
    model_params.setdefault("random_state", rs)

    columns = list(bundle.X_train.columns)
    if task == "binary":
        y_all = bundle.y_train_bin
        n_classes = 2
    else:
        pre_l = Preprocessor()
        y_all = pre_l.fit_labels(bundle.y_train_cat)
        n_classes = len(pre_l.label_encoder.classes_)

    idx = np.arange(len(y_all))
    tr_idx, val_idx = train_test_split(idx, test_size=float(pp.get("val_size", 0.15)),
                                       stratify=y_all, random_state=rs)
    tr_idx = _stratified_sample(tr_idx, y_all, int(fs.get("train_samples", 30000)), rs)
    val_idx = _stratified_sample(val_idx, y_all, int(fs.get("val_samples", 10000)), rs)
    X_tr_raw, X_val_raw = bundle.X_train.iloc[tr_idx], bundle.X_train.iloc[val_idx]
    y_tr, y_val = y_all[tr_idx], y_all[val_idx]

    def fitness(mask: np.ndarray) -> float:
        cols = [c for c, m in zip(columns, mask) if m]
        pre = Preprocessor([c for c in bundle.categorical_cols if c in cols],
                           scaler=pp.get("scaler", "minmax"),
                           log_transform=pp.get("log_transform", True),
                           onehot_min_frequency=int(pp.get("onehot_min_frequency", 50)))
        Xt = pre.fit_transform(X_tr_raw[cols])
        Xv = pre.transform(X_val_raw[cols])
        model = build_model(model_name, n_classes, model_params).fit(Xt, y_tr)
        pred = model.predict_proba(Xv).argmax(axis=1)
        if metric == "f1":
            avg = "binary" if n_classes == 2 else "macro"
            err = 1.0 - float(f1_score(y_val, pred, average=avg, zero_division=0))
        else:
            err = float((pred != y_val).mean())
        return w * err + (1.0 - w) * len(cols) / len(columns)

    log.info("GWO özellik seçimi: %d ham özellik, %d kurt × %d tur, uygunluk modeli=%s, "
             "eğitim=%d / doğrulama=%d örnek", len(columns), int(fs.get("wolves", 10)),
             int(fs.get("iterations", 30)), model_name, len(tr_idx), len(val_idx))
    gwo = BinaryGWO(len(columns), fitness, n_wolves=int(fs.get("wolves", 10)),
                    n_iter=int(fs.get("iterations", 30)), seed=rs,
                    min_features=int(fs.get("min_features", 3)))
    res = gwo.run(callback=callback)

    full_fit = fitness(np.ones(len(columns), dtype=np.int8))
    selected = [c for c, m in zip(columns, res.mask) if m]
    return {
        "task": task,
        "dataset": bundle.name,
        "n_features_total": len(columns),
        "n_features_selected": len(selected),
        "selected_features": selected,
        "removed_features": [c for c in columns if c not in selected],
        "fitness_selected": round(res.fitness, 5),
        "fitness_all_features": round(full_fit, 5),
        "val_error_selected": round((res.fitness - (1 - w) * len(selected) / len(columns)) / w, 5),
        "val_error_all_features": round((full_fit - (1 - w)) / w, 5),
        "convergence": [round(v, 5) for v in res.curve],
        "evaluations": res.evaluations,
        "seconds": res.seconds,
        "metric": metric,
        "settings": {"wolves": gwo.n_wolves, "iterations": gwo.n_iter, "error_weight": w,
                     "metric": metric, "min_features": gwo.min_features,
                     "fitness_model": model_name, "train_samples": len(tr_idx),
                     "val_samples": len(val_idx), "random_state": rs},
    }


__all__ = ["BinaryGWO", "GWOResult", "gwo_feature_selection", "subset_bundle", "NORMAL"]
