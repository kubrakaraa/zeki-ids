"""Ağaç tabanlı sınıflandırıcılar.

* Karar Ağacı  — IntruDTree (Sarker vd., 2020) temel çizgisi
* Random Forest — Oliveira vd. (2021), Wang vd. (2022)
* XGBoost      — TÜBİTAK B planında önerilen alternatif
* LightGBM     — AI@NTDS (Wang vd., 2022) ana modeli
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from .base import BaseModel


class SklearnModel(BaseModel):
    """scikit-learn uyumlu herhangi bir tahminciyi saran sınıf."""

    def _make_estimator(self):
        raise NotImplementedError

    def fit(self, X, y, X_val=None, y_val=None):
        self.estimator = self._make_estimator()
        self.estimator.fit(X, y)
        return self

    def predict_proba(self, X):
        proba = self.estimator.predict_proba(X)
        # Eğitimde bazı sınıflar yoksa sütunları tam sınıf sayısına genişlet
        if proba.shape[1] != self.n_classes:
            full = np.zeros((len(X), self.n_classes), dtype=float)
            full[:, self.estimator.classes_.astype(int)] = proba
            proba = full
        return proba

    def feature_importances(self) -> np.ndarray | None:
        return getattr(self.estimator, "feature_importances_", None)

    def _save_impl(self, directory: Path):
        joblib.dump(self.estimator, directory / "model.joblib")

    @classmethod
    def _load_impl(cls, directory: Path, meta: dict):
        obj = cls(n_classes=meta["n_classes"], **meta.get("params", {}))
        obj.estimator = joblib.load(directory / "model.joblib")
        return obj


class DecisionTreeModel(SklearnModel):
    name, display_name = "decision_tree", "Karar Ağacı (IntruDTree)"

    def _make_estimator(self):
        return DecisionTreeClassifier(max_depth=self.params.get("max_depth", 20),
                                      class_weight="balanced",
                                      random_state=self.params.get("random_state", 42))


class RandomForestModel(SklearnModel):
    name, display_name = "random_forest", "Random Forest"

    def _make_estimator(self):
        return RandomForestClassifier(n_estimators=self.params.get("n_estimators", 200),
                                      max_depth=self.params.get("max_depth"),
                                      n_jobs=-1, random_state=self.params.get("random_state", 42))


class XGBoostModel(SklearnModel):
    name, display_name = "xgboost", "XGBoost"

    def _make_estimator(self):
        from xgboost import XGBClassifier
        kw = dict(n_estimators=self.params.get("n_estimators", 300),
                  max_depth=self.params.get("max_depth", 8),
                  learning_rate=self.params.get("learning_rate", 0.1),
                  tree_method="hist", n_jobs=-1,
                  random_state=self.params.get("random_state", 42))
        if self.n_classes == 2:
            kw.update(objective="binary:logistic", eval_metric="logloss")
        else:
            kw.update(objective="multi:softprob", eval_metric="mlogloss")
        return XGBClassifier(**kw)


class LightGBMModel(SklearnModel):
    name, display_name = "lightgbm", "LightGBM"

    def _make_estimator(self):
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=self.params.get("n_estimators", 300),
                              num_leaves=self.params.get("num_leaves", 31),
                              learning_rate=self.params.get("learning_rate", 0.1),
                              n_jobs=-1, random_state=self.params.get("random_state", 42),
                              verbose=-1)
