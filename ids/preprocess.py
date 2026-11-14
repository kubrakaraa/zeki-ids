"""Veri ön işleme ve özellik hazırlama.

Adımlar (TÜBİTAK İş Paketi 1):
    1. Sonsuz/eksik değerlerin temizlenmesi
    2. Kategorik sütunların One-Hot kodlanması (nadir değerler birleştirilir)
    3. Çarpık sayısal sütunlara log1p dönüşümü
    4. Min-Max (veya Standard) ölçekleme
    5. (Sadece eğitim verisinde) SMOTE ile sınıf dengeleme
"""
from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, LabelEncoder, MinMaxScaler,
                                   OneHotEncoder, StandardScaler)

log = logging.getLogger(__name__)


def _signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


class Preprocessor:
    """Ham ağ akışı tablosunu modele hazır sayısal matrise çevirir."""

    def __init__(self, categorical_cols: list[str] | None = None, scaler: str = "minmax",
                 log_transform: bool = True, onehot_min_frequency: int = 50):
        self.categorical_cols = list(categorical_cols or [])
        self.scaler = scaler
        self.log_transform = log_transform
        self.onehot_min_frequency = onehot_min_frequency
        self.numeric_cols: list[str] = []
        self.feature_cols: list[str] = []
        self.ct: ColumnTransformer | None = None
        self.label_encoder: LabelEncoder | None = None

    # ------------------------------------------------------------------
    def _align(self, X: pd.DataFrame) -> pd.DataFrame:
        """Eksik sütunları tamamlar, fazla sütunları atar (yüklenen CSV'ler için)."""
        X = X.copy()
        X.columns = [str(c).strip() for c in X.columns]
        for c in self.feature_cols:
            if c not in X.columns:
                X[c] = "none" if c in self.categorical_cols else 0
        X = X[self.feature_cols]
        for c in self.numeric_cols:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        X[self.numeric_cols] = X[self.numeric_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
        for c in self.categorical_cols:
            X[c] = X[c].astype(str).fillna("none")
        return X

    def fit(self, X: pd.DataFrame) -> "Preprocessor":
        self.feature_cols = [str(c).strip() for c in X.columns]
        self.categorical_cols = [c for c in self.categorical_cols if c in self.feature_cols]
        self.numeric_cols = [c for c in self.feature_cols if c not in self.categorical_cols]
        X = self._align(X)

        num_steps = []
        if self.log_transform:
            num_steps.append(("log", FunctionTransformer(_signed_log1p, feature_names_out="one-to-one")))
        num_steps.append(("scale", MinMaxScaler() if self.scaler == "minmax" else StandardScaler()))

        transformers = [("num", Pipeline(num_steps), self.numeric_cols)]
        if self.categorical_cols:
            transformers.append((
                "cat",
                OneHotEncoder(handle_unknown="infrequent_if_exist",
                              min_frequency=self.onehot_min_frequency,
                              sparse_output=False),
                self.categorical_cols,
            ))
        self.ct = ColumnTransformer(transformers, remainder="drop")
        self.ct.fit(X)
        log.info("Ön işleme: %d ham özellik -> %d model özelliği",
                 len(self.feature_cols), len(self.output_feature_names))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        assert self.ct is not None, "Önce fit() çağrılmalı"
        out = self.ct.transform(self._align(X)).astype(np.float32)
        # MinMax ölçekleyici test verisinde [0,1] dışına taşabilir; kırp
        if self.scaler == "minmax":
            np.clip(out, -1.0, 2.0, out=out)
        return out

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)

    @property
    def output_feature_names(self) -> list[str]:
        return list(self.ct.get_feature_names_out()) if self.ct is not None else []

    # ------------------------------------------------------------------
    def fit_labels(self, y_cat: pd.Series) -> np.ndarray:
        self.label_encoder = LabelEncoder().fit(y_cat)
        return self.label_encoder.transform(y_cat)

    def encode_labels(self, y_cat: pd.Series) -> np.ndarray:
        known = set(self.label_encoder.classes_)
        y = y_cat.where(y_cat.isin(known), self.label_encoder.classes_[0])
        return self.label_encoder.transform(y)

    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "Preprocessor":
        return joblib.load(path)


# ---------------------------------------------------------------------------
def balance_with_smote(X: np.ndarray, y: np.ndarray, random_state: int = 42,
                       max_per_class: int | None = None):
    """SMOTE ile azınlık sınıflarını çoğaltır.

    imbalanced-learn kurulu değilse basit rastgele çoğaltmaya (random
    oversampling) geri düşer; böylece kod her ortamda çalışır.
    """
    classes, counts = np.unique(y, return_counts=True)
    target = int(counts.max()) if max_per_class is None else min(int(counts.max()), max_per_class)
    strategy = {int(c): max(int(n), target) for c, n in zip(classes, counts) if n < target}
    if not strategy:
        return X, y
    try:
        from imblearn.over_sampling import SMOTE
        k = max(1, min(5, int(counts.min()) - 1))
        sm = SMOTE(sampling_strategy=strategy, k_neighbors=k, random_state=random_state)
        Xb, yb = sm.fit_resample(X, y)
        log.info("SMOTE uygulandı: %d -> %d örnek", len(y), len(yb))
        return Xb.astype(np.float32), yb
    except ImportError:
        log.warning("imbalanced-learn bulunamadı; rastgele çoğaltma kullanılıyor")
        rng = np.random.default_rng(random_state)
        Xs, ys = [X], [y]
        for c, n_target in strategy.items():
            idx = np.flatnonzero(y == c)
            extra = rng.choice(idx, n_target - len(idx), replace=True)
            Xs.append(X[extra])
            ys.append(y[extra])
        return np.vstack(Xs).astype(np.float32), np.concatenate(ys)
