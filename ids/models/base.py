"""Tüm modeller için ortak arayüz."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class BaseModel:
    #: kısa ad (klasör adı ve config anahtarı)
    name: str = "base"
    #: raporlarda görünen ad
    display_name: str = "Base"

    def __init__(self, n_classes: int = 2, **params):
        self.n_classes = n_classes
        self.params = params
        self.history: dict | None = None

    # --- alt sınıflar uygular -------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray, X_val=None, y_val=None):
        raise NotImplementedError

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """(n_örnek, n_sınıf) boyutunda olasılık matrisi döndürür."""
        raise NotImplementedError

    def _save_impl(self, directory: Path) -> None:
        raise NotImplementedError

    @classmethod
    def _load_impl(cls, directory: Path, meta: dict) -> "BaseModel":
        raise NotImplementedError

    # --- ortak ---------------------------------------------------------
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        proba = self.predict_proba(X)
        if self.n_classes == 2:
            return (proba[:, 1] >= threshold).astype(int)
        return proba.argmax(axis=1)

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self._save_impl(directory)
        meta = {"name": self.name, "display_name": self.display_name,
                "n_classes": self.n_classes, "params": self.params}
        (directory / "meta.json").write_text(json.dumps(meta, indent=2, default=str),
                                             encoding="utf-8")
        if self.history:
            (directory / "history.json").write_text(json.dumps(self.history), encoding="utf-8")
