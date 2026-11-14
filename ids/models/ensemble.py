"""Topluluk (ensemble) öğrenme — yumuşak oylama (soft voting).

Vellela vd. (2024) "Improving Network Security Using Intelligent Ensemble
Techniques" çalışmasındaki fikir doğrultusunda, farklı yapıdaki modellerin
(ağaç tabanlı + derin öğrenme) olasılık çıktıları ağırlıklı ortalama ile
birleştirilir. Ağırlıklar, her üyenin doğrulama F1 skoruna göre belirlenir.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .base import BaseModel


class EnsembleModel(BaseModel):
    name, display_name = "ensemble", "Ensemble (Soft Voting)"

    def __init__(self, n_classes: int = 2, members: dict[str, BaseModel] | None = None,
                 weights: dict[str, float] | None = None, **params):
        super().__init__(n_classes, **params)
        self.members = members or {}
        self.weights = weights or {k: 1.0 for k in self.members}

    def fit(self, X, y, X_val=None, y_val=None):
        """Üyeler önceden eğitilmiştir; burada sadece ağırlıklar hesaplanır."""
        if X_val is not None and y_val is not None:
            from sklearn.metrics import f1_score
            avg = "binary" if self.n_classes == 2 else "macro"
            for name, m in self.members.items():
                self.weights[name] = max(f1_score(y_val, m.predict(X_val), average=avg), 1e-3)
        return self

    def predict_proba(self, X):
        total = sum(self.weights.values())
        out = np.zeros((len(X), self.n_classes))
        for name, m in self.members.items():
            out += self.weights[name] / total * m.predict_proba(X)
        return out

    def _save_impl(self, directory: Path):
        (directory / "ensemble.json").write_text(
            json.dumps({"members": list(self.members), "weights": self.weights}, indent=2),
            encoding="utf-8")

    @classmethod
    def _load_impl(cls, directory: Path, meta: dict):
        from .registry import load_model
        spec = json.loads((directory / "ensemble.json").read_text(encoding="utf-8"))
        members = {n: load_model(directory.parent / n) for n in spec["members"]}
        return cls(n_classes=meta["n_classes"], members=members, weights=spec["weights"])
