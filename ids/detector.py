"""Eğitilmiş modellerle saldırı tespiti.

İki aşamalı karar:
    1. İkili model   (artifacts/binary)     → akış saldırı mı? + olasılık
    2. Çok sınıflı   (artifacts/multiclass) → saldırının türü (varsa)
Sonra kategori ve olasılığa göre bir önem derecesi (severity) atanır.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from .config import resolve
from .data import NORMAL, UNSW_CATEGORICAL, _clean_unsw
from .models import load_model
from .preprocess import Preprocessor

log = logging.getLogger(__name__)

SEVERITY_LEVELS = ["düşük", "orta", "yüksek", "kritik"]
CATEGORY_SEVERITY = {
    # UNSW-NB15
    "Worms": "kritik", "Backdoor": "kritik", "Shellcode": "kritik",
    "Exploits": "yüksek", "DoS": "yüksek", "Generic": "orta",
    "Reconnaissance": "orta", "Analysis": "orta", "Fuzzers": "düşük",
    # Kural motoru ve log analizi
    "BruteForce": "yüksek", "PortScan": "orta", "XSS": "yüksek",
    # Anomali tespiti (Isolation Forest)
    "Anomali": "düşük",
}


def severity_for(category: str | None, prob: float) -> str:
    base = SEVERITY_LEVELS.index(CATEGORY_SEVERITY.get(category or "", "orta"))
    if prob >= 0.97:
        base += 1
    elif prob < 0.70:
        base -= 1
    return SEVERITY_LEVELS[int(np.clip(base, 0, 3))]


class Detector:
    def __init__(self, artifacts_dir: str | Path, model_name: str = "ensemble",
                 threshold: float = 0.5):
        self.root = resolve(artifacts_dir)
        self.threshold = threshold
        self._lock = threading.Lock()
        self.model_name = None
        self.model = None
        self.pre: Preprocessor | None = None
        self.cat_model = None
        self.cat_pre: Preprocessor | None = None
        self.load(model_name)

    # ------------------------------------------------------------------
    @staticmethod
    def available_models(artifacts_dir, task="binary") -> list[str]:
        d = resolve(artifacts_dir) / task
        if not d.exists():
            return []
        from .models import MODEL_CLASSES     # artık kullanılmayan eski model klasörleri listelenmez
        return sorted(p.name for p in d.iterdir()
                      if (p / "meta.json").exists() and p.name in MODEL_CLASSES)

    def load(self, model_name: str):
        bin_dir = self.root / "binary"
        if not (bin_dir / "preprocessor.joblib").exists():
            raise FileNotFoundError(
                "Eğitilmiş model bulunamadı. Önce 'python -m scripts.train' çalıştırın.")
        avail = self.available_models(self.root, "binary")
        if model_name not in avail:
            fallback = "ensemble" if "ensemble" in avail else (avail[0] if avail else None)
            if fallback is None:
                raise FileNotFoundError("artifacts/binary içinde model yok")
            log.warning("'%s' bulunamadı, '%s' kullanılıyor", model_name, fallback)
            model_name = fallback
        with self._lock:
            self.pre = Preprocessor.load(bin_dir / "preprocessor.joblib")
            self.model = load_model(bin_dir / model_name)
            self.model_name = model_name
            self._load_category_model()
        log.info("Tespit modeli yüklendi: %s", self.model.display_name)

    def _load_category_model(self):
        mc = self.root / "multiclass"
        self.cat_model = self.cat_pre = None
        metrics = mc / "reports" / "metrics.json"
        if not (mc / "preprocessor.joblib").exists() or not metrics.exists():
            return
        ranked = [r["key"] for r in json.loads(metrics.read_text(encoding="utf-8"))]
        for key in ranked:
            if (mc / key / "meta.json").exists():
                try:
                    self.cat_pre = Preprocessor.load(mc / "preprocessor.joblib")
                    self.cat_model = load_model(mc / key)
                    log.info("Saldırı türü modeli: %s", self.cat_model.display_name)
                    return
                except Exception as e:  # ör. TensorFlow kurulu değil
                    log.warning("%s yüklenemedi: %s", key, e)

    @property
    def display_name(self) -> str:
        return self.model.display_name if self.model else "-"

    # ------------------------------------------------------------------
    @staticmethod
    def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
        """Yüklenen CSV'yi ham özellik tablosuna çevirir (etiket sütunlarını ayırır)."""
        cols = {c.strip().lower() for c in df.columns}
        if {"proto", "service", "state"} <= cols:
            X, _ = _clean_unsw(df.assign(**({} if "label" in cols else {"label": 0})))
            return X
        return df

    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        """Her satır için olasılık, karar, saldırı türü ve önem derecesi döndürür."""
        X = self.prepare_frame(df)
        with self._lock:
            Xm = self.pre.transform(X)
            proba = self.model.predict_proba(Xm)[:, 1]
            is_attack = proba >= self.threshold
            cats = np.array(["Saldırı"] * len(X), dtype=object)
            if self.cat_model is not None and is_attack.any():
                cp = self.cat_model.predict_proba(self.cat_pre.transform(X.loc[is_attack]))
                names = np.array(self.cat_pre.label_encoder.classes_, dtype=object)
                # "Normal" dışındaki en olası saldırı türünü seç
                if NORMAL in names:
                    cp[:, list(names).index(NORMAL)] = -1
                cats[is_attack] = names[cp.argmax(axis=1)]
        out = pd.DataFrame({
            "probability": proba.round(4),
            "is_attack": is_attack.astype(int),
            "attack_cat": np.where(is_attack, cats, NORMAL),
        })
        out["severity"] = [severity_for(c, p) if a else None
                           for c, p, a in zip(out.attack_cat, out.probability, out.is_attack)]
        return out


__all__ = ["Detector", "severity_for", "UNSW_CATEGORICAL"]
