"""YZ tabanlı anomali tespiti — kendi ağının "normal"ini öğrenen model.

UNSW-NB15 ile eğitilen modeller laboratuvar trafiğini tanır; ev/kurum ağının
trafiği ondan farklıdır (alan kayması / domain shift). Bu yüzden Gerçek Ağ
Modunda sistem önce bir süre ağın normal trafiğini izler ve Isolation Forest
ile bir "temel çizgi" (baseline) öğrenir. Sonrasında bu normalden belirgin
şekilde sapan akışlar anomali olarak işaretlenir.
"""
from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

log = logging.getLogger(__name__)

FEATURES = ["dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sload", "dload",
            "sinpkt", "dinpkt", "sjit", "djit", "smean", "dmean", "tcprtt",
            "ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm",
            "ct_dst_sport_ltm", "ct_dst_src_ltm"]


class BaselineModel:
    def __init__(self, path: str | Path, min_flows: int = 500, contamination: float = 0.01):
        self.path = Path(path)
        self.min_flows = int(min_flows)
        self.contamination = float(contamination)
        self.buffer: list[np.ndarray] = []
        self.model: IsolationForest | None = None
        self.n_trained = 0
        if self.path.exists():
            try:
                saved = joblib.load(self.path)
                self.model, self.n_trained = saved["model"], saved["n"]
                log.info("Kayıtlı temel çizgi yüklendi (%d akış)", self.n_trained)
            except Exception as e:
                log.warning("Temel çizgi yüklenemedi: %s", e)

    @staticmethod
    def _matrix(df: pd.DataFrame) -> np.ndarray:
        X = df.reindex(columns=FEATURES).apply(pd.to_numeric, errors="coerce").fillna(0)
        return np.log1p(X.clip(lower=0).to_numpy(dtype=float))

    @property
    def ready(self) -> bool:
        return self.model is not None

    @property
    def progress(self) -> float:
        return 1.0 if self.ready else min(len(self.buffer) / self.min_flows, 1.0)

    def learn(self, df: pd.DataFrame):
        """Öğrenme aşamasında akışları biriktirir; yeterli olunca modeli eğitir."""
        if self.ready or df.empty:
            return
        self.buffer.extend(self._matrix(df))
        if len(self.buffer) >= self.min_flows:
            X = np.vstack(self.buffer)
            self.model = IsolationForest(n_estimators=200, contamination=self.contamination,
                                         random_state=42).fit(X)
            self.n_trained = len(X)
            self.buffer.clear()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({"model": self.model, "n": self.n_trained}, self.path)
            log.info("Temel çizgi öğrenildi: %d akış", self.n_trained)

    def score(self, df: pd.DataFrame) -> np.ndarray | None:
        """0–1 arası anomali olasılığı (0,5 üstü = temel çizginin dışında)."""
        if not self.ready or df.empty:
            return None
        s = -self.model.decision_function(self._matrix(df))  # >0 → anomali
        return 1.0 / (1.0 + np.exp(-12.0 * s))

    def reset(self):
        self.model, self.n_trained = None, 0
        self.buffer.clear()
        if self.path.exists():
            self.path.unlink()
