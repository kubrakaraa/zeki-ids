"""Referans (baseline) sınıflandırıcılar — karşılaştırmalı analiz için.

Literatürdeki çalışmalarla aynı çerçevede kıyas yapabilmek ve önerilen hibrit
CNN-LSTM / ensemble yaklaşımın basit modellere göre kazancını göstermek için
kullanılır:

* Logistic Regression  — doğrusal, istatistiksel temel çizgi
* Çok Katmanlı Algılayıcı (MLP) — sığ yapay sinir ağı (CNN-LSTM ile kıyas için)
"""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from .tree_models import SklearnModel


class LogisticRegressionModel(SklearnModel):
    name, display_name = "logistic_regression", "Logistic Regression"

    def _make_estimator(self):
        return LogisticRegression(max_iter=int(self.params.get("max_iter", 1000)), n_jobs=-1)


class MLPModel(SklearnModel):
    name, display_name = "mlp", "MLP (yapay sinir ağı)"

    def _make_estimator(self):
        return MLPClassifier(hidden_layer_sizes=tuple(self.params.get("hidden", [128, 64])),
                             early_stopping=True, max_iter=int(self.params.get("max_iter", 60)),
                             random_state=self.params.get("random_state", 42))
