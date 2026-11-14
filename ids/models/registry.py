"""Model fabrikası: ada göre model oluşturma, kaydetme ve yükleme."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from .base import BaseModel
from .baseline_models import LogisticRegressionModel, MLPModel
from .cnn_lstm import CNNLSTMModel
from .ensemble import EnsembleModel
from .tree_models import DecisionTreeModel, LightGBMModel, RandomForestModel, XGBoostModel

MODEL_CLASSES: dict[str, type[BaseModel]] = {
    c.name: c for c in [LogisticRegressionModel, MLPModel, DecisionTreeModel, RandomForestModel,
                        XGBoostModel, LightGBMModel, CNNLSTMModel, EnsembleModel]
}
REQUIRED_PACKAGE = {"xgboost": "xgboost", "lightgbm": "lightgbm", "cnn_lstm": "tensorflow"}


def is_available(name: str) -> bool:
    pkg = REQUIRED_PACKAGE.get(name)
    return pkg is None or importlib.util.find_spec(pkg) is not None


def build_model(name: str, n_classes: int, params: dict | None = None) -> BaseModel:
    params = {k: v for k, v in (params or {}).items() if k not in ("enabled", "members")}
    return MODEL_CLASSES[name](n_classes=n_classes, **params)


def load_model(directory: str | Path) -> BaseModel:
    directory = Path(directory)
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    model = MODEL_CLASSES[meta["name"]]._load_impl(directory, meta)
    hist = directory / "history.json"
    if hist.exists():
        model.history = json.loads(hist.read_text(encoding="utf-8"))
    return model
