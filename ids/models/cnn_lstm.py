"""Hibrit CNN-LSTM derin öğrenme modeli.

Mimari, Thaljaoui (2025) "Intelligent network intrusion detection system using
optimized deep CNN-LSTM with UNSW-NB15" çalışmasındaki yapıdan uyarlanmıştır:

    Girdi (özellik_sayısı, 1)
      └─ [Conv1D → Conv1D → BatchNorm → MaxPool]  x len(filters)   (uzamsal desenler)
      └─ LSTM                                                     (sıralı/zamansal desenler)
      └─ Dropout → Dense(64) → Dropout
      └─ Çıkış: sigmoid (ikili) | softmax (çok sınıflı)

Makaledeki Bayes optimizasyonu sonucu çekirdek boyutu = 3 bulunmuştur; bu
değer config.yaml'da varsayılandır. Erken durdurma (EarlyStopping) ile aşırı
öğrenme engellenir.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .base import BaseModel

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


class CNNLSTMModel(BaseModel):
    name, display_name = "cnn_lstm", "Hibrit CNN-LSTM"

    def _build(self, n_features: int):
        import tensorflow as tf
        from tensorflow.keras import layers, models, optimizers

        tf.random.set_seed(int(self.params.get("random_state", 42)))
        p = self.params
        filters = p.get("filters", [64, 128])
        k = int(p.get("kernel_size", 3))
        drop = float(p.get("dropout", 0.3))

        inp = layers.Input(shape=(n_features, 1), name="akış_özellikleri")
        x = inp
        for i, f in enumerate(filters):
            x = layers.Conv1D(f, k, padding="same", activation="relu", name=f"conv{i}_a")(x)
            x = layers.Conv1D(f, k, padding="same", activation="relu", name=f"conv{i}_b")(x)
            x = layers.BatchNormalization(momentum=0.9, name=f"bn{i}")(x)
            x = layers.MaxPooling1D(2, padding="same", name=f"pool{i}")(x)
        x = layers.LSTM(int(p.get("lstm_units", 64)), name="lstm")(x)
        x = layers.Dropout(drop)(x)
        x = layers.Dense(64, activation="relu")(x)
        x = layers.Dropout(drop / 2)(x)
        if self.n_classes == 2:
            out = layers.Dense(1, activation="sigmoid", name="cikis")(x)
            loss = "binary_crossentropy"
        else:
            out = layers.Dense(self.n_classes, activation="softmax", name="cikis")(x)
            loss = "sparse_categorical_crossentropy"
        model = models.Model(inp, out, name="CNN_LSTM_IDS")
        model.compile(optimizer=optimizers.Adam(float(p.get("learning_rate", 1e-3))),
                      loss=loss, metrics=["accuracy"])
        return model

    @staticmethod
    def _reshape(X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float32).reshape((X.shape[0], X.shape[1], 1))

    def fit(self, X, y, X_val=None, y_val=None):
        from tensorflow.keras import callbacks

        self.model = self._build(X.shape[1])
        cbs = [
            callbacks.EarlyStopping(monitor="val_loss", patience=int(self.params.get("patience", 5)),
                                    restore_best_weights=True),
            callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
        ]
        val = (self._reshape(X_val), y_val) if X_val is not None else None
        hist = self.model.fit(
            self._reshape(X), y,
            validation_data=val,
            validation_split=0.0 if val else 0.1,
            epochs=int(self.params.get("epochs", 30)),
            batch_size=int(self.params.get("batch_size", 256)),
            callbacks=cbs, verbose=2,
        )
        self.history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
        return self

    def predict_proba(self, X):
        p = self.model.predict(self._reshape(X), batch_size=2048, verbose=0)
        if self.n_classes == 2:
            p = p.reshape(-1)
            return np.column_stack([1.0 - p, p])
        return p

    def summary_text(self) -> str:
        lines: list[str] = []
        self.model.summary(print_fn=lambda s, **_: lines.append(s))
        return "\n".join(lines)

    def _save_impl(self, directory: Path):
        self.model.save(directory / "model.keras")
        (directory / "architecture.txt").write_text(self.summary_text(), encoding="utf-8")

    @classmethod
    def _load_impl(cls, directory: Path, meta: dict):
        import tensorflow as tf
        obj = cls(n_classes=meta["n_classes"], **meta.get("params", {}))
        obj.model = tf.keras.models.load_model(directory / "model.keras")
        return obj
