"""Çekirdek hattın birim testleri (sentetik veriyle, birkaç saniyede çalışır).

    pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from ids.data import _clean_unsw
from ids.db import Database
from ids.metrics import compute_metrics
from ids.models import build_model
from ids.models.ensemble import EnsembleModel
from ids.preprocess import Preprocessor, balance_with_smote
from ids.prevention import PreventionEngine, firewall_commands
from ids.synthetic import make_synthetic_unsw


@pytest.fixture(scope="module")
def data():
    X, y = _clean_unsw(make_synthetic_unsw(3000, seed=1))
    pre = Preprocessor(["proto", "service", "state"])
    Xm = pre.fit_transform(X)
    return pre, X, Xm, (y != "Normal").astype(int).to_numpy()


def test_preprocessor_shapes_and_unknown_columns(data):
    pre, X, Xm, _ = data
    assert Xm.shape[0] == len(X) and not np.isnan(Xm).any()
    # eksik sütun + bilinmeyen kategori içeren dosya da işlenebilmeli
    odd = X.head(5).drop(columns=["sbytes"]).assign(proto="yeni_protokol")
    assert pre.transform(odd).shape == (5, Xm.shape[1])


def test_smote_balances(data):
    _, _, Xm, y = data
    Xb, yb = balance_with_smote(Xm, y)
    _, counts = np.unique(yb, return_counts=True)
    assert counts.min() == counts.max()


@pytest.mark.parametrize("name", ["decision_tree", "random_forest"])
def test_tree_models_learn(data, name, tmp_path):
    _, _, Xm, y = data
    m = build_model(name, 2, {"n_estimators": 30})
    m.fit(Xm[:2400], y[:2400])
    met = compute_metrics(y[2400:], m.predict_proba(Xm[2400:]))
    assert met["accuracy"] > 0.85
    m.save(tmp_path / name)
    from ids.models import load_model
    assert np.allclose(load_model(tmp_path / name).predict_proba(Xm[:10]), m.predict_proba(Xm[:10]))


def test_ensemble_averages(data):
    _, _, Xm, y = data
    a = build_model("decision_tree", 2).fit(Xm, y)
    b = build_model("random_forest", 2, {"n_estimators": 20}).fit(Xm, y)
    e = EnsembleModel(2, {"dt": a, "rf": b}).fit(Xm, y, Xm[:500], y[:500])
    p = e.predict_proba(Xm[:50])
    assert p.shape == (50, 2) and np.allclose(p.sum(1), 1)


def test_metrics_binary():
    y = np.array([0, 0, 1, 1])
    proba = np.array([[.9, .1], [.4, .6], [.2, .8], [.7, .3]])
    m = compute_metrics(y, proba)
    assert m["tp"] == 1 and m["fp"] == 1 and m["fn"] == 1 and m["tn"] == 1
    assert m["accuracy"] == 0.5 and m["specificity"] == 0.5


def test_prevention_blocks_after_hits(tmp_path):
    db = Database(tmp_path / "t.db")
    eng = PreventionEngine(db, {"auto_block": True, "block_threshold": 0.9, "block_after_hits": 2,
                                "block_minutes": 5, "execute_firewall": False})
    row = {"src_ip": "203.0.113.5", "is_attack": 1, "probability": 0.99,
           "attack_cat": "DoS", "severity": "yüksek"}
    ids = db.add_detections([dict(row, source="t", model="m") for _ in range(3)])
    assert eng.handle(ids[0], row) == "uyarı"
    assert eng.handle(ids[1], row) == "engellendi"
    assert eng.handle(ids[2], row) == "düşürüldü"
    assert db.is_blocked("203.0.113.5")


def test_prevention_expires_old_blocks(tmp_path):
    """Süresi dolan engel 'pasif' olmalı; süresi dolmayan engel aktif kalmalı."""
    db = Database(tmp_path / "t.db")
    eng = PreventionEngine(db, {"execute_firewall": False})
    eng.block("175.45.176.1", "eski engel", minutes=60)
    eng.block("203.0.113.7", "yeni engel", minutes=60)
    with db.conn() as c:   # ilk engelin süresini geçmişe çek
        c.execute("UPDATE blocked_ips SET expires_at='2000-01-01T00:00:00' WHERE ip='175.45.176.1'")
    eng.expire()
    assert not db.is_blocked("175.45.176.1")
    assert db.is_blocked("203.0.113.7")
    active = {r["ip"] for r in db.list_blocked()}
    assert active == {"203.0.113.7"}


def test_firewall_command_rejects_injection():
    with pytest.raises(ValueError):
        firewall_commands("1.2.3.4; rm -rf /")
    assert "203.0.113.9" in " ".join(firewall_commands("203.0.113.9"))


def test_old_database_is_migrated(tmp_path):
    """Eski sürümde oluşturulmuş veritabanına yeni uyarı durumu sütunları eklenmeli."""
    import sqlite3
    p = tmp_path / "eski.db"
    c = sqlite3.connect(p)
    c.executescript("""CREATE TABLE alerts (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL,
        detection_id INTEGER, src_ip TEXT, severity TEXT NOT NULL, attack_cat TEXT, message TEXT NOT NULL,
        acknowledged INTEGER NOT NULL DEFAULT 0, ack_by TEXT, ack_at TEXT);
        INSERT INTO alerts(ts, severity, message, acknowledged) VALUES ('2026-10-10T10:00:00', 'orta', 'eski açık', 0);
        INSERT INTO alerts(ts, severity, message, acknowledged) VALUES ('2026-10-10T10:01:00', 'orta', 'eski onaylı', 1);""")
    c.commit(); c.close()
    db = Database(p)
    rows = {r["message"]: r["status"] for r in db.list_alerts()}
    assert rows == {"eski açık": "yeni", "eski onaylı": "cozuldu"}
