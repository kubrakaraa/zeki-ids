"""REST API (v1) — sistemin başka yazılımlarla entegrasyonu için.

Örneğin bir IoT ağ geçidi veya akıllı şebeke izleme yazılımı kendi topladığı akış
özelliklerini bu API'ye gönderip anında karar alabilir. Kimlik doğrulama
``X-API-Key`` başlığıyla yapılır; anahtar Ayarlar sayfasında görünür.

    GET  /api/v1/durum              → sistem durumu, aktif model, son 60 dk istatistik
    POST /api/v1/tahmin             → {"akislar": [{...özellikler...}], "kaydet": false}
    GET  /api/v1/uyarilar?limit=50  → son uyarılar
"""
from __future__ import annotations

import hmac
import secrets
from functools import wraps

import pandas as pd
from flask import Blueprint, current_app, jsonify, request

from ids.config import resolve
from ids.decision import decide_dataframe

bp = Blueprint("api", __name__, url_prefix="/api/v1")
MAX_ROWS = 10000


def api_key(cfg: dict) -> str:
    """config.yaml'daki app.api_key; yoksa data/api_key dosyasında üretilip saklanır."""
    key = str(cfg["app"].get("api_key") or "")
    if key:
        return key
    path = resolve("data/api_key")
    if path.exists():
        return path.read_text().strip()
    path.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_urlsafe(24)
    path.write_text(key)
    return key


def _svc():
    return current_app.extensions["ids"]


def key_required(view):
    @wraps(view)
    def wrapped(*a, **kw):
        sent = request.headers.get("X-API-Key", "")
        if not sent or not hmac.compare_digest(sent, api_key(_svc().cfg)):
            return jsonify(hata="Geçersiz veya eksik API anahtarı (X-API-Key)"), 401
        return view(*a, **kw)
    return wrapped


@bp.get("/durum")
@key_required
def status():
    s = _svc()
    det = s.detector
    return jsonify(
        calisiyor=True,
        model=det.model_name if det else None,
        esik=getattr(det, "threshold", None) if det else None,
        canli_ag=bool(s.live_running),
        simulasyon=bool(s.stream_running),
        istatistik=s.db.stats(60),
    )


@bp.post("/tahmin")
@key_required
def predict():
    s = _svc()
    det = s.detector
    if det is None:
        return jsonify(hata="Model yüklü değil — önce eğitim yapın"), 503
    body = request.get_json(silent=True) or {}
    flows = body.get("akislar", body.get("flows"))
    if not isinstance(flows, list) or not flows:
        return jsonify(hata="'akislar' alanı boş olmayan bir liste olmalı"), 400
    if len(flows) > MAX_ROWS:
        return jsonify(hata=f"Tek istekte en fazla {MAX_ROWS} akış gönderilebilir"), 413
    try:
        df = pd.DataFrame(flows)
        res = det.analyze(df)
    except Exception as e:  # eksik/hatalı sütunlar vb.
        return jsonify(hata=f"Akışlar işlenemedi: {e}"), 400
    decisions = decide_dataframe(df, res, s.cfg.get("live", {}).get("rules", {}),
                                 s.cfg.get("decision", {}), mode="dataset")
    lower = {c.lower(): c for c in df.columns}
    out, rows = [], []
    for i, d in enumerate(decisions):
        src = df.iloc[i][lower["srcip"]] if "srcip" in lower else None
        src = None if src is None or pd.isna(src) else str(src)
        out.append({"sira": i, "saldiri": bool(d.is_attack), "kategori": d.attack_cat,
                    "ciddiyet": d.severity, "risk": round(float(d.risk), 4),
                    "yontem": d.method if d.is_attack else "",
                    "yz_olasilik": round(float(res["probability"].iloc[i]), 4)})
        rows.append({"source": "api", "src_ip": src, "detail": d.detail,
                     "block_weight": d.block_weight, "model": d.label(det.model_name),
                     "probability": float(d.risk), "is_attack": int(d.is_attack),
                     "attack_cat": d.attack_cat, "severity": d.severity})
    if body.get("kaydet") or body.get("save"):
        ids = s.db.add_detections(rows)
        for i, row in zip(ids, rows):
            s.engine.handle(i, row)
    return jsonify(model=det.model_name, toplam=len(out),
                   saldiri=sum(o["saldiri"] for o in out), sonuclar=out)


@bp.get("/uyarilar")
@key_required
def alerts():
    try:
        limit = max(1, min(int(request.args.get("limit", 50)), 500))
    except ValueError:
        limit = 50
    return jsonify(uyarilar=_svc().db.list_alerts(limit=limit,
                                                  only_open=request.args.get("acik") == "1"))
