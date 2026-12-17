"""Web arayüzü (TÜBİTAK İş Paketi 4).

İki kullanıcı tipi:
  * Yönetici (admin)   : tüm ayarlar, detaylı raporlar, dosya analizi, IP engelleme,
                         kullanıcı yönetimi, canlı akışı başlatma/durdurma
  * Gözlemci (observer): uyarıları ve temel raporları görüntüleme
"""
from __future__ import annotations

import logging
import secrets
from datetime import timedelta

from flask import Flask, abort, request, session

from ids.config import deep_update, load_config, resolve
from ids.db import Database

from .services import Services


def create_app(config_path: str | None = None, overrides: dict | None = None) -> Flask:
    cfg = load_config(config_path)
    if overrides:
        cfg = deep_update(cfg, overrides)

    app = Flask(__name__)
    app.config["SECRET_KEY"] = _secret_key(cfg)
    app.permanent_session_lifetime = timedelta(minutes=int(cfg["app"].get("session_minutes", 30)))
    app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax")
    app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB CSV yükleme sınırı
    app.config["IDS"] = cfg
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        datefmt="%H:%M:%S")

    db = Database(resolve(cfg["app"]["db_path"]))
    _seed(db, cfg)
    app.extensions["ids"] = Services(cfg, db)

    # --- basit CSRF koruması ------------------------------------------------
    def csrf_token():
        if "_csrf" not in session:
            session["_csrf"] = secrets.token_hex(16)
        return session["_csrf"]

    @app.before_request
    def _check_csrf():
        if request.method == "POST" and not app.config.get("TESTING_NO_CSRF") \
                and not request.path.startswith("/api/v1/"):  # API: X-API-Key ile korunur
            sent = request.form.get("_csrf") or request.headers.get("X-CSRF-Token")
            if not sent or sent != session.get("_csrf"):
                abort(400, "Geçersiz form anahtarı (CSRF). Sayfayı yenileyip tekrar deneyin.")

    app.jinja_env.globals["csrf_token"] = csrf_token

    from .alert_info import MITRE_BY_CATEGORY, MITRE_BY_RULE, mitre_for
    app.jinja_env.globals["mitre"] = mitre_for
    app.jinja_env.globals["MITRE_JS"] = {"rule": MITRE_BY_RULE, "cat": MITRE_BY_CATEGORY}

    @app.after_request
    def _security_headers(resp):
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        return resp

    from .api import bp as api_bp
    from .auth import bp as auth_bp
    from .views import bp as views_bp
    app.register_blueprint(auth_bp)
    app.register_blueprint(views_bp)
    app.register_blueprint(api_bp)
    return app


def _seed(db: Database, cfg: dict):
    """İlk çalıştırmada varsayılan kullanıcıları ve ayarları oluşturur."""
    if db.count_users() == 0:
        force = bool(cfg["app"].get("force_password_change", True))
        db.create_user("admin", "admin123", "admin", must_change=force)
        db.create_user("gozlemci", "gozlemci123", "observer", must_change=force)
        logging.getLogger(__name__).warning(
            "Varsayılan kullanıcılar oluşturuldu: admin/admin123 ve gozlemci/gozlemci123 — "
            "ilk girişte şifre değiştirilmesi istenecek.")
    # Eski kurulumlarda hâlâ varsayılan şifreyle duran hesaplar da değiştirmeye zorlanır
    if cfg["app"].get("force_password_change", True):
        from werkzeug.security import check_password_hash
        with db.conn() as c:
            for name, pw in (("admin", "admin123"), ("gozlemci", "gozlemci123")):
                r = c.execute("SELECT id, password_hash FROM users WHERE username=?", (name,)).fetchone()
                if r and check_password_hash(r["password_hash"], pw):
                    c.execute("UPDATE users SET must_change=1 WHERE id=?", (r["id"],))
    defaults = {
        "detection.active_model": cfg["detection"]["active_model"],
        "detection.threshold": cfg["detection"]["threshold"],
        "prevention.auto_block": cfg["prevention"]["auto_block"],
        "prevention.block_threshold": cfg["prevention"]["block_threshold"],
        "prevention.block_after_hits": cfg["prevention"]["block_after_hits"],
        "prevention.block_minutes": cfg["prevention"]["block_minutes"],
        "stream.rows_per_second": cfg["stream"]["rows_per_second"],
    }
    for k, v in defaults.items():
        if db.get_setting(k) is None:
            db.set_setting(k, v)


def _secret_key(cfg: dict) -> str:
    """Oturum imzalama anahtarı. config'deki varsayılan değer kullanılıyorsa güçlü bir
    rastgele anahtar üretilir ve data/secret_key dosyasında saklanır."""
    key = cfg["app"].get("secret_key", "")
    if key and not key.startswith("degistir-beni"):
        return key
    path = resolve("data/secret_key")
    if path.exists():
        return path.read_text().strip()
    path.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_hex(32)
    path.write_text(key)
    return key
