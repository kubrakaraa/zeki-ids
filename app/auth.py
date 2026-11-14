"""Giriş/çıkış, rol tabanlı yetkilendirme ve güvenlik önlemleri.

Güvenlik (TÜBİTAK önerisi: "veri gizliliği ve güvenlik önlemleri"):
  * Şifreler düz metin değil, tuzlanmış özet (PBKDF2/scrypt) olarak saklanır.
  * Varsayılan hesaplar ve yöneticinin sıfırladığı şifreler ilk girişte değiştirilmek zorundadır.
  * Aynı IP + kullanıcı adıyla 10 dakikada 5 hatalı denemeden sonra giriş 5 dakika kilitlenir.
  * Oturum belirli süre işlem yapılmazsa sona erer (config: app.session_minutes).
  * Tüm formlar CSRF anahtarı ile korunur; giriş/çıkış ve hatalı denemeler kayda alınır.
"""
from __future__ import annotations

import time
from collections import defaultdict, deque
from functools import wraps

from flask import (Blueprint, abort, current_app, flash, g, redirect, render_template, request,
                   session, url_for)

bp = Blueprint("auth", __name__)

MAX_FAILS, FAIL_WINDOW, LOCK_SECONDS = 5, 600, 300
_fails: dict[tuple, deque] = defaultdict(deque)
_locked_until: dict[tuple, float] = {}
WEAK = {"admin123", "gozlemci123", "123456", "12345678", "password", "sifre123", "qwerty123"}


def services():
    return current_app.extensions["ids"]


@bp.before_app_request
def load_user():
    uid = session.get("user_id")
    g.user = services().db.get_user(uid) if uid else None
    if uid and g.user is None:          # silinmiş kullanıcı
        session.clear()
    # İlk girişte şifre değiştirme zorunluluğu
    if (g.user and g.user.get("must_change") and current_app.config["IDS"]["app"].get(
            "force_password_change", True)
            and request.endpoint not in ("auth.change_password", "auth.logout", "static")):
        return redirect(url_for("auth.change_password"))


def login_required(view):
    @wraps(view)
    def wrapped(*a, **kw):
        if g.user is None:
            return redirect(url_for("auth.login", next=request.path))
        return view(*a, **kw)
    return wrapped


def admin_required(view):
    @wraps(view)
    @login_required
    def wrapped(*a, **kw):
        if g.user["role"] != "admin":
            abort(403)
        return view(*a, **kw)
    return wrapped


def _key(username: str) -> tuple:
    return (request.remote_addr or "?", username.strip().lower())


@bp.route("/giris", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        db = services().db
        username = request.form.get("username", "")
        k = _key(username)
        now = time.time()
        if _locked_until.get(k, 0) > now:
            wait = int(_locked_until[k] - now)
            flash(f"Çok fazla hatalı deneme. {wait // 60} dk {wait % 60} sn sonra tekrar deneyin.", "danger")
            return render_template("login.html"), 429
        user = db.verify_user(username, request.form.get("password", ""))
        if user:
            _fails.pop(k, None)
            csrf = session.get("_csrf")
            session.clear()
            session["_csrf"] = csrf
            session["user_id"] = user["id"]
            session.permanent = True        # app.permanent_session_lifetime kadar hareketsizlikte biter
            db.audit(user["username"], "giriş", request.remote_addr or "")
            nxt = request.args.get("next", "")
            return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//")
                            else url_for("views.dashboard"))
        q = _fails[k]
        q.append(now)
        while q and now - q[0] > FAIL_WINDOW:
            q.popleft()
        db.audit(username[:50], "hatalı giriş", request.remote_addr or "")
        if len(q) >= MAX_FAILS:
            _locked_until[k] = now + LOCK_SECONDS
            q.clear()
            flash("Çok fazla hatalı deneme: giriş 5 dakika kilitlendi.", "danger")
            return render_template("login.html"), 429
        flash(f"Kullanıcı adı veya şifre hatalı (kalan deneme: {MAX_FAILS - len(q)})", "danger")
    return render_template("login.html")


@bp.route("/sifre-degistir", methods=["GET", "POST"])
@login_required
def change_password():
    db = services().db
    if request.method == "POST":
        cur, new, new2 = (request.form.get(k, "") for k in ("current", "new", "new2"))
        err = None
        if not db.check_password(g.user["id"], cur):
            err = "Mevcut şifre hatalı"
        elif new != new2:
            err = "Yeni şifreler eşleşmiyor"
        elif len(new) < 8 or new.isdigit() or new.isalpha():
            err = "Yeni şifre en az 8 karakter olmalı ve harf ile rakam içermeli"
        elif new.lower() in WEAK or new == cur:
            err = "Bu şifre çok zayıf veya eskisiyle aynı"
        if err:
            flash(err, "danger")
        else:
            db.set_password(g.user["id"], new, must_change=False)
            db.audit(g.user["username"], "şifre değiştirdi")
            flash("Şifreniz güncellendi", "success")
            return redirect(url_for("views.dashboard"))
    return render_template("change_password.html", forced=bool(g.user.get("must_change")))


@bp.route("/cikis")
def logout():
    if g.user:
        services().db.audit(g.user["username"], "çıkış")
    session.clear()
    return redirect(url_for("auth.login"))
