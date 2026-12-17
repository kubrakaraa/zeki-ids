"""Arayüz sayfaları ve JSON API uçları."""
from __future__ import annotations

import ipaddress
import json
import re
import secrets
import time

import numpy as np
import pandas as pd
from flask import (Blueprint, Response, abort, flash, g, jsonify, redirect, render_template,
                   request, send_from_directory, url_for)

from ids.config import resolve
from ids.detector import Detector
from ids.metrics import compute_metrics
from ids.decision import decide_dataframe
from ids.netcap import list_interfaces, local_ips, scapy_status

from .api import api_key
from .auth import admin_required, login_required, services

bp = Blueprint("views", __name__)

COL_LABELS = {"tahmin_probability": "Olasılık", "tahmin_is_attack": "Karar",
              "tahmin_method": "Yöntem",
              "tahmin_attack_cat": "Tahmini tür", "tahmin_severity": "Önem",
              "attack_cat": "Gerçek tür"}


def _artifacts():
    return resolve(services().cfg["app"]["artifacts_dir"])


def _load_metrics(task: str) -> list[dict]:
    p = _artifacts() / task / "reports" / "metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def _run_info(task: str) -> dict:
    p = _artifacts() / task / "run_info.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


# --------------------------------------------------------------------------- pano
@bp.route("/")
@login_required
def dashboard():
    s = services()
    det = s.detector
    return render_template("dashboard.html", detector=det, load_error=s.load_error,
                           stream_running=s.stream_running, live_running=s.live_running,
                           alerts=s.db.list_alerts(limit=10))


@bp.route("/api/stats")
@login_required
def api_stats():
    s = services()
    try:   # pano zaman aralığı: 15 dk – 30 gün
        minutes = max(1, min(int(request.args.get("minutes", 60)), 43200))
    except ValueError:
        minutes = 60
    st = s.db.stats(minutes=minutes)
    st.update(stream_running=s.stream_running, processed=s.stream_processed,
              live_running=s.live_running,
              proc_ms_sim=s.stream_proc_ms,
              proc_ms_live=(s._live.status()["avg_proc_ms"] if s._live else None),
              model=s.detector.display_name if s.detector else None)
    return jsonify(st)


@bp.route("/api/alerts")
@login_required
def api_alerts():
    return jsonify(services().db.list_alerts(limit=int(request.args.get("limit", 15))))


# ------------------------------------------------------------------------ uyarılar
@bp.route("/uyarilar")
@login_required
def alerts():
    from ids.db import ALERT_STATUSES
    only_open = request.args.get("acik") == "1"
    sev = request.args.get("seviye") or None
    st = request.args.get("durum") or None
    rows = services().db.list_alerts(limit=500, only_open=only_open, min_severity=sev)
    if st in ALERT_STATUSES:
        rows = [r for r in rows if (r.get("status") or "yeni") == st]
    return render_template("alerts.html", alerts=rows, only_open=only_open, sev=sev, st=st,
                           statuses=ALERT_STATUSES)


@bp.route("/uyarilar/<int:alert_id>")
@login_required
def alert_detail(alert_id):
    from .alert_info import (ADVICE, CATEGORY_DESC, DEFAULT_ADVICE, RULE_DESC, SOURCE_LABEL,
                             parse_label, rule_from_text)
    from ids.db import ALERT_STATUSES
    db = services().db
    a = db.get_alert(alert_id)
    if a is None:
        abort(404)
    det = db.get_detection(a.get("detection_id"))
    votes = parse_label(det.get("model") if det else None)
    rule = votes["rule"] or rule_from_text(a.get("message"), det.get("model") if det else None)
    cat = a.get("attack_cat") or (det or {}).get("attack_cat")
    ip = a.get("src_ip")
    history = [h for h in db.alerts_by_ip(ip, 15) if h["id"] != a["id"]] if ip else []
    summary = db.ip_summary(ip) if ip else None
    return render_template(
        "alert_detail.html", a=a, det=det, votes=votes, rule=rule,
        rule_desc=RULE_DESC.get(rule) if rule else None, cat_desc=CATEGORY_DESC.get(cat or ""),
        advice=ADVICE.get(cat or "", DEFAULT_ADVICE), source=SOURCE_LABEL.get((det or {}).get("source"),
                                                                              (det or {}).get("source")),
        history=history, summary=summary, statuses=ALERT_STATUSES)


@bp.route("/uyarilar/<int:alert_id>/onayla", methods=["POST"])
@admin_required
def ack_alert(alert_id):
    services().db.ack_alert(alert_id, g.user["username"])
    return redirect(request.referrer or url_for("views.alerts"))


@bp.route("/uyarilar/<int:alert_id>/durum", methods=["POST"])
@admin_required
def alert_status(alert_id):
    """Analist iş akışı: durum değiştir ve/veya not ekle."""
    from ids.db import ALERT_STATUSES
    db = services().db
    if db.get_alert(alert_id) is None:
        abort(404)
    status = request.form.get("status", "")
    note = (request.form.get("note") or "").strip()[:2000] or None
    if status not in ALERT_STATUSES:
        flash("Geçersiz durum", "danger")
    else:
        db.set_alert_status(alert_id, status, g.user["username"], note)
        db.audit(g.user["username"], f"uyarı #{alert_id} durumu: {ALERT_STATUSES[status]}", note or "")
        flash(f"Uyarı #{alert_id}: {ALERT_STATUSES[status]}", "success")
    return redirect(url_for("views.alert_detail", alert_id=alert_id))


@bp.route("/ara")
@login_required
def search():
    q = (request.args.get("q") or "").strip()[:100]
    res = services().db.search(q) if q else None
    is_ip = False
    if q:
        try:
            ipaddress.ip_address(q)
            is_ip = True
        except ValueError:
            pass
    summary = services().db.ip_summary(q) if is_ip else None
    return render_template("search.html", q=q, res=res, is_ip=is_ip, summary=summary)


@bp.route("/uyarilar/tumunu-onayla", methods=["POST"])
@admin_required
def ack_all():
    services().db.ack_all(g.user["username"])
    services().db.audit(g.user["username"], "tüm uyarıları onayladı")
    return redirect(url_for("views.alerts"))


# ---------------------------------------------------------------------- tespitler
@bp.route("/tespitler")
@admin_required
def detections():
    only = request.args.get("saldiri") == "1"
    src = request.args.get("kaynak") or None
    rows = services().db.recent_detections(limit=500, only_attacks=only, source=src)
    return render_template("detections.html", rows=rows, only=only, src=src)


# --------------------------------------------------------------------- akış kontrol
@bp.route("/akis/<action>", methods=["POST"])
@admin_required
def stream_control(action):
    s = services()
    if action == "baslat":
        if s.start_stream():
            flash("Canlı trafik simülasyonu başlatıldı", "success")
        else:
            flash(f"Başlatılamadı: {s.load_error}", "danger")
    elif action == "durdur":
        s.stop_stream()
        flash("Simülasyon durduruldu", "info")
    elif action == "temizle":
        n = s.db.purge_detections(older_than_hours=0)
        flash(f"{n} tespit kaydı silindi", "info")
    s.db.audit(g.user["username"], f"akış: {action}")
    return redirect(url_for("views.dashboard"))


# ------------------------------------------------------------------ dosya analizi
@bp.route("/analiz", methods=["GET", "POST"])
@admin_required
def analyze():
    s = services()
    det = s.detector
    if request.method == "GET":
        return render_template("analyze.html", detector=det, load_error=s.load_error)
    if det is None:
        flash("Model yüklü değil", "danger")
        return redirect(url_for("views.analyze"))
    f = request.files.get("file")
    if not f or not f.filename:
        flash("Bir CSV dosyası seçin", "warning")
        return redirect(url_for("views.analyze"))
    try:
        df = pd.read_csv(f, low_memory=False, encoding="utf-8-sig")
    except Exception as e:
        flash(f"CSV okunamadı: {e}", "danger")
        return redirect(url_for("views.analyze"))
    if df.empty:
        flash("Dosya boş", "warning")
        return redirect(url_for("views.analyze"))

    t = time.time()
    res = det.analyze(df)
    lower = {c.lower().strip(): c for c in df.columns}
    # Nihai Karar Motoru (Dataset Intelligence modu): IP/port bilgisi varsa kurallar da çalışır
    decisions = decide_dataframe(df, res, s.cfg.get("live", {}).get("rules", {}),
                                 s.cfg.get("decision", {}), mode="dataset")
    res["is_attack"] = [int(d.is_attack) for d in decisions]
    res["attack_cat"] = [d.attack_cat for d in decisions]
    res["severity"] = [d.severity for d in decisions]
    res["method"] = [d.method if d.is_attack else "" for d in decisions]
    elapsed = time.time() - t
    out = df.copy()
    for k in ["probability", "is_attack", "attack_cat", "severity", "method"]:
        out[f"tahmin_{k}"] = res[k].to_numpy()

    # Etiketli dosyaysa performans ölç
    perf = None
    if "label" in lower:
        y = df[lower["label"]].astype(int).to_numpy()
        p = res["probability"].to_numpy()
        perf = compute_metrics(y, np.column_stack([1 - p, p]), det.threshold)
        # Hibrit (kural + YZ) nihai kararın doğruluğu
        perf["hybrid_accuracy"] = float((res["is_attack"].to_numpy() == y).mean())

    # Veritabanına kaydet + önleme modülünden geçir (IP sütunu varsa)
    if request.form.get("save") == "1":
        rows = []
        for i, r in res.iterrows():
            src = df.iloc[i][lower["srcip"]] if "srcip" in lower else None
            d = decisions[i]
            rows.append({"source": "file", "src_ip": None if pd.isna(src) else str(src),
                         "detail": d.detail, "block_weight": d.block_weight,
                         "proto": df.iloc[i].get(lower.get("proto", ""), None),
                         "service": df.iloc[i].get(lower.get("service", ""), None),
                         "model": d.label(det.model_name), "probability": float(d.risk),
                         "is_attack": int(r.is_attack), "attack_cat": r.attack_cat,
                         "severity": r.severity})
        ids = s.db.add_detections(rows)
        for i, row in zip(ids, rows):
            s.engine.handle(i, row)

    s.db.audit(g.user["username"], "dosya analizi", f"{f.filename}: {len(df)} satır")
    token = secrets.token_hex(8)
    res_dir = resolve("data/results")
    res_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(res_dir / f"{token}.csv", index=False)
    summary = {
        "file": f.filename, "rows": len(df), "attacks": int(res.is_attack.sum()),
        "seconds": round(elapsed, 3), "per_row_ms": round(elapsed / len(df) * 1000, 4),
        "by_cat": res[res.is_attack == 1].attack_cat.value_counts().to_dict(),
        "by_sev": res[res.is_attack == 1].severity.value_counts().to_dict(),
        "rule_hits": int((res["method"].str.startswith("kural")).sum()),
    }
    preview = out.head(200)
    show_cols = [c for c in preview.columns if c.startswith("tahmin_")] + \
                [c for c in ["srcip", "proto", "service", "state", "sbytes", "dbytes", "attack_cat"]
                 if c in preview.columns]
    preview = preview[show_cols].round(3).astype(object)
    preview = preview.where(preview.notna(), None)
    return render_template("analyze.html", detector=det, summary=summary, perf=perf,
                           preview=preview.to_dict("records"), cols=show_cols,
                           col_labels=COL_LABELS,
                           token=token)


@bp.route("/analiz/log", methods=["POST"])
@admin_required
def analyze_log():
    """Sistem/uygulama günlüğü analizi (SSH auth.log, Apache/Nginx erişim, Windows 4625 CSV)."""
    from ids.logscan import LogScanner, summarize
    s = services()
    f = request.files.get("logfile")
    if not f or not f.filename:
        flash("Bir log dosyası seçin", "warning")
        return redirect(url_for("views.analyze"))
    raw = f.read()
    text = None
    for enc in ("utf-8-sig", "utf-16", "cp1254", "latin-1"):
        try:
            text = raw.decode(enc)
            if "\x00" not in text[:200]:
                break
        except UnicodeDecodeError:
            continue
    scanner = LogScanner(s.cfg.get("logs", {}))
    t = time.time()
    findings = scanner.scan_text(text or "")
    elapsed = time.time() - t
    actions = {}
    if request.form.get("save") == "1":
        for fd in findings:
            a = s.handle_log_finding(fd, f.filename)
            actions[a] = actions.get(a, 0) + 1
    s.db.audit(g.user["username"], "log analizi", f"{f.filename}: {scanner.lines} satır, {len(findings)} bulgu")
    kinds = {"ssh": "Linux SSH (auth.log)", "web": "Web sunucusu erişim günlüğü",
             "windows": "Windows Güvenlik günlüğü (CSV)"}
    log_summary = {"file": f.filename, "lines": scanner.lines, "kind": kinds.get(scanner.kind, "tanınamadı"),
                   "seconds": round(elapsed, 3), "actions": actions, **summarize(findings)}
    return render_template("analyze.html", detector=s.detector, load_error=s.load_error,
                           log_summary=log_summary, findings=findings[:300])


@bp.route("/analiz/indir/<token>")
@admin_required
def analyze_download(token):
    if not token.isalnum():
        abort(400)
    return send_from_directory(resolve("data/results"), f"{token}.csv", as_attachment=True,
                               download_name="analiz_sonucu.csv")


# ------------------------------------------------------------------------ raporlar
@bp.route("/raporlar")
@login_required
def reports():
    tasks = {}
    for task in ("binary", "multiclass", "binary_rastgele", "multiclass_rastgele"):
        m = _load_metrics(task)
        if m:
            rep = _artifacts() / task / "reports"
            imgs = sorted(p.name for p in rep.glob("*.png"))
            texts = {p.stem.replace("classification_report_", ""): p.read_text(encoding="utf-8")
                     for p in sorted(rep.glob("classification_report_*.txt"))}
            tasks[task] = {"metrics": m, "info": _run_info(task), "images": imgs, "texts": texts}
    tez = _artifacts() / "tez"
    tez_imgs = [n for n in TEZ_GORSELLERI if (tez / n).exists()]
    exp = _artifacts() / "experiments"
    exp_imgs = sorted(p.name for p in exp.glob("*.png")) if exp.exists() else []
    runs = services().db.model_runs(limit=40) if g.user["role"] == "admin" else []
    return render_template("reports.html", tasks=tasks, runs=runs, exp_imgs=exp_imgs,
                           tez_imgs=tez_imgs, tez_basliklar=TEZ_GORSELLERI,
                           stats=_load_statistics())


def _load_statistics() -> dict:
    """scripts.statistical_analysis çıktıları (İP5)."""
    out = {}
    root = _artifacts() / "statistics"
    if not root.exists():
        return out
    for d in sorted(p for p in root.iterdir() if (p / "summary.csv").exists()):
        def rd(name):
            f = d / name
            return pd.read_csv(f, encoding="utf-8-sig").to_dict("records") if f.exists() else []
        info = d / "info.json"
        out[d.name] = {"summary": rd("summary.csv"), "mcnemar": rd("mcnemar.csv"),
                       "bootstrap": rd("bootstrap_ci.csv"),
                       "info": json.loads(info.read_text(encoding="utf-8")) if info.exists() else {},
                       "img": f"{d.name}/repeated_runs_boxplot.png"
                       if (d / "repeated_runs_boxplot.png").exists() else None}
    return out


# scripts.tez_grafikleri çıktıları (artifacts/tez) — Raporlar sayfasında gösterilir
TEZ_GORSELLERI = {
    "sekil_sinif_dagilimi_egitim.png": "Eğitim seti sınıf dağılımı",
    "sekil_sinif_dagilimi_test.png": "Test seti sınıf dağılımı",
    "sekil_egitim_test_karsilastirma.png": "Eğitim / test sınıf oranları",
    "sekil_protokol_servis.png": "Protokol ve servis dağılımı",
    "sekil_on_isleme_hatti.png": "Veri ön işleme hattı",
    "sekil_model_karsilastirma_ikili.png": "Model karşılaştırması (ikili)",
    "sekil_model_karsilastirma_cok_sinifli.png": "Model karşılaştırması (çok sınıflı)",
    "sekil_gwo_karsilastirma.png": "GWO öznitelik seçimi karşılaştırması",
}


@bp.route("/raporlar/gorsel/<task>/<path:name>")
@login_required
def report_image(task, name):
    if task not in ("binary", "multiclass", "binary_rastgele", "multiclass_rastgele",
                    "experiments", "statistics", "tez"):
        abort(404)
    folder = _artifacts() / task / ("reports" if task not in ("experiments", "statistics", "tez") else "")
    return send_from_directory(folder, name)


# ------------------------------------------------------------------------ ayarlar
@bp.route("/ayarlar", methods=["GET", "POST"])
@admin_required
def settings():
    s = services()
    db = s.db
    if request.method == "POST":
        try:
            thr = float(request.form["threshold"])
            bthr = float(request.form["block_threshold"])
            hits = int(request.form["block_after_hits"])
            mins = int(request.form["block_minutes"])
            rps = float(request.form["rows_per_second"])
            if not (0 < thr < 1 and 0 < bthr <= 1 and hits >= 1 and mins >= 1 and rps > 0):
                raise ValueError
        except (KeyError, ValueError):
            flash("Geçersiz değer girdiniz", "danger")
            return redirect(url_for("views.settings"))
        new_model = request.form.get("active_model")
        old_model = db.get_setting("detection.active_model")
        db.set_setting("detection.threshold", thr)
        db.set_setting("prevention.auto_block", request.form.get("auto_block") == "on")
        db.set_setting("prevention.block_threshold", bthr)
        db.set_setting("prevention.block_after_hits", hits)
        db.set_setting("prevention.block_minutes", mins)
        db.set_setting("stream.rows_per_second", rps)
        s.apply_threshold(thr)
        if new_model and new_model != old_model:
            db.set_setting("detection.active_model", new_model)
            s.reload_detector()
        db.audit(g.user["username"], "ayarlar güncellendi",
                 f"model={new_model}, eşik={thr}, otomatik_engel={request.form.get('auto_block')}")
        flash("Ayarlar kaydedildi", "success")
        return redirect(url_for("views.settings"))

    models = Detector.available_models(_artifacts(), "binary")
    metrics = {m["key"]: m for m in _load_metrics("binary")}
    keys = ["detection.active_model", "detection.threshold", "prevention.auto_block",
            "prevention.block_threshold", "prevention.block_after_hits",
            "prevention.block_minutes", "stream.rows_per_second"]
    vals = {k.split(".")[1]: db.get_setting(k) for k in keys}
    return render_template("settings.html", models=models, metrics=metrics, v=vals,
                           execute_fw=s.cfg["prevention"].get("execute_firewall", False),
                           notif=s.notifier.status(), api_key=api_key(s.cfg))


# -------------------------------------------------------------------- engelli IP'ler
@bp.route("/engelliler", methods=["GET", "POST"])
@admin_required
def blocked():
    s = services()
    if request.method == "POST":
        ip = request.form.get("ip", "").strip()
        try:
            ipaddress.ip_address(ip)
        except ValueError:
            flash("Geçersiz IP adresi", "danger")
            return redirect(url_for("views.blocked"))
        mins = int(request.form.get("minutes") or 60)
        s.engine.block(ip, reason=request.form.get("reason") or "manuel engelleme",
                       by=g.user["username"], minutes=mins)
        s.db.audit(g.user["username"], "IP engelledi", ip)
        flash(f"{ip} engellendi", "success")
        nxt = request.form.get("next", "")
        return redirect(nxt if nxt.startswith("/uyarilar/") else url_for("views.blocked"))
    # Süresi dolan engelleri kapat (canlı izleme veya simülasyon çalışmıyorken de liste güncel kalsın)
    s.engine.expire()
    return render_template("blocked.html", rows=s.db.list_blocked(include_inactive=True))


@bp.route("/engelliler/<ip>/kaldir", methods=["POST"])
@admin_required
def unblock(ip):
    s = services()
    try:
        ipaddress.ip_address(ip)
    except ValueError:
        abort(400)
    s.engine.unblock(ip)
    s.db.audit(g.user["username"], "engeli kaldırdı", ip)
    flash(f"{ip} engeli kaldırıldı", "info")
    nxt = request.form.get("next", "")
    return redirect(nxt if nxt.startswith("/uyarilar/") else url_for("views.blocked"))


# ---------------------------------------------------------------------- kullanıcılar
def _check_pw(pw: str):
    """Şifre politikası (şifre değiştirme ekranıyla aynı): en az 8 karakter, harf + rakam."""
    if len(pw) < 8 or pw.isdigit() or pw.isalpha():
        raise ValueError("şifre en az 8 karakter olmalı ve harf ile rakam içermeli")


@bp.route("/kullanicilar", methods=["GET", "POST"])
@admin_required
def users():
    db = services().db
    if request.method == "POST":
        action = request.form.get("action")
        try:
            if action == "ekle":
                _check_pw(request.form["password"])
                db.create_user(request.form["username"], request.form["password"],
                               request.form.get("role", "observer"))
                flash("Kullanıcı eklendi", "success")
            elif action == "sil":
                uid = int(request.form["user_id"])
                if uid == g.user["id"]:
                    raise ValueError("kendi hesabınızı silemezsiniz")
                db.delete_user(uid)
                flash("Kullanıcı silindi", "info")
            elif action == "sifre":
                pw = request.form["password"]
                _check_pw(pw)
                uid = int(request.form["user_id"])
                db.set_password(uid, pw, must_change=uid != g.user["id"])
                flash("Şifre güncellendi", "success")
            db.audit(g.user["username"], f"kullanıcı işlemi: {action}",
                     request.form.get("username") or request.form.get("user_id", ""))
        except Exception as e:
            flash(f"İşlem başarısız: {e}", "danger")
        return redirect(url_for("views.users"))
    return render_template("users.html", users=db.list_users(), audit=db.audit_entries(50))


# ------------------------------------------------------------- GERÇEK AĞ MODU
@bp.route("/canli-ag")
@admin_required
def live():
    s = services()
    ok, msg = scapy_status()
    return render_template("live.html", ok=ok, msg=msg, ifaces=list_interfaces() if ok else [],
                           st=s.live.status(), lc=s.cfg.get("live", {}),
                           autostart=bool(s.db.get_setting("live.autostart", False)))


@bp.route("/canli-ag/<action>", methods=["POST"])
@admin_required
def live_control(action):
    s = services()
    if action == "baslat":
        if s.live.start(request.form.get("iface") or None):
            s.db.set_setting("live.iface", request.form.get("iface") or "")
            flash(f"Gerçek ağ izleme başladı: {s.live.iface}", "success")
        else:
            flash(s.live.error or "Başlatılamadı", "danger")
    elif action == "durdur":
        s.live.stop()
        flash("Gerçek ağ izleme durduruldu", "info")
    elif action == "otomatik":
        on = request.form.get("autostart") == "1"
        s.db.set_setting("live.autostart", on)
        if on and request.form.get("iface") is not None:
            s.db.set_setting("live.iface", request.form.get("iface") or "")
        flash("Uygulama açılınca canlı izleme otomatik başlayacak" if on
              else "Otomatik başlatma kapatıldı", "info")
    elif action == "temel-sifirla":
        s.live.reset_baseline()
        flash("Temel çizgi silindi; sistem ağınızın normal trafiğini yeniden öğrenecek", "info")
    s.db.audit(g.user["username"], f"canlı ağ: {action}")
    return redirect(url_for("views.live"))


@bp.route("/api/live")
@login_required
def api_live():
    s = services()
    st = s.live.status()
    st["flows"] = s.db.recent_detections(limit=int(request.args.get("limit", 40)), source="live")
    st["hosts"] = s.db.recent_hosts(minutes=5, source="live")
    st["local_ips"] = _my_ips()
    return jsonify(st)


_MY_IPS: dict = {"t": 0.0, "ips": []}


def _my_ips() -> list[str]:
    """Bu bilgisayarın IPv4 adresleri (radarın merkezi); 60 sn önbellekli."""
    if time.time() - _MY_IPS["t"] > 60:
        _MY_IPS["ips"] = sorted(ip for ip in local_ips() if ":" not in ip and not ip.startswith("127."))
        _MY_IPS["t"] = time.time()
    return _MY_IPS["ips"]


# ------------------------------------------------------- MODEL YÖNETİMİ (güncelleme)
TRAINABLE = [("logistic_regression", "Logistic Regression"), ("mlp", "MLP"),
             ("decision_tree", "Karar Ağacı"), ("random_forest", "Random Forest"),
             ("xgboost", "XGBoost"), ("lightgbm", "LightGBM"), ("cnn_lstm", "Hibrit CNN-LSTM"),
             ("ensemble", "Ensemble")]


def _extra_dir():
    return resolve(services().cfg["dataset"].get("extra_train_dir", "data/raw/extra"))


@bp.route("/modeller")
@admin_required
def models_page():
    s = services()
    extra = []
    d = _extra_dir()
    if d.exists():
        for f in sorted(d.glob("*.csv")):
            try:
                n = sum(1 for _ in open(f, encoding="utf-8-sig", errors="ignore")) - 1
            except OSError:
                n = 0
            extra.append({"name": f.name, "rows": n})
    from ids.models import is_available
    return render_template("models.html", job=s.training.status(), models=TRAINABLE,
                           available={k: is_available(k) for k, _ in TRAINABLE},
                           metrics={t: _load_metrics(t) for t in ("binary", "multiclass")},
                           active=s.db.get_setting("detection.active_model"),
                           runs=s.db.model_runs(limit=30), extra=extra,
                           dataset=s.cfg["dataset"]["name"])


@bp.route("/modeller/egit", methods=["POST"])
@admin_required
def models_train():
    s = services()
    tasks = {"binary": ["binary"], "multiclass": ["multiclass"],
             "both": ["binary", "multiclass"]}.get(request.form.get("task"), ["binary"])
    models = request.form.getlist("models")
    cfg = json.loads(json.dumps(s.cfg))
    try:
        cfg["models"]["cnn_lstm"]["epochs"] = max(1, int(request.form.get("epochs") or 10))
    except ValueError:
        pass
    if s.training.start(cfg, tasks, models, on_done=s.reload_detector):
        s.db.audit(g.user["username"], "model eğitimi başlattı", f"{tasks} {models}")
        flash("Eğitim arka planda başladı. İlerlemeyi bu sayfadan izleyebilirsiniz.", "success")
    else:
        flash("Zaten devam eden bir eğitim var.", "warning")
    return redirect(url_for("views.models_page"))


@bp.route("/modeller/veri-ekle", methods=["POST"])
@admin_required
def models_add_data():
    f = request.files.get("file")
    if not f or not f.filename.lower().endswith(".csv"):
        flash("Etiketli bir CSV dosyası seçin", "warning")
        return redirect(url_for("views.models_page"))
    try:
        df = pd.read_csv(f, low_memory=False, encoding="utf-8-sig")
    except Exception as e:
        flash(f"CSV okunamadı: {e}", "danger")
        return redirect(url_for("views.models_page"))
    cols = {c.strip().lower() for c in df.columns}
    need = {"label", "proto", "service", "state", "sbytes", "dbytes"}
    if not need <= cols:
        flash("Dosya UNSW-NB15 biçiminde olmalı ve 'label' (0/1) sütunu içermeli "
              f"(eksik: {', '.join(sorted(need - cols))})", "danger")
        return redirect(url_for("views.models_page"))
    d = _extra_dir()
    d.mkdir(parents=True, exist_ok=True)
    name = time.strftime("ek_%Y%m%d_%H%M%S.csv")
    df.to_csv(d / name, index=False)
    services().db.audit(g.user["username"], "etiketli veri ekledi", f"{name}: {len(df)} satır")
    flash(f"{len(df)} etiketli satır eklendi ({name}). Bir sonraki eğitimde kullanılacak.", "success")
    return redirect(url_for("views.models_page"))


@bp.route("/modeller/veri-sil/<name>", methods=["POST"])
@admin_required
def models_delete_data(name):
    if "/" in name or "\\" in name or not name.endswith(".csv"):
        abort(400)
    p = _extra_dir() / name
    if p.exists():
        p.unlink()
        flash(f"{name} silindi", "info")
    return redirect(url_for("views.models_page"))


@bp.route("/api/egitim")
@admin_required
def api_training():
    return jsonify(services().training.status())


# ------------------------------------------------------------ BİLDİRİM AYARLARI
@bp.route("/ayarlar/bildirim", methods=["POST"])
@admin_required
def notify_settings():
    s = services()
    sev = request.form.get("min_severity", "orta")
    topic = (request.form.get("ntfy_topic") or "").strip()
    if request.form.get("new_topic") == "1" or not topic:
        topic = s.notifier.new_topic()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", topic):
        flash("Kanal adı yalnızca harf, rakam, - ve _ içerebilir", "danger")
        return redirect(url_for("views.settings"))
    s.db.set_setting("notify.windows", request.form.get("windows") == "1")
    s.db.set_setting("notify.win_brand", request.form.get("win_brand") == "1")
    s.db.set_setting("notify.ntfy", request.form.get("ntfy") == "1")
    s.db.set_setting("notify.ntfy_topic", topic)
    s.db.set_setting("notify.min_severity", sev)
    s.load_notify_settings()
    s.db.audit(g.user["username"], "bildirim ayarları",
               f"windows={s.notifier.windows}, telefon={s.notifier.ntfy}, en düşük önem={sev}")
    flash("Bildirim ayarları kaydedildi", "success")
    return redirect(url_for("views.settings"))


# ------------------------------------------------------------ BİLDİRİM TESTİ
@bp.route("/ayarlar/bildirim-test", methods=["POST"])
@admin_required
def notify_test():
    n = services().notifier
    if not n.channels:
        flash("Hiçbir bildirim kanalı açık değil. Önce 'Windows bildirimi' veya 'Telefon (ntfy)' "
              "kutusunu işaretleyip kaydedin.", "warning")
        return redirect(url_for("views.settings"))
    res = n.send_now("Zeki IDS — Test bildirimi", "Bildirim sistemi çalışıyor ✓ Saldırı olduğunda böyle haber vereceğim.")
    for ch, ok, err in res:
        flash(f"{ch}: {'gönderildi' if ok else 'HATA — ' + err}", "success" if ok else "danger")
    return redirect(url_for("views.settings"))


# ---------------------------------------------------------------- DIŞA AKTARMA
@bp.route("/disa-aktar/<what>.<fmt>")
@login_required
def export(what, fmt):
    s = services()
    if what != "uyarilar" and g.user["role"] != "admin":
        abort(403)
    if what == "uyarilar":
        df = pd.DataFrame(s.db.list_alerts(limit=100_000))
    elif what == "tespitler":
        df = pd.DataFrame(s.db.recent_detections(limit=100_000))
    elif what == "engelliler":
        df = pd.DataFrame(s.db.list_blocked(include_inactive=True))
    elif what == "model-sonuclari":
        rows = []
        for t in ("binary", "multiclass", "binary_rastgele", "multiclass_rastgele"):
            rows += [{"görev": t, **m} for m in _load_metrics(t)]
        df = pd.DataFrame(rows)
    elif what == "egitim-gecmisi":
        df = pd.DataFrame([{**{k: v for k, v in r.items() if k != "metrics"}, **r["metrics"]}
                           for r in s.db.model_runs(limit=1000)])
    else:
        abort(404)
    name = f"zeki_ids_{what}_{time.strftime('%Y%m%d_%H%M')}"
    if fmt == "csv":
        return Response(df.to_csv(index=False).encode("utf-8-sig"), mimetype="text/csv",
                        headers={"Content-Disposition": f"attachment; filename={name}.csv"})
    if fmt == "xlsx":
        import io as _io
        buf = _io.BytesIO()
        try:
            df.to_excel(buf, index=False, sheet_name=what[:30])
        except ImportError:
            flash("Excel için 'pip install openpyxl' gerekli; CSV olarak indirebilirsiniz.", "warning")
            return redirect(request.referrer or url_for("views.dashboard"))
        return Response(buf.getvalue(), headers={"Content-Disposition": f"attachment; filename={name}.xlsx"},
                        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    abort(404)


@bp.route("/rapor.pdf")
@admin_required
def pdf_report():
    from ids.pdf_report import build_pdf
    s = services()
    data = build_pdf(_artifacts(), s.db, _load_metrics, _run_info, _load_statistics())
    return Response(data, mimetype="application/pdf",
                    headers={"Content-Disposition":
                             f"attachment; filename=zeki_ids_rapor_{time.strftime('%Y%m%d')}.pdf"})
