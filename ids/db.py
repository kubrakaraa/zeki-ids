"""Merkezi veritabanı (TÜBİTAK İş Paketi 3).

Ek kurulum gerektirmemesi için Python'un yerleşik SQLite modülü kullanılır.
İleride PostgreSQL/MySQL'e geçmek istenirse yalnızca bu dosya değişir.

Tablolar
--------
users        : kullanıcılar ve rolleri (admin = yönetici, observer = gözlemci)
detections   : her ağ akışı için model kararı
alerts       : saldırı olarak işaretlenen akışlardan üretilen uyarılar
blocked_ips  : önleme modülünün engellediği kaynak IP adresleri
model_runs   : eğitim sonuçları (model performans takibi)
settings     : arayüzden değiştirilebilen sistem ayarları
audit_log    : kullanıcı işlemleri kaydı
"""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

from werkzeug.security import check_password_hash, generate_password_hash

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('admin', 'observer')),
    created_at TEXT NOT NULL,
    last_login TEXT
);
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    source TEXT NOT NULL,
    src_ip TEXT, dst_ip TEXT, proto TEXT, service TEXT,
    model TEXT NOT NULL,
    probability REAL NOT NULL,
    is_attack INTEGER NOT NULL,
    attack_cat TEXT,
    severity TEXT,
    true_label TEXT,
    action TEXT
);
CREATE INDEX IF NOT EXISTS ix_det_ts ON detections(ts);
CREATE INDEX IF NOT EXISTS ix_det_attack ON detections(is_attack);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    detection_id INTEGER REFERENCES detections(id),
    src_ip TEXT,
    severity TEXT NOT NULL,
    attack_cat TEXT,
    message TEXT NOT NULL,
    acknowledged INTEGER NOT NULL DEFAULT 0,
    ack_by TEXT, ack_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_alert_ts ON alerts(ts);
CREATE TABLE IF NOT EXISTS blocked_ips (
    ip TEXT PRIMARY KEY,
    blocked_at TEXT NOT NULL,
    expires_at TEXT,
    reason TEXT,
    hits INTEGER DEFAULT 0,
    active INTEGER NOT NULL DEFAULT 1,
    command TEXT,
    blocked_by TEXT
);
CREATE TABLE IF NOT EXISTS model_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    key TEXT NOT NULL,
    model TEXT NOT NULL,
    dataset TEXT, task TEXT,
    metrics_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    username TEXT,
    action TEXT NOT NULL,
    detail TEXT
);
"""

SEVERITY_ORDER = {"kritik": 4, "yüksek": 3, "orta": 2, "düşük": 1}
ALERT_STATUSES = {"yeni": "Yeni", "inceleniyor": "İnceleniyor", "cozuldu": "Çözüldü",
                  "yanlis_alarm": "Yanlış alarm"}


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Database:
    _init_lock = threading.Lock()

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._init_lock, self.conn() as c:
            c.executescript(SCHEMA)
            cols = {r[1] for r in c.execute("PRAGMA table_info(users)")}
            if "must_change" not in cols:   # eski veritabanları için geçiş
                c.execute("ALTER TABLE users ADD COLUMN must_change INTEGER NOT NULL DEFAULT 0")
            acols = {r[1] for r in c.execute("PRAGMA table_info(alerts)")}
            for col, ddl in (("status", "TEXT NOT NULL DEFAULT 'yeni'"), ("note", "TEXT"),
                             ("status_by", "TEXT"), ("status_at", "TEXT")):
                if col not in acols:   # uyarı yaşam döngüsü (Yeni → İnceleniyor → Çözüldü / Yanlış alarm)
                    c.execute(f"ALTER TABLE alerts ADD COLUMN {col} {ddl}")
            if "status" not in acols:   # eski onaylı uyarılar "çözüldü" sayılır
                c.execute("UPDATE alerts SET status='cozuldu' WHERE acknowledged=1")

    @contextmanager
    def conn(self):
        c = sqlite3.connect(self.path, timeout=30)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        try:
            yield c
            c.commit()
        finally:
            c.close()

    def _all(self, sql, args=()):
        with self.conn() as c:
            return [dict(r) for r in c.execute(sql, args).fetchall()]

    def _one(self, sql, args=()):
        with self.conn() as c:
            r = c.execute(sql, args).fetchone()
            return dict(r) if r else None

    # ------------------------------------------------------------------ users
    def create_user(self, username: str, password: str, role: str = "observer",
                    must_change: bool = False) -> int:
        if role not in ("admin", "observer"):
            raise ValueError("rol 'admin' veya 'observer' olmalı")
        if len(password) < 6:
            raise ValueError("şifre en az 6 karakter olmalı")
        with self.conn() as c:
            cur = c.execute(
                "INSERT INTO users(username, password_hash, role, created_at, must_change) "
                "VALUES (?,?,?,?,?)",
                (username.strip(), generate_password_hash(password), role, now(), int(must_change)))
            return cur.lastrowid

    def verify_user(self, username: str, password: str) -> dict | None:
        u = self._one("SELECT * FROM users WHERE username=?", (username.strip(),))
        if u and check_password_hash(u["password_hash"], password):
            with self.conn() as c:
                c.execute("UPDATE users SET last_login=? WHERE id=?", (now(), u["id"]))
            return u
        return None

    def get_user(self, user_id: int) -> dict | None:
        return self._one("SELECT id, username, role, created_at, last_login, must_change FROM users "
                         "WHERE id=?", (user_id,))

    def list_users(self) -> list[dict]:
        return self._all("SELECT id, username, role, created_at, last_login FROM users ORDER BY id")

    def delete_user(self, user_id: int):
        with self.conn() as c:
            c.execute("DELETE FROM users WHERE id=?", (user_id,))

    def set_password(self, user_id: int, password: str, must_change: bool = False):
        with self.conn() as c:
            c.execute("UPDATE users SET password_hash=?, must_change=? WHERE id=?",
                      (generate_password_hash(password), int(must_change), user_id))

    def check_password(self, user_id: int, password: str) -> bool:
        u = self._one("SELECT password_hash FROM users WHERE id=?", (user_id,))
        return bool(u and check_password_hash(u["password_hash"], password))

    def count_users(self) -> int:
        return self._one("SELECT COUNT(*) n FROM users")["n"]

    # ------------------------------------------------------------- detections
    def add_detections(self, rows: list[dict]) -> list[int]:
        cols = ["ts", "source", "src_ip", "dst_ip", "proto", "service", "model", "probability",
                "is_attack", "attack_cat", "severity", "true_label", "action"]
        ids = []
        with self.conn() as c:
            for r in rows:
                r.setdefault("ts", now())
                cur = c.execute(f"INSERT INTO detections({','.join(cols)}) VALUES "
                                f"({','.join('?' * len(cols))})", [r.get(k) for k in cols])
                ids.append(cur.lastrowid)
        return ids

    def update_action(self, det_id: int, action: str):
        with self.conn() as c:
            c.execute("UPDATE detections SET action=? WHERE id=?", (action, det_id))

    def recent_detections(self, limit=100, only_attacks=False, source=None) -> list[dict]:
        where, args = [], []
        if only_attacks:
            where.append("is_attack=1")
        if source:
            where.append("source=?")
            args.append(source)
        w = ("WHERE " + " AND ".join(where)) if where else ""
        return self._all(f"SELECT * FROM detections {w} ORDER BY id DESC LIMIT ?", (*args, limit))

    def recent_hosts(self, minutes: int = 5, source: str | None = None, limit: int = 40) -> list[dict]:
        """Son dakikalarda görülen IP'ler (kaynak + hedef) — canlı ağ radarı için."""
        since = (datetime.now() - timedelta(minutes=minutes)).isoformat(timespec="seconds")
        src = " AND source=?" if source else ""
        args = (since, *([source] if source else []))
        return self._all(
            "SELECT ip, SUM(n) AS n, MAX(a) AS attacker, MAX(t) AS last_seen FROM ("
            f"SELECT src_ip ip, COUNT(*) n, MAX(is_attack) a, MAX(ts) t FROM detections WHERE ts>=?{src} GROUP BY src_ip "
            "UNION ALL "
            f"SELECT dst_ip ip, COUNT(*) n, 0 a, MAX(ts) t FROM detections WHERE ts>=?{src} GROUP BY dst_ip"
            ") WHERE ip IS NOT NULL AND ip<>'' GROUP BY ip ORDER BY attacker DESC, n DESC LIMIT ?",
            (*args, *args, limit))

    def stats(self, minutes: int = 60) -> dict:
        since = (datetime.now() - timedelta(minutes=minutes)).isoformat(timespec="seconds")
        with self.conn() as c:
            tot = c.execute("SELECT COUNT(*) n, COALESCE(SUM(is_attack),0) a FROM detections "
                            "WHERE ts>=?", (since,)).fetchone()
            by_cat = c.execute("SELECT COALESCE(attack_cat,'Bilinmiyor') k, COUNT(*) n FROM detections "
                               "WHERE ts>=? AND is_attack=1 GROUP BY k ORDER BY n DESC",
                               (since,)).fetchall()
            by_sev = c.execute("SELECT severity k, COUNT(*) n FROM alerts WHERE ts>=? GROUP BY k",
                               (since,)).fetchall()
            width = 16 if minutes <= 180 else 13      # ≤3 saat: dakikalık, üstü: saatlik gruplama
            timeline = c.execute(
                f"SELECT substr(ts,1,{width}) m, COUNT(*) n, SUM(is_attack) a FROM detections "
                "WHERE ts>=? GROUP BY m ORDER BY m", (since,)).fetchall()
            top_src = c.execute(
                "SELECT src_ip k, COUNT(*) n FROM detections WHERE ts>=? AND is_attack=1 "
                "AND src_ip IS NOT NULL GROUP BY src_ip ORDER BY n DESC LIMIT 8", (since,)).fetchall()
            unack = c.execute("SELECT COUNT(*) n FROM alerts WHERE acknowledged=0").fetchone()["n"]
            open_sev = c.execute("SELECT severity k, COUNT(*) n FROM alerts WHERE acknowledged=0 "
                                 "GROUP BY k").fetchall()
            blocked = c.execute("SELECT COUNT(*) n FROM blocked_ips WHERE active=1").fetchone()["n"]
            # Simülasyonda gerçek etiket biliniyorsa canlı doğruluk
            live = c.execute(
                "SELECT COUNT(*) n, SUM(CASE WHEN (true_label='Normal') = (is_attack=0) "
                "THEN 1 ELSE 0 END) ok FROM detections WHERE ts>=? AND true_label IS NOT NULL",
                (since,)).fetchone()
        return {
            "total": tot["n"], "attacks": tot["a"],
            "normal": tot["n"] - tot["a"],
            "by_category": {r["k"]: r["n"] for r in by_cat},
            "by_severity": {r["k"]: r["n"] for r in by_sev},
            "timeline": [{"t": r["m"][11:] if width == 16 else f"{r['m'][8:10]}.{r['m'][5:7]} {r['m'][11:13]}:00",
                          "n": r["n"], "a": r["a"] or 0} for r in timeline],
            "minutes": minutes,
            "top_sources": [{"ip": r["k"], "n": r["n"]} for r in top_src],
            "alerts": sum(r["n"] for r in by_sev),
            "unacknowledged_alerts": unack,
            "open_by_severity": {r["k"]: r["n"] for r in open_sev if r["k"]},
            "blocked_ips": blocked,
            "live_accuracy": (live["ok"] / live["n"]) if live["n"] else None,
        }

    def purge_detections(self, older_than_hours: int = 24) -> int:
        cutoff = (datetime.now() - timedelta(hours=older_than_hours)).isoformat(timespec="seconds")
        with self.conn() as c:
            c.execute("DELETE FROM alerts WHERE ts<?", (cutoff,))
            return c.execute("DELETE FROM detections WHERE ts<?", (cutoff,)).rowcount

    # ----------------------------------------------------------------- alerts
    def add_alert(self, detection_id, src_ip, severity, attack_cat, message) -> int:
        with self.conn() as c:
            return c.execute(
                "INSERT INTO alerts(ts, detection_id, src_ip, severity, attack_cat, message) "
                "VALUES (?,?,?,?,?,?)", (now(), detection_id, src_ip, severity, attack_cat, message)
            ).lastrowid

    def list_alerts(self, limit=200, only_open=False, min_severity: str | None = None) -> list[dict]:
        where, args = [], []
        if only_open:
            where.append("acknowledged=0")
        if min_severity:
            sev = [s for s, v in SEVERITY_ORDER.items() if v >= SEVERITY_ORDER[min_severity]]
            where.append(f"severity IN ({','.join('?' * len(sev))})")
            args += sev
        w = ("WHERE " + " AND ".join(where)) if where else ""
        return self._all(f"SELECT * FROM alerts {w} ORDER BY id DESC LIMIT ?", (*args, limit))

    def get_alert(self, alert_id: int) -> dict | None:
        return self._one("SELECT * FROM alerts WHERE id=?", (alert_id,))

    def get_detection(self, det_id: int | None) -> dict | None:
        return self._one("SELECT * FROM detections WHERE id=?", (det_id,)) if det_id else None

    def alerts_by_ip(self, ip: str, limit: int = 20) -> list[dict]:
        return self._all("SELECT * FROM alerts WHERE src_ip=? ORDER BY id DESC LIMIT ?", (ip, limit))

    def ip_summary(self, ip: str) -> dict:
        r = self._one("SELECT COUNT(*) AS total, SUM(is_attack) AS attacks, MIN(ts) AS first_seen, "
                      "MAX(ts) AS last_seen FROM detections WHERE src_ip=?", (ip,)) or {}
        r["block"] = self._one("SELECT * FROM blocked_ips WHERE ip=?", (ip,))
        return r

    def ack_alert(self, alert_id: int, username: str):
        with self.conn() as c:
            c.execute("UPDATE alerts SET acknowledged=1, ack_by=?, ack_at=?, "
                      "status=CASE WHEN status IN ('yeni','inceleniyor') THEN 'cozuldu' ELSE status END, "
                      "status_by=?, status_at=? WHERE id=?",
                      (username, now(), username, now(), alert_id))

    def ack_all(self, username: str):
        with self.conn() as c:
            c.execute("UPDATE alerts SET acknowledged=1, ack_by=?, ack_at=?, status='cozuldu', "
                      "status_by=?, status_at=? WHERE acknowledged=0",
                      (username, now(), username, now()))

    def set_alert_status(self, alert_id: int, status: str, username: str, note: str | None = None):
        """Analist iş akışı: yeni → inceleniyor → çözüldü / yanlış alarm (+ isteğe bağlı not)."""
        if status not in ALERT_STATUSES:
            raise ValueError(f"geçersiz durum: {status}")
        closed = status in ("cozuldu", "yanlis_alarm")
        with self.conn() as c:
            c.execute("UPDATE alerts SET status=?, status_by=?, status_at=?, acknowledged=?, "
                      "ack_by=CASE WHEN ? THEN ? ELSE NULL END, ack_at=CASE WHEN ? THEN ? ELSE NULL END, "
                      "note=COALESCE(?, note) WHERE id=?",
                      (status, username, now(), int(closed), closed, username, closed, now(),
                       note, alert_id))

    def search(self, q: str, limit: int = 100) -> dict:
        """Üst çubuktaki arama: IP adresi ya da uyarı mesajında geçen metin."""
        like = f"%{q}%"
        return {
            "alerts": self._all("SELECT * FROM alerts WHERE src_ip=? OR message LIKE ? "
                                "ORDER BY id DESC LIMIT ?", (q, like, limit)),
            "detections": self._all("SELECT * FROM detections WHERE src_ip=? OR dst_ip=? "
                                    "ORDER BY id DESC LIMIT ?", (q, q, limit)),
            "blocked": self._one("SELECT * FROM blocked_ips WHERE ip=?", (q,)),
        }

    # ------------------------------------------------------------ blocked ips
    def block_ip(self, ip, reason, minutes, hits=0, command=None, by="sistem"):
        exp = (datetime.now() + timedelta(minutes=minutes)).isoformat(timespec="seconds") \
            if minutes else None
        with self.conn() as c:
            c.execute(
                "INSERT INTO blocked_ips(ip, blocked_at, expires_at, reason, hits, active, command, "
                "blocked_by) VALUES (?,?,?,?,?,1,?,?) ON CONFLICT(ip) DO UPDATE SET "
                "blocked_at=excluded.blocked_at, expires_at=excluded.expires_at, "
                "reason=excluded.reason, hits=excluded.hits, active=1, command=excluded.command, "
                "blocked_by=excluded.blocked_by",
                (ip, now(), exp, reason, hits, command, by))

    def unblock_ip(self, ip):
        with self.conn() as c:
            c.execute("UPDATE blocked_ips SET active=0 WHERE ip=?", (ip,))

    def is_blocked(self, ip) -> bool:
        r = self._one("SELECT active, expires_at FROM blocked_ips WHERE ip=?", (ip,))
        return bool(r and r["active"] and (r["expires_at"] is None or r["expires_at"] > now()))

    def expire_blocks(self) -> list[str]:
        rows = self._all("SELECT ip FROM blocked_ips WHERE active=1 AND expires_at IS NOT NULL "
                         "AND expires_at<=?", (now(),))
        with self.conn() as c:
            c.execute("UPDATE blocked_ips SET active=0 WHERE active=1 AND expires_at IS NOT NULL "
                      "AND expires_at<=?", (now(),))
        return [r["ip"] for r in rows]

    def list_blocked(self, include_inactive=False) -> list[dict]:
        w = "" if include_inactive else "WHERE active=1"
        return self._all(f"SELECT * FROM blocked_ips {w} ORDER BY blocked_at DESC")

    # ------------------------------------------------------------- model runs
    def add_model_run(self, key, model, dataset, task, metrics: dict):
        with self.conn() as c:
            c.execute("INSERT INTO model_runs(ts, key, model, dataset, task, metrics_json) "
                      "VALUES (?,?,?,?,?,?)", (now(), key, model, dataset, task,
                                               json.dumps(metrics, default=float)))

    def model_runs(self, limit=50) -> list[dict]:
        rows = self._all("SELECT * FROM model_runs ORDER BY id DESC LIMIT ?", (limit,))
        for r in rows:
            r["metrics"] = json.loads(r.pop("metrics_json"))
        return rows

    # --------------------------------------------------------------- settings
    def get_setting(self, key, default=None):
        r = self._one("SELECT value FROM settings WHERE key=?", (key,))
        return json.loads(r["value"]) if r else default

    def set_setting(self, key, value):
        with self.conn() as c:
            c.execute("INSERT INTO settings(key, value) VALUES (?,?) ON CONFLICT(key) DO UPDATE "
                      "SET value=excluded.value", (key, json.dumps(value)))

    # ------------------------------------------------------------------ audit
    def audit(self, username, action, detail=""):
        with self.conn() as c:
            c.execute("INSERT INTO audit_log(ts, username, action, detail) VALUES (?,?,?,?)",
                      (now(), username, action, detail))

    def audit_entries(self, limit=100):
        return self._all("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,))
