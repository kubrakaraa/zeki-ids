"""Log analizi — ağ trafiğine ek olarak sistem/uygulama günlüklerinden saldırı tespiti.

Desteklenen biçimler (otomatik tanınır):
  * Linux SSH (auth.log / secure):  "Failed password for ... from 1.2.3.4"
      - Kısa sürede çok sayıda başarısız giriş           → BruteForce (yüksek)
      - Çok sayıda başarısızlığın ardından başarılı giriş → HesapEleGecirme (kritik)
  * Apache / Nginx erişim günlüğü (combined format)
      - SQL enjeksiyonu, XSS, dizin gezinme, komut enjeksiyonu kalıpları
      - Bilinen tarayıcı araçlarının User-Agent'ı (sqlmap, nikto, nmap ...)
      - Kısa sürede çok sayıda 404                         → WebTarama
  * Windows Güvenlik günlüğü CSV dışa aktarımı (Olay Görüntüleyicisi → "Farklı kaydet")
      - EventID 4625 (başarısız oturum açma) patlaması     → BruteForce

``LogScanner`` durum tutar: satırları parça parça besleyebilirsiniz (canlı izleme),
ya da ``scan_text`` ile tüm dosyayı tek seferde verebilirsiniz.
"""
from __future__ import annotations

import csv
import io
import re
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote_plus

SSH_FAIL = re.compile(r"(?:Failed password|Invalid user|authentication failure).*?"
                      r"(?:from|rhost=)\s*(\d{1,3}(?:\.\d{1,3}){3})")
SSH_OK = re.compile(r"Accepted (?:password|publickey) for (\S+) from (\d{1,3}(?:\.\d{1,3}){3})")
SYSLOG_TS = re.compile(r"^([A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})")
ACCESS = re.compile(r'^(\S+) \S+ \S+ \[([^\]]+)\] "(\S+) (\S+)[^"]*" (\d{3}) \S+'
                    r'(?: "[^"]*" "([^"]*)")?')

WEB_PATTERNS: list[tuple[str, str, re.Pattern]] = [
    ("SQLEnjeksiyonu", "kritik", re.compile(
        r"(union\s+(all\s+)?select|'\s*or\s*'?\d*'?\s*=\s*'?\d|\bor\s+1\s*=\s*1|sleep\(\d|benchmark\(|"
        r"information_schema|;\s*drop\s+table|'--|xp_cmdshell)", re.I)),
    ("KomutEnjeksiyonu", "kritik", re.compile(
        r"(;|\||`|\$\()\s*(cat|ls|id|whoami|wget|curl|nc|bash|sh|powershell|cmd)\b", re.I)),
    ("XSS", "yüksek", re.compile(r"(<script|javascript:|onerror\s*=|onload\s*=|<svg[^>]*on\w+=|alert\()", re.I)),
    ("DizinGezinme", "yüksek", re.compile(r"(\.\./|\.\.\\|/etc/passwd|win\.ini|boot\.ini)", re.I)),
]
SCANNER_UA = re.compile(r"(sqlmap|nikto|nmap|masscan|zgrab|dirbuster|gobuster|wpscan|acunetix|nessus|"
                        r"hydra|nuclei|ffuf)", re.I)


@dataclass
class LogFinding:
    src_ip: str | None
    attack_cat: str
    severity: str
    rule: str
    detail: str
    line_no: int | None = None
    ts: float = field(default_factory=time.time)

    def as_detection(self, filename: str = "") -> dict:
        return {"source": "log", "src_ip": self.src_ip, "proto": None, "service": None,
                "model": f"log-kural:{self.rule}", "probability": 1.0, "is_attack": 1,
                "attack_cat": self.attack_cat, "severity": self.severity,
                "detail": f"{filename}{':' + str(self.line_no) if self.line_no else ''} {self.detail}".strip(),
                "block_weight": 99 if self.severity in ("kritik", "yüksek") else 1}


class LogScanner:
    def __init__(self, cfg: dict | None = None):
        c = cfg or {}
        self.ssh_fail_count = int(c.get("ssh_fail_count", 5))
        self.win_fail_count = int(c.get("win_fail_count", 5))
        self.http404_count = int(c.get("http404_count", 30))
        self.window = float(c.get("window_seconds", 60))
        self._fails: dict[str, deque] = defaultdict(deque)      # ip → zaman damgaları
        self._fail_total: dict[str, int] = defaultdict(int)
        self._404: dict[str, deque] = defaultdict(deque)
        self._reported: dict[tuple, float] = {}                 # aynı uyarıyı tekrar etme
        self.lines = 0
        self.kind: str | None = None

    # ------------------------------------------------------------------ yardımcılar
    def _burst(self, store, key, ts, limit) -> bool:
        q = store[key]
        q.append(ts)
        while q and ts - q[0] > self.window:
            q.popleft()
        return len(q) >= limit

    def _once(self, key: tuple, ts: float) -> bool:
        last = self._reported.get(key)
        if last is not None and ts - last < self.window:
            return False
        self._reported[key] = ts
        return True

    @staticmethod
    def _syslog_ts(line: str) -> float | None:
        m = SYSLOG_TS.match(line)
        if not m:
            return None
        try:
            dt = datetime.strptime(f"{datetime.now().year} {m.group(1)}", "%Y %b %d %H:%M:%S")
            return dt.timestamp()
        except ValueError:
            return None

    @staticmethod
    def _access_ts(s: str) -> float | None:
        try:
            return datetime.strptime(s.split()[0], "%d/%b/%Y:%H:%M:%S").timestamp()
        except (ValueError, IndexError):
            return None

    # ------------------------------------------------------------------ satır işleme
    def feed_line(self, line: str, line_no: int | None = None) -> list[LogFinding]:
        self.lines += 1
        line = line.rstrip("\r\n")
        if not line:
            return []
        m = ACCESS.match(line)
        if m:
            self.kind = self.kind or "web"
            return self._web(m, line_no)
        if "sshd" in line or "Failed password" in line or "Accepted " in line:
            self.kind = self.kind or "ssh"
            return self._ssh(line, line_no)
        return []

    def _ssh(self, line, line_no) -> list[LogFinding]:
        ts = self._syslog_ts(line) or time.time()
        out = []
        m = SSH_FAIL.search(line)
        if m:
            ip = m.group(1)
            self._fail_total[ip] += 1
            if self._burst(self._fails, ip, ts, self.ssh_fail_count) and self._once(("ssh", ip), ts):
                out.append(LogFinding(ip, "BruteForce", "yüksek", "SSH-BruteForce",
                                      f"{len(self._fails[ip])} başarısız SSH girişi / {int(self.window)} sn",
                                      line_no, ts))
            return out
        m = SSH_OK.search(line)
        if m:
            user, ip = m.groups()
            if self._fail_total.get(ip, 0) >= self.ssh_fail_count:
                out.append(LogFinding(ip, "HesapEleGecirme", "kritik", "SSH-BasariliBruteForce",
                                      f"{self._fail_total[ip]} başarısız denemeden sonra '{user}' "
                                      f"hesabına giriş yapıldı", line_no, ts))
            self._fail_total.pop(ip, None)
        return out

    def _web(self, m, line_no) -> list[LogFinding]:
        ip, ts_s, method, path, status, ua = m.groups()
        ts = self._access_ts(ts_s) or time.time()
        out = []
        decoded = unquote_plus(unquote_plus(path))
        for cat, sev, rx in WEB_PATTERNS:
            if rx.search(decoded):
                out.append(LogFinding(ip, cat, sev, f"Web-{cat}",
                                      f"{method} {decoded[:160]} → HTTP {status}", line_no, ts))
                break
        if ua and SCANNER_UA.search(ua) and self._once(("ua", ip), ts):
            out.append(LogFinding(ip, "Reconnaissance", "orta", "Web-TarayiciAraci",
                                  f"Tarama aracı User-Agent: {ua[:80]}", line_no, ts))
        if status == "404" and self._burst(self._404, ip, ts, self.http404_count) \
                and self._once(("404", ip), ts):
            out.append(LogFinding(ip, "Reconnaissance", "orta", "Web-404Patlamasi",
                                  f"{len(self._404[ip])} adet 404 / {int(self.window)} sn (dizin taraması)",
                                  line_no, ts))
        return out

    # ------------------------------------------------------------------ Windows CSV
    def _windows_csv(self, text: str) -> list[LogFinding]:
        self.kind = "windows"
        reader = csv.DictReader(io.StringIO(text))
        cols = {c.lower().replace(" ", ""): c for c in (reader.fieldnames or [])}
        eid = cols.get("eventid") or cols.get("olaykimliği") or cols.get("olaykimligi")
        tcol = cols.get("date&time") or cols.get("datetime") or cols.get("tarihvesaat") or cols.get("timecreated")
        out = []
        ip_rx = re.compile(r"(?:Source Network Address|Kaynak Ağ Adresi):\s*(\d{1,3}(?:\.\d{1,3}){3})")
        for n, row in enumerate(reader, start=2):
            self.lines += 1
            if not eid or str(row.get(eid, "")).strip() != "4625":
                continue
            raw = " ".join(str(v) for v in row.values() if v)
            m = ip_rx.search(raw)
            ip = m.group(1) if m else "yerel"
            ts = time.time()
            if tcol and row.get(tcol):
                for fmt in ("%d.%m.%Y %H:%M:%S", "%m/%d/%Y %I:%M:%S %p", "%Y-%m-%d %H:%M:%S",
                            "%Y-%m-%dT%H:%M:%S"):
                    try:
                        ts = datetime.strptime(row[tcol].strip()[:22].split(".")[0], fmt).timestamp()
                        break
                    except ValueError:
                        continue
            if self._burst(self._fails, "win:" + ip, ts, self.win_fail_count) and self._once(("win", ip), ts):
                out.append(LogFinding(None if ip == "yerel" else ip, "BruteForce", "yüksek",
                                      "Windows-4625", f"{len(self._fails['win:' + ip])} başarısız Windows "
                                      f"oturum açma (EventID 4625) / {int(self.window)} sn", n, ts))
        return out

    # ------------------------------------------------------------------ toplu tarama
    def scan_text(self, text: str) -> list[LogFinding]:
        head = text[:2000].lower()
        if ("eventid" in head.replace(" ", "") or "olay kimliği" in head) and "," in head:
            return self._windows_csv(text)
        out = []
        for n, line in enumerate(text.splitlines(), start=1):
            out.extend(self.feed_line(line, n))
        return out


def summarize(findings: list[LogFinding]) -> dict:
    by_rule, by_ip = defaultdict(int), defaultdict(int)
    for f in findings:
        by_rule[f.rule] += 1
        by_ip[f.src_ip or "-"] += 1
    return {"total": len(findings), "by_rule": dict(by_rule),
            "top_ips": sorted(by_ip.items(), key=lambda x: -x[1])[:10]}


class LogWatcher:
    """config.yaml → live.log_files listesindeki dosyaları ``tail -f`` gibi izler."""

    def __init__(self, paths: list[str], on_finding, cfg: dict | None = None, interval: float = 1.0):
        self.paths = [Path(p) for p in paths]
        self.on_finding = on_finding
        self.scanners = {p: LogScanner(cfg) for p in self.paths}
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def start(self):
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="log-izleyici")
        self._thread.start()

    def stop(self):
        self._stop.set()

    def _loop(self):
        pos = {p: (p.stat().st_size if p.exists() else 0) for p in self.paths}   # yalnızca yeni satırlar
        while not self._stop.is_set():
            for p in self.paths:
                try:
                    size = p.stat().st_size
                except OSError:
                    continue
                if size < pos[p]:            # dosya döndürüldü (logrotate)
                    pos[p] = 0
                if size == pos[p]:
                    continue
                with p.open("r", encoding="utf-8", errors="replace") as fh:
                    fh.seek(pos[p])
                    for line in fh:
                        for f in self.scanners[p].feed_line(line):
                            self.on_finding(f, p.name)
                    pos[p] = fh.tell()
            self._stop.wait(self.interval)
