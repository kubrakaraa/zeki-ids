"""Otomatik alarm ve bildirim sistemi (TÜBİTAK önerisindeki özellik).

Belirlenen önem derecesinin (varsayılan: yüksek) üzerindeki uyarılar ve IP
engellemeleri bilgisayara (Windows bildirimi) ve telefona (ntfy) anında bildirilir.
Aynı kaynak + saldırı türü için ``cooldown_seconds`` boyunca tekrar bildirim
gönderilmez (bildirim yağmurunu önler). Gönderim arka planda yapılır; tespit
hattını yavaşlatmaz. Ek kütüphane gerektirmez.

Kanallar:
  * Windows masaüstü bildirimi — ek kurulum yok (PowerShell toast), ekranın sağ altında
  * Telefon (ntfy)             — ücretsiz ntfy uygulaması, hesap gerekmez, anında bildirim
Her iki kanal da arayüzden (Ayarlar → Bildirimler) açılıp kapatılır.
"""
from __future__ import annotations

import json
import logging
import os
import secrets
import subprocess
import threading
import time
import urllib.request

log = logging.getLogger(__name__)
SEVERITY_RANK = {"düşük": 1, "orta": 2, "yüksek": 3, "kritik": 4}


class Notifier:
    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.cfg = cfg
        self.enabled = bool(cfg.get("enabled", False))
        self.min_rank = SEVERITY_RANK.get(cfg.get("min_severity", "yüksek"), 3)
        self.cooldown = float(cfg.get("cooldown_seconds", 300))
        self._last: dict = {}
        self._lock = threading.Lock()
        self.sent = 0
        self.last_error: str | None = None
        # Arayüzden yönetilen kanallar (Ayarlar → Bildirimler)
        self.windows = False
        self.win_brand = True          # bildirimde gönderen adı "Zeki IDS" (kapalıysa "Windows PowerShell")
        self.ntfy = False
        self.ntfy_topic = ""
        self.ntfy_server = str(cfg.get("ntfy_server", "https://ntfy.sh")).rstrip("/")
        self._file_enabled = self.enabled
        # Toplu kaynaklar (simülasyon, dosya analizi) yüzlerce uyarı üretir → varsayılan bildirilmez
        self.sources = set(cfg.get("sources", ["live", "log", "api"]))
        self.max_per_minute = int(cfg.get("max_per_minute", 6))
        self._recent: list[float] = []

    @staticmethod
    def new_topic() -> str:
        """Tahmin edilemez ntfy kanal adı (kanalı bilen herkes bildirimleri görebilir)."""
        return "zekiids-" + secrets.token_hex(5)

    def apply_settings(self, windows: bool = False, ntfy: bool = False, topic: str = "",
                       min_severity: str | None = None, win_brand: bool = True):
        self.windows = bool(windows) and os.name == "nt"
        self.win_brand = bool(win_brand)
        self.ntfy = bool(ntfy) and bool(topic)
        self.ntfy_topic = topic or ""
        if min_severity in SEVERITY_RANK:
            self.min_rank = SEVERITY_RANK[min_severity]
            self.cfg = {**self.cfg, "min_severity": min_severity}
        self.enabled = self._file_enabled or self.windows or self.ntfy

    @property
    def channels(self) -> list[str]:
        ch = []
        if self.windows:
            ch.append("windows")
        if self.ntfy:
            ch.append("telefon")
        return ch

    def status(self) -> dict:
        return {"enabled": self.enabled, "channels": self.channels, "sent": self.sent,
                "min_severity": self.cfg.get("min_severity", "yüksek"),
                "last_error": self.last_error, "windows": self.windows, "ntfy": self.ntfy,
                "ntfy_topic": self.ntfy_topic, "is_windows": os.name == "nt",
                "win_brand": self.win_brand}

    # ------------------------------------------------------------------
    def notify(self, severity: str | None, title: str, message: str, key=None, source: str | None = None):
        if not self.enabled or not self.channels:
            return
        if source is not None and source not in self.sources:
            return
        if SEVERITY_RANK.get(severity or "", 0) < self.min_rank:
            return
        now = time.time()
        with self._lock:
            k = key or title
            if now - self._last.get(k, -1e9) < self.cooldown:
                return
            self._recent = [x for x in self._recent if now - x < 60]
            if len(self._recent) >= self.max_per_minute:      # bildirim yağmuru koruması
                return
            self._recent.append(now)
            self._last[k] = now
        threading.Thread(target=self.send_now, args=(title, message), daemon=True).start()

    def send_now(self, title: str, message: str) -> list[tuple[str, bool, str]]:
        """Tüm kanallara hemen gönderir; (kanal, başarılı, hata) listesi döndürür."""
        results = []
        if "windows" in self.channels:
            results.append(("windows", *self._windows(title, message)))
        if "telefon" in self.channels:
            results.append(("telefon", *self._ntfy(title, message)))
        for ch, ok, err in results:
            if ok:
                self.sent += 1
            else:
                self.last_error = f"{ch}: {err}"
                log.warning("Bildirim gönderilemedi (%s): %s", ch, err)
        return results

    def _windows(self, title: str, message: str) -> tuple[bool, str]:
        """Windows 10/11 bildirim balonu (ek kütüphane gerektirmez). Tıklayınca Uyarılar açılır."""
        ps = r"""
$ErrorActionPreference = 'Stop'
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null
[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] > $null
$t = [Security.SecurityElement]::Escape($env:ZIDS_TITLE)
$m = [Security.SecurityElement]::Escape($env:ZIDS_MSG)
$img = ''
if ($env:ZIDS_ICON -and (Test-Path $env:ZIDS_ICON)) {
  $u = ([Uri]$env:ZIDS_ICON).AbsoluteUri
  $img = "<image placement='appLogoOverride' src='$u'/>"
}
$xml = "<toast activationType='protocol' launch='http://127.0.0.1:5000/uyarilar' scenario='urgent'>" +
       "<visual><binding template='ToastGeneric'>$img<text>$t</text><text>$m</text></binding></visual>" +
       "<audio src='ms-winsoundevent:Notification.Looping.Alarm2' loop='false'/></toast>"
$x = New-Object Windows.Data.Xml.Dom.XmlDocument
$x.LoadXml($xml)
# Gönderen adı "Zeki IDS" görünsün: uygulama kimliğini (AppUserModelID) kullanıcı kaydına ekle
$app = 'ZekiIDS.App'
try {
  if ($env:ZIDS_BRAND -ne '1') { throw 'marka kapalı' }
  $k = 'HKCU:\Software\Classes\AppUserModelId\ZekiIDS.App'
  if (-not (Test-Path $k)) { New-Item -Path $k -Force | Out-Null }
  Set-ItemProperty -Path $k -Name DisplayName -Value 'Zeki IDS'
  if ($env:ZIDS_ICON) { Set-ItemProperty -Path $k -Name IconUri -Value $env:ZIDS_ICON }
  [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($app).Show(
      [Windows.UI.Notifications.ToastNotification]::new($x))
} catch {
  $app = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe'
  [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($app).Show(
      [Windows.UI.Notifications.ToastNotification]::new($x))
}
"""
        try:
            from .icon import ensure_png
            icon = ensure_png()
            env = {**os.environ, "ZIDS_TITLE": title[:120], "ZIDS_MSG": message[:300],
                   "ZIDS_ICON": str(icon) if icon else "", "ZIDS_BRAND": "1" if self.win_brand else "0"}
            r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
                               env=env, capture_output=True, text=True, timeout=20,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return (r.returncode == 0), (r.stderr.strip()[:200] if r.returncode else "")
        except Exception as e:
            return False, str(e)

    def _ntfy(self, title: str, message: str) -> tuple[bool, str]:
        """ntfy telefon bildirimi — JSON ile gönderilir (Türkçe karakterler bozulmaz)."""
        try:
            body = json.dumps({"topic": self.ntfy_topic, "title": title[:120], "message": message[:1000],
                               "priority": 4, "tags": ["rotating_light", "shield"]}).encode()
            req = urllib.request.Request(self.ntfy_server + "/", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                return 200 <= r.status < 300, ""
        except Exception as e:
            return False, str(e)
