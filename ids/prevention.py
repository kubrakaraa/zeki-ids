"""Saldırı önleme modülü.

Tespit sonuçlarına göre:
  * her saldırı için bir UYARI üretir,
  * aynı kaynak IP'den kısa sürede çok sayıda yüksek olasılıklı saldırı
    gelirse IP'yi belirli bir süre ENGELLER,
  * engelli IP'lerden gelen trafiği "düşürüldü" olarak işaretler.

Varsayılan olarak güvenlik duvarı komutları yalnızca üretilir ve
veritabanına yazılır (dry-run). ``prevention.execute_firewall: true``
yapılırsa komut işletim sisteminde gerçekten çalıştırılır (yönetici /
root yetkisi gerekir).
"""
from __future__ import annotations

import ipaddress
import logging
import platform
import subprocess
from collections import defaultdict

from .db import Database

log = logging.getLogger(__name__)
RULE_PREFIX = "ZekiIDS_"


def firewall_commands(ip: str, block: bool = True) -> list[str]:
    """IP için işletim sistemine uygun güvenlik duvarı komutunu (argüman listesi) üretir."""
    ip = str(ipaddress.ip_address(ip))  # geçersiz IP'de ValueError — komut enjeksiyonunu önler
    if platform.system() == "Windows":
        if block:
            return ["netsh", "advfirewall", "firewall", "add", "rule", f"name={RULE_PREFIX}{ip}",
                    "dir=in", "action=block", f"remoteip={ip}"]
        return ["netsh", "advfirewall", "firewall", "delete", "rule", f"name={RULE_PREFIX}{ip}"]
    return ["iptables", "-I" if block else "-D", "INPUT", "-s", ip, "-j", "DROP"]


class PreventionEngine:
    def __init__(self, db: Database, cfg: dict, notifier=None):
        from .notify import Notifier
        self.db = db
        self.cfg = cfg
        self.notifier = notifier or Notifier({})
        self.hits: dict[str, int] = defaultdict(int)
        # Asla engellenmeyecek adresler (kendi bilgisayarın, ağ geçidi vb.)
        self.never_block: set[str] = set(cfg.get("never_block", []))

    # Ayarlar arayüzden değiştirilebildiği için her seferinde DB'den okunur
    def _setting(self, key):
        return self.db.get_setting(f"prevention.{key}", self.cfg.get(key))

    def handle(self, detection_id: int, row: dict) -> str:
        """Tek bir tespit için aksiyon belirler; aksiyon metnini döndürür."""
        ip = row.get("src_ip")
        if ip and self.db.is_blocked(ip):
            self.db.update_action(detection_id, "düşürüldü")
            return "düşürüldü"
        if not row.get("is_attack"):
            return "izin verildi"

        cat, sev, p = row.get("attack_cat"), row.get("severity"), row.get("probability", 0)
        if row.get("detail"):
            msg = f"{cat} — {row['detail']}"
        else:
            msg = f"{cat} saldırısı tespit edildi (olasılık %{p * 100:.1f})"
        if ip:
            msg += f" — kaynak {ip}"
        self.db.add_alert(detection_id, ip, sev, cat, msg)
        self.notifier.notify(sev, f"⚠️ Zeki IDS — {cat} ({sev})", msg, key=(ip, cat),
                             source=row.get("source"))
        action = "uyarı"

        if (ip and not row.get("no_block") and ip not in self.never_block
                and self._setting("auto_block") and p >= float(self._setting("block_threshold"))):
            self.hits[ip] += int(row.get("block_weight", 1))
            if self.hits[ip] >= int(self._setting("block_after_hits")):
                reason = (row["detail"] if row.get("block_weight", 1) > 1 and row.get("detail")
                          else f"{self.hits[ip]} yüksek riskli {cat} akışı")
                self.block(ip, reason=reason, hits=self.hits[ip], source=row.get("source"))
                self.hits[ip] = 0
                action = "engellendi"
        self.db.update_action(detection_id, action)
        return action

    def block(self, ip: str, reason: str, hits: int = 0, by: str = "sistem",
              minutes: int | None = None, source: str | None = None):
        minutes = int(minutes if minutes is not None else self._setting("block_minutes"))
        cmd = firewall_commands(ip, block=True)
        self._maybe_execute(cmd)
        self.db.block_ip(ip, reason, minutes, hits, " ".join(cmd), by)
        msg = f"{ip} adresi {minutes} dk engellendi: {reason}"
        self.db.add_alert(None, ip, "kritik", "Önleme", msg)
        self.notifier.notify("kritik", "🛡️ Zeki IDS — IP engellendi", msg, key=("block", ip), source=source)
        log.warning("IP engellendi: %s (%s)", ip, reason)

    def unblock(self, ip: str):
        self._maybe_execute(firewall_commands(ip, block=False))
        self.db.unblock_ip(ip)

    def expire(self):
        for ip in self.db.expire_blocks():
            self._maybe_execute(firewall_commands(ip, block=False))
            log.info("Engel süresi doldu: %s", ip)

    def _maybe_execute(self, cmd: list[str]):
        if not self.cfg.get("execute_firewall", False):
            log.info("[dry-run] %s", " ".join(cmd))
            return
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=10)
        except Exception as e:
            log.error("Güvenlik duvarı komutu başarısız: %s", e)
