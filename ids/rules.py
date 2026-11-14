"""Kural (imza) tabanlı saldırı tespiti — hibrit yapının birinci katmanı.

Paket düzeyinde, kayan zaman pencereleriyle çalışır. Her kural belirli bir
kaynak IP için eşik aşıldığında bir ``RuleHit`` üretir; aynı kural aynı kaynak
için ``cooldown`` saniye boyunca tekrar uyarı üretmez (uyarı yağmurunu önler).

Kurallar (eşikler config.yaml → live.rules altında). Eşik kaynakları:
  PortScan / HostSweep : Zeek IDS scan.zeek varsayılanları (15 port / 25 makine, 5 dakika)
  BruteForce           : Emerging Threats "ET SCAN Potential SSH Scan" kuralı (5 bağlantı / 120 sn)
  SynFlood / IcmpFlood / RstSpike : normal trafiğin çok üzerinde seçilmiş, ayarlanabilir değerler

  PortScan       : bir kaynak tek hedefte kısa sürede çok sayıda farklı porta bağlanmayı dener
  HostSweep      : bir kaynak çok sayıda farklı makineye ping/SYN atar (ağ keşfi)
  SynFlood       : tamamlanmayan çok sayıda SYN (DoS)
  IcmpFlood      : çok sayıda ICMP echo (ping flood)
  RstSpike       : bir makineye kısa sürede çok sayıda TCP RST dönmesi (kapalı portları tarıyor)
  BruteForce     : SSH/RDP/FTP/Telnet/DB portlarına kısa sürede çok sayıda yeni bağlantı
  SuspiciousPort : bilinen arka kapı / zararlı yazılım portlarına bağlantı
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

import math

from .flows import Packet

DEFAULTS = {
    # Zeek scan.zeek varsayılanları: port taraması 5 dk'da 15 port, ağ taraması 5 dk'da 25 makine
    "portscan_ports": 15, "portscan_window": 300,
    "hostsweep_hosts": 25, "hostsweep_window": 300,
    "synflood_count": 200, "synflood_window": 5,
    "icmpflood_count": 100, "icmpflood_window": 5,
    "rstspike_count": 50, "rstspike_window": 5,
    # Emerging Threats "ET SCAN Potential SSH Scan" kuralı: aynı kaynaktan 120 sn'de 5 bağlantı
    "bruteforce_attempts": 5, "bruteforce_window": 120,
    "auth_ports": [21, 22, 23, 110, 143, 1433, 3306, 3389, 5900],
    "suspicious_ports": [1337, 4444, 5554, 6666, 6667, 9996, 12345, 27374, 31337],
    "cooldown": 60,
}
# Kural → (UNSW-NB15 uyumlu saldırı kategorisi, önem derecesi)
RULE_INFO = {
    "PortScan": ("Reconnaissance", "orta"),
    "HostSweep": ("Reconnaissance", "orta"),
    "SynFlood": ("DoS", "kritik"),
    "IcmpFlood": ("DoS", "yüksek"),
    "RstSpike": ("Reconnaissance", "orta"),
    "BruteForce": ("BruteForce", "yüksek"),
    "SuspiciousPort": ("Backdoor", "orta"),   # IRC vb. meşru kullanım olabilir → tek başına engellemez
}
COMMON_WEB_PORTS = {53, 80, 443}
# Bu kaynak portlardan gelen UDP paketleri bir servisin YANITIDIR (DNS, DHCP, NTP, QUIC,
# SSDP, mDNS, STUN/WebRTC...). Yanıtlar istemcinin rastgele portlarına gittiği için
# "çok sayıda farklı port" gibi görünür; port taraması sayılmamalıdır.
UDP_SERVICE_PORTS = {53, 67, 68, 123, 137, 138, 443, 500, 1900, 3478, 3479, 4500, 5353, 5355,
                     19302, 19305}
EPHEMERAL_PORT_MIN = 49152   # Windows / IANA geçici (istemci) port aralığı başlangıcı


def udp_is_probe(sport: int, dport: int) -> bool:
    """UDP paketi yeni bir bağlantı/yoklama girişimi mi, yoksa bir yanıt mı?"""
    if dport in COMMON_WEB_PORTS or sport in UDP_SERVICE_PORTS:
        return False
    return dport < EPHEMERAL_PORT_MIN


def is_multicast_or_broadcast(ip: str) -> bool:
    """Çoklu yayın/yayın adresleri (mDNS, SSDP, NetBIOS vb.) kurallarda yok sayılır."""
    if ip.startswith("ff") or ip.endswith(".255") or ip == "255.255.255.255":
        return True
    try:
        return 224 <= int(ip.split(".")[0]) <= 239
    except ValueError:
        return False


@dataclass
class RuleHit:
    ts: float
    rule: str
    category: str
    severity: str
    src: str
    dst: str | None
    detail: str
    count: int


class RuleEngine:
    def __init__(self, cfg: dict | None = None):
        c = {**DEFAULTS, **(cfg or {})}
        self.c = c
        self.auth = set(c["auth_ports"])
        self.bad = set(c["suspicious_ports"])
        self.scan = defaultdict(deque)    # (src, dst) -> [(ts, dport)]
        self.sweep = defaultdict(deque)   # src -> [(ts, dst, dport)]
        self.syn = defaultdict(deque)     # (src, dst) -> [ts]
        self.icmp = defaultdict(deque)    # src -> [ts]
        self.rst = defaultdict(deque)     # RST alan makine -> [ts]
        self.brute = defaultdict(deque)   # (src, dst, dport) -> [ts]
        self.last_hit: dict[tuple, float] = {}
        self.hit_counts: dict[str, int] = defaultdict(int)

    # ------------------------------------------------------------------
    @staticmethod
    def _prune(q: deque, now: float, window: float, key=lambda x: x):
        while q and now - key(q[0]) > window:
            q.popleft()

    def _hit(self, now, rule, src, dst, detail, count) -> RuleHit | None:
        k = (rule, src)
        if now - self.last_hit.get(k, -1e9) < self.c["cooldown"]:
            return None
        self.last_hit[k] = now
        self.hit_counts[rule] += 1
        cat, sev = RULE_INFO[rule]
        return RuleHit(now, rule, cat, sev, src, dst, detail, count)

    # ------------------------------------------------------------------
    def observe_packet(self, p: Packet) -> list[RuleHit]:
        if is_multicast_or_broadcast(p.dst):
            return []
        hits: list[RuleHit | None] = []
        now = p.ts
        syn = p.proto == "tcp" and "S" in p.flags and "A" not in p.flags
        if syn or (p.proto == "udp" and udp_is_probe(p.sport, p.dport)):
            hits += self.observe_connection(now, p.src, p.dst, p.dport, p.proto, syn=syn)
        if p.proto == "tcp" and "R" in p.flags:
            # RST'yi ALAN makine (p.dst) çok sayıda kapalı porta bağlanmaya çalışıyor demektir
            q = self.rst[p.dst]
            q.append(now)
            self._prune(q, now, self.c["rstspike_window"])
            if len(q) >= self.c["rstspike_count"]:
                hits.append(self._hit(now, "RstSpike", p.dst, p.src,
                                      f"{len(q)} TCP RST yanıtı / {self.c['rstspike_window']} sn", len(q)))
        if p.proto == "icmp" and p.icmp_type == 8:   # echo request
            q = self.icmp[p.src]
            q.append(now)
            self._prune(q, now, self.c["icmpflood_window"])
            if len(q) >= self.c["icmpflood_count"]:
                hits.append(self._hit(now, "IcmpFlood", p.src, p.dst,
                                      f"{len(q)} ping / {self.c['icmpflood_window']} sn", len(q)))
            hits += self._sweep(now, p.src, p.dst, -1)
        return [h for h in hits if h]

    def observe_connection(self, now, src, dst, dport, proto, syn=True) -> list[RuleHit]:
        """Yeni bağlantı denemesi (paketten veya akış kaydından)."""
        hits: list[RuleHit | None] = []
        # PortScan: aynı hedefte farklı portlar
        q = self.scan[(src, dst)]
        q.append((now, dport))
        self._prune(q, now, self.c["portscan_window"], key=lambda x: x[0])
        ports = {d for _, d in q}
        if len(ports) >= self.c["portscan_ports"]:
            hits.append(self._hit(now, "PortScan", src, dst,
                                  f"{dst} üzerinde {len(ports)} farklı port / "
                                  f"{self.c['portscan_window']} sn", len(ports)))
        # HostSweep: web dışı portlarda çok sayıda farklı makine
        if dport not in COMMON_WEB_PORTS:
            hits += self._sweep(now, src, dst, dport)
        if proto == "tcp" and syn:
            # SynFlood
            s = self.syn[(src, dst)]
            s.append(now)
            self._prune(s, now, self.c["synflood_window"])
            if len(s) >= self.c["synflood_count"]:
                hits.append(self._hit(now, "SynFlood", src, dst,
                                      f"{dst} hedefine {len(s)} SYN / {self.c['synflood_window']} sn",
                                      len(s)))
            # BruteForce
            if dport in self.auth:
                b = self.brute[(src, dst, dport)]
                b.append(now)
                self._prune(b, now, self.c["bruteforce_window"])
                if len(b) >= self.c["bruteforce_attempts"]:
                    hits.append(self._hit(now, "BruteForce", src, dst,
                                          f"{dst}:{dport} portuna {len(b)} bağlantı / "
                                          f"{self.c['bruteforce_window']} sn", len(b)))
        # SuspiciousPort
        if dport in self.bad:
            hits.append(self._hit(now, "SuspiciousPort", src, dst,
                                  f"şüpheli port {dport} ({dst})", 1))
        return [h for h in hits if h]

    def _sweep(self, now, src, dst, dport) -> list:
        q = self.sweep[src]
        q.append((now, dst, dport))
        self._prune(q, now, self.c["hostsweep_window"], key=lambda x: x[0])
        hosts = {d for _, d, _ in q}
        if len(hosts) >= self.c["hostsweep_hosts"]:
            return [self._hit(now, "HostSweep", src, None,
                              f"{len(hosts)} farklı makine / {self.c['hostsweep_window']} sn",
                              len(hosts))]
        return []

    def cleanup(self, now: float):
        """Uzun süre kullanılmayan sayaçları siler (bellek)."""
        for d, w in [(self.scan, self.c["portscan_window"]), (self.syn, self.c["synflood_window"]),
                     (self.brute, self.c["bruteforce_window"]), (self.icmp, self.c["icmpflood_window"]),
                     (self.sweep, self.c["hostsweep_window"]), (self.rst, self.c["rstspike_window"])]:
            for k in [k for k, q in d.items() if not q or now - (q[-1][0] if isinstance(q[-1], tuple)
                                                                   else q[-1]) > w]:
                del d[k]


def parse_port(v) -> int | None:
    """UNSW ham dosyalarında port bazen onaltılık ('0x000b') veya boş olabilir."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    try:
        return int(str(v).strip(), 0)
    except ValueError:
        return None
