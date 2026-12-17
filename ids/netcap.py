"""Gerçek Ağ Modu (Real Network Mode) — canlı paket yakalama ve hibrit tespit.

Akış:
    ağ kartı ──(scapy + Npcap)──► Packet ──┬─► RuleEngine  (imza/kural tabanlı)  ─┐
                                           └─► FlowTable ─► featurize ─┬─► BaselineModel (anomali)
                                                                                                   └─► Detector (UNSW modeli)
                                Nihai Karar Motoru (decision.py) ◄─────────────────┘
                                                │
                                   veritabanı + uyarı + önleme (IP engelleme)

Gereksinimler (Windows): Npcap (https://npcap.com) ve `pip install scapy`.
Scapy olmadan da modül içe aktarılabilir; yalnızca yakalama başlatılamaz.
"""
from __future__ import annotations

import ipaddress
import logging
import socket
import threading
import time
from collections import deque

import pandas as pd

from .anomaly import BaselineModel
from .config import resolve
from .db import Database
from .decision import FinalDecisionEngine
from .flows import ConnectionHistory, FlowTable, Packet, featurize
from .prevention import PreventionEngine
from .rules import RuleEngine, RuleHit, is_multicast_or_broadcast

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# scapy yardımcıları
# ---------------------------------------------------------------------------
def scapy_status() -> tuple[bool, str]:
    try:
        import scapy  # noqa: F401
    except ImportError:
        return False, "scapy kurulu değil. Terminalde: pip install scapy"
    try:
        import platform

        from scapy.all import conf
        if platform.system() == "Windows" and not conf.use_pcap:
            return False, ("Npcap bulunamadı. https://npcap.com adresinden kurun (kurulumda "
                           "'WinPcap API-compatible mode' seçili olsun), sonra uygulamayı yeniden başlatın.")
    except Exception as e:  # pragma: no cover - platforma bağlı
        return False, f"scapy başlatılamadı: {e}"
    return True, "hazır"


def list_interfaces() -> list[dict]:
    """Yakalama yapılabilecek ağ arayüzleri (ad, açıklama, IP)."""
    try:
        from scapy.all import conf
    except ImportError:
        return []
    try:   # Wi-Fi ağı değiştiyse (okul → hotspot) güncel IP'leri göster
        conf.ifaces.reload()
        conf.route.resync()
    except Exception:
        pass
    out = []
    default = getattr(conf.iface, "name", str(conf.iface))
    for i in conf.ifaces.values():
        ip = getattr(i, "ip", "") or ""
        out.append({"name": i.name, "description": getattr(i, "description", i.name) or i.name,
                    "ip": ip, "default": i.name == default})
    out.sort(key=lambda d: (not d["default"], not d["ip"], d["description"]))
    return out


def local_ips() -> set[str]:
    ips = {"127.0.0.1", "::1"}
    try:
        ips.update(socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError:
        pass
    try:
        from scapy.all import conf
        ips.update(i.ip for i in conf.ifaces.values() if getattr(i, "ip", None))
    except Exception:
        pass
    return ips


def from_scapy(pkt) -> Packet | None:
    """scapy paketini sade ``Packet`` nesnesine çevirir (yalnızca IP trafiği)."""
    from scapy.layers.inet import ICMP, IP, TCP, UDP
    try:
        from scapy.layers.inet6 import IPv6
    except ImportError:  # pragma: no cover
        IPv6 = None
    if IP in pkt:
        ip = pkt[IP]
        src, dst, ttl, length = ip.src, ip.dst, int(ip.ttl), int(ip.len or len(ip))
    elif IPv6 is not None and IPv6 in pkt:
        ip = pkt[IPv6]
        src, dst, ttl, length = ip.src, ip.dst, int(ip.hlim), int(ip.plen or 0) + 40
    else:
        return None
    p = Packet(ts=float(pkt.time), src=src, dst=dst, sport=0, dport=0, proto="other",
               length=length, ttl=ttl)
    if TCP in pkt:
        t = pkt[TCP]
        payload = bytes(t.payload)
        p.proto, p.sport, p.dport = "tcp", int(t.sport), int(t.dport)
        p.flags, p.window, p.seq = str(t.flags), int(t.window), int(t.seq)
        p.payload_len, p.payload_head = len(payload), payload[:8]
    elif UDP in pkt:
        u = pkt[UDP]
        p.proto, p.sport, p.dport = "udp", int(u.sport), int(u.dport)
        p.payload_len = max(int(u.len or 8) - 8, 0)
    elif ICMP in pkt:
        p.proto, p.icmp_type = "icmp", int(pkt[ICMP].type)
    return p


# ---------------------------------------------------------------------------
class LiveMonitor:
    """Canlı ağ izleme servisi (arka planda iş parçacığı olarak çalışır)."""

    def __init__(self, cfg: dict, db: Database, detector_getter, engine: PreventionEngine):
        self.cfg = cfg
        lc = cfg.get("live", {})
        self.lc = lc
        self.db = db
        self.get_detector = detector_getter
        self.engine = engine
        self.flows = FlowTable(float(lc.get("flow_idle_timeout", 10)),
                               float(lc.get("flow_active_timeout", 60)))
        self.history = ConnectionHistory(100)
        self.rules = RuleEngine(lc.get("rules", {}))
        self.baseline = BaselineModel(resolve(cfg["app"]["artifacts_dir"]) / "live" / "baseline.joblib",
                                      min_flows=int(lc.get("baseline_flows", 500)),
                                      contamination=float(lc.get("anomaly_contamination", 0.01)))
        dcfg = {**cfg.get("decision", {}),
                "anomaly_threshold": lc.get("anomaly_threshold", 0.5),
                "ai_threshold": lc.get("supervised_threshold", 0.5),
                "require_ml_agreement": lc.get("require_ml_agreement", True)}
        self.decision = FinalDecisionEngine(dcfg, mode="live")
        self.trusted_ports = set(int(x) for x in lc.get("trusted_service_ports",
                                                         [80, 443, 853, 993, 995, 5223, 5228]))
        self.proc_ms: deque = deque(maxlen=200)
        self._lock = threading.Lock()
        self._pending_hits: list[RuleHit] = []
        # (kaynak, hedef) → (zaman, RuleHit): kural olayına karışan akışları işaretlemek için
        self._hit_pairs: dict[tuple[str, str], tuple[float, RuleHit]] = {}
        self.hit_link_seconds = float(lc.get("hit_link_seconds", 60))
        self._thread: threading.Thread | None = None
        self._sniffer = None
        self._stop = threading.Event()
        self.iface: str | None = None
        self.error: str | None = None
        self.started_at: float | None = None
        self.packets = 0
        self.flows_done = 0
        self.ai_alerts = 0
        self._pps = deque(maxlen=10)
        self.recent_hits: deque = deque(maxlen=50)

    # ------------------------------------------------------------------ durum
    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def status(self) -> dict:
        return {
            "running": self.running, "iface": self.iface, "error": self.error,
            "uptime": int(time.time() - self.started_at) if self.started_at and self.running else 0,
            "packets": self.packets, "pps": round(sum(self._pps) / max(len(self._pps), 1), 1),
            "active_flows": len(self.flows), "flows_done": self.flows_done,
            "rule_hits": dict(self.rules.hit_counts), "ai_alerts": self.ai_alerts,
            "baseline_ready": self.baseline.ready, "baseline_progress": round(self.baseline.progress, 3),
            "baseline_flows": self.baseline.n_trained or len(self.baseline.buffer),
            "baseline_target": self.baseline.min_flows,
            "avg_proc_ms": round(sum(self.proc_ms) / len(self.proc_ms), 3) if self.proc_ms else None,
            "recent_hits": [{"ts": time.strftime("%H:%M:%S", time.localtime(h.ts)), "rule": h.rule,
                             "src": h.src, "dst": h.dst, "detail": h.detail, "severity": h.severity}
                            for h in list(self.recent_hits)[::-1][:15]],
        }

    # ------------------------------------------------------------- başlat/durdur
    def start(self, iface: str | None = None) -> bool:
        if self.running:
            return True
        ok, msg = scapy_status()
        if not ok:
            self.error = msg
            return False
        from scapy.all import AsyncSniffer, conf
        self.error = None
        never = set(self.lc.get("never_block", [])) | local_ips()
        self.engine.never_block = never
        iface_obj = None
        if iface:
            iface_obj = next((i for i in conf.ifaces.values() if i.name == iface), None)
        self.iface = getattr(iface_obj or conf.iface, "description", None) or str(iface_obj or conf.iface)
        try:
            self._sniffer = AsyncSniffer(iface=iface_obj or conf.iface,
                                         filter=self.lc.get("bpf_filter", "ip or ip6"),
                                         prn=self._on_scapy_packet, store=False)
            self._sniffer.start()
        except Exception as e:
            self.error = (f"Yakalama başlatılamadı: {e}. Npcap kurulu mu? Gerekirse VS Code'u "
                          "'Yönetici olarak çalıştır' ile açın.")
            log.error(self.error)
            return False
        self._stop.clear()
        self.reset_counters()
        self.started_at = time.time()
        self._thread = threading.Thread(target=self._loop, name="live", daemon=True)
        self._thread.start()
        log.info("Gerçek ağ izleme başladı: %s", self.iface)
        return True

    def stop(self):
        self._stop.set()
        if self._sniffer is not None:
            try:
                self._sniffer.stop()
            except Exception:
                pass
            self._sniffer = None

    def reset_counters(self):
        """Her 'İzlemeyi başlat'ta sayaçlar sıfırdan başlar (önceki oturumun sayıları kalmaz)."""
        self.packets = self.flows_done = self.ai_alerts = 0
        self._pps.clear()
        self.recent_hits.clear()
        self.proc_ms.clear()
        self.rules.hit_counts.clear()

    def reset_baseline(self):
        with self._lock:
            self.baseline.reset()

    # ------------------------------------------------------------------ paket
    def _on_scapy_packet(self, pkt):
        try:
            p = from_scapy(pkt)
        except Exception:
            return
        if p is not None:
            self.feed_packet(p)

    def feed_packet(self, p: Packet):
        """Tek paket işle (scapy'den veya testlerden)."""
        with self._lock:
            self.packets += 1
            self.flows.add(p)
            hits = self.rules.observe_packet(p)
            if hits:
                self._pending_hits.extend(hits)

    def _loop(self):
        last_packets = 0
        last_expire = time.time()
        while not self._stop.wait(1.0):
            sn = self._sniffer
            if sn is not None and not getattr(sn, "running", True):
                exc = getattr(sn, "exception", None)
                self.error = (f"Paket yakalama durdu: {exc or 'bilinmeyen hata'}. Npcap kurulu mu? "
                              "Gerekirse VS Code'u 'Yönetici olarak çalıştır' ile açın.")
                log.error(self.error)
                break
            self._pps.append(self.packets - last_packets)
            last_packets = self.packets
            try:
                self.tick(time.time())
                if time.time() - last_expire >= 30:   # 30 sn'de bir süresi dolan engelleri kaldır
                    self.engine.expire()
                    last_expire = time.time()
            except Exception as e:  # izleme döngüsü hata yüzünden durmasın
                log.exception("Canlı izleme hatası: %s", e)
        self.tick(time.time(), force=True)
        log.info("Gerçek ağ izleme durdu")

    def tick(self, now: float, force: bool = False):
        """Süresi dolan akışları ve kural tetiklemelerini işler."""
        with self._lock:
            expired = self.flows.expire(now, force=force)
            hits, self._pending_hits = self._pending_hits, []
            if int(now) % 30 == 0:
                self.rules.cleanup(now)
        if hits:
            self._process_hits(hits)
        if expired:
            rows = [featurize(f, self.history) for f in expired]
            self.flows_done += len(rows)
            self._process_flows(rows)

    # ------------------------------------------------------------------ karar
    def _process_hits(self, hits: list[RuleHit]):
        """Paket düzeyindeki kural olaylarını Nihai Karar Motoru'ndan geçirir."""
        for h in hits:
            self.recent_hits.append(h)
            self._hit_pairs[(h.src, h.dst)] = (time.time(), h)
            d = self.decision.decide_rule_event(h)
            row = {"source": "live", "src_ip": h.src, "dst_ip": h.dst, "proto": None,
                   "service": None, "model": d.label(), "probability": d.risk,
                   "is_attack": 1, "attack_cat": d.attack_cat, "severity": d.severity,
                   "detail": d.detail, "block_weight": d.block_weight, "no_block": d.no_block}
            det_id = self.db.add_detections([row])[0]
            self.engine.handle(det_id, row)

    def _linked_hit(self, r: dict) -> RuleHit | None:
        """Bu akış yakın zamanda tetiklenen bir kural olayının parçası mı? (ör. tarama paketleri)"""
        now = time.time()
        try:   # aynı cihazlar arasındaki DNS/NTP/DHCP altyapı trafiği saldırının parçası sayılmaz
            if {int(r.get("sport") or 0), int(r.get("dsport") or 0)} & {53, 67, 68, 123}:
                return None
        except (TypeError, ValueError):
            pass
        for key in ((r.get("srcip"), r.get("dstip")), (r.get("dstip"), r.get("srcip"))):
            v = self._hit_pairs.get(key)
            if v and now - v[0] <= self.hit_link_seconds:
                return v[1]
        if len(self._hit_pairs) > 1000:   # eski kayıtları temizle
            self._hit_pairs = {k: v for k, v in self._hit_pairs.items()
                               if now - v[0] <= self.hit_link_seconds}
        return None

    def _trusted(self, r: dict) -> bool:
        """İstemci (geçici port ≥ 1024) ↔ bilinen şifreli web/uygulama servisi oturumu mu?"""
        # Yerel keşif protokolleri (mDNS, SSDP, LLMNR, NetBIOS yayınları) — çok noktaya/yayına
        # giden akışlar saldırı hedefi değildir; bunlar için yalnızca kurallar çalışır.
        if is_multicast_or_broadcast(str(r.get("dstip", ""))):
            return True
        try:
            sp, dp = int(r.get("sport") or 0), int(r.get("dsport") or 0)
        except (TypeError, ValueError):
            return False
        return (dp in self.trusted_ports and sp >= 1024) or (sp in self.trusted_ports and dp >= 1024)

    def _process_flows(self, rows: list[dict]):
        t0 = time.perf_counter()
        df = pd.DataFrame(rows)
        if not self.baseline.ready:
            self.baseline.learn(df)
        anom = self.baseline.score(df)          # None → temel çizgi henüz öğreniliyor
        sup, det = None, self.get_detector()
        if det is not None:
            try:
                sup = det.analyze(df)
            except Exception as e:
                log.warning("Denetimli model canlı akışta çalışmadı: %s", e)

        out, linked = [], []
        for i, r in enumerate(rows):
            hit = self._linked_hit(r)
            d = self.decision.decide(
                ai_prob=float(sup.probability.iloc[i]) if sup is not None else None,
                ai_cat=sup.attack_cat.iloc[i] if sup is not None else None,
                anomaly=float(anom[i]) if anom is not None else None,
                rule_hit=hit, trusted_session=self._trusted(r))
            linked.append(hit is not None)
            label = d.label(det.model_name if det else None)
            if hit is not None:
                label += f" (kural olayına bağlı: {hit.rule})"
            if anom is None:
                label += " (temel çizgi öğreniliyor)"
            src_ip, dst_ip = r["srcip"], r["dstip"]
            if hit is not None and src_ip == hit.dst and dst_ip == hit.src:
                # Hedefin saldırgana verdiği yanıt (ör. kapalı porttan dönen RST) — akış saldırgan
                # yönünde kaydedilir; aksi halde hedef cihaz "saldırı kaynağı" listesinde görünürdü.
                src_ip, dst_ip = hit.src, hit.dst
                label += " · hedefin yanıtı"
            out.append({"source": "live", "src_ip": src_ip, "dst_ip": dst_ip,
                        "proto": r["proto"], "service": r["service"], "model": label,
                        "probability": d.risk, "is_attack": int(d.is_attack),
                        "attack_cat": d.attack_cat, "severity": d.severity,
                        "no_block": d.no_block, "block_weight": d.block_weight,
                        "detail": f"{r['proto']} {r['srcip']}:{r['sport']} → {r['dstip']}:{r['dsport']}"})
        ids = self.db.add_detections(out)
        for det_id, row, is_linked in zip(ids, out, linked):
            if is_linked:
                # Uyarı ve engelleme kararı kural olayında zaten verildi; akış yalnızca
                # saldırının parçası olarak işaretlenir (her paket için ayrı uyarı üretilmez).
                self.db.update_action(det_id, "kural olayına bağlı")
                continue
            if row["is_attack"]:
                self.ai_alerts += 1
            self.engine.handle(det_id, row)
        if rows:
            self.proc_ms.append((time.perf_counter() - t0) * 1000 / len(rows))


def is_private(ip: str) -> bool:
    try:
        return ipaddress.ip_address(ip).is_private
    except ValueError:
        return False
