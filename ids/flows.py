"""Paketlerden ağ akışı (flow) çıkarma — Gerçek Ağ Modu.

Yakalanan her paket (src, dst, sport, dport, protokol) anahtarına göre çift
yönlü bir akışa eklenir. Akış kapanınca (FIN/RST, boşta kalma süresi veya
maksimum süre dolunca) UNSW-NB15 ile AYNI ADLI özellikler hesaplanır; böylece
eğitilmiş modeller canlı trafiğe doğrudan uygulanabilir.

Not: UNSW-NB15 özellikleri Argus/Bro araçlarıyla üretilmiştir. Burada aynı
tanımlar Python ile yeniden hesaplanır; bazı özellikler (ör. ct_state_ttl,
response_body_len) birebir aynı değildir ve yaklaşık değer/0 alır.
"""
from __future__ import annotations

import statistics
from collections import deque
from dataclasses import dataclass

HTTP_METHODS = (b"GET ", b"POST ", b"PUT ", b"HEAD ", b"DELETE ", b"OPTIONS ", b"PATCH ")

# UNSW-NB15'teki servis adları (yoksa "-")
PORT_SERVICE = {
    80: "http", 8080: "http", 21: "ftp", 20: "ftp-data", 25: "smtp", 587: "smtp",
    22: "ssh", 53: "dns", 194: "irc", 6667: "irc", 110: "pop3", 161: "snmp",
    162: "snmp", 443: "ssl", 1812: "radius", 67: "dhcp", 68: "dhcp",
}


@dataclass(slots=True)
class Packet:
    ts: float
    src: str
    dst: str
    sport: int
    dport: int
    proto: str            # tcp | udp | icmp | diğer
    length: int           # IP paket uzunluğu (bayt)
    ttl: int = 0
    flags: str = ""       # TCP bayrakları: "S", "SA", "A", "PA", "FA", "R" ...
    window: int = 0
    seq: int = 0
    payload_len: int = 0
    payload_head: bytes = b""
    icmp_type: int = -1


class _Dir:
    """Akışın tek bir yönü (kaynak→hedef veya hedef→kaynak) için sayaçlar."""
    __slots__ = ("pkts", "bytes", "ttl", "win", "seq0", "times", "seqs", "loss", "http")

    def __init__(self):
        self.pkts = 0
        self.bytes = 0
        self.ttl = 0
        self.win = 0
        self.seq0 = 0
        self.times: list[float] = []
        self.seqs: set[int] = set()
        self.loss = 0
        self.http = 0

    def add(self, p: Packet):
        if self.pkts == 0:
            self.ttl, self.win, self.seq0 = p.ttl, p.window, p.seq
        self.pkts += 1
        self.bytes += p.length
        if len(self.times) < 2000:
            self.times.append(p.ts)
        if p.proto == "tcp" and p.payload_len > 0:
            if p.seq in self.seqs:       # aynı sıra numarası tekrar → yeniden iletim
                self.loss += 1
            elif len(self.seqs) < 5000:
                self.seqs.add(p.seq)
            if p.payload_head.startswith(HTTP_METHODS):
                self.http += 1

    def inter_arrival_ms(self) -> tuple[float, float]:
        if len(self.times) < 2:
            return 0.0, 0.0
        gaps = [(b - a) * 1000 for a, b in zip(self.times, self.times[1:])]
        return statistics.fmean(gaps), (statistics.pstdev(gaps) if len(gaps) > 1 else 0.0)


class Flow:
    __slots__ = ("src", "dst", "sport", "dport", "proto", "first", "last", "fwd", "bwd",
                 "t_syn", "t_synack", "t_ack", "fin", "rst", "icmp_type")

    def __init__(self, p: Packet):
        self.src, self.dst, self.sport, self.dport, self.proto = p.src, p.dst, p.sport, p.dport, p.proto
        self.first = self.last = p.ts
        self.fwd, self.bwd = _Dir(), _Dir()
        self.t_syn = self.t_synack = self.t_ack = None
        self.fin = self.rst = False
        self.icmp_type = p.icmp_type

    def add(self, p: Packet, forward: bool):
        self.last = max(self.last, p.ts)
        (self.fwd if forward else self.bwd).add(p)
        if p.proto == "tcp":
            f = p.flags
            if "S" in f and "A" not in f and forward and self.t_syn is None:
                self.t_syn = p.ts
            elif "S" in f and "A" in f and not forward and self.t_synack is None:
                self.t_synack = p.ts
            elif "A" in f and forward and self.t_synack is not None and self.t_ack is None:
                self.t_ack = p.ts
            if "F" in f:
                self.fin = True
            if "R" in f:
                self.rst = True

    @property
    def state(self) -> str:
        if self.proto == "tcp":
            if self.rst:
                return "RST"
            if self.fin:
                return "FIN"
            if self.t_ack is not None or (self.fwd.pkts and self.bwd.pkts):
                return "CON"
            if self.t_syn is not None and not self.bwd.pkts:
                return "INT"
            return "REQ"
        if self.proto == "icmp":
            return "ECO" if self.icmp_type == 8 else "ECR"
        return "CON" if self.bwd.pkts else "INT"

    @property
    def service(self) -> str:
        return PORT_SERVICE.get(self.dport, PORT_SERVICE.get(self.sport, "-"))


class FlowTable:
    """Açık akışları tutar; süresi dolanları dışarı verir."""

    def __init__(self, idle_timeout: float = 10.0, active_timeout: float = 60.0,
                 max_flows: int = 50_000):
        self.idle, self.active, self.max_flows = idle_timeout, active_timeout, max_flows
        self.flows: dict[tuple, Flow] = {}

    def add(self, p: Packet):
        key = (p.src, p.dst, p.sport, p.dport, p.proto)
        rkey = (p.dst, p.src, p.dport, p.sport, p.proto)
        if key in self.flows:
            self.flows[key].add(p, True)
        elif rkey in self.flows:
            self.flows[rkey].add(p, False)
        else:
            if len(self.flows) >= self.max_flows:  # bellek koruması: en eskiyi at
                self.flows.pop(next(iter(self.flows)))
            fl = Flow(p)
            fl.add(p, True)
            self.flows[key] = fl

    def expire(self, now: float, force: bool = False) -> list[Flow]:
        done = []
        for k, f in list(self.flows.items()):
            closed = (f.fin or f.rst) and now - f.last > 1.0
            if force or closed or now - f.last > self.idle or now - f.first > self.active:
                done.append(self.flows.pop(k))
        return done

    def __len__(self):
        return len(self.flows)


class ConnectionHistory:
    """UNSW-NB15'teki ct_* özellikleri: son 100 bağlantıya göre sayımlar."""

    def __init__(self, size: int = 100):
        self.q: deque = deque(maxlen=size)

    def add_and_count(self, src, dst, sport, dport, service) -> dict:
        self.q.append((src, dst, sport, dport, service))
        c = dict.fromkeys(["ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm",
                           "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm"], 0)
        for s, d, sp, dp, sv in self.q:
            c["ct_srv_src"] += s == src and sv == service
            c["ct_srv_dst"] += d == dst and sv == service
            c["ct_dst_ltm"] += d == dst
            c["ct_src_ltm"] += s == src
            c["ct_src_dport_ltm"] += s == src and dp == dport
            c["ct_dst_sport_ltm"] += d == dst and sp == sport
            c["ct_dst_src_ltm"] += s == src and d == dst
        return c


def featurize(f: Flow, history: ConnectionHistory) -> dict:
    """Bir akış için UNSW-NB15 sütun adlarıyla özellik sözlüğü üretir."""
    dur = max(f.last - f.first, 0.0)
    sp, dp = f.fwd.pkts, f.bwd.pkts
    sb, db = f.fwd.bytes, f.bwd.bytes
    sinpkt, sjit = f.fwd.inter_arrival_ms()
    dinpkt, djit = f.bwd.inter_arrival_ms()
    synack = (f.t_synack - f.t_syn) if (f.t_syn and f.t_synack) else 0.0
    ackdat = (f.t_ack - f.t_synack) if (f.t_synack and f.t_ack) else 0.0
    service = f.service
    row = {
        "srcip": f.src, "dstip": f.dst, "sport": f.sport, "dsport": f.dport,
        "dur": dur, "proto": f.proto, "service": service, "state": f.state,
        "spkts": sp, "dpkts": dp, "sbytes": sb, "dbytes": db,
        "rate": (sp + dp - 1) / dur if dur > 0 else 0.0,
        "sttl": f.fwd.ttl, "dttl": f.bwd.ttl,
        "sload": sb * 8 / dur if dur > 0 else 0.0, "dload": db * 8 / dur if dur > 0 else 0.0,
        "sloss": f.fwd.loss, "dloss": f.bwd.loss,
        "sinpkt": sinpkt, "dinpkt": dinpkt, "sjit": sjit, "djit": djit,
        "swin": f.fwd.win, "dwin": f.bwd.win, "stcpb": f.fwd.seq0, "dtcpb": f.bwd.seq0,
        "tcprtt": synack + ackdat, "synack": synack, "ackdat": ackdat,
        "smean": int(sb / sp) if sp else 0, "dmean": int(db / dp) if dp else 0,
        "trans_depth": f.fwd.http, "response_body_len": 0,
        "ct_state_ttl": 0, "is_ftp_login": 0, "ct_ftp_cmd": 0,
        "ct_flw_http_mthd": f.fwd.http,
        "is_sm_ips_ports": int(f.src == f.dst and f.sport == f.dport),
    }
    row.update(history.add_and_count(f.src, f.dst, f.sport, f.dport, service))
    return row
