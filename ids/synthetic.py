"""UNSW-NB15 şemasında SENTETİK veri üretici.

UYARI: Bu veri yalnızca kurulumu doğrulamak, arayüzü denemek ve kodun
uçtan uca çalıştığını görmek içindir. Rapor/tez sonuçları için mutlaka
gerçek UNSW-NB15 kullanılmalıdır.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import UNSW_COLUMNS

CATEGORIES = {
    # kategori: (oran, sbytes ölçeği, rate ölçeği, sttl, servis olasılıkları)
    "Normal":         (0.50, 1.0, 1.0, 31,  {"http": .3, "dns": .2, "none": .3, "ftp": .1, "smtp": .1}),
    "Generic":        (0.14, 0.2, 8.0, 254, {"dns": .8, "none": .2}),
    "Exploits":       (0.11, 3.0, 2.0, 254, {"http": .5, "none": .3, "ftp": .2}),
    "Fuzzers":        (0.07, 0.5, 4.0, 254, {"none": .7, "http": .3}),
    "DoS":            (0.05, 0.3, 15., 254, {"http": .4, "none": .6}),
    "Reconnaissance": (0.05, 0.1, 6.0, 254, {"none": .8, "dns": .2}),
    "Analysis":       (0.02, 0.4, 3.0, 254, {"none": .9, "http": .1}),
    "Backdoor":       (0.02, 2.0, 1.5, 254, {"none": .9, "ftp": .1}),
    "Shellcode":      (0.02, 1.5, 1.0, 254, {"none": 1.0}),
    "Worms":          (0.02, 4.0, 2.0, 254, {"http": .6, "none": .4}),
}
PROTOS = ["tcp", "udp", "arp", "ospf", "icmp", "sctp", "unas"]
STATES = ["FIN", "INT", "CON", "REQ", "RST", "ACC"]


def make_synthetic_unsw(n: int = 20000, seed: int = 42, label_noise: float = 0.03) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = list(CATEGORIES)
    probs = np.array([CATEGORIES[c][0] for c in names])
    cats = rng.choice(names, size=n, p=probs / probs.sum())

    rows = {c: np.zeros(n) for c in UNSW_COLUMNS if c not in ("proto", "service", "state", "attack_cat")}
    proto = np.empty(n, dtype=object)
    service = np.empty(n, dtype=object)
    state = np.empty(n, dtype=object)

    for c in names:
        m = cats == c
        k = int(m.sum())
        if k == 0:
            continue
        _, sb, rt, ttl, svc = CATEGORIES[c]
        normal = c == "Normal"
        rows["dur"][m] = rng.exponential(1.2 if normal else 0.4, k)
        rows["spkts"][m] = rng.poisson(20 if normal else 8, k) + 1
        rows["dpkts"][m] = rng.poisson(18 if normal else 4, k)
        rows["sbytes"][m] = rng.lognormal(7, 1.2, k) * sb
        rows["dbytes"][m] = rng.lognormal(7.5 if normal else 5, 1.4, k)
        rows["rate"][m] = rng.lognormal(3, 1.0, k) * rt
        # TTL değerlerine örtüşme eklenir: bazı saldırılar normal TTL ile gelir
        ttl_noise = rng.random(k) < (0.05 if normal else 0.15)
        rows["sttl"][m] = np.where(ttl_noise, rng.choice([31, 62, 254], k), ttl)
        rows["dttl"][m] = np.where(normal, 29, rng.choice([0, 29, 252], k))
        rows["sload"][m] = rows["sbytes"][m] * 8 / (rows["dur"][m] + 1e-3)
        rows["dload"][m] = rows["dbytes"][m] * 8 / (rows["dur"][m] + 1e-3)
        rows["sloss"][m] = rng.poisson(2 if normal else 0.5, k)
        rows["dloss"][m] = rng.poisson(2 if normal else 0.3, k)
        rows["sinpkt"][m] = rng.exponential(60 if normal else 10, k)
        rows["dinpkt"][m] = rng.exponential(50 if normal else 15, k)
        rows["sjit"][m] = rng.exponential(1500 if normal else 200, k)
        rows["djit"][m] = rng.exponential(500 if normal else 100, k)
        rows["swin"][m] = np.where(rng.random(k) < 0.7, 255, 0)
        rows["dwin"][m] = rows["swin"][m]
        rows["stcpb"][m] = rng.integers(0, 2**32 - 1, k)
        rows["dtcpb"][m] = rng.integers(0, 2**32 - 1, k)
        rows["tcprtt"][m] = rng.exponential(0.05 if normal else 0.02, k)
        rows["synack"][m] = rows["tcprtt"][m] * 0.55
        rows["ackdat"][m] = rows["tcprtt"][m] * 0.45
        rows["smean"][m] = rows["sbytes"][m] / rows["spkts"][m]
        rows["dmean"][m] = rows["dbytes"][m] / np.maximum(rows["dpkts"][m], 1)
        rows["trans_depth"][m] = rng.integers(0, 3, k)
        rows["response_body_len"][m] = rng.lognormal(5, 2, k) * (rng.random(k) < 0.3)
        rows["ct_srv_src"][m] = rng.poisson(5 if normal else 18, k) + 1
        rows["ct_state_ttl"][m] = rng.integers(0, 2, k) if normal else rng.integers(1, 4, k)
        rows["ct_dst_ltm"][m] = rng.poisson(3 if normal else 12, k) + 1
        rows["ct_src_dport_ltm"][m] = rng.poisson(2 if normal else 10, k) + 1
        rows["ct_dst_sport_ltm"][m] = rng.poisson(1 if normal else 8, k) + 1
        rows["ct_dst_src_ltm"][m] = rng.poisson(4 if normal else 15, k) + 1
        rows["is_ftp_login"][m] = (rng.random(k) < 0.02).astype(int)
        rows["ct_ftp_cmd"][m] = rows["is_ftp_login"][m]
        rows["ct_flw_http_mthd"][m] = rng.integers(0, 2, k)
        rows["ct_src_ltm"][m] = rng.poisson(3 if normal else 11, k) + 1
        rows["ct_srv_dst"][m] = rng.poisson(5 if normal else 17, k) + 1
        rows["is_sm_ips_ports"][m] = (rng.random(k) < (0.01 if normal else 0.002)).astype(int)
        proto[m] = rng.choice(PROTOS, k, p=[.6, .3, .02, .02, .02, .02, .02] if normal
                              else [.4, .35, .01, .04, .05, .05, .10])
        svc_names = list(svc)
        service[m] = rng.choice(svc_names, k, p=np.array(list(svc.values())))
        state[m] = rng.choice(STATES, k, p=[.6, .1, .2, .05, .04, .01] if normal
                              else [.3, .55, .05, .05, .04, .01])

    df = pd.DataFrame(rows)
    df["proto"] = proto
    df["service"] = np.where(service == "none", "-", service)
    df["state"] = state
    # Etiket gürültüsü: gerçekçi olmayan %100 başarıyı önlemek için
    flip = rng.random(n) < label_noise
    cats = np.where(flip, rng.choice(names, n), cats)
    df["attack_cat"] = np.where(cats == "Normal", "", cats)
    df["label"] = (cats != "Normal").astype(int)
    df["id"] = np.arange(1, n + 1)
    return df[UNSW_COLUMNS]
