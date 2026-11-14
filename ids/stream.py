"""Gerçek zamanlı akış simülatörü.

UNSW-NB15 test setindeki ağ akışlarını belirli bir hızda (ör. saniyede 20
akış) "canlı trafik" gibi sisteme verir. Her akış modelden geçer, sonuç
veritabanına yazılır ve önleme modülü uyarı/engelleme kararı verir.

Not: UNSW-NB15'in hazır train/test CSV'lerinde IP adresi bulunmadığından,
simülasyonda normal akışlara iç ağ IP'leri, saldırı akışlarına ise sabit bir
"saldırgan havuzundan" (belgelendirme amaçlı ayrılmış 203.0.113.0/24 ve
198.51.100.0/24 blokları) IP atanır. Gerçek ağa bağlanıldığında bu bilgi
doğrudan paket/akış başlığından gelir.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque

import numpy as np
import pandas as pd

from .config import resolve
from .db import Database
from .decision import FinalDecisionEngine
from .detector import Detector
from .prevention import PreventionEngine
from .rules import RuleEngine, parse_port  # noqa: F401 (geriye uyumluluk)

log = logging.getLogger(__name__)

ATTACKER_POOL = [f"203.0.113.{i}" for i in (7, 23, 45, 66, 88, 101, 150, 199)] + \
                [f"198.51.100.{i}" for i in (12, 34, 77, 120, 201)]


def load_stream_source(cfg: dict) -> pd.DataFrame:
    """Canlı akış için veri kaynağı.

    Öncelik sırası:
      1. Ham UNSW-NB15 kayıtları (data/raw/UNSW-NB15_1..4.csv) — GERÇEK IP adresleriyle
      2. UNSW-NB15 test seti (IP yok → simülasyon IP'si atanır)
      3. Sentetik veri
    """
    from .data import load_unsw_raw, raw_unsw_files
    scfg = cfg.get("stream", {})
    raw = raw_unsw_files()
    if raw and scfg.get("use_raw_files", True):
        path = min(raw, key=lambda p: p.stat().st_size)  # en küçük dosya: daha az bellek
        log.info("Akış kaynağı: %s (gerçek IP adresleri)", path.name)
        return load_unsw_raw(path, n_rows=int(scfg.get("raw_rows", 30000)),
                             attack_ratio=float(scfg.get("raw_attack_ratio", 0.25)),
                             sampling=scfg.get("raw_sampling", "contiguous"))
    d = cfg["dataset"]
    path = resolve(d.get("test_path", ""))
    if d["name"] == "unsw_nb15" and path.exists():
        df = pd.read_csv(path, low_memory=False, encoding="utf-8-sig")
    else:
        from .synthetic import make_synthetic_unsw
        df = make_synthetic_unsw(5000, seed=7)
    return df.sample(frac=1.0, random_state=int(time.time()) % 10_000).reset_index(drop=True)


def assign_ips(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    if "srcip" in df.columns:  # ham veri: gerçek IP'ler zaten var
        df["src_ip"] = df["srcip"].astype(str).str.strip()
        df["dst_ip"] = df["dstip"].astype(str).str.strip()
        return df
    is_att = df.get("label", pd.Series(0, index=df.index)).astype(int).to_numpy() == 1
    normal_src = [f"192.168.1.{i}" for i in rng.integers(10, 220, len(df))]
    att_src = rng.choice(ATTACKER_POOL, len(df))
    df["src_ip"] = np.where(is_att, att_src, normal_src)
    df["dst_ip"] = [f"10.0.0.{i}" for i in rng.integers(2, 30, len(df))]
    return df


class StreamSimulator:
    def __init__(self, cfg: dict, db: Database, detector: Detector, engine: PreventionEngine):
        self.cfg, self.db, self.detector, self.engine = cfg, db, detector, engine
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.processed = 0
        # Hibrit tespit: kural motoru + Nihai Karar Motoru (Real Network ile aynı çekirdek)
        self.rules = RuleEngine(cfg.get("live", {}).get("rules", {}))
        self.decision = FinalDecisionEngine(cfg.get("decision", {}), mode="simulated")
        self.proc_ms: deque = deque(maxlen=200)   # akış başına işleme süresi (ms)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="stream", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()

    def run_blocking(self, max_rows: int | None = None):
        self._run(max_rows)

    def _run(self, max_rows: int | None = None):
        rng = np.random.default_rng()
        src = assign_ips(load_stream_source(self.cfg), rng)
        scfg = self.cfg.get("stream", {})
        batch = int(scfg.get("batch_size", 20))
        log.info("Akış simülasyonu başladı (%d akış hazır)", len(src))
        i = 0
        while not self._stop.is_set():
            rps = float(self.db.get_setting("stream.rows_per_second", scfg.get("rows_per_second", 20)))
            chunk = src.iloc[i:i + batch]
            if chunk.empty:
                i = 0
                continue
            self.process_batch(chunk, source="stream")
            i += batch
            self.processed += len(chunk)
            if self.processed % 500 < batch:
                self.engine.expire()
            if max_rows and self.processed >= max_rows:
                break
            time.sleep(len(chunk) / max(rps, 0.1))
        log.info("Akış simülasyonu durdu (%d akış işlendi)", self.processed)

    def process_batch(self, chunk: pd.DataFrame, source: str) -> pd.DataFrame:
        t0 = time.perf_counter()
        res = self.detector.analyze(chunk)
        now = time.time()
        rows = []
        for (_, raw), (_, r) in zip(chunk.iterrows(), res.iterrows()):
            hit = None
            src, dst, dport = raw.get("src_ip"), raw.get("dst_ip"), parse_port(raw.get("dsport"))
            if src and dst and dport is not None:
                proto = str(raw.get("proto", ""))
                hits = self.rules.observe_connection(now, src, dst, dport, proto, syn=proto == "tcp")
                hit = hits[0] if hits else None
            d = self.decision.decide(ai_prob=float(r.probability), ai_cat=r.attack_cat, rule_hit=hit)
            true = None
            if "label" in raw:
                cat = raw.get("attack_cat")
                cat = "" if pd.isna(cat) else str(cat).strip()
                true = "Normal" if int(raw["label"]) == 0 else (cat or "Saldırı")
            rows.append({
                "source": source, "src_ip": src, "dst_ip": dst,
                "proto": raw.get("proto"), "service": raw.get("service"),
                "model": d.label(self.detector.model_name), "probability": d.risk,
                "is_attack": int(d.is_attack), "attack_cat": d.attack_cat,
                "severity": d.severity, "true_label": true, "detail": d.detail,
                "block_weight": d.block_weight, "no_block": d.no_block,
            })
        ids = self.db.add_detections(rows)
        actions = [self.engine.handle(i, row) for i, row in zip(ids, rows)]
        if len(chunk):
            self.proc_ms.append((time.perf_counter() - t0) * 1000 / len(chunk))
        res["action"] = actions
        return res

    @property
    def avg_proc_ms(self) -> float | None:
        return round(sum(self.proc_ms) / len(self.proc_ms), 3) if self.proc_ms else None

