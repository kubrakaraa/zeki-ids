"""Gerçek zamanlı trafik simülasyonunu arayüz olmadan çalıştırır.

    python -m scripts.simulate_stream               # Ctrl+C ile durdurulur
    python -m scripts.simulate_stream --rows 2000   # 2000 akıştan sonra durur
"""
from __future__ import annotations

import argparse
import logging

from ids.config import load_config, resolve
from ids.db import Database
from ids.detector import Detector
from ids.prevention import PreventionEngine
from ids.stream import StreamSimulator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=None)
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    cfg = load_config()
    db = Database(resolve(cfg["app"]["db_path"]))
    det = Detector(cfg["app"]["artifacts_dir"],
                   a.model or db.get_setting("detection.active_model",
                                             cfg["detection"]["active_model"]),
                   float(db.get_setting("detection.threshold", cfg["detection"]["threshold"])))
    sim = StreamSimulator(cfg, db, det, PreventionEngine(db, cfg["prevention"]))
    try:
        sim.run_blocking(max_rows=a.rows)
    except KeyboardInterrupt:
        pass
    s = db.stats(minutes=60 * 24)
    print(f"\nİşlenen: {sim.processed}  | Saldırı: {s['attacks']}  | Engelli IP: {s['blocked_ips']}"
          f"  | Canlı doğruluk: {s['live_accuracy']}")


if __name__ == "__main__":
    main()
