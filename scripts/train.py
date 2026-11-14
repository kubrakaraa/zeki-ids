"""Modelleri eğitir, test eder ve raporları üretir.

Örnekler:

    python -m scripts.train                                  # config.yaml'a göre her şey
    python -m scripts.train --task multiclass                # saldırı türü sınıflandırma
    python -m scripts.train --models random_forest xgboost   # sadece seçilen modeller
    python -m scripts.train --dataset synthetic              # gerçek veri yokken deneme
    python -m scripts.train --sample 0.2                     # verinin %20'si ile hızlı deneme
"""
from __future__ import annotations

import argparse
import logging

from ids.config import load_config
from ids.training import run_training


def main():
    ap = argparse.ArgumentParser(description="Zeki IDS — model eğitimi")
    ap.add_argument("--config", default=None, help="yapılandırma dosyası (varsayılan config.yaml)")
    ap.add_argument("--task", choices=["binary", "multiclass", "both"], default=None)
    ap.add_argument("--models", nargs="*", default=None,
                    help="decision_tree random_forest xgboost lightgbm cnn_lstm ensemble")
    ap.add_argument("--dataset", default=None, help="unsw_nb15 | synthetic")
    ap.add_argument("--sample", type=float, default=None, help="örnekleme oranı (0-1)")
    ap.add_argument("--epochs", type=int, default=None, help="CNN-LSTM epoch sayısı")
    ap.add_argument("--no-smote", action="store_true")
    ap.add_argument("--split", choices=["official", "random"], default=None,
                    help="UNSW-NB15: resmi ayrım veya birleştir+rastgele böl")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    if args.dataset:
        cfg["dataset"]["name"] = args.dataset
    if args.sample:
        cfg["dataset"]["sample_frac"] = args.sample
    if args.epochs:
        cfg["models"]["cnn_lstm"]["epochs"] = args.epochs
    if args.split:
        cfg["dataset"]["unsw_split"] = args.split
    if args.no_smote:
        cfg["preprocess"]["smote"] = False

    task = args.task or cfg.get("task", "binary")
    tasks = ["binary", "multiclass"] if task == "both" else [task]
    for t in tasks:
        print(f"\n######## GÖREV: {t.upper()} ########")
        run_training(cfg, only=args.models, task=t)


if __name__ == "__main__":
    main()
