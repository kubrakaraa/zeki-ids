"""Eğitilmiş modellerin rapor grafiklerini yeniden çizer (yeniden EĞİTİM YAPMAZ).

Kayıtlı modeller (artifacts/<görev>/<model>) ve ön işleyici aynı test setinde
çalıştırılır; karışıklık matrisi, ROC, karşılaştırma, özellik önemi ve eğitim
süreci grafikleri güncel (pastel) renklerle artifacts/<görev>/reports içine
yeniden yazılır. metrics.json ve tablodaki sayılar DEĞİŞMEZ.

Kullanım:
    python -m scripts.grafikleri_yenile
"""
from __future__ import annotations

import copy
import json

from ids import metrics as M
from ids.config import load_config, resolve
from ids.data import load_dataset
from ids.models.registry import is_available, load_model
from ids.preprocess import Preprocessor

GOREVLER = ("binary", "multiclass", "binary_rastgele", "multiclass_rastgele")


def yenile_gorev(cfg: dict, gorev: str, bundles: dict) -> int:
    out = resolve(cfg["app"]["artifacts_dir"]) / gorev
    rep = out / "reports"
    info_f, pre_f, met_f = out / "run_info.json", out / "preprocessor.joblib", rep / "metrics.json"
    if not (info_f.exists() and pre_f.exists() and met_f.exists()):
        return 0
    info = json.loads(info_f.read_text(encoding="utf-8"))
    class_names = info["class_names"]

    split = "random" if gorev.endswith("_rastgele") else "official"
    if split not in bundles:
        c = copy.deepcopy(cfg)
        c["dataset"]["unsw_split"] = split
        bundles[split] = load_dataset(c)
    bundle = bundles[split]

    pre = Preprocessor.load(pre_f)
    X_te = pre.transform(bundle.X_test)
    y_te = bundle.y_test_bin if gorev.startswith("binary") else pre.encode_labels(bundle.y_test_cat)
    thr = float(cfg["detection"].get("threshold", 0.5))

    roc_data, n = {}, 0
    for d in sorted(p for p in out.iterdir() if (p / "meta.json").exists()):
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        if not is_available(meta["name"]) or (meta["name"] == "ensemble" and not all(
                is_available(m) for m in meta.get("members", []))):
            print(f"  - {d.name}: gerekli kütüphane yok, atlandı")
            continue
        try:
            model = load_model(d)
        except Exception as e:  # noqa: BLE001
            print(f"  - {d.name}: yüklenemedi ({e}), atlandı")
            continue
        proba = model.predict_proba(X_te)
        M.plot_confusion(y_te, proba, class_names, rep / f"confusion_{d.name}.png",
                         f"Karışıklık Matrisi — {model.display_name}", thr)
        if len(class_names) == 2:
            roc_data[model.display_name] = (y_te, proba[:, 1])
        fi = model.feature_importances() if hasattr(model, "feature_importances") else None
        if fi is not None:
            M.plot_feature_importance(fi, pre.output_feature_names, rep / f"importance_{d.name}.png",
                                      f"Özellik Önemi — {model.display_name}")
        if model.history:
            M.plot_history(model.history, rep / f"history_{d.name}.png")
        print(f"  ✓ {model.display_name}")
        n += 1

    table = json.loads(met_f.read_text(encoding="utf-8"))
    if table:
        M.plot_comparison(table, rep / "comparison.png")
    if roc_data:
        M.plot_roc(roc_data, rep / "roc_curves.png")
    return n


def main():
    cfg = load_config()
    bundles: dict = {}
    toplam = 0
    for gorev in GOREVLER:
        if (resolve(cfg["app"]["artifacts_dir"]) / gorev / "run_info.json").exists():
            print(f"[{gorev}]")
            toplam += yenile_gorev(cfg, gorev, bundles)
    if toplam == 0:
        print("Yenilenecek eğitilmiş model bulunamadı. Önce: python -m scripts.train")
    else:
        print(f"\n{toplam} modelin grafikleri yenilendi (sayılar değişmedi).")


if __name__ == "__main__":
    main()
