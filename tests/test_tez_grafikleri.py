"""Tez grafikleri betiği testi (sentetik veriyle)."""
import json

from ids.data import DatasetBundle, _clean_unsw
from ids.synthetic import make_synthetic_unsw


def test_tez_grafikleri_uretir(tmp_path, monkeypatch):
    import scripts.tez_grafikleri as T
    Xtr, ytr = _clean_unsw(make_synthetic_unsw(1500, seed=1))
    Xte, yte = _clean_unsw(make_synthetic_unsw(500, seed=2))
    bundle = DatasetBundle("UNSW-NB15", Xtr, ytr, Xte, yte, ["proto", "service", "state"])
    rep = tmp_path / "binary" / "reports"
    rep.mkdir(parents=True)
    (rep / "metrics.json").write_text(json.dumps([
        {"key": "mlp", "model": "MLP (yapay sinir ağı)", "accuracy": 0.9, "precision": 0.88,
         "recall": 0.95, "f1": 0.91, "roc_auc": 0.98}]), encoding="utf-8")
    monkeypatch.setattr(T, "load_dataset", lambda cfg: bundle)
    monkeypatch.setattr(T, "load_config", lambda: {"app": {"artifacts_dir": str(tmp_path)}})
    T.main()
    out = tmp_path / "tez"
    for ad in ["sekil_sinif_dagilimi_egitim.png", "sekil_sinif_dagilimi_test.png",
               "sekil_egitim_test_karsilastirma.png", "sekil_protokol_servis.png",
               "sekil_on_isleme_hatti.png",
               "sekil_model_karsilastirma_ikili.png", "tablo_sinif_dagilimi.csv"]:
        assert (out / ad).stat().st_size > 0
    assert not (out / "sekil_gwo_karsilastirma.png").exists()   # GWO sonucu yoksa atlanır
