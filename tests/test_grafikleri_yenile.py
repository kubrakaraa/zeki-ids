"""scripts.grafikleri_yenile: eğitim yapmadan grafikleri yeniden çizer, sayıları değiştirmez."""
import json


def test_grafikleri_yenile(tmp_path, monkeypatch):
    from ids.config import load_config
    from ids.training import run_training
    import scripts.grafikleri_yenile as G

    cfg = load_config()
    cfg["dataset"]["name"] = "synthetic"
    cfg["app"]["artifacts_dir"] = str(tmp_path / "artifacts")
    cfg["app"]["db_path"] = str(tmp_path / "t.db")
    for m in cfg["models"].values():
        m["enabled"] = False
    cfg["models"]["decision_tree"]["enabled"] = True
    cfg["models"]["random_forest"].update(enabled=True, n_estimators=10)
    cfg["models"]["ensemble"]["enabled"] = True
    run_training(cfg, task="binary")

    rep = tmp_path / "artifacts" / "binary" / "reports"
    once = (rep / "metrics.json").read_text(encoding="utf-8")
    for f in rep.glob("*.png"):
        f.unlink()
    monkeypatch.setattr(G, "load_config", lambda *a, **k: cfg)
    G.main()
    for name in ["comparison.png", "roc_curves.png", "confusion_random_forest.png",
                 "confusion_decision_tree.png", "importance_random_forest.png"]:
        assert (rep / name).exists(), name
    assert json.loads((rep / "metrics.json").read_text(encoding="utf-8")) == json.loads(once)
