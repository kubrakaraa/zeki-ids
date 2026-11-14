"""Gri Kurt Optimizasyonu (GWO) ile özellik seçimi testleri."""
import numpy as np

from ids.data import DatasetBundle, _clean_unsw
from ids.feature_selection import BinaryGWO, gwo_feature_selection, subset_bundle
from ids.synthetic import make_synthetic_unsw


def test_binary_gwo_finds_target_subset():
    # Uygunluk: hedef alt kümeye Hamming uzaklığı → en iyi çözüm tam olarak hedef
    target = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0, 0], dtype=np.int8)
    gwo = BinaryGWO(len(target), lambda m: float(np.abs(m - target).sum()),
                    n_wolves=12, n_iter=40, seed=0)
    res = gwo.run()
    assert res.fitness <= 1.0
    assert res.mask.sum() >= 1
    assert len(res.curve) == 40
    assert all(b <= a + 1e-9 for a, b in zip(res.curve, res.curve[1:]))   # elitizm: kötüleşmez


def test_gwo_feature_selection_on_synthetic_data():
    Xtr, ytr = _clean_unsw(make_synthetic_unsw(2500, seed=1))
    Xte, yte = _clean_unsw(make_synthetic_unsw(800, seed=2))
    bundle = DatasetBundle("synthetic", Xtr, ytr, Xte, yte, ["proto", "service", "state"])
    cfg = {"preprocess": {"val_size": 0.2, "random_state": 42},
           "models": {"decision_tree": {"max_depth": 10}},
           "feature_selection": {"wolves": 4, "iterations": 3, "fitness_model": "decision_tree",
                                 "train_samples": 1500, "val_samples": 400}}
    res = gwo_feature_selection(bundle, cfg, task="binary")
    assert 1 <= res["n_features_selected"] <= res["n_features_total"]
    assert set(res["selected_features"]) | set(res["removed_features"]) == set(Xtr.columns)
    assert len(res["convergence"]) == 3 and 0.0 <= res["val_error_selected"] <= 1.0
    sub = subset_bundle(bundle, res["selected_features"])
    assert list(sub.X_train.columns) == list(sub.X_test.columns) == res["selected_features"]
    assert set(sub.categorical_cols) <= set(res["selected_features"])


def test_reports_drop_disabled_models(tmp_path):
    import json

    from ids.training import _write_reports
    base = {"accuracy": 0.9, "precision": 0.9, "recall": 0.9, "specificity": 0.9, "f1": 0.9,
            "roc_auc": 0.95, "fpr": 0.1, "fnr": 0.1}
    (tmp_path / "metrics.json").write_text(json.dumps(
        [dict(base, key="naive_bayes", model="Naive Bayes")]), encoding="utf-8")
    _write_reports(tmp_path, [dict(base, key="random_forest", model="Random Forest")], {}, 2,
                   keep={"random_forest"})
    keys = [r["key"] for r in json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))]
    assert keys == ["random_forest"]
