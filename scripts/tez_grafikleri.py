"""Bitirme tezi için grafikler — yumuşak (pastel) renklerle, Türkçe etiketlerle.

Veri seti grafikleri her zaman çizilir. Model sonuç grafikleri, ilgili eğitim / deney
daha önce çalıştırılmışsa (sonuç dosyaları varsa) çizilir; yoksa atlanır.

Kullanım:
    python -m scripts.tez_grafikleri

Sonuçlar: artifacts/tez/
    sekil_sinif_dagilimi_egitim.png    eğitim seti saldırı türü dağılımı (pasta + sütun)
    sekil_sinif_dagilimi_test.png      test seti saldırı türü dağılımı (pasta + sütun)
    sekil_egitim_test_karsilastirma.png  sınıf oranları: eğitim vs test
    sekil_protokol_servis.png          en sık protokol ve servisler
    sekil_on_isleme_hatti.png          veri ön işleme hattı (akış şeması)
    sekil_model_karsilastirma_ikili.png       8 modelin ikili sınıflandırma sonuçları   (eğitim sonrası)
    sekil_model_karsilastirma_cok_sinifli.png 8 modelin çok sınıflı sonuçları           (eğitim sonrası)
    sekil_gwo_karsilastirma.png        tüm özellikler vs GWO özellikleri              (gwo_secim sonrası)
    tablo_sinif_dagilimi.csv           sınıf sayıları ve oranları (Excel'de açılır)
"""
from __future__ import annotations

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402

from ids.config import load_config, resolve  # noqa: E402
from ids.data import load_dataset  # noqa: E402

# Yumuşak (pastel) renk paleti — her sınıf tüm grafiklerde aynı renkte
SINIF_RENK = {
    "Normal": "#8dd3c7", "Generic": "#ffffb3", "Exploits": "#fb8072", "Fuzzers": "#80b1d3",
    "DoS": "#fdb462", "Reconnaissance": "#b3de69", "Analysis": "#fccde5", "Backdoor": "#bebada",
    "Shellcode": "#bc80bd", "Worms": "#ccebc5",
}
PASTEL = ["#8dd3c7", "#ffffb3", "#bebada", "#fb8072", "#80b1d3", "#fdb462", "#b3de69",
          "#fccde5", "#d9d9d9", "#bc80bd", "#ccebc5", "#ffed6f"]
OLCUTLER = [("accuracy", "Doğruluk"), ("precision", "Kesinlik"), ("recall", "Duyarlılık"),
            ("f1", "F1 skoru"), ("roc_auc", "ROC-AUC")]
OLCUT_RENK = ["#80b1d3", "#fdb462", "#b3de69", "#fb8072", "#bebada"]


def _sayi(v: float) -> str:
    return f"{int(round(v)):,}".replace(",", ".")


def _yuzde(p: float) -> str:
    return f"%{p:.1f}".replace(".", ",")


def _renk(ad: str, i: int) -> str:
    return SINIF_RENK.get(ad, PASTEL[i % len(PASTEL)])


def _kaydet(fig, yol):
    fig.tight_layout()
    fig.savefig(yol, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {yol.name}")


def _sade(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# 1) Veri seti grafikleri
# ---------------------------------------------------------------------------
def sinif_dagilimi(sayilar: dict[str, int], baslik: str, yol) -> None:
    sirali = sorted(sayilar.items(), key=lambda kv: kv[1], reverse=True)
    adlar = [k for k, _ in sirali]
    degerler = [v for _, v in sirali]
    toplam = sum(degerler)
    renkler = [_renk(ad, i) for i, ad in enumerate(adlar)]

    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})
    fig.suptitle(f"UNSW-NB15 {baslik} — Saldırı Türü Dağılımı", fontsize=13, fontweight="bold")

    dilimler, _, _ = a.pie(degerler, colors=renkler, startangle=90, counterclock=False,
                           autopct=lambda p: _yuzde(p) if p >= 3 else "", pctdistance=0.75,
                           wedgeprops={"edgecolor": "white", "linewidth": 1.2},
                           textprops={"fontsize": 9})
    a.legend(dilimler, [f"{ad} ({_yuzde(v / toplam * 100)})" for ad, v in zip(adlar, degerler)],
             loc="center left", bbox_to_anchor=(-0.42, 0.5), fontsize=8.5, frameon=False)
    a.set_title("Pasta grafik", fontsize=10)

    x = range(len(adlar))
    b.bar(x, degerler, color=renkler, edgecolor="#555555", linewidth=0.6)
    for xi, v in zip(x, degerler):
        b.text(xi, v + max(degerler) * 0.015, _sayi(v), ha="center", va="bottom", fontsize=8,
               fontweight="bold")
    b.set_xticks(list(x), adlar, rotation=40, ha="right", fontsize=8.5)
    b.set_ylabel("Örnek sayısı")
    b.set_ylim(0, max(degerler) * 1.12)
    b.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _sayi(v)))
    _sade(b)
    b.set_title("Sütun grafik", fontsize=10)
    _kaydet(fig, yol)


def egitim_test_karsilastirma(egitim: dict, test: dict, yol) -> None:
    adlar = sorted(egitim, key=egitim.get, reverse=True)
    te, tt = sum(egitim.values()), sum(test.values())
    e_oran = [egitim.get(a, 0) / te * 100 for a in adlar]
    t_oran = [test.get(a, 0) / tt * 100 for a in adlar]
    x = np.arange(len(adlar))
    w = 0.4
    fig, ax = plt.subplots(figsize=(12, 4.8))
    b1 = ax.bar(x - w / 2, e_oran, w, label=f"Eğitim seti ({_sayi(te)} kayıt)", color="#80b1d3",
                edgecolor="#555555", linewidth=0.5)
    b2 = ax.bar(x + w / 2, t_oran, w, label=f"Test seti ({_sayi(tt)} kayıt)", color="#fdb462",
                edgecolor="#555555", linewidth=0.5)
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.5, _yuzde(r.get_height()),
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, adlar, rotation=30, ha="right")
    ax.set_ylabel("Oran (%)")
    ax.set_title("UNSW-NB15 — Eğitim ve Test Setlerinde Sınıf Oranları", fontweight="bold")
    ax.legend(frameon=False)
    _sade(ax)
    _kaydet(fig, yol)


def protokol_servis(X_train, yol, n: int = 8) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, sutun, baslik in [(axes[0], "proto", "Protokol"), (axes[1], "service", "Servis")]:
        if sutun not in X_train.columns:
            ax.set_visible(False)
            continue
        vc = X_train[sutun].astype(str).value_counts()
        ust = vc.head(n)
        diger = vc.iloc[n:].sum()
        etiket = list(ust.index) + (["diğer"] if diger else [])
        deger = list(ust.values) + ([diger] if diger else [])
        etiket = ["(yok)" if e == "none" else e for e in etiket]
        y = np.arange(len(etiket))[::-1]
        ax.barh(y, deger, color=[PASTEL[i % len(PASTEL)] for i in range(len(etiket))],
                edgecolor="#555555", linewidth=0.5)
        for yi, v in zip(y, deger):
            ax.text(v + max(deger) * 0.01, yi, f"{_sayi(v)} ({_yuzde(v / vc.sum() * 100)})",
                    va="center", fontsize=8)
        ax.set_yticks(y, etiket)
        ax.set_xlim(0, max(deger) * 1.3)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _sayi(v)))
        ax.set_title(f"En sık {baslik.lower()} türleri", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("UNSW-NB15 Eğitim Seti — Protokol ve Servis Dağılımı", fontsize=12, fontweight="bold")
    _kaydet(fig, yol)


# ---------------------------------------------------------------------------
# 2) Model sonuç grafikleri (eğitim / deney sonrası)
# ---------------------------------------------------------------------------
def model_karsilastirma(metrics_path, baslik: str, yol) -> bool:
    if not metrics_path.exists():
        print(f"  – {yol.name} atlandı (önce eğitim: python -m scripts.train --task both)")
        return False
    tablo = json.loads(metrics_path.read_text(encoding="utf-8"))
    tablo = sorted(tablo, key=lambda r: r.get("accuracy", 0), reverse=True)
    modeller = [r["model"].replace(" (yapay sinir ağı)", "").replace(" (IntruDTree)", "")
                .replace(" (Soft Voting)", "") for r in tablo]
    x = np.arange(len(modeller))
    w = 0.16
    fig, ax = plt.subplots(figsize=(13, 5.2))
    for j, ((k, ad), renk) in enumerate(zip(OLCUTLER, OLCUT_RENK)):
        vals = [float(r.get(k) or 0) for r in tablo]
        ax.bar(x + (j - 2) * w, vals, w, label=ad, color=renk, edgecolor="#555555", linewidth=0.4)
    for xi, r in zip(x, tablo):
        ax.text(xi - 2 * w, r["accuracy"] + 0.005, f"{r['accuracy']:.3f}".replace(".", ","),
                ha="center", va="bottom", fontsize=7, rotation=90)
    tum = [float(r.get(k) or 0) for r in tablo for k, _ in OLCUTLER]
    ax.set_ylim(max(0.0, min(tum) - 0.05), 1.02)
    ax.set_xticks(x, modeller, rotation=15, ha="right")
    ax.set_ylabel("Değer")
    ax.set_title(baslik, fontweight="bold")
    ax.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    _sade(ax)
    _kaydet(fig, yol)
    return True


def gwo_karsilastirma(csv_path, yol) -> bool:
    if not csv_path.exists():
        print(f"  – {yol.name} atlandı (önce: python -m scripts.gwo_secim)")
        return False
    with open(csv_path, encoding="utf-8-sig") as f:
        satirlar = list(csv.DictReader(f))
    modeller = list(dict.fromkeys(r["model"] for r in satirlar))
    n_tum = next((r["n_raw_features"] for r in satirlar if r["features"] != "GWO"), "")
    n_gwo = next((r["n_raw_features"] for r in satirlar if r["features"] == "GWO"), "")
    x = np.arange(len(modeller))
    w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, k, ad in [(axes[0], "accuracy", "Doğruluk"), (axes[1], "f1", "F1 skoru")]:
        for j, (grup, renk, etiket) in enumerate([
                ("Tüm özellikler", "#d9d9d9", f"Tüm özellikler ({n_tum})"),
                ("GWO", "#80b1d3", f"GWO ile seçilen ({n_gwo})")]):
            vals = [float(next((r[k] for r in satirlar if r["model"] == m and
                                (r["features"] == "GWO") == (grup == "GWO")), 0)) for m in modeller]
            bars = ax.bar(x + (j - 0.5) * w, vals, w, color=renk, label=etiket,
                          edgecolor="#555555", linewidth=0.5)
            for r in bars:
                ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.003,
                        f"{r.get_height():.3f}".replace(".", ","), ha="center", va="bottom",
                        fontsize=6.5, rotation=90)
        tum = [float(r[k]) for r in satirlar]
        ax.set_ylim(max(0.0, min(tum) - 0.05), 1.0)
        kisa = [m.replace(" (yapay sinir ağı)", "").replace(" (IntruDTree)", "") for m in modeller]
        ax.set_xticks(x, kisa, rotation=20, ha="right", fontsize=8.5)
        ax.set_title(ad, fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        _sade(ax)
    fig.suptitle("Gri Kurt Optimizasyonu — Tüm Özellikler ile Seçilen Özelliklerin Karşılaştırması",
                 fontsize=12, fontweight="bold")
    _kaydet(fig, yol)
    return True


# ---------------------------------------------------------------------------
# Ön işleme hattı (akış şeması)
# ---------------------------------------------------------------------------
def on_isleme_hatti(n_ham: int, n_model: int, sinif_sayisi: int, val_yuzde: int, yol) -> None:
    """ids/preprocess.py + ids/training.prepare_data adımlarının akış şeması."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    adimlar = [
        ("Veri Okuma", f"UNSW-NB15\neğitim / test CSV\n({n_ham} öznitelik)", "#8dd3c7"),
        ("Veri\nTemizleme", "Sonsuz / eksik\ndeğerler → 0", "#ffffb3"),
        ("Etiketleme", f"İkili (Normal / Saldırı)\nÇok sınıflı ({sinif_sayisi} sınıf)", "#fdb462"),
        ("Doğrulama\nAyrımı", f"Eğitimden %{val_yuzde}\ntabakalı doğrulama", "#fb8072"),
        ("Dönüştürme", f"log1p + Min-Max\nOne-Hot (proto,\nservice, state)\n→ {n_model} öznitelik",
         "#80b1d3"),
        ("SMOTE", "Yalnızca eğitim\nverisinde sınıf\ndengeleme", "#bebada"),
        ("Model Girişi", f"ML: (n, {n_model})\nCNN-LSTM:\n(n, {n_model}, 1)", "#b3de69"),
    ]
    fig, ax = plt.subplots(figsize=(15, 3.6))
    ax.set_xlim(0, 15)
    ax.set_ylim(0.75, 3.6)
    ax.axis("off")
    w, h, gap, x0, y = 1.75, 1.0, 0.36, 0.25, 2.0
    for i, (ad, aciklama, renk) in enumerate(adimlar):
        x = x0 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc=renk, ec="#555555", lw=1))
        ax.text(x + w / 2, y + h / 2, ad, ha="center", va="center", fontsize=10,
                fontweight="bold", color="#1f2937", linespacing=1.15)
        ax.text(x + w / 2, y - 0.12, aciklama, ha="center", va="top", fontsize=8.6,
                color="#374151", linespacing=1.3)
        if i < len(adimlar) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.03, y + h / 2), (x + w + gap - 0.03, y + h / 2),
                                         arrowstyle="-|>", mutation_scale=13, color="#6b7280", lw=1.3))
    ax.text(7.5, 3.35, "Veri Ön İşleme Hattı", ha="center", fontsize=13, fontweight="bold",
            color="#1f2937")
    fig.savefig(yol, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {yol.name}")


def _model_oznitelik_sayisi(cfg, art, bundle) -> int:
    """Eğitimde kaydedilen ön işleyiciden (yoksa eğitim verisine yeniden uydurarak) çıktı boyutu."""
    from ids.preprocess import Preprocessor
    kayitli = art / "binary" / "preprocessor.joblib"
    if kayitli.exists():
        try:
            return len(Preprocessor.load(kayitli).output_feature_names)
        except Exception:  # noqa: BLE001
            pass
    pp = cfg.get("preprocess", {})
    pre = Preprocessor(bundle.categorical_cols, scaler=pp.get("scaler", "minmax"),
                       log_transform=pp.get("log_transform", True),
                       onehot_min_frequency=int(pp.get("onehot_min_frequency", 50)))
    pre.fit(bundle.X_train)
    return len(pre.output_feature_names)


def main():
    cfg = load_config()
    art = resolve(cfg["app"]["artifacts_dir"])
    out = art / "tez"
    out.mkdir(parents=True, exist_ok=True)

    bundle = load_dataset(cfg)
    print(bundle.summary())
    egitim = bundle.y_train_cat.value_counts().to_dict()
    test = bundle.y_test_cat.value_counts().to_dict()

    print("\nGrafikler çiziliyor:")
    sinif_dagilimi(egitim, "Eğitim Seti", out / "sekil_sinif_dagilimi_egitim.png")
    sinif_dagilimi(test, "Test Seti", out / "sekil_sinif_dagilimi_test.png")
    egitim_test_karsilastirma(egitim, test, out / "sekil_egitim_test_karsilastirma.png")
    protokol_servis(bundle.X_train, out / "sekil_protokol_servis.png")
    on_isleme_hatti(bundle.X_train.shape[1], _model_oznitelik_sayisi(cfg, art, bundle), len(egitim),
                    round(float(cfg.get("preprocess", {}).get("val_size", 0.15)) * 100),
                    out / "sekil_on_isleme_hatti.png")
    model_karsilastirma(art / "binary" / "reports" / "metrics.json",
                        "İkili Sınıflandırma (Normal / Saldırı) — Model Karşılaştırması (test seti)",
                        out / "sekil_model_karsilastirma_ikili.png")
    model_karsilastirma(art / "multiclass" / "reports" / "metrics.json",
                        "Çok Sınıflı Sınıflandırma (Saldırı Türü) — Model Karşılaştırması (test seti)",
                        out / "sekil_model_karsilastirma_cok_sinifli.png")
    gwo_karsilastirma(art / "feature_selection" / "karsilastirma_binary.csv",
                      out / "sekil_gwo_karsilastirma.png")

    te, tt = sum(egitim.values()), sum(test.values())
    with open(out / "tablo_sinif_dagilimi.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["Sınıf", "Eğitim örnek sayısı", "Eğitim oranı (%)",
                    "Test örnek sayısı", "Test oranı (%)"])
        for ad in sorted(egitim, key=egitim.get, reverse=True):
            e, t = egitim.get(ad, 0), test.get(ad, 0)
            w.writerow([ad, e, f"{e / te * 100:.1f}".replace(".", ","), t,
                        f"{t / tt * 100:.1f}".replace(".", ",")])
        w.writerow(["Toplam", te, "100", tt, "100"])
    print("  ✓ tablo_sinif_dagilimi.csv")

    print("\nSınıf                 Eğitim      %      Test      %")
    for ad in sorted(egitim, key=egitim.get, reverse=True):
        e, t = egitim.get(ad, 0), test.get(ad, 0)
        print(f"{ad:<18}{_sayi(e):>10}{_yuzde(e / te * 100):>8}{_sayi(t):>10}{_yuzde(t / tt * 100):>8}")
    print(f"{'Toplam':<18}{_sayi(te):>10}{'%100':>8}{_sayi(tt):>10}{'%100':>8}")
    print(f"\nTüm grafikler kaydedildi: {out}")


if __name__ == "__main__":
    main()
