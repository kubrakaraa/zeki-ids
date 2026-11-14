"""Tek tıkla PDF rapor (Detaylı raporlama modülü).

İçerik: model performans tabloları (ikili ve çok sınıflı), istatistiksel analiz özeti,
karşılaştırma ve ROC grafikleri, en iyi modelin karışıklık matrisi ve son 24 saatin
uyarı özeti. matplotlib dışında kütüphane gerektirmez.
"""
from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

A4 = (8.27, 11.69)


def _page(pdf, title: str):
    fig = plt.figure(figsize=A4)
    fig.text(0.07, 0.955, title, fontsize=15, weight="bold", color="#0f172a")
    fig.text(0.07, 0.935, "Zeki Saldırı Tespit ve Önleme Sistemi", fontsize=8.5, color="#64748b")
    return fig


def _table(fig, rect, header, rows, fontsize=7.5):
    ax = fig.add_axes(rect)
    ax.axis("off")
    if not rows:
        ax.text(0, 0.5, "Veri yok", fontsize=9, color="#64748b")
        return
    n = len(header)
    widths = [0.3] + [0.7 / (n - 1)] * (n - 1) if n > 1 else [1.0]
    t = ax.table(cellText=rows, colLabels=header, loc="upper left", cellLoc="center", colWidths=widths)
    t.auto_set_font_size(False)
    t.set_fontsize(fontsize)
    t.scale(1, 1.35)
    for (r, _), cell in t.get_celld().items():
        cell.set_edgecolor("#e2e8f0")
        if r == 0:
            cell.set_facecolor("#0f172a")
            cell.set_text_props(color="white", weight="bold")


def _image(fig, rect, path: Path, caption: str | None = None):
    if not path.exists():
        return
    ax = fig.add_axes(rect)
    ax.imshow(plt.imread(path))
    ax.axis("off")
    if caption:
        ax.set_title(caption, fontsize=8.5, color="#334155")


def _metric_rows(metrics):
    return [[m["model"], f"{m['accuracy']:.4f}", f"{m['precision']:.4f}", f"{m['recall']:.4f}",
             f"{m['f1']:.4f}", f"{m['roc_auc']:.4f}", f"{m['fpr']:.4f}",
             "✓" if m.get("meets_targets") else "✗"] for m in metrics]


HEAD = ["Model", "Doğruluk", "Kesinlik", "Duyarlılık", "F1", "ROC-AUC", "FPR", "Hedef"]


def build_pdf(artifacts: Path, db, load_metrics, run_info, stats: dict) -> bytes:
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        # ---- Sayfa 1: özet + ikili sonuçlar
        fig = _page(pdf, "Model Performans Raporu")
        info = run_info("binary")
        fig.text(0.07, 0.905, f"Oluşturulma: {datetime.now():%d.%m.%Y %H:%M}   ·   Veri seti: "
                 f"{info.get('dataset', '-')}   ·   Eğitim: {info.get('n_train', 0):,}   ·   "
                 f"Test: {info.get('n_test', 0):,}", fontsize=8.5)
        fig.text(0.07, 0.885, "Başarı ölçütü (TÜBİTAK): Doğruluk ≥ %90 ve ROC-AUC ≥ 0,95",
                 fontsize=8.5, color="#64748b")
        fig.text(0.07, 0.855, "1. İkili sınıflandırma (Normal / Saldırı) — resmi eğitim/test ayrımı",
                 fontsize=10.5, weight="bold")
        mb = load_metrics("binary")
        _table(fig, [0.07, 0.62, 0.86, 0.22], HEAD, _metric_rows(mb))
        rnd = load_metrics("binary_rastgele")
        y = 0.6
        if rnd:
            fig.text(0.07, y, "1b. İkili sınıflandırma — rastgele %70/%30 bölme", fontsize=10.5, weight="bold")
            _table(fig, [0.07, y - 0.2, 0.86, 0.18], HEAD, _metric_rows(rnd))
            y -= 0.24
        mm = load_metrics("multiclass")
        if mm:
            fig.text(0.07, y, "2. Çok sınıflı sınıflandırma (saldırı türü, makro ortalama)",
                     fontsize=10.5, weight="bold")
            _table(fig, [0.07, y - 0.22, 0.86, 0.2], HEAD, _metric_rows(mm))
        pdf.savefig(fig)
        plt.close(fig)

        # ---- Sayfa 2: grafikler
        rep = artifacts / "binary" / "reports"
        fig = _page(pdf, "Grafikler — İkili Sınıflandırma")
        _image(fig, [0.05, 0.52, 0.9, 0.38], rep / "comparison.png", "Model karşılaştırması")
        _image(fig, [0.05, 0.08, 0.44, 0.4], rep / "roc_curves.png", "ROC eğrileri")
        if mb:
            _image(fig, [0.51, 0.08, 0.44, 0.4], rep / f"confusion_{mb[0]['key']}.png",
                   f"Karışıklık matrisi — {mb[0]['model']}")
        pdf.savefig(fig)
        plt.close(fig)

        # ---- Sayfa 3: istatistik
        for key, st in stats.items():
            fig = _page(pdf, "İstatistiksel Analiz (İş Paketi 5)")
            fig.text(0.07, 0.905, f"{st['info'].get('runs', '?')} tekrarlı deney, McNemar testi, "
                     f"bootstrap ({st['info'].get('bootstrap', '?')}) — {key}", fontsize=8.5)
            rows = [[r["model"], f"{r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f}",
                     f"[{r['accuracy_ci_low']:.4f}, {r['accuracy_ci_high']:.4f}]",
                     f"{r['f1_mean']:.4f} ± {r['f1_std']:.4f}", f"{r['roc_auc_mean']:.4f}"]
                    for r in st["summary"]]
            _table(fig, [0.07, 0.7, 0.86, 0.18], ["Model", "Doğruluk ort ± std", "%95 GA", "F1 ort ± std",
                                                    "ROC-AUC"], rows)
            rows = [[r["model_a"], r["model_b"], str(r["chi2"]), f"{r['p_value']:.2e}",
                     "anlamlı" if r["anlamli_fark"] else "değil"] for r in st["mcnemar"]][:12]
            fig.text(0.07, 0.66, "McNemar testi (p < 0,05 → anlamlı fark)", fontsize=10, weight="bold")
            _table(fig, [0.07, 0.36, 0.86, 0.28], ["Model A", "Model B", "χ²", "p", "Sonuç"], rows, 7)
            if st.get("img"):
                _image(fig, [0.1, 0.03, 0.8, 0.3], artifacts / "statistics" / st["img"])
            pdf.savefig(fig)
            plt.close(fig)

        # ---- Sayfa 4: uyarı özeti
        s = db.stats(minutes=24 * 60)
        fig = _page(pdf, "Son 24 Saat — Tespit ve Uyarı Özeti")
        fig.text(0.07, 0.9, f"İncelenen akış: {s['total']:,}   ·   Saldırı: {s['attacks']:,}   ·   "
                 f"Açık uyarı: {s['unacknowledged_alerts']}   ·   Engelli IP: {s['blocked_ips']}",
                 fontsize=9)
        _table(fig, [0.07, 0.62, 0.4, 0.25], ["Saldırı türü", "Adet"],
               [[k, str(v)] for k, v in s["by_category"].items()][:15])
        _table(fig, [0.53, 0.62, 0.4, 0.25], ["Kaynak IP", "Saldırı"],
               [[r["ip"], str(r["n"])] for r in s["top_sources"]])
        alerts = db.list_alerts(limit=25)
        _table(fig, [0.07, 0.05, 0.86, 0.52], ["Zaman", "Önem", "Tür", "Kaynak", "Mesaj"],
               [[a["ts"].replace("T", " ")[5:], a["severity"], a["attack_cat"] or "", a["src_ip"] or "",
                 (a["message"] or "")[:70]] for a in alerts], 6.5)
        pdf.savefig(fig)
        plt.close(fig)
    return buf.getvalue()
