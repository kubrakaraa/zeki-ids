"""Nihai Karar Motoru (Final Decision Engine).

Sistem mimarisindeki son katman. Üç çalışma modu (Dataset Intelligence,
Simulated Live, Real Network) aynı karar motorunu kullanır; yalnızca veri
kaynağı değişir.

Girdiler (her akış için):
    1. Kural tabanlı tespit   → RuleHit (imza eşleşmesi) veya yok
    2. YZ tabanlı tespit      → denetimli modelin saldırı olasılığı ve türü
                                 (8 modelden arayüzde seçilen aktif model)
    3. Ensemble oylama        → XGBoost, MLP ve CNN-LSTM'in soft-voting birleşimi
                                 (varsayılan aktif model; YZ olasılığı oylamanın sonucudur)
    4. Anomali skoru          → yalnızca Real Network modunda; ağın öğrenilmiş
                                 normal trafiğinden sapma (Isolation Forest)

Karar kuralı:
    * Kural eşleşmesi varsa → SALDIRI (imza kesin ve açıklanabilirdir).
    * Kural yoksa:
        - dataset / simulated : YZ olasılığı ≥ eşik → SALDIRI
        - real network        : anomali ≥ eşik VE (require_ml_agreement ise) YZ ≥ eşik;
                                istemcinin başlattığı şifreli web oturumlarında yalnızca
                                kurallar uyarı üretir (alan kayması kaynaklı yanlış alarm önlemi)
    * Risk skoru = mevcut bileşenlerin ağırlıklı ortalaması (config: decision.weights);
      kural yalnızca tetiklendiğinde hesaba katılır (pozitif kanıt).
    * Önem derecesi saldırı türü ve risk skorundan hesaplanır.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .detector import severity_for
from .rules import RuleEngine, RuleHit, parse_port

DEFAULT_WEIGHTS = {"rule": 0.5, "ai": 0.35, "anomaly": 0.15}


@dataclass
class Decision:
    is_attack: bool
    attack_cat: str
    severity: str | None
    risk: float                       # 0–1 nihai risk skoru
    method: str                       # "kural", "YZ", "kural+YZ", "YZ+anomali" ...
    votes: dict = field(default_factory=dict)
    no_block: bool = False            # otomatik IP engellemeye izin verilmez
    block_weight: int = 1             # engelleme sayacına eklenecek ağırlık
    detail: str | None = None

    def label(self, model_name: str | None = None) -> str:
        """Veritabanındaki 'model' sütunu için okunabilir açıklama."""
        parts = []
        for k, v in self.votes.items():
            if v is None:
                continue
            parts.append(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}")
        name = f" [{model_name}]" if model_name else ""
        return f"{self.method}{name}: " + ", ".join(parts)


class FinalDecisionEngine:
    def __init__(self, cfg: dict | None = None, mode: str = "simulated"):
        cfg = cfg or {}
        self.mode = mode                       # dataset | simulated | live
        self.weights = {**DEFAULT_WEIGHTS, **cfg.get("weights", {})}
        self.ai_threshold = float(cfg.get("ai_threshold", 0.5))
        self.anomaly_threshold = float(cfg.get("anomaly_threshold", 0.5))
        self.require_agreement = bool(cfg.get("require_ml_agreement", True))

    def _risk(self, rule: float | None, ai: float | None, anomaly: float | None) -> float:
        comps = {"rule": rule, "ai": ai, "anomaly": anomaly}
        num = sum(self.weights[k] * v for k, v in comps.items() if v is not None)
        den = sum(self.weights[k] for k, v in comps.items() if v is not None)
        return num / den if den else 0.0

    def decide(self, ai_prob: float | None = None, ai_cat: str | None = None,
               rule_hit: RuleHit | None = None, anomaly: float | None = None,
               trusted_session: bool = False) -> Decision:
        """``trusted_session``: canlı ağda istemcinin başlattığı şifreli web oturumu
        (ör. yerel geçici port ↔ uzak 443). Bu oturumlarda yalnızca YZ/anomali kararı
        uyarı üretmez — UNSW-NB15 modern HTTPS/QUIC trafiğini tanımadığı için (alan
        kayması) yanlış alarm kaynağıdır. Kural motoru bu oturumlarda da çalışır."""
        rule_v = 1.0 if rule_hit else None   # kural yalnızca pozitif kanıttır
        votes = {"kural": rule_hit.rule if rule_hit else 0, "YZ": ai_prob, "anomali": anomaly}
        risk = self._risk(rule_v, ai_prob, anomaly)
        ai_says = ai_prob is not None and ai_prob >= self.ai_threshold

        if rule_hit:
            method = "kural+YZ" if ai_says else "kural"
            risk = max(risk, 0.9)
            return Decision(True, rule_hit.category, rule_hit.severity, round(risk, 4), method,
                            votes, no_block=False,
                            block_weight=99 if rule_hit.severity in ("kritik", "yüksek") else 1,
                            detail=f"{rule_hit.rule}: {rule_hit.detail}")

        if self.mode == "live":
            an_says = anomaly is not None and anomaly >= self.anomaly_threshold
            attack = an_says and (ai_says or not self.require_agreement)
            method = "YZ+anomali" if attack and ai_says else ("anomali" if attack else "YZ")
            if attack and trusted_session:
                attack, method = False, "YZ+anomali (güvenilir web oturumu → bastırıldı)"
            # Canlı ağda YZ kararları tek başına IP engellemez (alan kayması riski)
            no_block = True
        else:
            attack = ai_says
            method = "YZ"
            no_block = False

        if not attack:
            return Decision(False, "Normal", None, round(risk, 4), method, votes, no_block)
        cat = ai_cat if (ai_cat and ai_cat != "Normal" and ai_says) else "Anomali"
        sev = ("orta" if risk >= 0.9 else "düşük") if cat == "Anomali" else severity_for(cat, risk)
        return Decision(True, cat, sev, round(risk, 4), method, votes, no_block)

    def decide_rule_event(self, hit: RuleHit) -> Decision:
        """Akışa bağlı olmayan kural olayları (ör. paket düzeyinde SYN flood)."""
        return self.decide(ai_prob=None, rule_hit=hit)


def decide_dataframe(df, ai_res, rules_cfg: dict | None = None, decision_cfg: dict | None = None,
                     mode: str = "dataset") -> list[Decision]:
    """Bir akış tablosunu (UNSW biçimi) Nihai Karar Motoru'ndan geçirir.

    ``ai_res``: Detector.analyze() çıktısı. IP/port sütunları (srcip, dstip, dsport) varsa
    kural motoru da çalışır; ``stime`` varsa zaman damgası olarak kullanılır.
    """
    lower = {str(c).lower().strip(): c for c in df.columns}
    rules = RuleEngine(rules_cfg or {})
    engine = FinalDecisionEngine(decision_cfg or {}, mode=mode)
    has_net = all(k in lower for k in ("srcip", "dstip", "dsport"))
    out = []
    for i, r in enumerate(ai_res.itertuples()):
        hit = None
        if has_net:
            row = df.iloc[i]
            try:
                ts = float(row[lower["stime"]]) if "stime" in lower else i * 0.05
            except (TypeError, ValueError):
                ts = i * 0.05
            dport = parse_port(row[lower["dsport"]])
            if dport is not None:
                proto = str(row[lower["proto"]]) if "proto" in lower else ""
                hits = rules.observe_connection(ts, str(row[lower["srcip"]]), str(row[lower["dstip"]]),
                                                dport, proto, syn=proto == "tcp")
                hit = hits[0] if hits else None
        out.append(engine.decide(ai_prob=float(r.probability), ai_cat=r.attack_cat, rule_hit=hit))
    return out
