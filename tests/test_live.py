"""Gerçek Ağ Modu testleri — scapy gerektirmez (sahte paketlerle)."""
from ids.flows import ConnectionHistory, FlowTable, Packet, featurize
from ids.rules import RuleEngine

ME, GW = "192.168.1.10", "192.168.1.1"


def _tcp_session(t, sport):
    return [Packet(t, ME, "1.1.1.1", sport, 80, "tcp", 60, 128, "S", 64240, 100),
            Packet(t + .02, "1.1.1.1", ME, 80, sport, "tcp", 60, 57, "SA", 65535, 900),
            Packet(t + .03, ME, "1.1.1.1", sport, 80, "tcp", 52, 128, "A", 64240, 101),
            Packet(t + .04, ME, "1.1.1.1", sport, 80, "tcp", 300, 128, "PA", 64240, 101, 248, b"GET / HT"),
            Packet(t + .10, "1.1.1.1", ME, 80, sport, "tcp", 1500, 57, "PA", 65535, 901, 1448),
            Packet(t + .20, ME, "1.1.1.1", sport, 80, "tcp", 52, 128, "FA", 64240, 349)]


def test_flow_features_match_unsw_schema():
    ft, hist = FlowTable(), ConnectionHistory()
    for p in _tcp_session(10.0, 40000):
        ft.add(p)
    (flow,) = ft.expire(20.0)
    f = featurize(flow, hist)
    assert f["proto"] == "tcp" and f["service"] == "http" and f["state"] == "FIN"
    assert f["spkts"] == 4 and f["dpkts"] == 2 and f["sbytes"] == 464
    assert f["sttl"] == 128 and f["dttl"] == 57 and f["trans_depth"] == 1
    assert abs(f["synack"] - 0.02) < 1e-9 and abs(f["tcprtt"] - 0.03) < 1e-9
    assert abs(f["rate"] - (4 + 2 - 1) / 0.2) < 1e-6
    assert f["ct_src_ltm"] == 1


def test_portscan_and_bruteforce_rules():
    r = RuleEngine({"cooldown": 60})
    hits = []
    for port in range(1, 40):
        hits += r.observe_packet(Packet(100 + port * .01, "203.0.113.5", ME, 5555, port, "tcp", 44, 50, "S"))
    assert [h.rule for h in hits] == ["PortScan"]  # bekleme süresi sayesinde tek uyarı
    hits = []
    for k in range(12):
        hits += r.observe_packet(Packet(200 + k, "198.51.100.3", ME, 60000 + k, 22, "tcp", 60, 50, "S"))
    assert any(h.rule == "BruteForce" for h in hits)


def test_normal_browsing_triggers_no_rule():
    r = RuleEngine()
    hits = []
    for k in range(300):  # çok sayıda farklı siteye HTTPS + DNS + mDNS
        hits += r.observe_packet(Packet(k * .05, ME, f"142.250.{k % 250}.{k % 7}", 40000 + k, 443, "tcp", 60, 128, "S"))
        hits += r.observe_packet(Packet(k * .05, ME, GW, 50000 + k, 53, "udp", 70, 128))
        hits += r.observe_packet(Packet(k * .05, ME, "224.0.0.251", 5353, 5353, "udp", 90, 255))
    assert hits == []


def test_final_decision_engine_modes():
    from ids.decision import FinalDecisionEngine
    from ids.rules import RuleHit
    hit = RuleHit(0, "SynFlood", "DoS", "kritik", "1.2.3.4", "5.6.7.8", "200 SYN", 200)
    sim = FinalDecisionEngine(mode="simulated")
    assert sim.decide(ai_prob=0.1, rule_hit=hit).method == "kural"          # kural tek başına yeter
    assert sim.decide(ai_prob=0.95, ai_cat="Exploits").attack_cat == "Exploits"
    assert not sim.decide(ai_prob=0.2, ai_cat="Normal").is_attack
    live = FinalDecisionEngine(mode="live")
    assert not live.decide(ai_prob=0.9, ai_cat="DoS", anomaly=None).is_attack   # öğrenme sürerken YZ karar vermez
    assert not live.decide(ai_prob=0.9, ai_cat="DoS", anomaly=0.2).is_attack    # ağ için normal → alarm yok
    d = live.decide(ai_prob=0.9, ai_cat="DoS", anomaly=0.8)
    assert d.is_attack and d.method == "YZ+anomali" and d.no_block


def test_rst_spike_rule():
    r = RuleEngine()
    hits = []
    for k in range(60):
        hits += r.observe_packet(Packet(k * 0.05, GW, ME, k + 1, 50000, "tcp", 40, 64, "RA"))
    assert [h.rule for h in hits] == ["RstSpike"] and hits[0].src == ME


def test_notifier_filters_and_cooldown(monkeypatch):
    import ids.notify as nn
    sent = []
    n = nn.Notifier({"enabled": True, "min_severity": "yüksek", "cooldown_seconds": 60})
    n.apply_settings(ntfy=True, topic="zekiids-test", min_severity="yüksek")
    monkeypatch.setattr(n, "send_now", lambda t, m: sent.append(t))

    class _T:
        def __init__(self, target, args, daemon):
            self.f, self.a = target, args

        def start(self):
            self.f(*self.a)
    monkeypatch.setattr(nn.threading, "Thread", _T)
    n.notify("orta", "a", "m", key=1)
    n.notify("yüksek", "b", "m", key=2)
    n.notify("kritik", "c", "m", key=2)
    assert sent == ["b"]


def test_dns_replies_are_not_portscan():
    """Modem/hotspot DNS yanıtları istemcinin onlarca farklı geçici portuna gider — tarama değildir."""
    eng = RuleEngine({})
    hits = []
    for i in range(60):
        hits += eng.observe_packet(Packet(ts=1000 + i * 0.1, src="172.28.139.182", dst="172.28.139.37",
                                          sport=53, dport=50000 + i, proto="udp", length=120))
        hits += eng.observe_packet(Packet(ts=1000 + i * 0.1, src="142.250.1.1", dst="172.28.139.37",
                                          sport=443, dport=60000 + i, proto="udp", length=1200))
    assert not hits
    # gerçek UDP taraması (yüksek kaynak port → düşük hedef portlar) hâlâ yakalanır
    for i in range(25):
        hits += eng.observe_packet(Packet(ts=2000 + i * 0.1, src="172.28.139.99", dst="172.28.139.37",
                                          sport=45123, dport=1 + i * 7, proto="udp", length=40))
    assert any(h.rule == "PortScan" for h in hits)


def test_trusted_web_session_suppresses_ml_only_alert():
    from ids.decision import FinalDecisionEngine
    from ids.rules import RuleHit
    live = FinalDecisionEngine(mode="live")
    d = live.decide(ai_prob=0.95, ai_cat="DoS", anomaly=0.9, trusted_session=True)
    assert not d.is_attack and "bastırıldı" in d.method
    hit = RuleHit(0, "SynFlood", "DoS", "kritik", "1.2.3.4", "5.6.7.8", "200 SYN", 200)
    assert live.decide(ai_prob=0.1, rule_hit=hit, trusted_session=True).is_attack   # kural yine çalışır


def test_live_config_yaml_is_valid():
    from ids.config import load_config
    lc = load_config()["live"]
    assert lc["supervised_threshold"] >= 0.5 and 443 in lc["trusted_service_ports"]


def test_multicast_flows_are_trusted():
    from ids.netcap import LiveMonitor
    m = LiveMonitor.__new__(LiveMonitor)
    m.trusted_ports = {443}
    assert m._trusted({"dstip": "ff02::fb", "sport": 5353, "dsport": 5353})
    assert m._trusted({"dstip": "239.255.255.250", "sport": 50000, "dsport": 1900})
    assert m._trusted({"dstip": "142.250.1.1", "sport": 51000, "dsport": 443})
    assert not m._trusted({"dstip": "172.28.139.37", "sport": 40000, "dsport": 4444})


def test_flows_of_a_portscan_are_marked_as_attack():
    import time as _t
    from ids.netcap import LiveMonitor
    from ids.rules import RuleHit
    m = LiveMonitor.__new__(LiveMonitor)
    m.hit_link_seconds = 60
    hit = RuleHit(0, "PortScan", "Reconnaissance", "orta", "172.28.139.37", "172.28.139.182", "20 port", 20)
    m._hit_pairs = {(hit.src, hit.dst): (_t.time(), hit)}
    assert m._linked_hit({"srcip": "172.28.139.37", "dstip": "172.28.139.182"}) is hit
    assert m._linked_hit({"srcip": "172.28.139.182", "dstip": "172.28.139.37"}) is hit
    assert m._linked_hit({"srcip": "172.28.139.37", "dstip": "8.8.8.8"}) is None
    assert m._linked_hit({"srcip": "172.28.139.37", "dstip": "172.28.139.182",
                          "sport": 50000, "dsport": 53}) is None          # DNS sorgusu bağlanmaz


def test_target_reply_is_not_listed_as_attack_source(tmp_path):
    """Port taramasında hedefin (ör. telefonun) RST yanıtları saldırgan yönünde kaydedilmeli."""
    import time as _t
    from collections import deque
    from ids.db import Database
    from ids.decision import FinalDecisionEngine
    from ids.netcap import LiveMonitor
    from ids.prevention import PreventionEngine
    from ids.rules import RuleHit
    attacker, target = "10.107.33.37", "10.107.33.125"
    m = LiveMonitor.__new__(LiveMonitor)
    m.db = Database(tmp_path / "t.db")
    m.engine = PreventionEngine(m.db, {"execute_firewall": False})
    m.decision = FinalDecisionEngine({}, mode="live")
    m.baseline = type("B", (), {"ready": True, "learn": lambda self, df: None, "score": lambda self, df: None})()
    m.get_detector = lambda: None
    m.trusted_ports, m.hit_link_seconds, m.ai_alerts, m.proc_ms = set(), 60, 0, deque(maxlen=50)
    hit = RuleHit(0, "PortScan", "Reconnaissance", "orta", attacker, target, "15 port", 15)
    m._hit_pairs = {(attacker, target): (_t.time(), hit)}
    base = {"proto": "tcp", "service": "-", "state": "RST"}
    m._process_flows([dict(base, srcip=attacker, dstip=target, sport=50001, dsport=22),
                      dict(base, srcip=target, dstip=attacker, sport=23, dsport=50002)])   # hedefin yanıtı
    srcs = {r["ip"] for r in m.db.stats(minutes=60)["top_sources"]}
    assert srcs == {attacker}


def test_live_counters_reset():
    from collections import defaultdict, deque
    from ids.netcap import LiveMonitor
    m = LiveMonitor.__new__(LiveMonitor)
    m.packets, m.flows_done, m.ai_alerts = 500, 40, 2
    m._pps, m.recent_hits, m.proc_ms = deque([3.0]), deque(["x"]), deque([1.0])
    m.rules = type("R", (), {"hit_counts": defaultdict(int, {"PortScan": 1})})()
    m.reset_counters()
    assert m.packets == m.flows_done == m.ai_alerts == 0
    assert not m.recent_hits and not m.rules.hit_counts


def test_notifier_windows_ntfy_sources_and_ratelimit(monkeypatch):
    import json as _j
    import ids.notify as nn
    n = nn.Notifier({"min_severity": "orta", "cooldown_seconds": 0, "max_per_minute": 2})
    assert not n.enabled and n.channels == []
    topic = nn.Notifier.new_topic()
    assert topic.startswith("zekiids-") and len(topic) == 18
    n.apply_settings(windows=False, ntfy=True, topic=topic, min_severity="orta")
    assert n.enabled and n.channels == ["telefon"]
    sent = []

    class _R:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False
    monkeypatch.setattr(nn.urllib.request, "urlopen",
                        lambda req, timeout=10: sent.append(_j.loads(req.data)) or _R())

    class _T:
        def __init__(self, target, args, daemon): self.f, self.a = target, args
        def start(self): self.f(*self.a)
    monkeypatch.setattr(nn.threading, "Thread", _T)
    n.notify("orta", "PortScan", "tarama", key=1, source="stream")   # simülasyon → bildirilmez
    n.notify("orta", "PortScan ç", "tarama ğ", key=2, source="live")
    n.notify("yüksek", "B", "m", key=3, source="live")
    n.notify("kritik", "C", "m", key=4, source="live")                # dakikalık sınır (2)
    assert [s["title"] for s in sent] == ["PortScan ç", "B"]
    assert sent[0]["topic"] == topic and sent[0]["message"] == "tarama ğ"


def test_notify_settings_page(tmp_path):
    from app import create_app
    from ids.config import load_config
    import re as _re
    cfg = load_config()
    a = create_app(overrides={"app": {**cfg["app"], "db_path": str(tmp_path / "n.db"),
                                      "artifacts_dir": str(tmp_path / "art"), "force_password_change": False}})
    c = a.test_client()
    page = c.get("/giris").get_data(as_text=True)
    tok = _re.search(r'name="_csrf" value="([^"]+)"', page).group(1)
    c.post("/giris", data={"username": "admin", "password": "admin123", "_csrf": tok})
    html = c.get("/ayarlar").get_data(as_text=True)
    topic = _re.search(r'name="ntfy_topic"[^>]*value="([^"]+)"', html).group(1)
    assert topic.startswith("zekiids-") and "ntfy" in html
    c.post("/ayarlar/bildirim", data={"ntfy": "1", "ntfy_topic": topic, "min_severity": "yüksek", "_csrf": tok})
    n = a.extensions["ids"].notifier
    assert n.ntfy and n.ntfy_topic == topic and n.min_rank == 3
    r = c.post("/ayarlar/bildirim", data={"ntfy_topic": "kötü ad!", "_csrf": tok}, follow_redirects=True)
    assert "yalnızca harf" in r.get_data(as_text=True)
