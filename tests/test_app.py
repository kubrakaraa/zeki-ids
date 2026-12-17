"""Web arayüzü testleri: giriş, rol yetkileri, dosya analizi."""
import io
import re

import pytest

from ids.config import load_config
from ids.training import run_training


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ids")
    cfg = load_config()
    cfg["dataset"]["name"] = "synthetic"
    cfg["app"]["artifacts_dir"] = str(tmp / "artifacts")
    cfg["app"]["db_path"] = str(tmp / "test.db")
    cfg["app"]["force_password_change"] = False
    for m in cfg["models"].values():
        m["enabled"] = False
    cfg["models"]["decision_tree"]["enabled"] = True
    cfg["models"]["random_forest"].update(enabled=True, n_estimators=20)
    cfg["models"]["ensemble"]["enabled"] = True
    run_training(cfg, task="binary")

    from app import create_app
    a = create_app(overrides={"app": cfg["app"], "dataset": cfg["dataset"]})
    a.config.update(TESTING=True)
    return a


def login(client, user, pw):
    page = client.get("/giris").get_data(as_text=True)
    token = re.search(r'name="_csrf" value="([^"]+)"', page).group(1)
    client.post("/giris", data={"username": user, "password": pw, "_csrf": token})
    return token


def test_login_required(app):
    assert app.test_client().get("/").status_code == 302


def test_observer_cannot_open_admin_pages(app):
    c = app.test_client()
    login(c, "gozlemci", "gozlemci123")
    assert c.get("/").status_code == 200
    assert c.get("/uyarilar").status_code == 200
    assert c.get("/raporlar").status_code == 200
    for url in ["/ayarlar", "/analiz", "/kullanicilar", "/engelliler", "/tespitler"]:
        assert c.get(url).status_code == 403, url


def test_csrf_required(app):
    c = app.test_client()
    login(c, "admin", "admin123")
    assert c.post("/akis/durdur").status_code == 400


def test_admin_file_analysis(app):
    from ids.synthetic import make_synthetic_unsw
    c = app.test_client()
    token = login(c, "admin", "admin123")
    df = make_synthetic_unsw(300, seed=5)
    df.insert(0, "srcip", "203.0.113.77")
    buf = io.BytesIO(df.to_csv(index=False).encode())
    r = c.post("/analiz", data={"file": (buf, "deneme.csv"), "save": "1", "_csrf": token},
               content_type="multipart/form-data")
    html = r.get_data(as_text=True)
    assert r.status_code == 200 and "Doğruluk" in html
    stats = c.get("/api/stats").get_json()
    assert stats["total"] >= 300 and stats["attacks"] > 0
    assert stats["blocked_ips"] >= 1  # aynı saldırgan IP'den çok sayıda saldırı → engellendi


def test_forced_password_change_and_lockout(tmp_path):
    from app import create_app
    from ids.config import load_config
    cfg = load_config()
    a = create_app(overrides={"app": {**cfg["app"], "db_path": str(tmp_path / "s.db"),
                                      "artifacts_dir": str(tmp_path / "art"),
                                      "force_password_change": True}})
    c = a.test_client()
    token = login(c, "admin", "admin123")
    r = c.get("/")
    assert r.status_code == 302 and "/sifre-degistir" in r.headers["Location"]
    r = c.post("/sifre-degistir", data={"current": "admin123", "new": "kisa", "new2": "kisa",
                                        "_csrf": token}, follow_redirects=True)
    assert "en az 8" in r.get_data(as_text=True)
    c.post("/sifre-degistir", data={"current": "admin123", "new": "Guclu2026x", "new2": "Guclu2026x",
                                    "_csrf": token})
    assert c.get("/").status_code == 200
    # hatalı giriş kilidi
    d = a.test_client()
    page = d.get("/giris").get_data(as_text=True)
    tok = re.search(r'name="_csrf" value="([^"]+)"', page).group(1)
    codes = [d.post("/giris", data={"username": "gozlemci", "password": "yanlis", "_csrf": tok}).status_code
             for _ in range(6)]
    assert codes[-1] == 429
    r = d.post("/giris", data={"username": "gozlemci", "password": "gozlemci123", "_csrf": tok})
    assert r.status_code == 429          # doğru şifre de kilit süresince reddedilir


def test_api_predict_with_model(app):
    from app.api import api_key
    from ids.synthetic import make_synthetic_unsw
    key = api_key(app.config["IDS"])
    df = make_synthetic_unsw(50, seed=9)
    flows = df.drop(columns=[c for c in ["label", "attack_cat"] if c in df.columns]).to_dict("records")
    r = app.test_client().post("/api/v1/tahmin", json={"akislar": flows}, headers={"X-API-Key": key})
    body = r.get_json()
    assert r.status_code == 200 and body["toplam"] == 50 and 0 < body["saldiri"] < 50


def test_desktop_launcher_files(tmp_path):
    from scripts.masaustu import make_icon, write_scripts
    ico = make_icon(tmp_path / "z.ico")
    assert ico.stat().st_size > 1000
    bg, op = write_scripts(tmp_path)
    b = bg.read_text(encoding="utf-16")
    o = open(op, encoding="utf-16", newline="").read()
    assert "pythonw.exe" in b and "run.py" in b and ", 0, False" in b      # konsolsuz
    assert "msedge --app=" in o and "SunucuHazir" in o and "\r\n" in o


def test_live_autostart_setting(tmp_path, monkeypatch):
    from app import create_app
    from ids.config import load_config
    cfg = load_config()
    a = create_app(overrides={"app": {**cfg["app"], "db_path": str(tmp_path / "x.db"),
                                      "artifacts_dir": str(tmp_path / "art"),
                                      "force_password_change": False}})
    s = a.extensions["ids"]
    started = []
    monkeypatch.setattr(type(s.live), "start", lambda self, iface=None: started.append(iface) or True)
    c = a.test_client()
    tok = login(c, "admin", "admin123")
    c.post("/canli-ag/otomatik", data={"autostart": "1", "iface": "Wi-Fi", "_csrf": tok})
    assert s.db.get_setting("live.autostart") in (True, 1, "1", "true", "True")
    s.autostart(delay=0)
    import time
    for _ in range(50):
        if started:
            break
        time.sleep(0.05)
    assert started == ["Wi-Fi"]


def test_alert_detail_page(app):
    from app.alert_info import parse_label
    v = parse_label("kural+YZ [ensemble]: kural=PortScan, YZ=0.93, anomali=0.80 (kural olayına bağlı: PortScan)")
    assert v["rule"] == "PortScan" and v["ai"] == 0.93 and v["anomaly"] == 0.8 and v["model"] == "ensemble"
    assert parse_label("YZ [ensemble]: kural=0, YZ=0.41, anomali=None")["rule"] is None
    db = app.extensions["ids"].db
    det = db.add_detections([{"source": "live", "src_ip": "198.51.100.9", "dst_ip": "10.0.0.5",
                              "proto": "tcp", "model": "kural [ensemble]: kural=PortScan, YZ=0.30, anomali=0.20",
                              "probability": 0.9, "is_attack": 1, "attack_cat": "Reconnaissance",
                              "severity": "orta"}])[0]
    aid = db.add_alert(det, "198.51.100.9", "orta", "Reconnaissance", "PortScan: 10.0.0.5 üzerinde 20 farklı port")
    db.create_user("izleyici2", "izleyici123", "observer")
    c = app.test_client()
    login(c, "izleyici2", "izleyici123")
    html = c.get(f"/uyarilar/{aid}").get_data(as_text=True)
    assert "Karar nasıl verildi" in html and "PortScan kuralı" in html and "Gerçek ağ" in html
    assert "🛡️ IP" not in html and "Onayla</button>" not in html          # gözlemci aksiyon göremez
    assert c.get("/uyarilar/999999").status_code == 404
    c2 = app.test_client()
    tok = login(c2, "admin", "admin123")
    assert "🛡️ IP" in c2.get(f"/uyarilar/{aid}").get_data(as_text=True)
    r = c2.post("/engelliler", data={"ip": "198.51.100.9", "minutes": "60", "next": f"/uyarilar/{aid}",
                                      "_csrf": tok})
    assert r.status_code == 302 and r.headers["Location"].endswith(f"/uyarilar/{aid}")
    assert "engelli" in c2.get(f"/uyarilar/{aid}").get_data(as_text=True)


def test_reports_shows_thesis_graphs(app):
    from pathlib import Path
    import matplotlib.pyplot as plt
    with app.app_context():
        from app import views
        tez = views._artifacts() / "tez"
    tez.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(1, 1)); fig.savefig(tez / "sekil_sinif_dagilimi_egitim.png"); plt.close(fig)
    c = app.test_client()
    login(c, "admin", "admin123")
    html = c.get("/raporlar").get_data(as_text=True)
    assert "Eğitim seti sınıf dağılımı" in html
    assert c.get("/raporlar/gorsel/tez/sekil_sinif_dagilimi_egitim.png").status_code == 200
    assert c.get("/raporlar/gorsel/baska/x.png").status_code == 404


def test_mitre_mapping():
    from app.alert_info import mitre_for
    m = mitre_for("Reconnaissance", "Reconnaissance — PortScan: 10.0.0.2 üzerinde 15 farklı port")
    assert m["id"] == "T1046" and m["url"].endswith("/T1046/")
    assert mitre_for("Reconnaissance", "HostSweep: 25 makine")["id"] == "T1018"
    assert mitre_for(None, "SSH-BasariliBruteForce: giriş")["id"] == "T1078"   # en özel kural önce
    assert mitre_for("DoS", "SynFlood: 300 SYN")["url"].endswith("/T1498/001/")
    assert mitre_for("Generic", "") is None


def test_alert_workflow_search_and_range(app):
    c = app.test_client()
    token = login(c, "admin", "admin123")
    db = app.extensions["ids"].db
    aid = db.add_alert(None, "198.51.100.23", "orta", "Reconnaissance", "PortScan: 198.51.100.9 üzerinde 15 farklı port")
    assert db.get_alert(aid)["status"] == "yeni"
    r = c.post(f"/uyarilar/{aid}/durum", data={"status": "inceleniyor", "note": "test notu", "_csrf": token})
    assert r.status_code == 302
    a = db.get_alert(aid)
    assert a["status"] == "inceleniyor" and a["note"] == "test notu" and a["acknowledged"] == 0
    c.post(f"/uyarilar/{aid}/durum", data={"status": "yanlis_alarm", "_csrf": token})
    a = db.get_alert(aid)
    assert a["status"] == "yanlis_alarm" and a["acknowledged"] == 1 and a["note"] == "test notu"
    html = c.get(f"/uyarilar/{aid}").get_data(as_text=True)
    assert "Analist iş akışı" in html and "test notu" in html and "T1046" in html
    html = c.get("/ara?q=198.51.100.23").get_data(as_text=True)
    assert "Engel durumu" in html and f"/uyarilar/{aid}" in html
    assert c.get("/ara?q=PortScan").status_code == 200
    st = c.get("/api/stats?minutes=10080").get_json()
    assert st["minutes"] == 10080 and "open_by_severity" in st
    assert c.get("/api/stats?minutes=abc").get_json()["minutes"] == 60
