"""Log analizi ve REST API testleri."""
import re
from pathlib import Path

import pytest

from ids.logscan import LogScanner

ROOT = Path(__file__).resolve().parents[1]


def test_ssh_bruteforce_and_success_after_fail():
    s = LogScanner({"ssh_fail_count": 5})
    lines = [f"Oct  9 10:05:{i:02d} h sshd[1]: Failed password for root from 1.2.3.4 port 22 ssh2"
             for i in range(6)]
    lines.append("Oct  9 10:05:30 h sshd[1]: Accepted password for root from 1.2.3.4 port 22 ssh2")
    lines.append("Oct  9 10:06:00 h sshd[1]: Accepted publickey for ali from 10.0.0.2 port 22 ssh2")
    rules = [f.rule for f in s.scan_text("\n".join(lines))]
    assert rules == ["SSH-BruteForce", "SSH-BasariliBruteForce"]


def test_web_attacks_detected_and_normal_clean():
    s = LogScanner()
    base = '9.9.9.9 - - [09/Oct/2026:11:00:00 +0300] "GET {} HTTP/1.1" 200 10 "-" "Mozilla/5.0"'
    assert s.scan_text(base.format("/urun/12?renk=mavi")) == []
    cats = {f.attack_cat for p in ["/a?id=1%20UNION%20SELECT%20a", "/a?q=<script>x</script>",
                                   "/a?f=../../etc/passwd", "/a?h=1;whoami"]
            for f in s.scan_text(base.format(p))}
    assert cats == {"SQLEnjeksiyonu", "XSS", "DizinGezinme", "KomutEnjeksiyonu"}


def test_sample_logs():
    d = ROOT / "data/raw/ornek_loglar"
    if not d.exists():
        pytest.skip("örnek loglar yok")
    w = LogScanner().scan_text((d / "windows_guvenlik.csv").read_text())
    assert w and w[0].rule == "Windows-4625" and w[0].src_ip == "10.0.0.66"


@pytest.fixture()
def client(tmp_path):
    from app import create_app
    from ids.config import load_config
    cfg = load_config()
    a = create_app(overrides={"app": {**cfg["app"], "db_path": str(tmp_path / "a.db"),
                                      "artifacts_dir": str(tmp_path / "art"),
                                      "force_password_change": False, "api_key": "test-anahtar"}})
    return a.test_client()


def test_api_requires_key(client):
    assert client.get("/api/v1/durum").status_code == 401
    assert client.get("/api/v1/durum", headers={"X-API-Key": "yanlis"}).status_code == 401
    r = client.get("/api/v1/durum", headers={"X-API-Key": "test-anahtar"})
    assert r.status_code == 200 and r.get_json()["calisiyor"] is True
    # API'de CSRF gerekmez; model yoksa 503 döner
    r = client.post("/api/v1/tahmin", json={"akislar": [{"dur": 1}]}, headers={"X-API-Key": "test-anahtar"})
    assert r.status_code == 503


def test_log_upload_creates_alerts(client):
    import io
    page = client.get("/giris").get_data(as_text=True)
    tok = re.search(r'name="_csrf" value="([^"]+)"', page).group(1)
    client.post("/giris", data={"username": "admin", "password": "admin123", "_csrf": tok})
    text = "\n".join(f"Oct  9 10:05:{i:02d} h sshd[1]: Failed password for root from 5.6.7.8 port 22"
                     for i in range(8))
    r = client.post("/analiz/log", data={"logfile": (io.BytesIO(text.encode()), "auth.log"),
                                         "save": "1", "_csrf": tok}, content_type="multipart/form-data")
    html = r.get_data(as_text=True)
    assert r.status_code == 200 and "SSH-BruteForce" in html
    r = client.get("/api/v1/uyarilar", headers={"X-API-Key": "test-anahtar"})
    assert any(a["src_ip"] == "5.6.7.8" for a in r.get_json()["uyarilar"])
