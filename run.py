"""Web arayüzünü başlatır:  python run.py   →  http://127.0.0.1:5000

Masaüstü uygulaması olarak (scripts/masaustu.py ile kurulduğunda) konsolsuz
``pythonw.exe`` ile arka planda çalışır; bu durumda çıktılar
data/logs/zeki-ids.log dosyasına yazılır.
"""
import os
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

# Konsolsuz çalışma (pythonw): stdout/stderr yok → günlük dosyasına yönlendir
if sys.stdout is None or sys.stderr is None:
    log_dir = ROOT / "data" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    _f = open(log_dir / "zeki-ids.log", "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stdout or _f
    sys.stderr = sys.stderr or _f


def _already_running(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


from app import create_app  # noqa: E402

app = create_app()

if __name__ == "__main__":
    cfg = app.config["IDS"]["app"]
    host, port = cfg.get("host", "127.0.0.1"), int(cfg.get("port", 5000))
    if _already_running("127.0.0.1" if host in ("0.0.0.0", "") else host, port):
        print(f"Zeki IDS zaten çalışıyor: http://127.0.0.1:{port}")
        sys.exit(0)
    app.extensions["ids"].autostart()
    print(f"Zeki IDS çalışıyor → http://127.0.0.1:{port}  (durdurmak için Ctrl + C)")
    # use_reloader=False: arka plandaki akış iş parçacığının iki kez başlamasını önler
    app.run(host=host, port=port, debug=False, use_reloader=False, threaded=True)
