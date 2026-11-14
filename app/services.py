"""Uygulama genelinde paylaşılan servisler (dedektör, önleme, akış)."""
from __future__ import annotations

import logging
import threading

from ids.db import Database
from ids.detector import Detector
from ids.logscan import LogWatcher
from ids.netcap import LiveMonitor
from ids.notify import Notifier
from ids.prevention import PreventionEngine
from ids.stream import StreamSimulator

log = logging.getLogger(__name__)


class Services:
    def __init__(self, cfg: dict, db: Database):
        self.cfg = cfg
        self.db = db
        self.notifier = Notifier(cfg.get("notifications", {}))
        self.load_notify_settings()
        self.engine = PreventionEngine(db, cfg["prevention"], self.notifier)
        self._detector: Detector | None = None
        self._stream: StreamSimulator | None = None
        self._lock = threading.Lock()
        self.load_error: str | None = None
        self._live: LiveMonitor | None = None
        self.training = TrainingJob()
        self.log_watcher: LogWatcher | None = None
        files = (cfg.get("live", {}) or {}).get("log_files") or []
        if files:
            self.log_watcher = LogWatcher(files, self.handle_log_finding, cfg.get("logs", {}))
            self.log_watcher.start()
            log.info("Log izleme başladı: %s", ", ".join(files))

    def load_notify_settings(self):
        """Arayüzden kaydedilen bildirim ayarlarını uygular (ilk açılışta kanal adı üretilir)."""
        topic = self.db.get_setting("notify.ntfy_topic", "")
        if not topic:
            topic = Notifier.new_topic()
            self.db.set_setting("notify.ntfy_topic", topic)
        self.notifier.apply_settings(
            windows=bool(self.db.get_setting("notify.windows", False)),
            ntfy=bool(self.db.get_setting("notify.ntfy", False)), topic=topic,
            win_brand=bool(self.db.get_setting("notify.win_brand", True)),
            min_severity=self.db.get_setting("notify.min_severity",
                                             self.cfg.get("notifications", {}).get("min_severity", "orta")))

    def autostart(self, delay: float = 3.0):
        """Uygulama açılışında: modeli önceden yükler ve ayar açıksa canlı izlemeyi başlatır."""
        def run():
            import time
            time.sleep(delay)
            _ = self.detector                       # ilk açılışta model yükleme gecikmesini öne al
            if self.db.get_setting("live.autostart", False):
                iface = self.db.get_setting("live.iface", "") or None
                if self.live.start(iface):
                    log.info("Canlı ağ izleme otomatik başlatıldı: %s", self.live.iface)
                    self.db.audit("sistem", "canlı ağ: otomatik başlatıldı", str(self.live.iface))
                else:
                    log.warning("Canlı ağ izleme otomatik başlatılamadı: %s", self.live.error)
        threading.Thread(target=run, daemon=True, name="otomatik-baslat").start()

    def handle_log_finding(self, finding, filename: str = ""):
        """Log analizinden gelen bulguyu veritabanına yazar ve önleme modülüne iletir."""
        row = finding.as_detection(filename)
        det_id = self.db.add_detections([row])[0]
        return self.engine.handle(det_id, row)

    @property
    def live(self) -> LiveMonitor:
        """Gerçek Ağ Modu servisi (ilk kullanımda oluşturulur)."""
        if self._live is None:
            self._live = LiveMonitor(self.cfg, self.db, lambda: self.detector, self.engine)
        return self._live

    @property
    def live_running(self) -> bool:
        return bool(self._live and self._live.running)

    @property
    def detector(self) -> Detector | None:
        """Dedektörü ilk ihtiyaçta yükler; model yoksa None döner."""
        with self._lock:
            if self._detector is None:
                try:
                    self._detector = Detector(
                        self.cfg["app"]["artifacts_dir"],
                        self.db.get_setting("detection.active_model", "ensemble"),
                        float(self.db.get_setting("detection.threshold", 0.5)))
                    self.load_error = None
                except Exception as e:
                    self.load_error = str(e)
                    log.error("Dedektör yüklenemedi: %s", e)
            return self._detector

    def reload_detector(self):
        running = self.stream_running
        if running:
            self._stream.stop()
        with self._lock:
            self._detector = None
            self._stream = None
        _ = self.detector
        if running:
            self.start_stream()

    def apply_threshold(self, thr: float):
        if self._detector:
            self._detector.threshold = thr

    @property
    def stream_running(self) -> bool:
        return bool(self._stream and self._stream.running)

    @property
    def stream_proc_ms(self) -> float | None:
        return self._stream.avg_proc_ms if self._stream else None

    @property
    def stream_processed(self) -> int:
        return self._stream.processed if self._stream else 0

    def start_stream(self) -> bool:
        det = self.detector
        if det is None:
            return False
        if self._stream is None:
            self._stream = StreamSimulator(self.cfg, self.db, det, self.engine)
        self._stream.start()
        return True

    def stop_stream(self):
        if self._stream:
            self._stream.stop()


class TrainingJob:
    """Yönetici panelinden başlatılan arka plan eğitimi (model güncelleme mekanizması)."""

    def __init__(self):
        from collections import deque
        self.thread: threading.Thread | None = None
        self.lines: deque = deque(maxlen=60)
        self.state = "boşta"            # boşta | çalışıyor | tamamlandı | hata
        self.started = self.finished = None
        self.summary: list[dict] = []

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def status(self) -> dict:
        return {"state": self.state, "running": self.running, "started": self.started,
                "finished": self.finished, "log": list(self.lines), "summary": self.summary}

    def start(self, cfg: dict, tasks: list[str], models: list[str] | None, on_done=None) -> bool:
        if self.running:
            return False
        import copy
        from datetime import datetime
        self.lines.clear()
        self.summary = []
        self.state, self.started, self.finished = "çalışıyor", datetime.now().strftime("%H:%M:%S"), None
        cfg = copy.deepcopy(cfg)

        class _H(logging.Handler):
            def __init__(h):
                super().__init__()
                h.setFormatter(logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S"))

            def emit(h, record):
                self.lines.append(h.format(record))

        def run():
            from ids.training import run_training
            handler = _H()
            root = logging.getLogger()
            root.addHandler(handler)
            try:
                for t in tasks:
                    self.lines.append(f"===== Görev: {t} =====")
                    res = run_training(cfg, only=models or None, task=t)
                    self.summary += [{"task": t, "model": r["model"], "accuracy": r["accuracy"],
                                      "f1": r["f1"], "roc_auc": r["roc_auc"]} for r in res]
                self.state = "tamamlandı"
                if on_done:
                    on_done()
            except Exception as e:
                log.exception("Eğitim hatası")
                self.lines.append(f"HATA: {e}")
                self.state = "hata"
            finally:
                from datetime import datetime as _dt
                self.finished = _dt.now().strftime("%H:%M:%S")
                root.removeHandler(handler)

        self.thread = threading.Thread(target=run, name="egitim", daemon=True)
        self.thread.start()
        return True
