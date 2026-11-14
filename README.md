# Zeki Saldırı Tespit ve Önleme Sistemi

**Bitirme Projesi · TÜBİTAK 2209-A** — Kübra Kara · Danışman: Dr. Öğr. Üyesi Erdem Erkan · Bartın Üniversitesi

Makine öğrenmesi ve derin öğrenme (hibrit **CNN-LSTM** + ağaç tabanlı modeller + **ensemble**) ile ağ
trafiğindeki saldırıları tespit eden, saldırı türünü sınıflandıran, uyarı üreten ve yüksek riskli kaynak
IP'leri otomatik olarak engelleyen; **yönetici** ve **gözlemci** arayüzlerine sahip bir prototip sistem.

---

## ⚡ Hızlı başlangıç (Windows — komut yazmadan)

Klasörde sırayla bu üç dosyaya **çift tıklayın**:

| Dosya | Ne yapar | Ne zaman |
|---|---|---|
| `1_KURULUM.bat` | Python ortamını kurar, kütüphaneleri yükler (5–15 dk) | Sadece **ilk seferde** |
| `2_EGITIM.bat` | UNSW-NB15 ile tüm modelleri eğitir, raporları üretir (20–60 dk) | İlk seferde ve kod/ayar değişince |
| `3_ARAYUZ.bat` | Web arayüzünü açar → http://127.0.0.1:5000 | Her kullanımda |

Gereken tek şey: **Python 3.11 (64-bit)** kurulu olmalı. UNSW-NB15 veri dosyaları `data/raw/` içinde hazırdır.

---

## 1. Sistem mimarisi

```
                ┌──────────────────────┐
  Ağ akışları → │ Veri Toplama Modülü  │  (UNSW-NB15, canlı akış simülatörü,      
  (CSV / canlı) │  ids/data.py         │   CSV yükleme)
                │  ids/stream.py       │
                └─────────┬────────────┘
                          ▼
                ┌──────────────────────┐
                │ Ön İşleme & Özellik  │  temizleme · One-Hot · log1p · Min-Max · SMOTE
                │  ids/preprocess.py   │
                └─────────┬────────────┘
                          ▼
   ┌──────────────────────────────────────────────────────────┐
   │ ML Tabanlı Sınıflandırma  (ids/models/)                   │
   │  Karar Ağacı · Random Forest · XGBoost · LightGBM ·       │
   │  Hibrit CNN-LSTM · Ensemble (soft voting)                 │
   │  1) İkili: Normal / Saldırı   2) Çok sınıflı: saldırı türü│
   └─────────┬────────────────────────────────────────────────┘
             ▼
   ┌──────────────────┐    ┌──────────────────────┐    ┌───────────────────────────┐
   │ Tespit           │ →  │ Önleme Modülü        │ →  │ Merkezi Veritabanı        │
   │ ids/detector.py  │    │ ids/prevention.py    │    │ ids/db.py (SQLite)        │
   │ olasılık + tür + │    │ uyarı · IP engelleme │    │ tespit · uyarı · engelli  │
   │ önem derecesi    │    │ güvenlik duvarı kuralı│   │ IP · model sonuçları ·    │
   └──────────────────┘    └──────────────────────┘    │ kullanıcılar · işlem kaydı│
                                                       └────────────┬──────────────┘
                                                                    ▼
                                         ┌──────────────────────────────────────────┐
                                         │ Web Arayüzü (app/, Flask)                 │
                                         │  Yönetici: ayarlar, raporlar, dosya analizi│
                                         │            IP engelleme, kullanıcılar      │
                                         │  Gözlemci: uyarılar ve temel raporlar      │
                                         └──────────────────────────────────────────┘
```

### TÜBİTAK iş paketleri ↔ kod

| İş paketi (öneri formu) | Karşılığı |
|---|---|
| İP1 — Veri toplama ve ön işleme | `ids/data.py`, `ids/preprocess.py`, `ids/stream.py`, `notebooks/01_veri_kesfi.ipynb` |
| İP2 — ML modellerinin geliştirilmesi | `ids/models/` (CNN-LSTM, DT, RF, XGBoost, LightGBM, Ensemble), `ids/training.py` |
| İP3 — Merkezi veritabanı | `ids/db.py` (SQLite: 7 tablo) |
| İP4 — Kullanıcı arayüzleri | `app/` (yönetici + gözlemci rolleri) |
| İP5 — Test ve istatistiksel analiz | `ids/metrics.py`, `artifacts/*/reports/`, `scripts/poisoning_experiment.py`, `tests/` |

### Literatür ↔ kod

| Kaynak | Projede nerede kullanıldı |
|---|---|
| [1] Sağıroğlu vd. (2011) Zeki saldırı tespit sistemi | Genel mimari: tespit + yanıt + yönetim arayüzü |
| [2] Sarker vd. (2020) IntruDTree | `decision_tree` modeli (temel karşılaştırma çizgisi) |
| [3] Susilo vd. (2025) Hibrit derin öğrenme | CNN + LSTM birleşimi, Conv1D katmanları |
| [4] Thaljaoui (2025) Optimize CNN-LSTM, UNSW-NB15 | `cnn_lstm` mimarisi, kernel=3, SMOTE, UNSW-NB15 seçimi |
| [5] Kumari vd. (2022) Tespit **ve önleme** şeması | `ids/prevention.py` (uyarı + engelleme) |
| [6] Jagielski vd. (2018) Zehirlenme saldırıları | `scripts/poisoning_experiment.py` (saldırı + savunma) |
| [7] Vellela vd. (2024) Ensemble teknikleri | `ensemble` modeli (F1 ağırlıklı soft voting) |
| [9] Oliveira vd. (2021) NIDS sınıflandırma | RF/MLP karşılaştırması, çok sınıflı sınıflandırma |
| [10] Wang vd. (2022) AI@NTDS | `lightgbm` (lr=0.1, num_leaves=31), özellik önemi analizi, 3 seviyeli tehdit (önem derecesi) |

---

## 2. Klasör yapısı

```
zeki-ids/
├── config.yaml              ← TÜM ayarlar (veri seti, modeller, eşikler, önleme)
├── run.py                   ← web arayüzünü başlatır
├── requirements.txt
├── ids/                     ← çekirdek paket
│   ├── data.py              ← veri seti yükleyicileri
│   ├── synthetic.py         ← deneme amaçlı sentetik veri
│   ├── preprocess.py        ← ön işleme + SMOTE
│   ├── models/              ← tree_models.py, cnn_lstm.py, ensemble.py, registry.py
│   ├── training.py          ← eğitim + değerlendirme + rapor üretimi
│   ├── metrics.py           ← metrikler ve grafikler
│   ├── detector.py          ← eğitilmiş modelle tahmin + önem derecesi
│   ├── prevention.py        ← uyarı / IP engelleme
│   ├── stream.py            ← gerçek zamanlı akış simülatörü
│   └── db.py                ← merkezi veritabanı
├── app/                     ← Flask web arayüzü (internet bağlantısı gerektirmez)
├── scripts/                 ← train, gwo_secim, statistical_analysis, simulate_stream, create_user, poisoning_experiment
├── notebooks/               ← veri keşfi (EDA) not defteri
├── tests/                   ← pytest testleri
├── data/raw/                ← veri setlerini buraya koyun
└── artifacts/               ← eğitilen modeller ve raporlar (otomatik oluşur)
```

---

## 3. Kurulum (VS Code)

### 3.1 Gerekenler
* **Python 3.11** (veya 3.12) — TensorFlow 3.13'ü her platformda desteklemeyebilir.
  Windows'ta python.org'dan kurarken **"Add python.exe to PATH"** kutusunu işaretleyin.
* **VS Code** + eklentiler: *Python*, *Pylance*, *Jupyter* (klasörü açınca VS Code bunları önerir).

### 3.2 Adımlar
1. VS Code → **File › Open Folder…** → `zeki-ids` klasörünü açın.
2. **Terminal › New Terminal** açın ve sanal ortamı oluşturun:

   **Windows (PowerShell)**
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   # "running scripts is disabled" hatası alırsanız bir kez şunu çalıştırın:
   # Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
   **macOS / Linux**
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip && pip install -r requirements.txt
   ```
3. `Ctrl+Shift+P` → **Python: Select Interpreter** → `.venv` olanı seçin.
4. Kurulumu doğrulayın: `pytest -q` (tüm testler geçmeli).

---

## 4. Veri setleri

### UNSW-NB15 (ana veri seti)
Kaggle'dan ("UNSW-NB15") veya https://research.unsw.edu.au/projects/unsw-nb15-dataset adresinden indirin.
`data/raw/` klasörüne koyun:

| Dosya | Gerekli mi? | Ne için |
|---|---|---|
| `UNSW_NB15_training-set.csv` | **Evet** | Model eğitimi/testi |
| `UNSW_NB15_testing-set.csv` | **Evet** | Model eğitimi/testi |
| `UNSW-NB15_1.csv` … `UNSW-NB15_4.csv` | İsteğe bağlı (biri yeterli, en küçüğü `_4`) | Canlı akış simülasyonunda **gerçek IP adresleri** |
| `NUSW-NB15_features.csv`, `UNSW-NB15_LIST_EVENTS.csv` | Hayır | Sütun açıklamaları / saldırı alt türleri (rapor için faydalı) |

> **Kaggle notu:** Kaggle'daki kopyada dosya adları terstir (`testing-set` 175.341 satır, `training-set`
> 82.332 satır). Resmi eğitim seti 175.341 satırlıktır. Program bunu algılayıp **otomatik düzeltir**;
> dosyaları yeniden adlandırmanız gerekmez. Dosyaların başındaki BOM karakteri de otomatik temizlenir.

**Bölme yöntemi** (`config.yaml → dataset.unsw_split` veya `--split`):
* `official` (varsayılan): resmi eğitim/test ayrımı. Test seti farklı dağılımlı olduğu için daha zordur.
* `random`: iki dosya birleştirilip %70/%30 tabakalı rastgele bölünür. Literatürde yaygındır, daha iyimser sonuç verir.
Raporda ikisini birlikte vermek önerilir.

Gerçek veri indirmeden önce denemek için `--dataset synthetic` kullanılabilir
(sentetik sonuçlar **rapora yazılmaz**).

## 5. Çalıştırma

VS Code'da sol menüden **Run and Debug** (`Ctrl+Shift+D`) → üstteki listeden senaryoyu seçip ▶.
Aynı komutlar terminalden de çalışır:

```bash
# 1) Model eğitimi
python -m scripts.train --dataset synthetic --task both --epochs 5   # hızlı deneme
python -m scripts.train --task both                                   # UNSW-NB15, ikili + çok sınıflı (resmi ayrım)
python -m scripts.train --task both --split random                    # birleştir + %70/%30 rastgele böl
python -m scripts.train --sample 0.3                                  # verinin %30'u ile hızlı deneme
python -m scripts.train --models random_forest lightgbm ensemble      # sadece bazı modeller

# Tez grafikleri (pastel renkli; sonuçlar artifacts/tez/)
python -m scripts.tez_grafikleri

# Eğitilmiş modellerin grafiklerini yeniden çiz (eğitim yapmaz, sayılar değişmez)
python -m scripts.grafikleri_yenile

# 2) Web arayüzü → http://127.0.0.1:5000
python run.py

# 3) Arayüzsüz canlı akış simülasyonu
python -m scripts.simulate_stream --rows 2000

# 4) Zehirlenme (poisoning) dayanıklılık deneyi
python -m scripts.poisoning_experiment

# 4b) İstatistiksel analiz (İP5): 5 tekrar, McNemar, bootstrap
python -m scripts.statistical_analysis

# 5) Testler
pytest -q
```

**Önemli:** İkinci bir veri seti eğittiğinizde `artifacts/` içindeki önceki modellerin üzerine yazılır.
Sonuçları saklamak için önce `artifacts/` klasörünü kopyalayın (örn. `artifacts_unsw/`).

### Varsayılan kullanıcılar
| Kullanıcı | Şifre | Rol |
|---|---|---|
| `admin` | `admin123` | Yönetici (tam yetki) |
| `gozlemci` | `gozlemci123` | Gözlemci (uyarılar + temel raporlar) |

İlk girişte sistem **şifre değiştirmenizi zorunlu tutar** (en az 8 karakter, harf + rakam).

### Arayüzde demo akışı (sunum için)
1. `admin` ile girin → **Pano** → **Simülasyonu başlat**. Akışlar saniyede ~20 adet işlenir; grafikler 3 sn'de bir yenilenir.
2. Saldırgan havuzundaki IP'lerden gelen yüksek riskli saldırılar 3. tekrarda **otomatik engellenir**
   (**Engelli IP'ler** sayfası). Engelli IP'lerin sonraki trafiği "düşürüldü" olarak işaretlenir.
3. **Ayarlar**'dan aktif modeli (ör. CNN-LSTM ↔ Ensemble) ve eşiği değiştirip etkisini canlı izleyin.
4. **Dosya Analizi** ile bir CSV yükleyin; sonuç CSV olarak indirilebilir. Etiketli dosyada doğruluk/F1 da hesaplanır.
5. `gozlemci` ile girip yetki farkını gösterin.

---

## Çalışma modları

| Mod | Ne yapar | Nerede |
|---|---|---|
| **1 · Dataset Intelligence Mode** | UNSW-NB15 üzerinde çevrimdışı eğitim ve performans değerlendirmesi | `python -m scripts.train`, **Raporlar**, **Dosya Analizi** |
| **2 · Simulated Live Mode** | Veri setindeki gerçek ağ kayıtlarını (gerçek IP'lerle) gerçek zamanlıymış gibi oynatır — sunum ve test | Pano → **Simülasyonu başlat** |
| **3 · Real Network Mode** | Bilgisayarın ağ kartından **canlı** paket yakalar; hibrit (kural + YZ) tespit yapar | **Canlı Ağ** sayfası |

### Nihai Karar Motoru (Final Decision Engine) — üç modun ortak çekirdeği
Mimari: **Mod (veri kaynağı) → Özellik çıkarımı & ön işleme → Kural tabanlı tespit + YZ tabanlı tespit
+ Ensemble oylama → Nihai Karar Motoru → Gerçek zamanlı pano.** Üç mod aynı çekirdeği kullanır,
yalnızca veri kaynağı farklıdır (`ids/decision.py`).

| Mod | Kural (imza) | YZ (ensemble) | Anomali | Karar |
|---|---|---|---|---|
| Dataset Intelligence (dosya analizi) | IP/port sütunları varsa | ✓ | – | kural **veya** YZ |
| Simulated Live | ✓ (akış düzeyinde) | ✓ | – | kural **veya** YZ |
| Real Network | ✓ (paket düzeyinde) | ✓ | ✓ | kural **veya** (anomali **ve** YZ) |

* Risk skoru = tetiklenen bileşenlerin ağırlıklı ortalaması (`config.yaml → decision.weights`).
* Her kararın yöntemi kaydedilir: `kural`, `YZ`, `kural+YZ`, `YZ+anomali`.
* Panoda her mod için **akış başına ortalama işleme süresi (ms)** gösterilir (rapordaki gerçek zamanlılık tablosu için).
* Not: UNSW-NB15 saldırılarının çoğu içerik/istismar tabanlıdır (Generic, Exploits); bu yüzden simülasyonda
  kurallar seyrek, YZ sık tetiklenir. Tarama/flood türü saldırıları ise kurallar anında yakalar — iki katman
  birbirini tamamlar.

### Gerçek Ağ Modu — hibrit tespit
```
ağ kartı ─(Npcap+scapy)─► paket ─┬─► Kural motoru (imza)      → PortScan, HostSweep, SynFlood,
                                 │                               IcmpFlood, RstSpike, BruteForce, SuspiciousPort
                                 └─► Akış tablosu → UNSW-NB15 özellikleri
                                        ├─► Isolation Forest (ağınızın "normal"ini öğrenir) → anomali skoru
                                        └─► Eğitilmiş UNSW modeli (Ensemble/CNN-LSTM)        → saldırı olasılığı + türü
                              karar birleştirme → veritabanı → uyarı → (kural ise) IP engelleme
```
* **Kural katmanı** kesin ve açıklanabilir saldırıları yakalar (ör. "10 sn'de 20 farklı port").
* **YZ katmanı** önce `live.baseline_flows` kadar (varsayılan 500) akışla ağınızın normal trafiğini öğrenir
  (`artifacts/live/baseline.joblib`); sonra bu normalden sapan **ve** UNSW modelinin de şüpheli bulduğu
  akışları işaretler (`require_ml_agreement: true` — yanlış alarmı azaltır).
* **Neden iki katman?** UNSW modeli laboratuvar trafiğiyle eğitildiği için ev/kurum ağında tek başına
  güvenilir değildir (alan kayması). Anomali modeli sizin ağınıza uyum sağlar; kurallar kesin tespit yapar.
* Otomatik IP engelleme yalnızca **kural** eşleşmelerinde yapılır; kendi bilgisayarınızın IP'leri asla engellenmez.

### Kurulum (Windows, bir kez)
1. **Npcap**'i kurun: https://npcap.com → *Npcap installer*. Kurulumda **"Install Npcap in WinPcap
   API-compatible Mode"** işaretli kalsın.
2. Terminalde (`(.venv)` açıkken): `pip install scapy`
3. `python run.py` → **Canlı Ağ** → arayüzü seçin (Wi-Fi/Ethernet) → **İzlemeyi başlat**.
4. Paket gelmiyorsa VS Code'u **Yönetici olarak çalıştır** ile açıp tekrar deneyin.

### Kontrollü test (yalnızca kendi cihazlarınıza)
* Port tarama: [Nmap](https://nmap.org/download.html) kurup `nmap -p 1-200 192.168.1.1` → **PortScan**
* Ağ keşfi: `nmap -sn 192.168.1.0/24` → **HostSweep**
* Şüpheli port: PowerShell `Test-NetConnection 192.168.1.1 -Port 4444` → **SuspiciousPort**

Eşikler `config.yaml → live.rules` altında değiştirilebilir.

---

## TÜBİTAK önerisindeki ek özellikler

| Önerideki madde | Karşılığı | Nasıl kullanılır |
|---|---|---|
| İP5 — "istatistiksel analiz yöntemleriyle güvenilirlik ve genellenebilirlik" | `scripts/statistical_analysis.py`: N tekrarlı deney (ortalama ± std, %95 GA), **McNemar testi**, **bootstrap** güven aralığı | `python -m scripts.statistical_analysis` → **Raporlar** sayfasında görünür |
| Otomatik alarm ve bildirim sistemleri | `ids/notify.py`: Windows bildirimi + telefon (ntfy) | **Ayarlar → Bildirimler** + **Test bildirimi gönder** |
| Model güncelleme ve öğrenme mekanizması | **Modeller** sayfası: etiketli veri ekleme (`data/raw/extra`), panelden yeniden eğitim, eğitim geçmişi | Yönetici → **Modeller** |
| Detaylı raporlama | Excel/CSV dışa aktarma (uyarılar, tespitler, engelli IP'ler, model sonuçları), **tek tıkla PDF rapor** | **Raporlar → PDF rapor indir** |
| Veri gizliliği ve güvenlik önlemleri | Şifre özeti, ilk girişte zorunlu şifre değişimi, 5 hatalı denemede 5 dk kilit, 30 dk oturum zaman aşımı, CSRF, güvenlik başlıkları, işlem kaydı | Otomatik |

| Karşılaştırmalı analiz (literatürle kıyas) | 8 model: Logistic Regression, Karar Ağacı, Random Forest, XGBoost, LightGBM, **MLP**, **CNN-LSTM**, Ensemble — hepsi aynı ön işleme ve aynı test setiyle | `python -m scripts.train --task both` (config'de açık olanlar otomatik eğitilir) |
| Sistem entegrasyonu (IoT ağ geçidi, SIEM vb.) | **REST API** (`app/api.py`): `GET /api/v1/durum`, `POST /api/v1/tahmin`, `GET /api/v1/uyarilar`; `X-API-Key` ile korunur | Anahtar **Ayarlar** sayfasında; örnek: `python -m scripts.api_ornek --key <anahtar>` |
| Özellik seçimi (Gri Kurt Optimizasyonu) | `ids/feature_selection.py`: ikili GWO ile 42 ham özellikten alt küme seçimi, tüm özellikler ile karşılaştırma | `python -m scripts.gwo_secim` → `artifacts/feature_selection/` |
| Farklı veri kaynakları (ağ dışı) | **Log analizi** `ids/logscan.py`: SSH kaba kuvvet ve başarılı ele geçirme, web saldırıları (SQLi, XSS, dizin gezinme, komut enjeksiyonu, tarama araçları, 404 patlaması), Windows 4625 | **Dosya Analizi → Log dosyası analizi**; örnekler `data/raw/ornek_loglar/`; canlı izleme için `config.yaml → live.log_files` |

**Eşik ayarı hakkında:** Eğitim sonunda her ikili model için karar eşiği *doğrulama* verisiyle seçilir ve test
sonucu ayrıca raporlanır (test setine bakılmaz). UNSW-NB15'in resmi eğitim ve test dağılımları farklı olduğundan
ayarlı eşik test başarısını artırmayabilir — bu da raporda tartışılabilecek bir bulgudur.

---

## 6. Üretilen çıktılar (rapor/tez için)

`artifacts/binary/reports/` ve `artifacts/multiclass/reports/` altında:

| Dosya | İçerik |
|---|---|
| `comparison.csv` | Tüm modellerin Doğruluk, Kesinlik, Duyarlılık, Özgüllük, F1, ROC-AUC, FPR, FNR, eğitim süresi, akış başına tahmin süresi — **Excel'de açılır** |
| `comparison.png` | Model karşılaştırma grafiği |
| `roc_curves.png` | ROC eğrileri (ikili) |
| `confusion_<model>.png` | Karışıklık matrisleri |
| `importance_<model>.png` | Özellik önemi (ağaç modelleri) |
| `history_cnn_lstm.png` | CNN-LSTM eğitim/doğrulama kayıp ve doğruluk eğrileri |
| `classification_report_<model>.txt` | Sınıf bazlı precision/recall/F1 |
| `artifacts/binary/cnn_lstm/architecture.txt` | Keras model özeti (katmanlar, parametre sayısı) |
| `artifacts/experiments/poisoning_results.*` | Zehirlenme deneyi tablosu ve grafiği |
| `artifacts/eda/*.png` | Veri keşfi grafikleri (not defterinden) |

Terminal çıktısının sonunda TÜBİTAK başarı ölçütü (**doğruluk ≥ %90, ROC-AUC ≥ 0.95**) her model için ✓/✗ olarak gösterilir.

---

## 7. Yöntem notları

* **Veri bölme:** UNSW-NB15'in resmi eğitim/test ayrımı korunur. Eğitim setinin %15'i doğrulama
  (erken durdurma ve ensemble ağırlıkları) için ayrılır. Test seti eğitimde **hiç** kullanılmaz.
* **SMOTE yalnızca eğitim verisine** uygulanır (veri sızıntısını önlemek için).
* **Ön işleme** sadece eğitim verisiyle `fit` edilir; doğrulama/test/canlı veriye `transform` uygulanır.
* **CNN-LSTM:** `[Conv1D×2 → BatchNorm → MaxPool] × 2 → LSTM(64) → Dropout → Dense(64) → çıkış`.
  Adam (lr=0.001), EarlyStopping (patience=5), ReduceLROnPlateau. Hiperparametreler `config.yaml`'da.
* **Ensemble:** üyelerin olasılıkları, doğrulama F1 skorlarıyla ağırlıklandırılarak ortalanır.
* **Önem derecesi:** saldırı türü (ör. Worms/Backdoor/Shellcode → kritik) ve model olasılığına göre
  4 seviye (düşük/orta/yüksek/kritik) — AI@NTDS'teki seviyeli tehdit yaklaşımına benzer.
* **Önleme:** varsayılan **dry-run** modundadır; güvenlik duvarı komutu (`netsh` / `iptables`) üretilip
  kaydedilir ama çalıştırılmaz. Gerçek uygulama için `prevention.execute_firewall: true` ve yönetici yetkisi gerekir.
* **Canlı akış:** `data/raw/UNSW-NB15_*.csv` ham dosyalarından biri varsa, oradaki kayıtlar **gerçek IP
  adresleriyle** (saldırganlar `175.45.176.0–3`, hedefler `149.171.126.x`) gerçek zamanlıymış gibi oynatılır.
  Ham dosyada olmayan `rate` özelliği eğitim setindeki tanımıyla birebir hesaplanır: `(spkts+dpkts−1)/dur`.
  Ham dosya yoksa test seti oynatılır ve IP'ler belgelendirme bloklarından (`203.0.113.0/24`,
  `198.51.100.0/24`) atanır. Not: train/test setleri ham kayıtlardan türetildiği için canlı akıştaki
  "canlı doğruluk" iyimserdir; resmi performans için `artifacts/*/reports` sonuçlarını kullanın.

## 8. Süre ve donanım ipuçları
* Ağaç modelleri UNSW-NB15'in tamamında birkaç dakikada eğitilir.
* CNN-LSTM CPU'da epoch başına birkaç dakika sürebilir. Hızlı denemede `--sample 0.3 --epochs 5`,
  nihai sonuçlar için tam veri kullanın. Gerekirse eğitim Google Colab/Kaggle'da yapılıp
  `artifacts/` klasörü bilgisayara kopyalanabilir (TÜBİTAK risk planındaki B planı).

## Masaüstü uygulaması olarak kullanım (Windows)

```
python -m scripts.masaustu kur        (veya 4_MASAUSTU_KUR.bat)
```
* Masaüstüne ve Başlat menüsüne **Zeki IDS** simgesi eklenir; arayüz adres çubuğu olmayan
  kendi penceresinde açılır (Edge uygulama modu).
* Windows'a giriş yapılınca sunucu **konsol penceresi olmadan** arka planda başlar
  (Başlangıç klasörü kısayolu; yönetici izni gerekmez). Günlükler: `data/logs/zeki-ids.log`.
* **Canlı Ağ → "Uygulama açılınca izlemeyi otomatik başlat"** işaretlenirse ağ izleme de
  açılışta son seçilen arayüzde otomatik başlar.
* Kaldırmak için: `python -m scripts.masaustu kaldir` · Arka plandaki sunucuyu kapatmak için:
  `taskkill /F /IM pythonw.exe`

## 9. Sık karşılaşılan sorunlar
| Sorun | Çözüm |
|---|---|
| `No module named 'ids'` | Komutları proje kök klasöründen (`zeki-ids/`) çalıştırın; `python -m scripts.train` biçimini kullanın. |
| TensorFlow kurulmuyor | Python sürümünü kontrol edin (`python --version` → 3.11/3.12 olmalı). |
| `cnn_lstm atlandı` uyarısı | TensorFlow kurulu değil; diğer modeller yine eğitilir. |
| Arayüzde "Model yüklenemedi" | Önce `python -m scripts.train` çalıştırın. |
| CSV yüklemede sütun hatası | Dosya UNSW-NB15 sütun adlarını içermeli; eksik sütunlar 0 kabul edilir. |
