"""Veri seti yükleyicileri.

Yükleyici bir ``DatasetBundle`` döndürür; eğitim hattı (train.py) bu yapıyla çalışır.

Desteklenen veri setleri
------------------------
* UNSW-NB15  (ana veri seti — Moustafa ve Slay 2015; Thaljaoui 2025, Susilo vd. 2025)
              resmi eğitim/test CSV'leri ve gerçek IP içeren ham kayıtlar (UNSW-NB15_1..4.csv)
* synthetic  (UNSW-NB15 şemasında sahte veri; yalnızca kurulum denemesi ve testler için)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import resolve

NORMAL = "Normal"


@dataclass
class DatasetBundle:
    name: str
    X_train: pd.DataFrame
    y_train_cat: pd.Series          # saldırı kategorisi (metin) — "Normal" dahil
    X_test: pd.DataFrame
    y_test_cat: pd.Series
    categorical_cols: list[str] = field(default_factory=list)
    # canlı akış simülasyonunda kullanılmak üzere (varsa) IP sütunları
    meta_cols: list[str] = field(default_factory=list)

    @property
    def y_train_bin(self) -> np.ndarray:
        return (self.y_train_cat != NORMAL).astype(int).to_numpy()

    @property
    def y_test_bin(self) -> np.ndarray:
        return (self.y_test_cat != NORMAL).astype(int).to_numpy()

    def summary(self) -> str:
        lines = [
            f"Veri seti         : {self.name}",
            f"Eğitim örnekleri  : {len(self.X_train):,}",
            f"Test örnekleri    : {len(self.X_test):,}",
            f"Özellik sayısı    : {self.X_train.shape[1]}  (kategorik: {', '.join(self.categorical_cols) or '-'})",
            "Eğitim sınıf dağılımı:",
        ]
        for k, v in self.y_train_cat.value_counts().items():
            lines.append(f"    {k:<16} {v:>9,}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# UNSW-NB15
# ---------------------------------------------------------------------------
UNSW_COLUMNS = [
    "id", "dur", "proto", "service", "state", "spkts", "dpkts", "sbytes", "dbytes",
    "rate", "sttl", "dttl", "sload", "dload", "sloss", "dloss", "sinpkt", "dinpkt",
    "sjit", "djit", "swin", "stcpb", "dtcpb", "dwin", "tcprtt", "synack", "ackdat",
    "smean", "dmean", "trans_depth", "response_body_len", "ct_srv_src",
    "ct_state_ttl", "ct_dst_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm",
    "ct_dst_src_ltm", "is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd",
    "ct_src_ltm", "ct_srv_dst", "is_sm_ips_ports", "attack_cat", "label",
]
UNSW_CATEGORICAL = ["proto", "service", "state"]
UNSW_DROP = ["id", "label", "attack_cat", "srcip", "dstip", "sport", "dsport", "stime", "ltime"]


def _clean_unsw(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    df = df.copy()
    # "\ufeff" (BOM) bazı CSV'lerde ilk sütun adının başına yapışır; temizlenmezse
    # "id" sütunu silinmez ve modele sızar (UNSW'de satırlar kategoriye göre sıralıdır!)
    df.columns = [str(c).replace("\ufeff", "").strip().lower() for c in df.columns]
    if "attack_cat" in df.columns:
        cat = df["attack_cat"].fillna(NORMAL).astype(str).str.strip()
        cat = cat.replace({"": NORMAL, "Backdoors": "Backdoor", "normal": NORMAL})
    else:
        cat = pd.Series(np.where(df["label"] == 1, "Attack", NORMAL), index=df.index)
    # Etiket 0 ise kategori ne yazarsa yazsın Normal kabul edilir
    if "label" in df.columns:
        cat = cat.where(df["label"].astype(int) == 1, NORMAL)
    X = df.drop(columns=[c for c in UNSW_DROP if c in df.columns])
    for c in UNSW_CATEGORICAL:
        if c in X.columns:
            X[c] = X[c].astype(str).str.strip().replace({"-": "none"})
    return X, cat.reset_index(drop=True)


def load_unsw_nb15(train_path: str | Path, test_path: str | Path) -> DatasetBundle:
    train = pd.read_csv(resolve(train_path), low_memory=False, encoding="utf-8-sig")
    test = pd.read_csv(resolve(test_path), low_memory=False, encoding="utf-8-sig")
    # Kaggle'daki bazı kopyalarda dosya adları terstir: resmi eğitim seti 175.341,
    # test seti 82.332 satırdır (Moustafa & Slay, 2015). Küçük olan eğitim olarak
    # gelmişse yer değiştir.
    if len(train) < len(test):
        import logging
        logging.getLogger(__name__).warning(
            "UNSW-NB15: eğitim dosyası (%d satır) test dosyasından (%d) küçük; dosya adları "
            "ters görünüyor, otomatik olarak yer değiştirildi.", len(train), len(test))
        train, test = test, train
    Xtr, ytr = _clean_unsw(train)
    Xte, yte = _clean_unsw(test)
    Xte = Xte[Xtr.columns]
    return DatasetBundle("UNSW-NB15", Xtr.reset_index(drop=True), ytr,
                         Xte.reset_index(drop=True), yte, UNSW_CATEGORICAL)


# ---------------------------------------------------------------------------
# UNSW-NB15 ham kayıtlar (UNSW-NB15_1..4.csv) — gerçek IP adresleri içerir
# ---------------------------------------------------------------------------
# Sütun adları NUSW-NB15_features.csv dosyasındaki sıradadır; dosyalarda başlık yoktur.
UNSW_RAW_COLUMNS = [
    "srcip", "sport", "dstip", "dsport", "proto", "state", "dur", "sbytes", "dbytes",
    "sttl", "dttl", "sloss", "dloss", "service", "sload", "dload", "spkts", "dpkts",
    "swin", "dwin", "stcpb", "dtcpb", "smean", "dmean", "trans_depth",
    "response_body_len", "sjit", "djit", "stime", "ltime", "sinpkt", "dinpkt",
    "tcprtt", "synack", "ackdat", "is_sm_ips_ports", "ct_state_ttl",
    "ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd", "ct_srv_src", "ct_srv_dst",
    "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm",
    "ct_dst_src_ltm", "attack_cat", "label",
]


def raw_unsw_files(directory: str | Path = "data/raw") -> list[Path]:
    return sorted(resolve(directory).glob("UNSW-NB15_[0-9].csv"))


def load_unsw_raw(path: str | Path, n_rows: int | None = 30000, attack_ratio: float = 0.35,
                  random_state: int | None = None, sampling: str = "contiguous") -> pd.DataFrame:
    """Ham UNSW-NB15 kayıtlarını train/test şemasına çevirir (srcip/dstip korunur).

    sampling="contiguous" (varsayılan): kayıtlar başlangıç zamanına göre sıralanır ve
    rastgele bir noktadan başlayan ARDIŞIK ``n_rows`` kayıt alınır — gerçek zaman
    sırası ve saldırı yoğunluğu korunur (kural motoru için gerekli). Saldırı oranı en az
    ``attack_ratio`` olan bir blok seçilmeye çalışılır.
    sampling="stratified": ``attack_ratio`` oranında saldırı içeren rastgele örneklem. ``rate`` sütunu ham dosyada yoktur; eğitim
    setindeki tanımıyla birebir aynı şekilde hesaplanır: (spkts + dpkts - 1) / dur.
    """
    df = pd.read_csv(resolve(path), header=None, names=UNSW_RAW_COLUMNS, low_memory=False,
                     encoding="utf-8-sig")
    for c in ["dur", "spkts", "dpkts"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    df["rate"] = np.where(df["dur"] > 0, (df["spkts"] + df["dpkts"] - 1) / df["dur"].where(df["dur"] > 0, 1), 0.0)
    df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)
    df["attack_cat"] = df["attack_cat"].fillna("").astype(str).str.strip()
    if n_rows and n_rows < len(df):
        rng = np.random.default_rng(random_state)
        if sampling == "contiguous":
            df["stime"] = pd.to_numeric(df["stime"], errors="coerce").fillna(0)
            df = df.sort_values("stime", kind="stable").reset_index(drop=True)
            lab = df["label"].to_numpy()
            best_start, best_ratio = 0, -1.0
            for start in rng.integers(0, len(df) - n_rows, 25):
                ratio = lab[start:start + n_rows].mean()
                if ratio >= attack_ratio:
                    best_start = start
                    break
                if ratio > best_ratio:
                    best_start, best_ratio = start, ratio
            df = df.iloc[best_start:best_start + n_rows]
        else:
            att = np.flatnonzero(df["label"].to_numpy() == 1)
            nor = np.flatnonzero(df["label"].to_numpy() == 0)
            k_att = min(len(att), int(n_rows * attack_ratio))
            idx = np.concatenate([rng.choice(att, k_att, replace=False),
                                  rng.choice(nor, min(len(nor), n_rows - k_att), replace=False)])
            df = df.iloc[np.sort(idx)]  # zaman sırası korunur
    return df.reset_index(drop=True)


def load_extra_training(directory: str | Path) -> tuple[pd.DataFrame, pd.Series] | None:
    """Model güncelleme mekanizması: yöneticinin eklediği etiketli UNSW biçimli CSV'ler
    (data/raw/extra/*.csv) bir sonraki eğitimde eğitim setine eklenir."""
    d = resolve(directory)
    files = sorted(d.glob("*.csv")) if d.exists() else []
    if not files:
        return None
    parts = [_clean_unsw(pd.read_csv(f, low_memory=False, encoding="utf-8-sig")) for f in files]
    return (pd.concat([p[0] for p in parts], ignore_index=True),
            pd.concat([p[1] for p in parts], ignore_index=True))


# ---------------------------------------------------------------------------
def load_dataset(cfg: dict) -> DatasetBundle:
    d = cfg["dataset"]
    name = d["name"].lower()
    rs = cfg.get("preprocess", {}).get("random_state", 42)
    if name == "unsw_nb15":
        bundle = load_unsw_nb15(d["train_path"], d["test_path"])
        if d.get("unsw_split", "official") == "random":
            # Eğitim + test birleştirilip tabakalı rastgele %70/%30 bölünür. Literatürdeki
            # pek çok çalışma bunu yapar; ancak resmi ayrımdan daha iyimser sonuç verir.
            X = pd.concat([bundle.X_train, bundle.X_test], ignore_index=True)
            y = pd.concat([bundle.y_train_cat, bundle.y_test_cat], ignore_index=True)
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y,
                                                  random_state=rs)
            bundle = DatasetBundle("UNSW-NB15 (rastgele %70/%30)", Xtr.reset_index(drop=True),
                                   ytr.reset_index(drop=True), Xte.reset_index(drop=True),
                                   yte.reset_index(drop=True), UNSW_CATEGORICAL)
    elif name == "synthetic":
        from .synthetic import make_synthetic_unsw
        tr = make_synthetic_unsw(20000, seed=rs)
        te = make_synthetic_unsw(6000, seed=rs + 1)
        Xtr, ytr = _clean_unsw(tr)
        Xte, yte = _clean_unsw(te)
        bundle = DatasetBundle("Sentetik (UNSW şeması)", Xtr, ytr, Xte, yte, UNSW_CATEGORICAL)
    else:
        raise ValueError(f"Bilinmeyen veri seti: {name}")

    # Model güncelleme: yöneticinin eklediği etiketli veriler eğitim setine katılır
    if name == "unsw_nb15":
        extra = load_extra_training(d.get("extra_train_dir", "data/raw/extra"))
        if extra is not None:
            ex_X, ex_y = extra
            ex_X = ex_X.reindex(columns=bundle.X_train.columns)
            bundle.X_train = pd.concat([bundle.X_train, ex_X], ignore_index=True)
            bundle.y_train_cat = pd.concat([bundle.y_train_cat, ex_y], ignore_index=True)
            import logging
            logging.getLogger(__name__).info("Ek etiketli veri eklendi: %d satır", len(ex_X))

    frac = float(d.get("sample_frac", 1.0))
    if frac < 1.0:
        idx_tr = bundle.X_train.sample(frac=frac, random_state=rs).index
        idx_te = bundle.X_test.sample(frac=frac, random_state=rs).index
        bundle.X_train = bundle.X_train.loc[idx_tr].reset_index(drop=True)
        bundle.y_train_cat = bundle.y_train_cat.loc[idx_tr].reset_index(drop=True)
        bundle.X_test = bundle.X_test.loc[idx_te].reset_index(drop=True)
        bundle.y_test_cat = bundle.y_test_cat.loc[idx_te].reset_index(drop=True)
    return bundle
