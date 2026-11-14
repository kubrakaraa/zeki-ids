"""Zeki Saldırı Tespit ve Önleme Sistemi — çekirdek paket.

Modüller:
    data        : veri seti yükleyicileri (UNSW-NB15, sentetik)
    preprocess  : temizleme, kodlama, ölçekleme, SMOTE
    models      : karar ağacı, RF, XGBoost, LightGBM, CNN-LSTM, ensemble
    metrics     : doğruluk, kesinlik, duyarlılık, özgüllük, F1, ROC-AUC
    detector    : eğitilmiş modelle tahmin
    prevention  : uyarı ve IP engelleme kararları
    db          : SQLite merkezi veritabanı
    stream      : gerçek zamanlı akış simülatörü
"""
__version__ = "1.0.0"
