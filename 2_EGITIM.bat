@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Zeki IDS - Model Egitimi
set PYTHONIOENCODING=utf-8
if not exist ".venv\Scripts\python.exe" (
    echo [HATA] Once 1_KURULUM.bat dosyasini calistirin.
    pause
    exit /b 1
)
call ".venv\Scripts\activate.bat"
echo ============================================================
echo   ZEKI IDS - MODEL EGITIMI (UNSW-NB15)
echo   Tum modeller egitilir: Karar Agaci, Random Forest, XGBoost,
echo   LightGBM, CNN-LSTM, Ensemble. CNN-LSTM nedeniyle 20-60 dk surebilir.
echo   Bu pencereyi KAPATMAYIN.
echo ============================================================
echo.
echo ##### 1/4: Resmi egitim/test ayrimi - Normal/Saldiri + saldiri turu #####
python -m scripts.train --task both
if errorlevel 1 goto hata
echo.
echo ##### 2/4: Rastgele %%70/%%30 bolme - karsilastirma icin #####
python -m scripts.train --task binary --split random
if errorlevel 1 goto hata
echo.
echo ##### 3/4: Zehirlenme (poisoning) dayaniklilik deneyi #####
python -m scripts.poisoning_experiment
if errorlevel 1 goto hata
echo.
echo ##### 4/4: Istatistiksel analiz (5 tekrar, McNemar, bootstrap) #####
python -m scripts.statistical_analysis
if errorlevel 1 goto hata
echo.
echo ============================================================
echo   EGITIM TAMAM. Sonuclar: artifacts klasoru
echo   Simdi 3_ARAYUZ.bat dosyasina cift tiklayin.
echo ============================================================
pause
exit /b 0
:hata
echo.
echo [HATA] Bir sorun olustu. Bu pencerenin ekran goruntusunu gonderin.
pause
exit /b 1
