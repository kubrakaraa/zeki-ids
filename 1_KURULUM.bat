@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Zeki IDS - Kurulum
echo ============================================================
echo   ZEKI IDS - KURULUM (sadece ilk seferde, 5-15 dakika)
echo ============================================================
echo.
py -3.11 --version >nul 2>&1
if errorlevel 1 (
    echo [HATA] Python 3.11 bulunamadi.
    echo python.org/downloads adresinden Python 3.11 ^(64-bit^) kurun.
    echo Kurulumda "Add python.exe to PATH" kutusunu isaretleyin.
    pause
    exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Sanal ortam olusturuluyor...
    py -3.11 -m venv .venv
)
call ".venv\Scripts\activate.bat"
echo [2/3] pip guncelleniyor...
python -m pip install --upgrade pip
echo [3/3] Kutuphaneler kuruluyor (TensorFlow buyuk, bekleyin)...
pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [HATA] Kurulum basarisiz. Bu pencerenin ekran goruntusunu gonderin.
    pause
    exit /b 1
)
echo.
echo ============================================================
echo   KURULUM TAMAM. Simdi 2_EGITIM.bat dosyasina cift tiklayin.
echo ============================================================
pause
