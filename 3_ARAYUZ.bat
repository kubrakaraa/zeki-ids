@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Zeki IDS - Web Arayuzu
set PYTHONIOENCODING=utf-8
if not exist ".venv\Scripts\python.exe" (
    echo [HATA] Once 1_KURULUM.bat dosyasini calistirin.
    pause
    exit /b 1
)
call ".venv\Scripts\activate.bat"
echo ============================================================
echo   ZEKI IDS - WEB ARAYUZU
echo   Tarayici birazdan acilacak: http://127.0.0.1:5000
echo   Yonetici: admin / admin123     Gozlemci: gozlemci / gozlemci123
echo   Kapatmak icin bu pencereyi kapatin.
echo ============================================================
start "" cmd /c "timeout /t 5 >nul & start http://127.0.0.1:5000"
python run.py
pause
