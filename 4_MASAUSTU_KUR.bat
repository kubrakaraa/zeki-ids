@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Zeki IDS - Masaustu kurulumu
set PYTHONIOENCODING=utf-8
if not exist ".venv\Scripts\python.exe" (
    echo [HATA] Once 1_KURULUM.bat dosyasini calistirin.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m scripts.masaustu kur
pause
