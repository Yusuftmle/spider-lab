@echo off
cd /d "%~dp0"
title Spider Robot - Masaustu Fizik Simulatoru
echo ========================================================
echo   SPIDER ROBOT // MASAUSTU AR-GE SIMULATORU BASLATILIYOR
echo   Native C++ MuJoCo 3.17 + Dinamik Moloz Sahasi + PPO
echo ========================================================
python apps/desktop_sim/main.py --arena debris_field
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Bir hata olustu. Hata kodu: %ERRORLEVEL%
    pause
)
pause

