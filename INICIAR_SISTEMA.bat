@echo off
cd /d "%~dp0"
title Iniciando Sistema de Prediccion de Precios - Lima

REM 1. Detectar Python automaticamente en cualquier PC
set "PY_CMD="
where py >nul 2>nul
if %errorlevel%==0 (
    set "PY_CMD=py"
) else (
    where python >nul 2>nul
    if %errorlevel%==0 (
        set "PY_CMD=python"
    )
)

if "%PY_CMD%"=="" (
    echo [ERROR] No se encontro Python instalado en esta PC.
    echo Descargalo desde https://www.python.org/downloads/
    echo IMPORTANTE: Marca la casilla "Add python.exe to PATH" al instalar.
    pause
    exit /b 1
)

REM 2. Instalar librerias automaticamente si faltan (ideal para otra PC)
"%PY_CMD%" -c "import streamlit, sklearn, pandas, plotly" >nul 2>nul
if not %errorlevel%==0 (
    echo Instalando librerias necesarias por primera vez...
    "%PY_CMD%" -m pip install -r requirements.txt
)

REM 3. Entrenar modelos si no existe la carpeta models
if not exist "models\model_summary.json" (
    echo Entrenando modelos por primera vez...
    "%PY_CMD%" -m src.train_models
)

REM 4. Cerrar cualquier instancia previa en el puerto 8501 e iniciar Streamlit en segundo plano
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8501 -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }"
powershell -NoProfile -Command "Start-Process -WindowStyle Hidden -FilePath '%PY_CMD%' -ArgumentList '-m','streamlit','run','app.py','--server.port','8501','--server.headless','true' -WorkingDirectory '%CD%'"

REM Esperar 2 segundos y abrir el navegador si aun no abrio
timeout /t 2 /nobreak >nul
start "" "http://localhost:8501"
exit
