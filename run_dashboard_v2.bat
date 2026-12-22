@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ==========================================
echo   BDOS - Dashboard Deteksi DDoS (V2)
echo ==========================================
echo.

REM Load .env (format sederhana: KEY=VALUE, tanpa spasi/quote)
if exist ".env" (
    for /f "usebackq eol=# tokens=1,* delims==" %%A in (".env") do (
        set "%%A=%%B"
    )
    echo [INFO] Konfigurasi dimuat dari .env
) else (
    echo [INFO] File .env tidak ditemukan, pakai default.
    echo        (Opsional: copy .env.example .env)
)

if "%STREAMLIT_PORT%"=="" set "STREAMLIT_PORT=8501"
if "%STREAMLIT_HEADLESS%"=="" set "STREAMLIT_HEADLESS=false"

if not exist ".venv\Scripts\python.exe" (
    echo.
    echo [ERROR] Python venv tidak ditemukan: .venv\Scripts\python.exe
    echo Ikuti langkah setup di README.md dulu.
    echo.
    pause
    exit /b 1
)

echo.
echo Menjalankan dashboard di http://localhost:%STREAMLIT_PORT%
echo (Tutup jendela ini untuk menghentikan dashboard)
echo.

".venv\Scripts\python.exe" -m streamlit run "Scripts\v2\dashboard_v2.py" --server.port %STREAMLIT_PORT% --server.headless %STREAMLIT_HEADLESS%

echo.
if errorlevel 1 (
    echo [ERROR] Dashboard berhenti dengan error.
) else (
    echo Dashboard berhenti.
)
pause
