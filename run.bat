@echo off
cd /d "%~dp0"
if not exist .venv (
  echo Membuat virtual environment...
  python -m venv .venv
)
call .venv\Scripts\activate.bat
echo Memasang library (pertama kali agak lama)...
pip install -r requirements.txt
echo.
echo Menjalankan dashboard... browser akan terbuka otomatis.
streamlit run app.py
pause
