@echo off
cd /d "%~dp0"
rem Tranh loi "mkl_malloc: failed to allocate memory" khi nhan dang giong noi
set CT2_USE_MKL=0
rem Dong ban app cu con chay (tranh nhieu ban cung luc, Chrome mo nham ban cu)
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }"
rem Mo bang Chrome sau 4 giay (cho may chu khoi dong). Khong co Chrome thi mo trinh duyet mac dinh.
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep 4; try { Start-Process chrome 'http://localhost:8501' -ErrorAction Stop } catch { Start-Process 'http://localhost:8501' }"
venv\Scripts\python -m streamlit run app.py --server.headless true --server.port 8501
pause
