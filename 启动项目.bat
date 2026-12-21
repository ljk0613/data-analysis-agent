@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo 未找到项目虚拟环境：.venv
    echo 请先创建虚拟环境并安装 requirements.txt
    pause
    exit /b 1
)

echo 正在启动 AI 数据分析助手...
for /f %%P in ('powershell -NoProfile -Command "$p=8501; while(Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue){$p++}; $p"') do set "PORT=%%P"
echo 使用端口 %PORT%
start "等待 Streamlit" powershell -NoProfile -ExecutionPolicy Bypass -Command "$url='http://localhost:%PORT%'; for($i=0; $i -lt 30; $i++){ try { Invoke-WebRequest -UseBasicParsing -Uri $url -TimeoutSec 1 | Out-Null; Start-Process $url; exit 0 } catch { Start-Sleep -Seconds 1 } }; Write-Host '启动超时，请检查 Streamlit 窗口'; pause"

".venv\Scripts\python.exe" -m streamlit run app.py --server.port %PORT%
