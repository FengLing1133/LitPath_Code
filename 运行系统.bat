@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
echo ============================================================
echo   LitPath . 智研问答 - 学术文献多跳问答系统
echo   第一阶段：搜索层 MVP
echo   启动后浏览器会自动打开 http://127.0.0.1:5001
echo   关闭本窗口即停止服务
echo ============================================================
"E:\Develop\Anaconda3\envs\py310\python.exe" -X utf8 backend\app.py
pause