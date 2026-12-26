@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title DDZ 欢乐斗地主 AI 军师
echo [DDZ] 正在加载已验收的模型...
if /i "%~1"=="--screen" (
    title DDZ 画面识别
    echo [DDZ] 请将终端放在牌桌旁，保持游戏窗口完整可见。
) else if /i not "%~1"=="--video" (
    echo [DDZ] 0/T/10=10，X=小王，D=大王，undo=撤回，r=重新加载，exit=退出
)
echo.
wsl.exe -d Ubuntu -u root --cd "%CD%" -- bash tools/best.sh %*
set "DDZ_RESULT=%ERRORLEVEL%"
echo.
if not "%DDZ_RESULT%"=="0" echo [DDZ] 启动或运行失败，错误码 %DDZ_RESULT%。请保留上方的报错信息。
if /i not "%~1"=="--check-model" if not defined DDZ_NO_PAUSE pause
endlocal & exit /b %DDZ_RESULT%
