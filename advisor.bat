@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title DDZ 网战实时 AI 指挥军师 (standard3)

set "CKPT_ARG=runs/classic_large_v1/policy_latest.pt"
if not exist "runs\classic_large_v1\policy_latest.pt" (
    if exist "runs\classic_large_v1\champion.pt" (
        set "CKPT_ARG=runs/classic_large_v1/champion.pt"
    )
)

echo [DDZ] 正在启动网战 AI 指挥军师 (模型: %CKPT_ARG%)...
echo [DDZ] 快捷提示: 0/T/10=10, X=小王, D=大王, 回车=采纳AI建议/对方不出, r=热加载最新模型, undo=撤回
echo.

wsl -d Ubuntu -- /root/.venvs/ddz/bin/python -m ddz.cli.advisor ^
    --checkpoint %CKPT_ARG% ^
    --rule classic_rob_v1 ^
    --arch large_v1 ^
    --search-profile standard3 ^
    %*

echo.
echo [DDZ] 军师已退出 (ExitCode=%ERRORLEVEL%)。
pause
endlocal
