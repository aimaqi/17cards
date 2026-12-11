@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title DDZ Self-Play Trainer (large_v1 / classic_rob_v1)

set "RUN_DIR=runs/classic_large_v1"
set "CKPT_WIN=runs\classic_large_v1\ckpt_latest.pt"
set "RESUME_ARG="

if exist "%CKPT_WIN%" (
    echo [DDZ] 检测到已有存档 %CKPT_WIN%，将无缝断点续炼...
    set "RESUME_ARG=--resume runs/classic_large_v1/ckpt_latest.pt"
) else (
    echo [DDZ] 未检测到已有存档，将从 gen=0 开始新训练...
)

echo [DDZ] 提示: 可随时最小化本窗口，反重力可放心关闭；按一次 Ctrl+C 将在本代结束后安全存盘退出。
echo.

wsl -d Ubuntu -- /root/.venvs/ddz/bin/python -u -m ddz.cli.train ^
    --config configs/local_5080.yaml ^
    --rule classic_rob_v1 ^
    --arch large_v1 ^
    --run-dir %RUN_DIR% ^
    %RESUME_ARG% ^
    --eval-interval 200 ^
    --eval-seeds 30 ^
    --save-interval 100 ^
    --archive-interval 2000 ^
    --snapshot-interval 50 ^
    %*

echo.
echo [DDZ] 训练进程已退出 (ExitCode=%ERRORLEVEL%)。
pause
endlocal
