@echo off
call "%~dp0advisor.bat" --screen --gpu-search %*
exit /b %ERRORLEVEL%
