@echo off
setlocal
set GPP=C:\msys64\mingw64\bin\g++.exe
if not exist "%GPP%" set GPP=g++
if not exist build mkdir build

echo [Step 01] Building test_step01.exe...
"%GPP%" -std=c++20 -O3 -mavx2 -Wall -Wextra -Wpedantic test_step01.cpp -o build\test_step01.exe
if errorlevel 1 exit /b 1

echo [Step 01] Running verification...
build\test_step01.exe
exit /b %errorlevel%
