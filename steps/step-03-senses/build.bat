@echo off
setlocal
set GPP=C:\msys64\mingw64\bin\g++.exe
if not exist "%GPP%" set GPP=g++
if not exist build mkdir build

echo [Step 03] Building test_step03.exe...
"%GPP%" -std=c++20 -O3 -mavx2 -Wall -Wextra -Wpedantic test_step03.cpp -o build\test_step03.exe -lole32 -lwinmm
if errorlevel 1 exit /b 1

echo [Step 03] Running verification...
build\test_step03.exe
exit /b %errorlevel%
