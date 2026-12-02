@echo off
setlocal
set GPP=C:\msys64\mingw64\bin\g++.exe
if not exist "%GPP%" set GPP=g++
if not exist build mkdir build

echo [Step 08] Building b4_v1_eval.exe...
"%GPP%" -std=c++20 -O3 -mavx2 -Wall -Wextra -Wpedantic ../../b4_v1/tests/b4_v1_eval.cpp -o build\b4_v1_eval.exe -lwinmm -lole32
if errorlevel 1 exit /b 1

echo [Step 08] Building b4_v1_inspect.exe...
"%GPP%" -std=c++20 -O3 -mavx2 -Wall -Wextra -Wpedantic ../../b4_v1/app/b4_v1_inspect.cpp -o build\b4_v1_inspect.exe -lole32 -lwinmm
if errorlevel 1 exit /b 1

echo [Step 08] Building b4_v1_probe.exe...
"%GPP%" -std=c++20 -O3 -mavx2 -Wall -Wextra -Wpedantic ../../b4_v1/app/b4_v1_probe.cpp -o build\b4_v1_probe.exe -lole32 -lwinmm
if errorlevel 1 exit /b 1

echo [Step 08] Building b4_v1_live.exe...
"%GPP%" -std=c++20 -O3 -mavx2 -Wall -Wextra -Wpedantic ../../b4_v1/app/b4_v1_live.cpp -o build\b4_v1_live.exe -lgdi32 -luser32 -lwinmm -lole32 -lmf -lmfplat -lmfreadwrite -lmfuuid
if errorlevel 1 exit /b 1

echo [Step 08] Running full 55-test suite...
build\b4_v1_eval.exe
exit /b %errorlevel%
