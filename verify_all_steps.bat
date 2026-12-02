@echo off
setlocal
set ROOT=%~dp0

echo ==========================================================================
echo  VERIFYING step-01-neuron
echo ==========================================================================
cd /d "%ROOT%steps\step-01-neuron" && call build.bat
if errorlevel 1 exit /b 1

echo ==========================================================================
echo  VERIFYING step-02-geometry
echo ==========================================================================
cd /d "%ROOT%steps\step-02-geometry" && call build.bat
if errorlevel 1 exit /b 1

echo ==========================================================================
echo  VERIFYING step-03-senses
echo ==========================================================================
cd /d "%ROOT%steps\step-03-senses" && call build.bat
if errorlevel 1 exit /b 1

echo ==========================================================================
echo  VERIFYING step-04-vocal
echo ==========================================================================
cd /d "%ROOT%steps\step-04-vocal" && call build.bat
if errorlevel 1 exit /b 1

echo ==========================================================================
echo  VERIFYING step-05-cortex
echo ==========================================================================
cd /d "%ROOT%steps\step-05-cortex" && call build.bat
if errorlevel 1 exit /b 1

echo ==========================================================================
echo  VERIFYING step-06-control-nautilus
echo ==========================================================================
cd /d "%ROOT%steps\step-06-control-nautilus" && call build.bat
if errorlevel 1 exit /b 1

echo ==========================================================================
echo  VERIFYING step-07-memory-sleep
echo ==========================================================================
cd /d "%ROOT%steps\step-07-memory-sleep" && call build.bat
if errorlevel 1 exit /b 1

echo ==========================================================================
echo  VERIFYING step-08-live-and-e2e
echo ==========================================================================
cd /d "%ROOT%steps\step-08-live-and-e2e" && call build.bat
if errorlevel 1 exit /b 1

echo ==========================================================================
echo  VERIFYING step-09-robotics
echo ==========================================================================
cd /d "%ROOT%steps\step-09-robotics" && call build.bat
if errorlevel 1 exit /b 1

echo.
echo ==========================================================================
echo  ALL 9 STEPS BUILT (0 WARNINGS) AND PASSED!
echo ==========================================================================
exit /b 0
