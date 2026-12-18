@echo off
rem Build and run from the project folder
cd /d "%~dp0"
set PATH=C:\msys64\ucrt64\bin;%PATH%
g++ -std=c++17 -Wall -Wextra -static -o kursach.exe src\main.cpp
if errorlevel 1 exit /b 1
.\kursach.exe
