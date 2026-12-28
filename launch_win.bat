@REM dependencies\libraries\py310\python.exe F:\repos\BallonsTranslator\ballontranslator
@REM @echo %PATH%

cd /d "%~dp0"

@echo off

:: Set the path for PaddleOCR and PyTorch libraries

@REM if not defined PYTHON (set PATH=pylibs;pylibs\Scripts;%%PATH%%
if exist "python\" (
    if not exist "ballontrans_pylibs_win\" ren "python" "ballontrans_pylibs_win"
)
set "PYTHON=python.exe"
@REM Machine-specific settings such as BALLOONTRANS_PYTHON; ignored by git.
if exist "local_launch_env.bat" call ".\local_launch_env.bat"
if defined BALLOONTRANS_PYTHON (
    if exist "%BALLOONTRANS_PYTHON%" goto :use_custom_python
)
if exist "ballontrans_pylibs_win\python.exe" goto :use_pylibs
set "PATH=ballontrans_pylibs_win;ballontrans_pylibs_win\Scripts;%PATH%"
goto :python_ready

:use_custom_python
set "PYTHON=%BALLOONTRANS_PYTHON%"
goto :python_ready

:use_pylibs
set "PATH=ballontrans_pylibs_win;ballontrans_pylibs_win\Scripts;%PATH%"
goto :python_ready

:python_ready

@REM use uv if available
doskey uv=uv.exe $* 

set ERROR_REPORTING=FALSE

mkdir tmp 2>NUL

"%PYTHON%" -c "" >tmp/stdout.txt 2>tmp/stderr.txt
if %ERRORLEVEL% == 0 goto :check_pip
echo Couldn't launch python
goto :show_stdout_stderr

:check_pip
"%PYTHON%" -mpip --help >tmp/stdout.txt 2>tmp/stderr.txt
if %ERRORLEVEL% == 0 goto :launch
if "%PIP_INSTALLER_LOCATION%" == "" goto :show_stdout_stderr
"%PYTHON%" "%PIP_INSTALLER_LOCATION%" >tmp/stdout.txt 2>tmp/stderr.txt
if %ERRORLEVEL% == 0 goto :launch
echo Couldn't install pip
goto :show_stdout_stderr


:launch
"%PYTHON%" -m ballontranslator %*
if not defined BALLOONTRANS_NO_PAUSE pause
exit /b


:show_stdout_stderr

echo.
echo exit code: %errorlevel%

for /f %%i in ("tmp\stdout.txt") do set size=%%~zi
if %size% equ 0 goto :show_stderr
echo.
echo stdout:
type tmp\stdout.txt

:show_stderr
for /f %%i in ("tmp\stderr.txt") do set size=%%~zi
if %size% equ 0 goto :endofscript
echo.
echo stderr:
type tmp\stderr.txt

:endofscript

echo.
echo Launch unsuccessful. Exiting.
if not defined BALLOONTRANS_NO_PAUSE pause
exit /b 1
