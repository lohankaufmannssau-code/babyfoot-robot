@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PY="
for %%D in ("%~dp0venv" "%~dp0..\venv" "%~dp0..\..\venv" "J:\babyfoot_ia\venv" "C:\babyfoot_ia\venv") do (
  if not defined PY if exist "%%~D\Scripts\python.exe" set "PY=%%~D\Scripts\python.exe"
)
if not defined PY (
  echo Je ne trouve pas le dossier venv. Cherche ici : a cote de ce dossier, un ou deux
  echo niveaux au-dessus, J:\babyfoot_ia\venv et C:\babyfoot_ia\venv.
  pause
  exit /b
)
"%PY%" -c "import stable_baselines3" >nul 2>&1 || (
  echo Le venv trouve ne marche pas : %PY%
  echo ^(un venv deplace d'un disque a l'autre peut casser : dis-le moi^)
  pause
  exit /b
)
echo Python utilise : %PY%
echo Ajout de Numba ^(physique rapide^) et matplotlib ^(images des tests^)...
"%PY%" -m pip install numba matplotlib
"%PY%" -c "import numba, matplotlib; print('OK : numba', numba.__version__)"
pause
