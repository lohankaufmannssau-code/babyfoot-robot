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
if not exist modeles_v3\meilleure_ia.zip (
  echo Il manque modeles_v3\meilleure_ia.zip : lance d'abord 20_NUIT_entrainement_v3.bat
  pause
  exit /b
)
echo === Export de la meilleure IA v3 pour le Raspberry Pi ===
"%PY%" exporter_ia.py modeles_v3\meilleure_ia.zip ia_babyfoot.npz
echo.
echo Copie maintenant ia_babyfoot.npz dans le dossier codev5 du Pi.
pause
