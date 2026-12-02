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
echo ================================================================
echo  ENTRAINEMENT v3.3 : BARRIERES (calme impose) + recompenses pour les buts
echo  Reprend l'IA de la nuit (modeles_v3\etape5\meilleure.zip).
echo  Duree : jusqu'a 500 M de pas (~16 h). Ctrl+C quand tu veux : la meilleure
echo  version est deja enregistree (modeles_v3\etape6\meilleure.zip).
echo  FENETRE AU PREMIER PLAN, ecran allume, mode Performances optimales.
echo ================================================================
echo.
echo === 1/5 Tests des gestes (1 min) ===
"%PY%" tests_gestes.py --rapide
echo.
set "DEPART=modeles_v3\etape5\meilleure.zip"
if not exist "%DEPART%" set "DEPART=modeles_v3\meilleure_ia.zip"
if not exist "%DEPART%" (
  echo Je ne trouve ni modeles_v3\etape5\meilleure.zip ni modeles_v3\meilleure_ia.zip
  pause
  exit /b
)
copy /y "%DEPART%" modeles_v3\avant_v3_3.zip >nul
echo Depart : %DEPART% ^(copie de securite : modeles_v3\avant_v3_3.zip^)
echo.
echo === 2/5 Mesure de depart AVEC les barrieres ===
"%PY%" evaluer.py --ia "%DEPART%" --test standard --points 600 --note "depart v3.3 (barrieres)"
echo.
echo === 3/5 Entrainement (le plus long) ===
"%PY%" entrainer.py --etape 6 --envs 32 --reprendre "%DEPART%"
echo.
echo === 4/5 Mesure de la nouvelle IA ===
"%PY%" evaluer.py --ia modeles_v3\etape6\meilleure.zip --test standard --points 600 --note "apres v3.3"
echo.
echo === 5/5 Export pour le Raspberry Pi ===
"%PY%" exporter_ia.py modeles_v3\etape6\meilleure.zip ia_babyfoot.npz
echo.
echo ================================================================
echo  Termine. Pour le Pi : ia_babyfoot.npz + gestes.py (dans simu/) + patch_barrieres.py
echo ================================================================
pause
