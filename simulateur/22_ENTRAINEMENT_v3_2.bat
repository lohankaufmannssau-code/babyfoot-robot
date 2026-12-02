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
echo  ENTRAINEMENT v3.2 : barres plus calmes (rotations, gestes pour rien)
echo  et plus de balle renvoyee vers notre but quand elle arrive de derriere.
echo  Reprend l'IA de la nuit v3 (modeles_v3\meilleure_ia.zip).
echo  Duree : jusqu'a ~16 h (700 M de pas). Ctrl+C quand tu veux : la
echo  meilleure version est deja enregistree, puis lance 19_exporter_ia_pour_le_pi.bat
echo  ECRAN ALLUME (luminosite basse), mode Performances optimales, pas de veille.
echo ================================================================
echo.
echo === 1/5 Tests des gestes v3.2 (1 min, 27 tests) ===
"%PY%" tests_gestes.py --rapide
echo.
set "DEPART=modeles_v3\meilleure_ia.zip"
if not exist "%DEPART%" set "DEPART=modeles_v3\etape4\meilleure.zip"
if not exist "%DEPART%" (
  echo Je ne trouve ni modeles_v3\meilleure_ia.zip ni modeles_v3\etape4\meilleure.zip
  pause
  exit /b
)
copy /y "%DEPART%" modeles_v3\avant_v3_2.zip >nul
echo Depart : %DEPART% ^(copie de securite : modeles_v3\avant_v3_2.zip^)
echo.
echo === 2/5 Mesure de depart avec les nouvelles recompenses ===
"%PY%" evaluer.py --ia "%DEPART%" --test standard --note "depart v3.2"
echo.
echo === 3/5 Entrainement (le plus long) ===
"%PY%" entrainer.py --etape 5 --envs 32 --reprendre "%DEPART%"
echo.
echo === 4/5 Mesures de la nouvelle IA ===
"%PY%" evaluer.py --ia modeles_v3\meilleure_ia.zip --test tout --note "apres v3.2"
echo.
echo === 5/5 Export pour le Raspberry Pi ===
"%PY%" exporter_ia.py modeles_v3\meilleure_ia.zip ia_babyfoot.npz
echo.
echo ================================================================
echo  Termine. Pour le Pi : ia_babyfoot.npz ET gestes.py (dans simu/ sur le Pi).
echo ================================================================
pause
