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
echo  NUIT v3 : l'IA reapprend avec la butee +-85 deg, les vitesses
echo  mesurees des moteurs DC, et une penalite quand elle bouge pour rien.
echo  Duree : environ 7 a 8 h. Le PC doit rester allume (pas de veille).
echo  Ctrl+C a tout moment : ce qui est deja appris est enregistre.
echo ================================================================
echo.
echo === 1/5 Tests des gestes v3 (1 min) ===
"%PY%" tests_gestes.py --rapide
echo.
echo === 2/5 Mesure de depart : l'IA actuelle dans la physique v3 ===
if exist modeles_v3\meilleure_ia.zip (
  set DEPART=modeles_v3\meilleure_ia.zip
) else (
  set DEPART=modeles_v3\depart_v2.zip
)
"%PY%" evaluer.py --ia %DEPART% --test standard --note "depart de la nuit"
echo.
echo === 3/5 Entrainement (le plus long) ===
"%PY%" entrainer.py --etape 4
echo.
echo === 4/5 Mesures de la nouvelle IA ===
"%PY%" evaluer.py --ia modeles_v3\meilleure_ia.zip --test tout --note "apres la nuit v3"
echo.
echo === 5/5 Export pour le Raspberry Pi ===
"%PY%" exporter_ia.py modeles_v3\meilleure_ia.zip ia_babyfoot.npz
echo.
echo ================================================================
echo  Termine. Resultats dans suivi_v3.csv (colonnes diff_par_point
echo  et mm_loin_par_point). Pour le Pi : ia_babyfoot.npz, dans ce dossier.
echo  Relancer ce fichier une autre nuit = l'IA continue de progresser.
echo ================================================================
pause
