@echo off
cd /d "C:\Users\USER\Documents\Projet par d?faut\Projet_Etudiant_Classification_EEG_Methode_Simple"
echo Lancement de l'interface EEG...
python -m src.gui
if errorlevel 1 (
  echo.
  echo ERREUR - voir message ci-dessus.
  pause
)
