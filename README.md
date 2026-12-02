# Babyfoot robot

Un babyfoot dont une équipe (gardien, défense, milieu, attaque) est jouée par un robot.
Une caméra sous le terrain suit la balle à 42 images/s, un **Raspberry Pi 5** décide,
un **ESP32-S3** pilote les moteurs (pas à pas pour la translation, moteurs DC pour la rotation).
Une intelligence artificielle est entraînée dans un simulateur sur PC.

| Dossier | Contenu |
| --- | --- |
| `raspberry/` | Code du Pi (Python) : vision, décision, interface, moteurs, calibrations. Lancer `python3 main.py`. |
| `raspberry/simu/` | Les gestes et la physique du simulateur, utilisés par l'IA sur le Pi. |
| `simulateur/` | Simulateur physique + entraînement de l'IA (PPO, stable-baselines3) sur PC Windows. |
| `esp32/` | Firmware de l'ESP32-S3 (Arduino). |

## Documentation

- **Comment marche le code** (architecture, matériel, fichiers, IA) :
  https://claude.ai/artifact/3PZzTtVeGfbMktxS1LnZ5n
- **Protocole de démarrage et d'arrêt** :
  https://claude.ai/artifact/KdxaKL62WCRdcaF7ZTEXCT

## Démarrage rapide (Pi)

```
cd raspberry
python3 main.py
```
Les écrans guident la calibration caméra (retirer la balle, bouger les barres 15 s,
allumer le transfo). Ensuite : clic = niveau (1 facile, 2 normal, 3 IA), appui long = jouer.

## Entraîner l'IA (PC)

Dans `simulateur/`, avec un environnement Python (numpy, torch, stable-baselines3, gymnasium) :
lancer le dernier `.bat` d'entraînement (`23_ENTRAINEMENT_v3_3_barrieres.bat`),
puis `19_exporter_ia_pour_le_pi.bat` et copier `ia_babyfoot.npz` + `gestes.py` sur le Pi.

## Ce qui n'est pas dans le dépôt

Musiques et sons (droits d'auteur), modèles et journaux d'entraînement (trop gros),
fichiers produits à chaque partie (`journal.csv`, `fond_terrain.npz`). Voir `.gitignore`.

## Sécurité

Ne jamais mettre 3,3 V, 5 V ou 12 V directement sur une broche GPIO.
Toujours éteindre le Pi avec le bouton d'arrêt avant de couper le courant.
