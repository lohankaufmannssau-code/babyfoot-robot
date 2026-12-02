# ============================================================
# BROCHES : toutes les GPIO du babyfoot, au même endroit (numéros BCM = GPIOxx).
# Valeurs vérifiées avec test_cablage.py (câblage réel du 03/11).
# Si un fil change de place : modifier UNIQUEMENT ce fichier.
# ============================================================

# ---------- Translation (TB6600) : (PUL, DIR, FIN DE COURSE) ----------
# Depuis l'ESP32 : PUL et DIR sont branchés sur l'ESP32 (esp32_babyfoot.ino), le Pi n'utilise
# plus ici que la 3e valeur, le FIN DE COURSE (les 2 premières sont gardées pour les anciens tests).
AXES = {
    "gardien": (23, 18, 17),
    "defense": (27, 22, 5),
    "milieu":  (9, 11, 10),
    "attaque": (19, 13, 6),
}

# ---------- Rotation (L298N) : (INa, INb) ----------
MOTEURS_DC = {
    "gardien": (24, 25),     # DRV5 IN1 / IN2
    "defense": (8, 7),       # DRV5 IN3 / IN4
    "milieu":  (12, 16),     # DRV6 IN1 / IN2
    "attaque": (20, 21),     # DRV6 IN3 / IN4
}

# ---------- Bouton (un seul : clic = difficulté, appui long = start / stop) ----------
BOUTON = 0                   # GPIO0 (broche physique 27)

# ---------- Capteurs de but (barrière IR) : faisceau reçu = 0, balle = 1 ----------
BUT_JOUEURS = (13, 20)       # 2 fins de course, cage des joueurs
BUT_ROBOT = (18, 16)         # 2 fins de course, cage du robot

# ---------- Écrans OLED SSD1306 (adresse 0x3C) : numéro du bus I2C ----------
I2C_ECRAN_ROBOT = 3          # GPIO2 SDA / GPIO3 SCL (bus matériel)
I2C_ECRAN_JOUEURS = 1        # GPIO15 SDA / GPIO14 SCL (dtoverlay i2c-gpio, bus=3)

# ---------- Réservées : ne pas utiliser pour autre chose ----------
RESERVEES = {2: "I2C1 SDA", 3: "I2C1 SCL", 14: "I2C3 SCL", 15: "I2C3 SDA"}
