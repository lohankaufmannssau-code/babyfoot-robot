# BOUTON_ARRET : bouton entre GPIO26 (broche 37) et GND. Appui de 2 s = arrêt propre du Pi :
#   1. main.py est arrêté comme avec Ctrl+C (barres rangées, pieds à 0)
#   2. animation « ARRÊT EN COURS » sur les deux écrans pendant ce temps
#   3. « AU REVOIR », puis arrêt du Raspberry Pi
import os
import subprocess
import signal
import sys
import time

from gpiozero import Button
from PIL import ImageDraw

DOSSIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DOSSIER)
ATTENTE_MAX = 25.0              # s : temps laissé à main.py pour ranger les barres

b = Button(26, pull_up=True, hold_time=2.0, bounce_time=0.05)


def ecrans():
    try:
        import broches
        import interface as I
        devs = []
        for port in (broches.I2C_ECRAN_ROBOT, broches.I2C_ECRAN_JOUEURS):
            try:
                devs.append(I.creer_ecran(port))
            except Exception as e:
                print("Écran bus %d : %s" % (port, e), flush=True)
        return I, devs
    except Exception as e:
        print("Écrans indisponibles (%s)" % e, flush=True)
        return None, []


def ligne(I, d, texte, y, taille_max, fine=False):
    for taille in range(taille_max, 5, -1):
        pol = I._police(taille, fine)
        bb = d.textbbox((0, 0), texte, font=pol)
        if bb[2] - bb[0] <= I.LARGEUR - 4:
            break
    I.texte_centre(d, texte, pol, y)


def image_arret(I, k):
    img = I.image_vide()
    d = ImageDraw.Draw(img)
    cx, cy, r = 16, 18, 12                       # icône marche/arrêt qui tourne
    debut = (k * 30) % 360
    d.arc((cx - r, cy - r, cx + r, cy + r), start=debut - 60, end=debut + 240, fill=255, width=3)
    d.line((cx, cy - r - 3, cx, cy + 2), fill=255, width=3)
    ligne(I, d, "AR", 42, 15)
    ligne(I, d, "RÊT", 62, 15)
    ligne(I, d, "EN", 86, 10, fine=True)
    ligne(I, d, "COURS", 99, 10, fine=True)
    p = min(1.0, k / 20.0)                       # barre de progression
    d.rectangle((3, 118, 28, 124), outline=255)
    d.rectangle((3, 118, 3 + int(25 * p), 124), fill=255)
    return img


def envoyer(I, devs, img):
    if I.DECALAGE_X:
        dec = I.image_vide()
        dec.paste(img, (I.DECALAGE_X, 0))
        img = dec
    img = img.rotate(90, expand=True)
    for dev in devs:
        try:
            dev.display(img)
        except Exception:
            pass


def main_tourne():
    return subprocess.run(["pgrep", "-f", "python3 main.py"], capture_output=True).returncode == 0


def arreter():
    print("Bouton d'arrêt : arrêt du Raspberry Pi.", flush=True)
    subprocess.run(["pkill", "-INT", "-f", "python3 main.py"])      # comme Ctrl+C : barres rangées
    I, devs = ecrans()
    t0, k = time.monotonic(), 0
    while True:
        if I is not None:
            envoyer(I, devs, image_arret(I, k))
        k += 1
        time.sleep(0.15)
        fini = time.monotonic() - t0 > 3.0 and not main_tourne()   # au moins 3 s d'animation
        if fini or time.monotonic() - t0 > ATTENTE_MAX:
            break
    if I is not None:
        envoyer(I, devs, I.image_lignes(["AU", "RE", "VOIR"]))
    os.sync()
    os.system("systemctl poweroff")


b.when_held = arreter
signal.pause()
