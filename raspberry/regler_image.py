# ============================================================
# REGLER_IMAGE : rend l'image de la caméra NETTE (mise au point) et moins bruitée.   [25/11]
#
#   DISPLAY=:0 python3 regler_image.py
#
# La Camera Module 3 a une mise au point MOTORISÉE. Si personne ne la règle, elle reste au
# réglage d'usine (loin) : le terrain, tout proche, est FLOU. Ici on la règle une fois pour toutes.
#
#   a      : mise au point AUTOMATIQUE (pose un objet net au centre : la balle, un papier écrit)
#   + / -  : mise au point à la main (regarde le chiffre NETTETÉ : le plus grand = le plus net)
#   g / h  : gain + / -   (moins de gain = moins de grain ; 1.0 = minimum)
#   s      : enregistrer (reglages_camera.json, utilisé ensuite par vision.py)
#   q      : quitter
# Après un changement : refaire le terrain vide (etalonner_fond.py, touche f).
# ============================================================
import json
import os
import time

import cv2
import numpy as np

import vision

FICHIER = os.path.join(vision.DOSSIER, "reglages_camera.json")
E = vision.ECHELLE_TRAITEMENT

r_cam = {}
if os.path.exists(FICHIER):
    r_cam = json.load(open(FICHIER))
reglages = vision.charger_reglages()
picam2 = vision.ouvrir_camera(reglages["exposition"])
try:
    import lumiere
    led = lumiere.Lumiere()
    led.fixe()
except Exception:
    led = None

lentille = float(r_cam.get("lentille", 2.0))     # en dioptries (1/distance en m) : 2.0 = 50 cm
gain = float(r_cam.get("gain", 1.0))
picam2.set_controls({"AfMode": 0, "LensPosition": lentille, "AnalogueGain": gain})
meta = picam2.capture_metadata()
print("Au démarrage : mise au point %.2f, gain %.2f, exposition %s" % (
    meta.get("LensPosition", -1), meta.get("AnalogueGain", -1), meta.get("ExposureTime")))

cv2.namedWindow("Image", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Image", 900, 600)
cv2.namedWindow("Zoom centre", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Zoom centre", 600, 400)
auto_jusqua = 0.0
print("a = mise au point auto   +/- = à la main   g/h = gain   s = enregistrer   q = quitter")
try:
    while True:
        img = picam2.capture_array()
        h, w = img.shape[:2]
        centre = img[h // 3:2 * h // 3, w // 3:2 * w // 3]
        nettete = cv2.Laplacian(cv2.cvtColor(centre, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        if auto_jusqua and time.monotonic() > auto_jusqua:      # fin de l'autofocus : on fige
            meta = picam2.capture_metadata()
            lentille = float(meta.get("LensPosition", lentille))
            picam2.set_controls({"AfMode": 0, "LensPosition": lentille})
            auto_jusqua = 0.0
            print("Mise au point auto trouvée : %.2f" % lentille)
        vue = cv2.resize(img, None, fx=E, fy=E, interpolation=cv2.INTER_AREA)
        txt = "NETTETE %.0f   mise au point %.2f (+/-, a=auto)   gain %.1f (g/h)   s=enregistrer" % (nettete, lentille, gain)
        cv2.putText(vue, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if auto_jusqua:
            cv2.putText(vue, "MISE AU POINT AUTO...", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("Image", vue)
        cv2.imshow("Zoom centre", centre)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("+"), ord("=")):
            lentille = min(10.0, lentille + 0.1)
            picam2.set_controls({"AfMode": 0, "LensPosition": lentille})
        elif k == ord("-"):
            lentille = max(0.0, lentille - 0.1)
            picam2.set_controls({"AfMode": 0, "LensPosition": lentille})
        elif k == ord("a"):
            picam2.set_controls({"AfMode": 1, "AfTrigger": 0})
            auto_jusqua = time.monotonic() + 2.5
        elif k == ord("g"):
            gain = min(8.0, gain + 0.5)
            picam2.set_controls({"AnalogueGain": gain})
        elif k == ord("h"):
            gain = max(1.0, gain - 0.5)
            picam2.set_controls({"AnalogueGain": gain})
        elif k == ord("s"):
            with open(FICHIER, "w") as f:
                json.dump({"lentille": round(lentille, 2), "gain": gain}, f, indent=4)
            print("Enregistré dans reglages_camera.json : mise au point %.2f, gain %.1f" % (lentille, gain))
            print("-> refais le terrain vide : DISPLAY=:0 python3 etalonner_fond.py  (touche f)")
        elif k in (ord("q"), 27):
            break
finally:
    picam2.stop()
    if led:
        led.eteindre()
    cv2.destroyAllWindows()
