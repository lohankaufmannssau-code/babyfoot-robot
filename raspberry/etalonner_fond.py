# ============================================================
# ETALONNER_FOND : apprend le TERRAIN VIDE pour la détection par différence.   [25/11 v2]
#
#   DISPLAY=:0 python3 etalonner_fond.py
#
# Bande LED allumée (comme en jeu). Exposition réglable avec + / - (6000 conseillé).
#   1. RETIRE LA BALLE du terrain.
#   2. Appuie sur  f , puis pendant 15 s BOUGE TOUTES LES BARRES (translations, pieds levés/baissés).
#   3. C'est enregistré tout seul (fond_terrain.npz + exposition dans reglages_balle.json).
#      Puis mode TEST : remets la balle, elle doit être entourée en VERT partout.
#   q = quitter.  À refaire si la lumière de la salle change beaucoup ou si la caméra bouge.
# ============================================================
import json
import time

import cv2
import numpy as np

import detection_difference as dd
import vision

DUREE_S = 15.0
E = vision.ECHELLE_TRAITEMENT

reglages = vision.charger_reglages()
H, H_INV, (TW, TH) = vision.charger_calibration()
cx0, cy0 = vision.mm_vers_pixel(H_INV, TW / 2, TH / 2)
cx1, cy1 = vision.mm_vers_pixel(H_INV, TW / 2 + 17.5, TH / 2)
rayon_petit = np.hypot(cx1 - cx0, cy1 - cy0) * E          # rayon de la balle dans l'image 900x600


def zone_calibration(forme):
    """Zone du terrain d'après la calibration (si le cadre lumineux n'est pas trouvé)."""
    m = vision.MARGE_TERRAIN_MM
    coins = [vision.mm_vers_pixel(H_INV, X, Y) for X, Y in ((m, m), (TW - m, m), (TW - m, TH - m), (m, TH - m))]
    z = np.zeros(forme, np.uint8)
    k = E * dd.ECHELLE
    cv2.fillPoly(z, [np.array([[int(px * k), int(py * k)] for px, py in coins], np.int32)], 255)
    return z


expo = reglages["exposition"] if reglages["exposition"] <= 8000 else 6000
picam2 = vision.ouvrir_camera(expo)
try:
    import lumiere
    led = lumiere.Lumiere()
    led.fixe()
except Exception:
    led = None
cv2.namedWindow("Terrain", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Terrain", 900, 600)
detecteur = dd.DetecteurDifference.charger(rayon_petit)
etat = "test" if detecteur is not None else "attente"
pile, gris, t0 = [], [], 0.0
n = 0
print("+/- = exposition   f = apprendre le terrain vide (balle retirée, 15 s en bougeant les barres)   q = quitter")
try:
    while True:
        img = picam2.capture_array()
        petit = cv2.resize(img, None, fx=E, fy=E, interpolation=cv2.INTER_AREA)
        vue = petit.copy()
        n += 1
        if etat == "capture":
            reste = DUREE_S - (time.monotonic() - t0)
            if n % 2 == 0:
                b_, g_ = dd.preparer(petit)
                pile.append(b_)
                gris.append(g_)
            cv2.putText(vue, "PAS DE BALLE - BOUGE LES BARRES : %.0f s" % max(0, reste), (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            if reste <= 0:
                ref = np.percentile(np.stack(pile), 97, axis=0).astype(np.float32)
                gris = np.stack(gris)
                sombre = np.percentile(gris, 3, axis=0).astype(np.float32)
                interieur = dd.zone_depuis_bande(np.median(gris, axis=0))
                if interieur is None:
                    print("Cadre lumineux non trouvé : zone du terrain prise dans la calibration.")
                    interieur = zone_calibration(ref.shape)
                zone, bord, bande = dd.zones(interieur, sombre)
                np.savez_compressed(dd.FICHIER_FOND, ref=ref, zone=zone, sombre=sombre, bord=bord, bande=bande, expo=expo)
                r = vision.charger_reglages()
                r["exposition"] = int(expo)
                with open(vision.FICHIER_REGLAGES, "w") as f:
                    json.dump(r, f, indent=4)
                print("Terrain vide enregistré (%d images, exposition %d). Mode TEST : remets la balle." % (len(pile), expo))
                pile, gris = [], []
                detecteur = dd.DetecteurDifference(ref, zone, rayon_petit, sombre, bord, bande)
                etat = "test"
        elif etat == "test":
            p = detecteur.detecter(petit)
            zz = cv2.resize(detecteur.zone, (vue.shape[1], vue.shape[0]), interpolation=cv2.INTER_NEAREST)
            cs, _ = cv2.findContours((zz > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vue, cs, -1, (0, 255, 255), 1)
            if p is not None:
                cv2.circle(vue, (int(p[0]), int(p[1])), int(rayon_petit) + 6, (0, 255, 0), 3)
                txt = "BALLE  score %.0f" % detecteur.score
            else:
                txt = "pas de balle"
            cv2.putText(vue, "TEST : %s   (f = refaire le terrain vide, q = quitter)" % txt, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.putText(vue, "expo %d (+/-)   RETIRE LA BALLE puis appuie sur f" % expo, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("Terrain", vue)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("+"), ord("="), ord("-")) and etat != "capture":
            expo += 1000 if k != ord("-") else -1000
            expo = max(1000, min(vision.EXPO_MAX, expo))
            picam2.set_controls({"ExposureTime": expo})
            print("Exposition :", expo, "-> refais le terrain vide (f)")
            etat = "attente"
        elif k == ord("f") and etat != "capture":
            pile, gris, t0, etat = [], [], time.monotonic(), "capture"
            print("Capture du terrain vide : 15 s, bouge les barres, PAS de balle.")
        elif k in (ord("q"), 27):
            break
finally:
    picam2.stop()
    if led:
        led.eteindre()
    cv2.destroyAllWindows()
