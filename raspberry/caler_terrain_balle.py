# ============================================================
# CALER_TERRAIN_BALLE : refait la grille caméra (pixels -> mm) avec la BALLE posée à 5 endroits connus.   [01/12]
#
#   cd ~/projet_babyfoot/codev5 && DISPLAY=:0 python3 caler_terrain_balle.py
#
# Pas besoin des moteurs (transfo éteint ou allumé, peu importe). Écran du Pi.
# Pour chaque endroit demandé en haut de l'écran : pose la balle, clique au CENTRE de la balle, Entrée.
#   1-4 : les 4 COINS du terrain, balle collée contre les 2 bords (coins de l'IMAGE : haut-gauche, ...)
#   5   : le CENTRE du terrain (point de lancement)
# La balle donne directement le repère où la caméra la verra en jeu (hauteur du centre de la balle comprise).
# Puis : vérification (cadre du terrain + cercles), o = enregistrer, q = annuler.
# Enregistre calibration_terrain.json (copie *.avant_balle) + le cadre lumineux actuel
# (pour le recalage automatique au démarrage si la caméra bouge un peu).
# APRÈS : recalibrer les joueurs avec  DISPLAY=:0 python3 calibrer_barres.py
# ============================================================
import json
import os
import shutil

import cv2
import numpy as np

import calibration_demarrage as CD
import detection_difference as dd
import vision

LONGUEUR_MM = 1045.0          # terrain : ligne de but à ligne de but (CAO TABLE_ENSEMBLE_ASM)
LARGEUR_MM = 585.0            # terrain : bande à bande (CAO)
R = 17.5                      # rayon de la balle
FENETRE = "Caler le terrain (balle)"
POINTS = [("COIN HAUT-GAUCHE de l'image (contre les 2 bords)", R, R),
          ("COIN HAUT-DROITE de l'image (contre les 2 bords)", LONGUEUR_MM - R, R),
          ("COIN BAS-DROITE de l'image (contre les 2 bords)", LONGUEUR_MM - R, LARGEUR_MM - R),
          ("COIN BAS-GAUCHE de l'image (contre les 2 bords)", R, LARGEUR_MM - R),
          ("CENTRE du terrain (point de lancement)", LONGUEUR_MM / 2, LARGEUR_MM / 2)]
clic = []


def souris(evenement, x, y, flags, param):
    if evenement == cv2.EVENT_LBUTTONDOWN:
        clic[:] = [(x, y)]


def texte(img, lignes):
    for i, t in enumerate(lignes):
        cv2.putText(img, t, (20, 50 + 46 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (0, 0, 0), 7)
        cv2.putText(img, t, (20, 50 + 46 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (255, 255, 255), 2)


def cadre_actuel(picam2):
    """Cadre lumineux dans l'image (comme calibration_demarrage), ou None."""
    E = vision.ECHELLE_TRAITEMENT
    gris = []
    for _ in range(40):
        img = picam2.capture_array()
        gris.append(dd.preparer(cv2.resize(img, None, fx=E, fy=E, interpolation=cv2.INTER_AREA))[1])
    z = CD._interieur(np.percentile(np.stack(gris), 3, axis=0).astype(np.float32))
    if z is None:
        return None
    ys, xs = np.nonzero(z)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def main():
    import lumiere
    led = lumiere.Lumiere()
    led.fixe()                                       # éclairage comme en jeu
    picam2 = vision.ouvrir_camera(vision.charger_reglages()["exposition"])
    cv2.namedWindow(FENETRE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(FENETRE, 1350, 900)
    cv2.setMouseCallback(FENETRE, souris)
    try:
        px = []
        for i, (ou, X, Y) in enumerate(POINTS, 1):
            clic.clear()
            while True:
                img = picam2.capture_array()
                for p in px:
                    cv2.circle(img, p, 8, (0, 255, 0), -1)
                if clic:
                    cv2.circle(img, clic[0], 30, (0, 255, 255), 3)
                    cv2.circle(img, clic[0], 3, (0, 255, 255), -1)
                texte(img, ["%d/%d : balle au %s" % (i, len(POINTS), ou),
                            "clique au CENTRE de la balle, puis Entree   (q = quitter)"])
                cv2.imshow(FENETRE, img)
                k = cv2.waitKey(15) & 0xFF
                if k in (ord("q"), 27):
                    print("Abandon : rien n'est modifié.")
                    return
                if k in (13, 10) and clic:
                    px.append(clic[0])
                    break
        mm = np.float64([(X, Y) for _, X, Y in POINTS])
        H, _ = cv2.findHomography(np.float64(px), mm, 0)
        ecarts = np.hypot(*(cv2.perspectiveTransform(np.float64(px).reshape(-1, 1, 2), H).reshape(-1, 2) - mm).T)
        print("Grille calculée : écart aux 5 points %.1f mm en moyenne (max %.1f)." % (ecarts.mean(), ecarts.max()))
        if ecarts.max() > 10:
            print("ATTENTION : un point colle mal (clic à côté ? balle pas au bon endroit ?).")
        H_INV = np.linalg.inv(H)
        while True:                                   # vérification
            img = picam2.capture_array()
            coins = [vision.mm_vers_pixel(H_INV, a, b) for a, b in
                     ((0, 0), (LONGUEUR_MM, 0), (LONGUEUR_MM, LARGEUR_MM), (0, LARGEUR_MM))]
            cv2.polylines(img, [np.array(coins, np.int32)], True, (0, 255, 0), 3)
            for X, Y in mm:
                cv2.circle(img, vision.mm_vers_pixel(H_INV, X, Y), 30, (255, 0, 0), 3)
            texte(img, ["VERT = bords du terrain, BLEU = les 5 points : bien places ?",
                        "ecart %.1f mm.   o = enregistrer   q = annuler" % ecarts.mean()])
            cv2.imshow(FENETRE, img)
            k = cv2.waitKey(15) & 0xFF
            if k in (ord("q"), 27):
                print("Rien n'est modifié.")
                return
            if k == ord("o"):
                break
        cadre = cadre_actuel(picam2)
        chemin = vision.FICHIER_TERRAIN
        calib = {}
        if os.path.exists(chemin):
            if not os.path.exists(chemin + ".avant_balle"):
                shutil.copyfile(chemin, chemin + ".avant_balle")
            with open(chemin, encoding="utf-8") as f:
                calib = json.load(f)
        calib["H"] = H.tolist()
        calib["terrain_mm"] = [LONGUEUR_MM, LARGEUR_MM]
        if cadre is not None:
            calib["cadre_px"] = cadre
        else:
            print("ATTENTION : cadre lumineux pas trouvé (bande LED éteinte ?) : recalage auto au démarrage désactivé.")
            calib["cadre_px"] = None
        with open(chemin, "w", encoding="utf-8") as f:
            json.dump(calib, f, indent=4)
        os.sync()
        print("Enregistré : calibration_terrain.json (copie : calibration_terrain.json.avant_balle), cadre %s." % cadre)
        print("Maintenant : DISPLAY=:0 python3 calibrer_barres.py")
    finally:
        cv2.destroyAllWindows()
        picam2.stop()
        led.eteindre()


if __name__ == "__main__":
    main()
