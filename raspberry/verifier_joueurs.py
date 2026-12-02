# ============================================================
# VERIFIER_JOUEURS : où le robot CROIT que sont ses joueurs, dessiné sur la photo.   [01/12]
#
#   cd ~/projet_babyfoot/codev5 && python3 verifier_joueurs.py
#
# À lancer SEUL (pas de main.py en même temps). Transfo ALLUMÉ, mains loin, balle retirée.
# Référence les 4 barres (comme au démarrage du jeu), met les pieds verticaux, puis place les
# barres à 3 positions (20 %, 50 %, 80 % de leur course). À chaque position : une photo
# verif_joueurs_1.jpg, _2.jpg, _3.jpg avec :
#   cercles de couleur = où le robot croit que sont ses joueurs (un par joueur, nom de la barre)
#   cadre vert         = bords du terrain d'après la calibration caméra
# Si les cercles tombent à côté des vrais joueurs : on voit de combien et dans quel sens.
# Rien n'est modifié (aucun fichier de réglage touché).
# ============================================================
import os
import time

import cv2
import numpy as np

import config_axes as ca
import moteurs as M
import vision

DOSSIER = os.path.dirname(os.path.abspath(__file__))
POSITIONS = (0.2, 0.5, 0.8)
COULEURS = {"gardien": (0, 0, 255), "defense": (255, 0, 0), "milieu": (0, 200, 255), "attaque": (255, 0, 255)}


def attendre(lien, s):
    t = time.monotonic() + s
    while time.monotonic() < t:
        lien.envoyer()                  # chien de garde de l'ESP32
        time.sleep(0.01)


def photo(picam2, lien):
    for _ in range(6):                  # vide les images en attente
        lien.envoyer()
        img = picam2.capture_array()
    return img


def dessiner(img, H_INV, axes, TW, TH):
    coins = [vision.mm_vers_pixel(H_INV, X, Y) for X, Y in ((0, 0), (TW, 0), (TW, TH), (0, TH))]
    cv2.polylines(img, [np.array(coins, np.int32)], True, (0, 255, 0), 3)
    for a in axes:
        cal = ca.calibration(a.nom)
        x = cal["x_ligne"] if cal["x_ligne"] is not None else vision.charger_x_gardien()
        y1 = a.pas_vers_mm(a.pos)
        c = COULEURS.get(a.nom, (255, 255, 255))
        for k, d in enumerate(cal["decalages"]):
            p = vision.mm_vers_pixel(H_INV, x, y1 + d)
            cv2.circle(img, p, 24, (0, 0, 0), 7)
            cv2.circle(img, p, 24, c, 3)
            cv2.putText(img, "%s%d" % (a.nom[:3].upper(), k + 1), (p[0] + 28, p[1] + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 6)
            cv2.putText(img, "%s%d" % (a.nom[:3].upper(), k + 1), (p[0] + 28, p[1] + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, 2)
    return img


def main():
    noms = ca.axes_actifs()
    H, H_INV, (TW, TH) = vision.charger_calibration()
    input("Transfo ALLUMÉ, balle RETIRÉE, mains loin des barres -> Entrée ")
    import lumiere
    led = lumiere.Lumiere()
    led.fixe()                                       # bande LED allumée (éclairage comme en jeu)
    picam2 = vision.ouvrir_camera(vision.charger_reglages()["exposition"])
    accels = [min(ca.reglages(n)["accel"] for n in noms) * M.MP] * 4
    for n in noms:
        accels[M.VOIE_ESP[n]] = ca.reglages(n)["accel"] * M.MP
    lien = M.LienMoteurs(min(accels), accels)
    axes = [M.AxeMulti(n, lien) for n in noms]
    try:
        for a in axes:
            print("Référencement %s..." % a.nom)
            a.referencer()
            a.compter_jusquau_contact()
            if not a._degager(100 * M.MP):
                raise RuntimeError("%s : le fin de course ne se relâche pas." % a.nom)
            lien.zero(a.voie)
        if M.ROTATION_ACTIVE:
            for a in axes:
                if a.nom in M.ROTATION_BARRES:
                    print("Rotation %s : pieds à la verticale..." % a.nom)
                    lien.rot_zero[a.voie] = M.referencer_rotation(lien, a.nom, a.voie)
        for i, f in enumerate(POSITIONS, 1):
            for a in axes:
                a.aller_a(int(f * a.course), v_max=400 * M.MP)
            attendre(lien, 0.8)
            img = dessiner(photo(picam2, lien), H_INV, axes, TW, TH)
            img = cv2.resize(img, (1200, 800), interpolation=cv2.INTER_AREA)
            nom = os.path.join(DOSSIER, "verif_joueurs_%d.jpg" % i)
            cv2.imwrite(nom, img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            print("Photo %d/3 : %s   (%s)" % (i, nom, ", ".join(
                "%s J1 y=%.0f mm" % (a.nom, a.pas_vers_mm(a.pos)) for a in axes)))
        for a in axes:
            a.aller_a(a.centre(), v_max=400 * M.MP)
        print("Fini. Envoie les 3 photos verif_joueurs_*.jpg.")
    finally:
        try:
            if M.ROTATION_ACTIVE:
                M.rotation_au_zero(lien, [a.voie for a in axes])
        except Exception as e:
            print("Rotation : retour à 0 impossible (%s)." % e)
        lien.fermer()
        picam2.stop()
        led.eteindre()
        if M.GPIO is not None:
            M.GPIO.cleanup()


if __name__ == "__main__":
    main()
