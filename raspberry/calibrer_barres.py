# ============================================================
# CALIBRER_BARRES : refait la calibration de TOUTES les barres (pas -> mm), avec la BALLE.   [01/12]
#
#   cd ~/projet_babyfoot/codev5 && DISPLAY=:0 python3 calibrer_barres.py
#      (ou seulement certaines :  DISPLAY=:0 python3 calibrer_barres.py defense attaque)
#      (seulement les joueurs J2, J3... sans refaire J1 :  DISPLAY=:0 python3 calibrer_barres.py autres)
#
# À faire APRÈS caler_terrain_balle.py. Seul (pas de main.py), écran du Pi, transfo ALLUMÉ, mains loin.
# Ligne de chaque barre (x) : prise dans la CAO. Ensuite, barre au milieu : balle contre CHAQUE autre
# joueur (J2, J3...) -> écart réel de chaque joueur avec J1 (la CAO n'est qu'une valeur de départ).
# Seule inconnue : où est la barre en y selon ses pas. Pour chaque barre, le robot la place à 3 endroits
# (début, milieu, fin de course). À chaque fois : POSE LA BALLE contre le pied de J1 (le joueur le plus
# en HAUT de l'image), bien en face du pied, côté adversaire, puis clique au CENTRE de la balle et Entrée.
# La balle est vue comme en jeu -> le pied ira exactement là où la caméra voit la balle.
# Enregistre calibration_<barre>.json (copies *.avant_calib).
# Touches : clic = placer le point   Entrée = valider   q / Échap = quitter
# ============================================================
import json
import os
import shutil
import sys

import cv2
import numpy as np

import config_axes as ca
import moteurs as M
import vision

FENETRE = "Calibrer les barres"
POSITIONS = (0.03, 0.5, 0.97)      # fractions de la course (les bouts : le gardien en a besoin)
POSITIONS_AUTRES = (0.2, 0.8)      # J2, J3... mesurés à ces 2 endroits (moyenne + contrôle)
# CAO (TABLE_ENSEMBLE_ASM, table_babyfoot.json du simulateur) : ligne x et position des joueurs
CAO = {"gardien": (62.75, [292.4]),
       "defense": (194.25, [171.0, 414.0]),
       "milieu": (457.25, [86.5, 193.5, 292.5, 391.5, 498.5]),
       "attaque": (719.25, [123.75, 296.75, 461.25])}
DOSSIER = os.path.dirname(os.path.abspath(__file__))
clics = []


def souris(evenement, x, y, flags, param):
    if evenement == cv2.EVENT_LBUTTONDOWN:
        clics.append((x, y))


def texte(img, lignes, couleur=(255, 255, 255)):
    for i, t in enumerate(lignes):
        cv2.putText(img, t, (20, 50 + 46 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 7)
        cv2.putText(img, t, (20, 50 + 46 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.2, couleur, 2)


def cliquer(picam2, lien, nom, n_pos, joueur=1, total=None):
    """-> pixel du centre de la balle cliqué, ou None (quitter)."""
    clics.clear()
    while True:
        lien.envoyer()
        img = picam2.capture_array()
        if clics:
            cv2.circle(img, clics[-1], 30, (0, 255, 255), 3)
            cv2.circle(img, clics[-1], 3, (0, 255, 255), -1)
        texte(img, ["%s, position %d/%d : balle contre le pied de J%d%s" % (
            nom.upper(), n_pos, total or len(POSITIONS), joueur, " (le plus en HAUT)" if joueur == 1 else
            " (%de en partant du HAUT)" % joueur),
            "clique au CENTRE de la balle, puis Entree   (q = quitter)"])
        cv2.imshow(FENETRE, img)
        k = cv2.waitKey(15) & 0xFF
        if k in (ord("q"), 27):
            return None
        if k in (13, 10) and clics:
            return clics[-1]


def sauvegarder(nom, pas, y1, decalages, x):
    fichier = ca.fichier_calibration(nom)
    chemin = os.path.join(DOSSIER, fichier)
    c = {}
    if os.path.exists(chemin):
        if not os.path.exists(chemin + ".avant_calib"):
            shutil.copyfile(chemin, chemin + ".avant_calib")
        with open(chemin, encoding="utf-8") as f:
            c = json.load(f)
    c.pop("p1", None), c.pop("p2", None), c.pop("y1", None), c.pop("y2", None)
    c["micropas"] = M.MP
    c["points"] = [[int(p), round(float(y), 2)] for p, y in sorted(zip(pas, y1))]
    c["y_min"] = round(float(min(y1)), 2)
    c["y_max"] = round(float(max(y1)), 2)
    if nom == "gardien":
        c["x_gardien"] = round(float(x), 2)
    else:
        c["axe"] = nom
        c["nb_joueurs"] = len(decalages)
        c["decalages_joueurs"] = [round(float(d), 2) for d in decalages]
        c["x_ligne"] = round(float(x), 2)
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(c, f, indent=4)
    os.sync()
    return fichier


def main():
    actifs = ca.axes_actifs()
    autres_seulement = "autres" in sys.argv[1:]        # seulement J2, J3... (J1 déjà calibré)
    choix = [n for n in sys.argv[1:] if n in actifs] or actifs
    H, H_INV, _ = vision.charger_calibration()
    input("Transfo ALLUMÉ, balle à portée de main, mains loin des barres -> Entrée ")
    import lumiere
    led = lumiere.Lumiere()
    led.fixe()                                       # bande LED allumée (éclairage comme en jeu)
    picam2 = vision.ouvrir_camera(vision.charger_reglages()["exposition"])
    cv2.namedWindow(FENETRE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(FENETRE, 1350, 900)
    cv2.setMouseCallback(FENETRE, souris)
    accels = [min(ca.reglages(n)["accel"] for n in actifs) * M.MP] * 4
    for n in actifs:
        accels[M.VOIE_ESP[n]] = ca.reglages(n)["accel"] * M.MP
    lien = M.LienMoteurs(min(accels), accels)
    axes = [M.AxeMulti(n, lien) for n in actifs]
    try:
        for a in axes:
            print("Référencement %s..." % a.nom)
            a.referencer()
            a.compter_jusquau_contact()
            if not a._degager(100 * M.MP):
                raise RuntimeError("%s : le fin de course ne se relâche pas." % a.nom)
            lien.zero(a.voie)
            a.aller_a(a.centre(), v_max=400 * M.MP)
        if M.ROTATION_ACTIVE:
            for a in axes:
                if a.nom in M.ROTATION_BARRES:
                    lien.rot_zero[a.voie] = M.referencer_rotation(lien, a.nom, a.voie)
        for a in axes:
            if a.nom not in choix:
                continue
            x_cao, ys_cao = CAO[a.nom]
            if not autres_seulement:
                pas, ys = [], []
                for n_pos, f in enumerate(POSITIONS, 1):
                    a.aller_a(int(f * a.course), v_max=400 * M.MP)
                    r = cliquer(picam2, lien, a.nom, n_pos)
                    if r is None:
                        print("Abandon : %s n'est pas modifiée." % a.nom)
                        return
                    X, Y = vision.pixel_vers_mm(H, r[0], r[1])
                    pas.append(a.pos)
                    ys.append(Y)
                    print("  %s à %d pas : balle (= J1) en x = %.0f mm, y = %.1f mm" % (a.nom, a.pos, X, Y))
                pente = np.polyfit(pas, ys, 1)
                residu = max(abs(np.polyval(pente, p) - y) for p, y in zip(pas, ys))
                print("%s : %.3f mm/pas (soit %.2f pas/mm), écart à une droite %.1f mm"
                      % (a.nom, pente[0], 1.0 / abs(pente[0]), residu))
                if residu > 6:
                    print("  ATTENTION : les 3 positions ne sont pas bien alignées (balle mal placée ? clic ?).")
                if a.nom == "gardien":
                    ys = [float(np.polyval(pente, p)) for p in pas]   # droite : bouts propres pour la course
                decalages = [y - ys_cao[0] for y in ys_cao]           # provisoire (CAO), mesuré juste après
                print("  Enregistré : %s" % sauvegarder(a.nom, pas, ys, decalages, x_cao))
            # ----- les AUTRES joueurs : mesurés un par un, barre au milieu de sa course
            cal = ca.calibration(a.nom)
            n_j = len(ys_cao)
            if n_j > 1:
                mesures = {j: [] for j in range(2, n_j + 1)}
                for n_pos, f in enumerate(POSITIONS_AUTRES, 1):      # chaque joueur à 2 endroits
                    a.aller_a(int(f * a.course), v_max=400 * M.MP)
                    y1 = ca.pas_vers_mm(cal, a.pos)                   # J1 d'après la NOUVELLE calibration
                    for j in range(2, n_j + 1):
                        r = cliquer(picam2, lien, a.nom, n_pos, joueur=j, total=len(POSITIONS_AUTRES))
                        if r is None:
                            print("Abandon : joueurs de %s pas modifiés." % a.nom)
                            return
                        X, Y = vision.pixel_vers_mm(H, r[0], r[1])
                        mesures[j].append(Y - y1)
                decalages = [0.0]
                for j in range(2, n_j + 1):
                    m = mesures[j]
                    decalages.append(float(np.mean(m)))
                    print("  %s J%d : %s mm de J1 -> %.1f (CAO : %.1f)%s" % (
                        a.nom, j, " / ".join("%.1f" % v for v in m), np.mean(m), ys_cao[j - 1] - ys_cao[0],
                        "   ATTENTION : les 2 mesures ne sont pas d'accord (mauvais joueur ?)" if max(m) - min(m) > 8 else ""))
                fichier = ca.fichier_calibration(a.nom)
                chemin = os.path.join(DOSSIER, fichier)
                with open(chemin, encoding="utf-8") as f:
                    c = json.load(f)
                c["decalages_joueurs"] = [round(float(d), 2) for d in decalages]
                c["nb_joueurs"] = n_j
                with open(chemin, "w", encoding="utf-8") as f:
                    json.dump(c, f, indent=4)
                os.sync()
                print("  Enregistré : écarts des joueurs de %s." % a.nom)
            a.aller_a(a.centre(), v_max=400 * M.MP)
        print("Fini. Vérifie avec : python3 verifier_joueurs.py")
    finally:
        try:
            if M.ROTATION_ACTIVE:
                M.rotation_au_zero(lien, [a.voie for a in axes])
        except Exception as e:
            print("Rotation : retour à 0 impossible (%s)." % e)
        cv2.destroyAllWindows()
        lien.fermer()
        picam2.stop()
        led.eteindre()
        if M.GPIO is not None:
            M.GPIO.cleanup()


if __name__ == "__main__":
    main()
