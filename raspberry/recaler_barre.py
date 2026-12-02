# ============================================================
# RECALER_BARRE : un fin de course de TRANSLATION a été déplacé -> le 0 de la barre a bougé.
# On mesure de combien avec la caméra, et on décale la calibration d'autant (sans tout refaire).   [30/11]
#
#   DISPLAY=:0 python3 recaler_barre.py defense        (ou gardien / milieu / attaque)
# À lancer SEUL (pas de main.py en même temps), avec l'écran du Pi.
#
# Déroulé :
#   1. référencement de la barre sur son NOUVEAU fin de course (comme au démarrage du jeu)
#   2. la barre va à 3 positions ; à chacune, clique les DEUX BORDS du pied de J1
#      (cercle orange = où l'ANCIENNE calibration place chaque joueur)
#   3. le programme calcule de combien la butée a bougé, et l'enregistre si tu dis oui :
#        calibration_<barre>.json : positions décalées d'autant
#        reglages_axes.json       : course raccourcie (ou allongée) d'autant
#      (copies de sécurité : *.avant_recalage)
#   4. vérification : cercles BLEUS = nouvelle calibration, ils doivent tomber sur les joueurs
#
# Touches (fenêtre active) : Entrée = valider   r = recommencer les clics   q / Échap = quitter
#                            vérification : a / d = barre -/+ 20 pas, m = milieu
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

FENETRE = "Recalage barre"
V_LENT = 400                    # pas/s : déplacements lents
POSITIONS = (0.25, 0.45, 0.65)  # fractions de l'ANCIENNE course où l'on mesure
DOSSIER = os.path.dirname(os.path.abspath(__file__))
clics = []


def souris(evenement, x, y, flags, param):
    if evenement == cv2.EVENT_LBUTTONDOWN:
        clics.append((x, y))


def texte(img, lignes, couleur=(255, 255, 255)):
    for i, t in enumerate(lignes):
        cv2.putText(img, t, (20, 45 + 42 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6)
        cv2.putText(img, t, (20, 45 + 42 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.1, couleur, 2)


def joueurs(img, H_INV, cal, pas, couleur):
    """Dessine où la calibration 'cal' place chaque joueur quand la barre est à 'pas'."""
    y1 = ca.pas_vers_mm(cal, pas)
    for k, d in enumerate(cal["decalages"]):
        c = vision.mm_vers_pixel(H_INV, cal["x_ligne"], y1 + d)
        cv2.circle(img, c, 22, couleur, 3)
        cv2.putText(img, "J%d" % (k + 1), (c[0] + 26, c[1] + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, couleur, 3)


def attendre_clics(picam2, lien, H_INV, cal, pas, consigne):
    """Image en direct jusqu'à 2 clics + Entrée. Nourrit l'ESP32 (chien de garde). None = quitter."""
    clics.clear()
    while True:
        lien.envoyer()
        img = picam2.capture_array()
        joueurs(img, H_INV, cal, pas, (0, 165, 255))
        for p in clics:
            cv2.circle(img, p, 7, (0, 255, 255), -1)
        texte(img, consigne + ["%d / 2 clics%s   r = recommencer   q = quitter" % (
            len(clics), "  -> Entrée pour valider" if len(clics) >= 2 else "")])
        cv2.imshow(FENETRE, img)
        k = cv2.waitKey(15) & 0xFF
        if k in (ord("q"), 27):
            return None
        if k == ord("r"):
            clics.clear()
        if k in (13, 10) and len(clics) >= 2:
            return clics[:2]


def sauvegarder(fichier):
    chemin = os.path.join(DOSSIER, fichier)
    if not os.path.exists(chemin + ".avant_recalage"):
        shutil.copyfile(chemin, chemin + ".avant_recalage")


def main():
    nom = sys.argv[1] if len(sys.argv) > 1 else "defense"
    cal, r = ca.calibration(nom), ca.reglages(nom)
    if cal is None or not r["course_pas"]:
        raise SystemExit("%s : pas de calibration ou pas de course dans reglages_axes.json." % nom)
    course = int(r["course_pas"]) * M.MP
    H, H_INV, _ = vision.charger_calibration()
    print("Barre %s : course actuelle %d pas, %.2f pas/mm, %d joueur(s)." % (
        nom, course, r["pas_par_mm"], len(cal["decalages"])))
    input("Pieds de la barre VERTICAUX, mains loin, alimentation des moteurs allumée -> Entrée ")
    picam2 = vision.ouvrir_camera(vision.charger_reglages()["exposition"])
    cv2.namedWindow(FENETRE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(FENETRE, 1200, 800)
    cv2.setMouseCallback(FENETRE, souris)
    lien = M.LienMoteurs(r["accel"] * M.MP)
    axe = M.AxeMulti(nom, lien)
    try:
        # ----- 1. référencement : exactement comme au démarrage du jeu (moteurs.ProcessusMoteurs.run)
        print("Référencement de %s sur son nouveau fin de course..." % nom)
        axe.referencer()
        axe.compter_jusquau_contact()
        if not axe._degager(100 * M.MP):
            raise RuntimeError("le fin de course ne se relâche pas")
        lien.zero(axe.voie)
        # ----- 2. mesures
        decalages = []
        for f in POSITIONS:
            cible = int(f * course)
            axe.aller_a(cible, v_max=V_LENT)
            pts = attendre_clics(picam2, lien, H_INV, cal, axe.pos, [
                "%s a %d pas : clique les 2 BORDS du pied de J1" % (nom.upper(), axe.pos),
                "(cercle orange J1 = ancienne calibration)"])
            if pts is None:
                print("Abandon : rien n'est modifié.")
                return
            _, y_mesure = vision.pixel_vers_mm(H, (pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2)
            y_ancien = ca.pas_vers_mm(cal, axe.pos)
            pente = (ca.pas_vers_mm(cal, axe.pos + 20) - ca.pas_vers_mm(cal, axe.pos - 20)) / 40.0   # mm par pas
            dp = (y_mesure - y_ancien) / pente
            decalages.append(dp)
            print("  à %d pas : J1 mesuré y = %.1f mm, ancienne calibration %.1f mm -> écart %+.0f pas" % (
                axe.pos, y_mesure, y_ancien, dp))
        dp = float(np.median(decalages))
        etalement = max(decalages) - min(decalages)
        print("\nLe fin de course a bougé de %+.0f pas = %+.1f mm (écart entre les 3 mesures : %.0f pas)." % (
            dp, dp / (r["pas_par_mm"] * M.MP), etalement))
        if etalement > 15:
            print("ATTENTION : les 3 mesures ne sont pas d'accord (> 15 pas) : clics imprécis ? Relance.")
        nouvelle_course = int(round((course - dp) / M.MP))
        print("Nouvelle course : %d pas (avant : %d)." % (nouvelle_course, course // M.MP))
        if input("Enregistrer ? (o / n) ").strip().lower() not in ("o", "oui"):
            print("Rien n'est modifié.")
            return
        # ----- 3. enregistrement
        fichier = ca.fichier_calibration(nom)
        sauvegarder(fichier)
        sauvegarder("reglages_axes.json")
        with open(os.path.join(DOSSIER, fichier), encoding="utf-8") as f:
            c = json.load(f)
        facteur = float(c.get("micropas", 1)) / M.MP
        c["points"] = [[round(p - dp * facteur, 1), y] for p, y in c["points"]]
        nouv = ca.calibration(nom)
        nouv["pas"] = [p - dp for p in nouv["pas"]]
        if nom != "gardien":
            ys = sorted((ca.pas_vers_mm(nouv, 0), ca.pas_vers_mm(nouv, course - dp)))
            c["y_min"] = round(max(min(nouv["y"]), ys[0]), 2)
            c["y_max"] = round(min(max(nouv["y"]), ys[1]), 2)
        with open(os.path.join(DOSSIER, fichier), "w", encoding="utf-8") as f:
            json.dump(c, f, indent=4)
        with open(os.path.join(DOSSIER, "reglages_axes.json"), encoding="utf-8") as f:
            reg = json.load(f)
        reg.setdefault(nom, {})["course_pas"] = nouvelle_course
        with open(os.path.join(DOSSIER, "reglages_axes.json"), "w", encoding="utf-8") as f:
            json.dump(reg, f, indent=4)
        os.sync()
        print("Enregistré : %s et reglages_axes.json (copies *.avant_recalage)." % fichier)
        # ----- 4. vérification avec la nouvelle calibration
        cal = ca.calibration(nom)
        axe.course = nouvelle_course * M.MP
        cible = axe.centre()
        while True:
            axe.viser(cible, V_LENT)
            lien.envoyer()
            img = picam2.capture_array()
            joueurs(img, H_INV, cal, axe.pos, (255, 0, 0))
            texte(img, ["VERIFICATION : les cercles BLEUS doivent etre sur les joueurs",
                        "pos = %d pas   a / d = -/+ 20 pas   m = milieu   q = fin" % axe.pos])
            cv2.imshow(FENETRE, img)
            k = cv2.waitKey(15) & 0xFF
            if k in (ord("q"), 27):
                break
            cible = {ord("a"): cible - 20, ord("d"): cible + 20, ord("m"): axe.centre()}.get(k, cible)
            cible = max(M.m.MARGE_PAS, min(axe.course - M.m.MARGE_PAS, cible))
        axe.aller_a(axe.centre(), v_max=V_LENT)
    finally:
        cv2.destroyAllWindows()
        lien.fermer()
        picam2.stop()
        if M.GPIO is not None:
            M.GPIO.cleanup()


if __name__ == "__main__":
    main()
