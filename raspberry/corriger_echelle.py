# CORRIGER_ECHELLE : remet la grille caméra à la bonne échelle EN TRAVERS (y), d'après les joueurs. [01/12]
# Corrige la grille ET les calibrations des barres avec la même transformation. Copies : *.avant_echelle
import json
import os
import shutil

import numpy as np

DOSSIER = os.path.dirname(os.path.abspath(__file__))
CAO_DERNIER = {"defense": 243.0, "milieu": 412.0, "attaque": 337.5}
Y_CENTRE = 292.5


def lire(nom):
    with open(os.path.join(DOSSIER, nom), encoding="utf-8") as f:
        return json.load(f)


def ecrire(nom, d):
    chemin = os.path.join(DOSSIER, nom)
    if not os.path.exists(chemin + ".avant_echelle"):
        shutil.copyfile(chemin, chemin + ".avant_echelle")
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=4)


def main():
    terrain = lire("calibration_terrain.json")
    if terrain.get("echelle_y_corrigee"):
        print("Déjà corrigé (facteur %.4f). Rien à faire." % terrain["echelle_y_corrigee"])
        return
    ratios = []
    for nom, cao in CAO_DERNIER.items():
        d = lire("calibration_%s.json" % nom)["decalages_joueurs"]
        ratios.append(d[-1] / cao)
        print("  %s : dernier joueur à %.1f mm de J1, CAO %.1f -> rapport %.3f" % (nom, d[-1], cao, d[-1] / cao))
    k = float(np.median(ratios))
    if max(ratios) - min(ratios) > 0.03:
        raise SystemExit("Les barres ne sont pas d'accord entre elles (%s) : je ne corrige rien." % ratios)
    if abs(k - 1) < 0.01:
        print("Échelle déjà bonne (%.3f) : rien à faire." % k)
        return
    print("Grille %.1f %% trop large en y -> correction." % ((k - 1) * 100))

    def y_corr(y):
        return Y_CENTRE + (y - Y_CENTRE) / k

    S = np.array([[1, 0, 0], [0, 1 / k, Y_CENTRE * (1 - 1 / k)], [0, 0, 1]])
    terrain["H"] = (S @ np.array(terrain["H"], dtype=np.float64)).tolist()
    terrain["echelle_y_corrigee"] = round(k, 4)
    for nom in ("gardien", "defense", "milieu", "attaque"):
        fichier = "calibration_gardien.json" if nom == "gardien" else "calibration_%s.json" % nom
        if not os.path.exists(os.path.join(DOSSIER, fichier)):
            continue
        c = lire(fichier)
        c["points"] = [[p, round(y_corr(y), 2)] for p, y in c["points"]]
        for cle in ("y_min", "y_max"):
            if cle in c:
                c[cle] = round(y_corr(c[cle]), 2)
        if "decalages_joueurs" in c:
            c["decalages_joueurs"] = [round(d / k, 2) for d in c["decalages_joueurs"]]
        ecrire(fichier, c)
        print("  %s : corrigé." % fichier)
    ecrire("calibration_terrain.json", terrain)
    os.sync()
    print("Fini : grille et barres corrigées ensemble (facteur %.4f). Copies *.avant_echelle." % k)


if __name__ == "__main__":
    main()
