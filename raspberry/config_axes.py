# ============================================================
# CONFIG_AXES : réglages mécaniques (reglages_axes.json) et calibrations
# visuelles (calibration_<axe>.json) de chaque barre, au même endroit.
# ============================================================
import json
import os

import broches

DOSSIER = os.path.dirname(os.path.abspath(__file__))
MICROPAS = 1

NB_JOUEURS = {"gardien": 1, "defense": 2, "milieu": 5, "attaque": 3}

# Valeurs du gardien (mesurées). Les autres barres utilisent la MÊME vitesse
# tant que leur test 5 n'a pas été enregistré.
GARDIEN = {"niveau_appuye": 1, "niveau_dir_eloigne": 0, "course_pas": 500,
           "pas_par_mm": 2.5, "accel": 40000, "v_max": 3500}


def _lire(fichier):
    try:
        with open(os.path.join(DOSSIER, fichier), "r") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def reglages(nom):
    r = dict(GARDIEN)
    if nom != "gardien":
        r["course_pas"] = None
    r.update({k: v for k, v in ((_lire("reglages_axes.json") or {}).get(nom, {})).items() if v is not None})
    r["accel"] = r.get("accel") or GARDIEN["accel"]
    r["v_max"] = r.get("v_max") or GARDIEN["v_max"]
    return r


def fichier_calibration(nom):
    return "calibration_gardien.json" if nom == "gardien" else "calibration_%s.json" % nom


def calibration(nom):
    """{'pas': [...], 'y': [...] (y du joueur J1, mm), 'decalages': [...], 'x_ligne': X ou None,
        'y_min', 'y_max'} ou None si la barre n'est pas calibrée."""
    c = _lire(fichier_calibration(nom))
    if not c:
        return None
    if "points" in c:
        pts = [(float(p), float(y)) for p, y in c["points"]]
    else:
        pts = [(float(c["p1"]), float(c["y1"])), (float(c["p2"]), float(c["y2"]))]
    facteur = MICROPAS / float(c.get("micropas", 1))
    pts = sorted((p * facteur, y) for p, y in pts)
    ys = [y for _, y in pts]
    return {
        "pas": [p for p, _ in pts],
        "y": ys,
        "decalages": [float(d) for d in c.get("decalages_joueurs", [0.0])],
        "x_ligne": c.get("x_ligne", c.get("x_gardien")),
        "y_min": float(c.get("y_min", min(ys))) if nom != "gardien" else min(ys),
        "y_max": float(c.get("y_max", max(ys))) if nom != "gardien" else max(ys),
    }


def axes_actifs():
    """Barres prêtes à jouer : réglages mécaniques connus ET calibration visuelle faite."""
    return [n for n in broches.AXES if calibration(n) and reglages(n)["course_pas"]]


def interpoler(x, xs, ys):
    """Interpolation linéaire par morceaux (prolongée aux extrémités). xs croissants."""
    if x <= xs[0]:
        i = 0
    elif x >= xs[-1]:
        i = len(xs) - 2
    else:
        i = next(k for k in range(len(xs) - 1) if xs[k] <= x <= xs[k + 1])
    x0, x1, y0, y1 = xs[i], xs[i + 1], ys[i], ys[i + 1]
    return y0 + (x - x0) * (y1 - y0) / (x1 - x0)


def pas_vers_mm(cal, pas):
    return interpoler(pas, cal["pas"], cal["y"])


def mm_vers_pas(cal, y):
    inv = sorted(zip(cal["y"], cal["pas"]))
    return interpoler(y, [a for a, _ in inv], [b for _, b in inv])
