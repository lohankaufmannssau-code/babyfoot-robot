# ============================================================
# EVALUER v3 : protocole d'évaluation fixe (cahier des charges).
# Toujours les mêmes points tirés au sort (graines fixes), IA sans hasard.
#   python evaluer.py                                   la stratégie à règles (référence)
#   python evaluer.py --ia modeles_v3\meilleure_ia.zip  test standard
#   python evaluer.py --ia X.zip --test tout            standard + robustesse
#   python evaluer.py --ia X.zip --test progres --contre Y.zip
#   ... --note "étape 1, nuit du 8/11"                  (noté dans suivi_v2.csv)
# Tests :
#   standard   : contre les règles niveau 0,6, physique normale, 500 points
#   robustesse : contre les règles niveaux 0,3 / 0,6 / 0,9, physique variable, 3 x 300 points
#   progres    : contre une autre IA (en miroir), 500 points ; gagne si part des buts > 50 %
# v3 : on mesure aussi ce que les barres du robot bougent LOIN de la balle (mm et degrés par
# point) et les changements de sens : c'est ce qui doit baisser (barres calmes).
# ============================================================
import argparse
import csv
import datetime
import os
from multiprocessing import Pool

DOSSIER = os.path.dirname(os.path.abspath(__file__))


def _jouer(args):
    """Joue une liste de points ; renvoie [marqués, encaissés, sans but, mm loin, degrés loin,
    allers-retours, pénalité] (les 4 derniers : sommes sur les points)."""
    ia, contre, niveau, difficulte, graines = args
    import torch
    torch.set_num_threads(1)
    import gestes as G
    from environnement import BabyfootEnv, Mouvement
    modele = None
    if ia:
        from stable_baselines3 import PPO
        modele = PPO.load(ia, device="cpu")
    env = BabyfootEnv("1", niveau=niveau, difficulte=difficulte, auto_jeu=1.0 if contre else 0.0)
    if contre:
        env.regler_adversaires([contre])
    res = [0, 0, 0, 0.0, 0.0, 0, 0.0]
    for g in graines:
        obs, _ = env.reset(seed=g)
        regles = None if modele else G.StrategieRegles(env.jeu, "robot", 1.0, graine=g)
        mv = None if modele else Mouvement(env.jeu, env.mvt_reglages)
        c = []
        while True:
            if modele:
                a, _ = modele.predict(obs, deterministic=True)
                obs, _, fin, tronque, info = env.step(a)
                but = info["but"]
                m = info.get("mouvement")
            else:
                regles.jouer(c); env.adv.jouer(c)
                but, c = env.jeu.avancer()
                mv.pas(regles.g.barre_occupee())
                fin, tronque = but is not None, env.jeu.fini()
                m = mv.stats
            if fin or tronque:
                res[0 if but == "robot" else 1 if but == "humain" else 2] += 1
                if m:
                    res[3] += m["mm_loin"]; res[4] += m["deg_loin"]
                    res[5] += m["aller_retours"]; res[6] += m["penalite"]
                break
    return res


def jouer(ia, points, niveau=0.6, difficulte=0.0, contre=None, coeurs=None, depart=10_000):
    coeurs = coeurs or max(1, (os.cpu_count() or 2) - 1)
    graines = list(range(depart, depart + points))
    paquets = [graines[k::coeurs] for k in range(coeurs) if graines[k::coeurs]]
    with Pool(len(paquets)) as pool:
        r = pool.map(_jouer, [(ia, contre, niveau, difficulte, p) for p in paquets])
    return [sum(x[k] for x in r) for k in range(7)]


def ligne(nom, r, points):
    a, b, n = r[:3]
    print("%-34s %8d %8d %8d %+10.3f %7.0f%% %9.0f %8.0f %7.0f %8.3f" % (
        nom, a, b, n, (a - b) / points, 100 * a / max(1, a + b),
        r[3] / points, r[4] / points, r[5] / points, r[6] / points))
    return (a - b) / points


def noter(ia, test, r, points, note):
    chemin = os.path.join(DOSSIER, "suivi_v3.csv")
    neuf = not os.path.exists(chemin)
    with open(chemin, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        if neuf:
            w.writerow(["date", "ia", "test", "marques", "encaisses", "sans_but", "diff_par_point",
                        "mm_loin_par_point", "degres_loin_par_point", "allers_retours_par_point",
                        "penalite_par_point", "note"])
        w.writerow([datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), ia or "règles", test,
                    r[0], r[1], r[2], "%.3f" % ((r[0] - r[1]) / points), "%.0f" % (r[3] / points),
                    "%.0f" % (r[4] / points), "%.1f" % (r[5] / points), "%.3f" % (r[6] / points), note])


def main():
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--ia", help="modèle .zip (sinon : la stratégie à règles)")
    ap.add_argument("--test", default="standard", choices=["standard", "robustesse", "progres", "tout"])
    ap.add_argument("--contre", help="autre IA pour le test 'progres'")
    ap.add_argument("--points", type=int)
    ap.add_argument("--coeurs", type=int)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    with open(os.path.join(DOSSIER, "config_entrainement.json"), encoding="utf-8") as f:
        ev = json.load(f)["evaluation"]
    print("\n%s\n" % (a.ia or "Stratégie à règles"))
    print("%-34s %8s %8s %8s %10s %8s %9s %8s %7s %8s" % ("test", "marqués", "encaiss.", "sans but", "diff/point",
                                                       "% buts", "mm loin", "° loin", "a-r", "pénal."))
    if a.test in ("standard", "tout"):
        n = a.points or ev["standard"]["points"]
        r = jouer(a.ia, n, ev["standard"]["niveau"], 0.0, coeurs=a.coeurs)
        ligne("standard (règles 0,6)", r, n)
        noter(a.ia, "standard", r, n, a.note)
    if a.test in ("robustesse", "tout"):
        n = a.points or ev["robustesse"]["points"]
        pire = None
        for niv in ev["robustesse"]["niveaux"]:
            r = jouer(a.ia, n, niv, 1.0, coeurs=a.coeurs, depart=20_000)
            d = ligne("robustesse (règles %.1f, variable)" % niv, r, n)
            noter(a.ia, "robustesse %.1f" % niv, r, n, a.note)
            pire = d if pire is None else min(pire, d)
        print("%-34s %+44.3f" % ("  -> pire des trois", pire))
    if a.test == "progres":
        if not (a.ia and a.contre):
            raise SystemExit("--test progres demande --ia et --contre")
        n = a.points or ev["progres"]["points"]
        r = jouer(a.ia, n, contre=a.contre, coeurs=a.coeurs, depart=30_000)
        ligne("progrès (contre %s)" % os.path.basename(a.contre), r, n)
        noter(a.ia, "progres contre " + os.path.basename(a.contre), r, n, a.note)
        print("  -> %s" % ("GAGNE" if r[0] > r[1] else "ne gagne pas"))


if __name__ == "__main__":
    main()
