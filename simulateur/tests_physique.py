# ============================================================
# TESTS DE LA PHYSIQUE v2 : cas fixes (rebond, arrêt, tir, blocage...) + vitesse.
#   python tests_physique.py            tous les tests, image tests_physique.png
#   python tests_physique.py --vitesse  seulement la mesure de vitesse
# Chaque test affiche OK / ÉCHEC avec la valeur mesurée. Ces mêmes cas serviront à
# comparer le simulateur aux mesures sur la vraie table.
# ============================================================
import argparse
import math
import os
import time

import numpy as np

import physique as ph
from jeu import Jeu, parametres, L, W, R, HX, HY, PIED, TETE, H_AXE, BUT_Y0, BUT_Y1

DOSSIER = os.path.dirname(os.path.abspath(__file__))
GARDIEN, DEFENSE, MILIEU, ATTAQUE = 0, 1, 2, 3


def table_vide(**reglages):
    """Partie sans pente, toutes les barres pied levé (à l'horizontale) : la balle passe dessous."""
    p = parametres()
    p.update(reglages)
    j = Jeu(p, graine=0)
    j.engager(pos=(L / 2, W / 2), vel=(0, 0))
    j.P[ph.P_PX] = j.P[ph.P_PY] = 0.0
    for i in range(8):
        lever(j, i)
    return j


def lever(j, i):
    j.Bb[i, ph.B_TH] = j.Bb[i, ph.B_THC] = math.pi / 2
    j.Bb[i, ph.B_MODE] = 0.0


def placer(j, i, theta=0.0, s=0.0):
    j.Bb[i, ph.B_TH] = j.Bb[i, ph.B_THC] = theta
    j.Bb[i, ph.B_S] = j.Bb[i, ph.B_SC] = s


def lancer(j, x, y, vx, vy):
    j.A[:] = (x, y, vx, vy, -1, -1)
    j.histo.clear(); j._noter()


def enregistrer(j, duree, barre=None, pendant=None):
    """Simule par pas de 1 ms et garde la trajectoire (t, x, y, v, theta, bloquée)."""
    traj, buts, contacts = [], [], []
    n = int(round(duree / j.p["dt"]))
    for k in range(n):
        if pendant:
            pendant(j, k * j.p["dt"])
        but, c = j.avancer(j.p["dt"])
        contacts += c
        x, y, vx, vy = j.balle
        th = j.Bb[barre, ph.B_TH] if barre is not None else 0.0
        traj.append((j.t, x, y, math.hypot(vx, vy), vx, vy, th, j.bloquee_par()))
        if but:
            buts.append(but)
            break
    return traj, buts, contacts


RESULTATS = []
ANGLE_PASSE = 73


def verifier(nom, ok, detail):
    RESULTATS.append((nom, ok, detail))
    print("%-34s %-6s %s" % (nom, "OK" if ok else "ÉCHEC", detail))


# ------------------------------------------------------------------ les cas
def test_rebond_bande():
    j = table_vide()
    lancer(j, 500, 300, 0, -2000)
    traj, _, _ = enregistrer(j, 0.4)
    k = next(i for i, t in enumerate(traj) if t[5] > 0)
    v0, v1 = abs(traj[k - 1][5]), abs(traj[k][5])
    e = j.p["contacts.restitution_bande"]
    verifier("Rebond sur la bande", abs(v1 / v0 - e) < 0.03, "rapport %.2f (réglage %.2f)" % (v1 / v0, e))
    return "Rebond sur la bande", traj, None


def test_rebond_pied():
    j = table_vide()
    placer(j, DEFENSE, 0.0)
    y = j.joueurs_y(DEFENSE)[0]
    lancer(j, 400, y, -2000, 0)
    traj, _, c = enregistrer(j, 0.4, DEFENSE)
    vx0, vx1 = c[0]["v_avant"][0], c[0]["v_apres"][0]
    e = j.p["contacts.restitution_joueur"]
    verifier("Rebond sur un pied immobile", abs(-vx1 / vx0 - e) < 0.05,
             "rapport %.2f (réglage %.2f)" % (-vx1 / vx0, e))
    return "Rebond sur un pied vertical", traj, (DEFENSE, j)


def test_passe_dessous():
    j = table_vide()
    placer(j, DEFENSE, math.pi / 2)
    y = j.joueurs_y(DEFENSE)[0]
    lancer(j, 400, y, -2000, 0)
    traj, _, c = enregistrer(j, 0.2, DEFENSE)
    passe = min(t[1] for t in traj) < j.Bb[DEFENSE, ph.B_X] - 30 and not c
    verifier("Pied levé : la balle passe dessous", passe, "aucun contact" if not c else "%d contact(s)" % len(c))
    return "Pied levé à 90° : la balle passe", traj, (DEFENSE, j)


def test_angle_limite():
    """Angle à partir duquel la balle passe sous le pied (géométrie de la CAO)."""
    lim = None
    for deg in range(30, 91):
        j = table_vide()
        placer(j, DEFENSE, math.radians(deg))
        lancer(j, 400, j.joueurs_y(DEFENSE)[0], -1500, 0)
        _, _, c = enregistrer(j, 0.25, DEFENSE)
        if not c:
            lim = deg
            break
    # attendu : le coin bas du pied passe au-dessus de la balle (z > 35 mm)
    th = math.acos((H_AXE - 2 * R) / math.hypot(PIED, HX)) + math.atan2(HX, PIED)
    global ANGLE_PASSE
    ANGLE_PASSE = lim or 73
    verifier("Angle où la balle passe dessous", lim is not None and abs(lim - math.degrees(th)) < 4,
             "%s° (géométrie : %.0f°)" % (lim, math.degrees(th)))


def test_arret_gardien():
    j = table_vide()
    placer(j, GARDIEN, 0.0)
    yb = (BUT_Y0 + BUT_Y1) / 2
    placer(j, GARDIEN, 0.0, yb - j.base[GARDIEN, 0])
    lancer(j, 600, yb + 20, -3000, -40)
    traj, buts, _ = enregistrer(j, 1.0, GARDIEN)
    verifier("Gardien arrête un tir à 3 m/s", "humain" not in buts,
             "but encaissé" if "humain" in buts else "arrêté")
    return "Arrêt du gardien (tir à 3 m/s)", traj, (GARDIEN, j)


def test_but():
    j = table_vide()
    lancer(j, 850, 292, 3000, 0)
    _, buts, _ = enregistrer(j, 1.0)
    verifier("But marqué dans le but adverse", buts == ["robot"], str(buts))
    j = table_vide()
    lancer(j, 850, BUT_Y0 - 30, 3000, 0)
    _, buts, _ = enregistrer(j, 1.0)
    verifier("Tir à côté : pas de but", not buts, str(buts))


def test_poteau():
    j = table_vide()
    lancer(j, 900, BUT_Y1 + 5, 2500, 0)
    traj, buts, _ = enregistrer(j, 0.4)
    verifier("Tir sur le poteau : rebond", not buts and traj[-1][4] < 0, "vx final %.0f" % traj[-1][4])


def test_tir():
    j = table_vide()
    placer(j, ATTAQUE, 0.0)
    yj = j.joueurs_y(ATTAQUE)[1]
    lancer(j, j.Bb[ATTAQUE, ph.B_X] + 32, yj, 0, 0)
    etat = {"phase": "armer"}

    def tir(j, t):
        th = j.Bb[ATTAQUE, ph.B_TH]
        if etat["phase"] == "armer":
            j.viser_angle(ATTAQUE, -0.8)
            if th < -0.75:
                etat["phase"] = "frappe"
        if etat["phase"] == "frappe":
            j.tourner(ATTAQUE, 99)
            if th > 1.6:
                etat["phase"] = "retour"
        if etat["phase"] == "retour":
            j.viser_angle(ATTAQUE, 0.0)

    traj, buts, c = enregistrer(j, 1.2, ATTAQUE, tir)
    vmax = max(t[3] for t in traj)
    verifier("Tir de l'attaquant (moteur 333 tr/min)", 1500 < vmax < 6000 and buts == ["robot"],
             "balle à %.1f m/s, %s" % (vmax / 1000, "but" if buts else "pas de but"))
    return "Tir de l'attaquant : armer puis frapper", traj, (ATTAQUE, j)


def _blocage(nom, barre, cote, titre):
    """La balle arrive lentement ; le pied, levé, attend qu'elle passe sous la pointe
    puis se pose dessus : elle est coincée contre le terrain. Ensuite la barre se décale
    de 40 mm (la balle doit suivre), puis le pied se relève (la balle est relâchée).
    cote = +1 : devant le pied (balle qui vient de l'adversaire), -1 : derrière."""
    j = table_vide()
    placer(j, barre, cote * math.radians(80))
    yj = j.joueurs_y(barre)[1 if j.nj[barre] > 1 else 0]
    X = j.Bb[barre, ph.B_X]
    lancer(j, X + cote * 200, yj, -cote * 500, 0)
    etat = {"t_bloc": None, "pose": False}

    def suite(j, t):
        x = j.balle[0]
        if not etat["pose"] and (x - X) * cote < 38:
            etat["pose"] = True
        if etat["pose"] and (etat["t_bloc"] is None or t - etat["t_bloc"] <= 0.80):
            j.tourner(barre, -cote * 12.0)           # le pied redescend DOUCEMENT et appuie
        if j.bloquee_par() == barre and etat["t_bloc"] is None:
            etat["t_bloc"] = t
        if etat["t_bloc"] is not None:
            if t - etat["t_bloc"] > 0.30:
                j.viser(barre, 40.0)                 # la barre se décale : la balle suit
            if t - etat["t_bloc"] > 0.80:
                j.viser_angle(barre, cote * math.radians(80))   # on relève le pied

    traj, _, _ = enregistrer(j, 1.6, barre, suite)
    bloque = etat["t_bloc"] is not None
    k = int(round((etat["t_bloc"] or 0) / j.p["dt"]))
    suivi = traj[k + 300:k + 790]
    a_suivi = bool(bloque and suivi and all(u[7] == barre for u in suivi) and
                   abs(suivi[-1][2] - (yj + 40)) < 8)
    relache = bloque and traj[-1][7] is None
    th = math.degrees(traj[k + 200][6]) if bloque else float("nan")
    verifier(nom, bloque and a_suivi and relache,
             "bloquée %s (pied calé à %.0f°), suit la barre %s, relâchée %s" % (
                 "oui" if bloque else "non", th, "oui" if a_suivi else "non", "oui" if relache else "non"))
    return titre, traj, (barre, j)


def test_blocage_devant():
    return _blocage("Blocage DEVANT le pied", ATTAQUE, +1, "Blocage devant : le pied se pose sur la balle")


def test_blocage_derriere():
    return _blocage("Blocage DERRIÈRE le pied", MILIEU, -1, "Blocage derrière : le pied se pose sur la balle")


def test_blocage_en_appuyant():
    """Balle arrêtée devant le pied levé : le pied redescend et vient se poser dessus."""
    j = table_vide()
    placer(j, DEFENSE, math.radians(85))
    yj = j.joueurs_y(DEFENSE)[0]
    lancer(j, j.Bb[DEFENSE, ph.B_X] + 30, yj, 0, 0)
    traj, _, _ = enregistrer(j, 0.6, DEFENSE, lambda j, t: j.tourner(DEFENSE, -12.0))
    bloque = traj[-1][7] == DEFENSE
    th = math.degrees(traj[-1][6])
    verifier("Pied qui se pose sur une balle arrêtée", bloque and th > 15,
             "bloquée %s, moteur calé à %.0f°" % ("oui" if bloque else "non", th))
    return "Le pied vient appuyer sur la balle", traj, (DEFENSE, j)


def test_balle_rapide_rebondit():
    """Une balle rapide sur un pied incliné ne doit pas être bloquée net."""
    j = table_vide()
    placer(j, ATTAQUE, math.radians(40))
    yj = j.joueurs_y(ATTAQUE)[1]
    lancer(j, j.Bb[ATTAQUE, ph.B_X] + 200, yj, -4000, 0)
    traj, _, _ = enregistrer(j, 0.3, ATTAQUE)
    v_fin = traj[-1][3]
    verifier("Balle rapide sur pied incliné : rebondit", v_fin > 1000 and traj[-1][7] is None,
             "vitesse après %.1f m/s" % (v_fin / 1000))


def test_symetrie():
    """La table est symétrique : le même coup joué par l'humain, vu dans son repère,
    doit donner exactement la même trajectoire (indispensable pour l'auto-jeu)."""
    trajs = []
    for camp in ("robot", "humain"):
        p = parametres()
        j = Jeu(p, graine=0, adversaire_comme_robot=True)
        j.engager(pos=(L / 2, W / 2), vel=(0, 0))
        j.P[ph.P_PX] = j.P[ph.P_PY] = 0.0
        for i in range(8):
            lever(j, i)
        i = ATTAQUE if camp == "robot" else 4 + ATTAQUE
        placer(j, i, 0.0)
        yj = j.base_camp(i, camp)[1]
        X_camp = j.vers_camp(camp, j.Bb[i, ph.B_X], 0)[0]       # x de la barre vu par ce camp
        x0, y0, _, _ = j.vers_camp(camp, X_camp + 32, yj + 8)    # même position de balle, en miroir
        lancer(j, x0, y0, 0, 0)
        out = []
        for k in range(400):
            if k < 60:
                j.viser_angle(i, -0.8)
            else:
                j.tourner(i, 99)
            j.avancer(0.001)
            bx, by, _, _ = j.vers_camp(camp, *j.balle)
            out.append((bx, by))
        trajs.append(np.array(out))
    ecart = np.abs(trajs[0] - trajs[1]).max()
    verifier("Symétrie robot / humain (miroir)", ecart < 1e-6, "écart max %.2g mm" % ecart)


def test_robustesse(points=300, graines=(7, 4, 5)):
    """Commandes au hasard pendant des centaines de points : la balle ne doit jamais
    sortir du terrain, traverser un joueur ou prendre une valeur absurde."""
    pb, buts, n_total = 0, 0, 0
    for g in graines:
        j = Jeu(graine=g)
        rng = np.random.default_rng(g)
        n = 0
        while n < points:
            for i in range(8):
                j.viser(i, rng.uniform(-150, 150))
                if rng.random() < 0.1:
                    j.tourner(i, rng.uniform(-40, 40))
                else:
                    j.viser_angle(i, rng.uniform(-1.6, 1.6))
            but, _ = j.avancer()
            x, y, vx, vy = j.balle
            if not (np.isfinite([x, y, vx, vy]).all() and -3 * R < x < L + 3 * R and R - 1 < y < W - R + 1
                    and math.hypot(vx, vy) < 9001):
                pb += 1
            if but or j.fini():
                n += 1
                buts += but is not None
                j.engager()
        n_total += n
    points = n_total
    verifier("Robustesse (%d points au hasard)" % points, pb == 0, "%d anomalie(s), %d buts" % (pb, buts))


def test_vitesse(secondes=10.0):
    """Parties avec des commandes au hasard : combien de décisions (pas de l'IA) par seconde."""
    ph.compiler()
    j = Jeu(graine=3)
    rng = np.random.default_rng(0)
    n, t0 = 0, time.time()
    while time.time() - t0 < secondes:
        for i in range(8):
            j.viser(i, rng.uniform(-150, 150))
            j.viser_angle(i, rng.uniform(-1.5, 1.5))
        j.mesure_balle("robot"); j.mesure_balle("humain")
        j.mesure_adversaires("robot"); j.predire("robot", *j.balle)
        but, _ = j.avancer()
        n += 1
        if but or j.fini():
            j.engager()
    dt = time.time() - t0
    print("\nVitesse : %.0f décisions/s sur 1 coeur (%.0f x le temps réel) ; numba %s"
          % (n / dt, n / dt / 56, "oui" if ph.NUMBA else "NON (installer numba !)"))
    return n / dt


# ------------------------------------------------------------------ image
def dessiner(cas, chemin):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon, Rectangle
    n = len(cas)
    fig, ax = plt.subplots(n, 2, figsize=(13, 3.1 * n), gridspec_kw={"width_ratios": [1.6, 1]})
    for r, (titre, traj, barre) in enumerate(cas):
        a, b = ax[r]
        t = np.array([u[0] for u in traj]); x = np.array([u[1] for u in traj]); y = np.array([u[2] for u in traj])
        a.add_patch(Rectangle((0, 0), L, W, fc="#2e7d32", ec="w"))
        a.plot([0, 0], [BUT_Y0, BUT_Y1], "w", lw=5); a.plot([L, L], [BUT_Y0, BUT_Y1], "w", lw=5)
        bl = np.array([u[7] is not None for u in traj])
        a.plot(x, y, color="#90caf9", lw=1.5)
        if bl.any():
            a.plot(x[bl], y[bl], ".", color="#ffd54f", ms=2)
        a.add_patch(Circle((x[0], y[0]), R, fc="none", ec="#bbdefb", ls="--"))
        a.add_patch(Circle((x[-1], y[-1]), R, fc="#42a5f5"))
        if barre is not None:
            i, j = barre
            X = j.Bb[i, ph.B_X]
            a.axvline(X, color="#bbb", lw=1)
            for yj in j.joueurs_y(i):
                a.add_patch(Rectangle((X - HX, yj - HY), 2 * HX, 2 * HY, fc="#e53935"))
        a.set_xlim(-60, L + 60); a.set_ylim(-20, W + 20); a.set_aspect("equal"); a.set_title(titre, fontsize=10)
        a.set_xticks([]); a.set_yticks([])
        v = np.array([u[3] for u in traj]) / 1000
        b.plot(t, v, color="#1565c0", label="vitesse balle (m/s)")
        if barre is not None:
            b2 = b.twinx()
            b2.plot(t, np.degrees([u[6] for u in traj]), color="#e53935", lw=1, label="angle du pied (°)")
            b2.set_ylabel("angle du pied (°)", color="#e53935", fontsize=8)
        if bl.any():
            b.fill_between(t, 0, v.max() * 1.05 + 0.01, where=bl, color="#ffd54f", alpha=0.4, label="balle bloquée")
        b.set_xlabel("temps (s)", fontsize=8); b.set_ylabel("m/s", fontsize=8); b.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(chemin, dpi=110)
    plt.close(fig)


def _pose(cote):
    """Pied qui se pose sur une balle arrêtée (devant ou derrière) : angle et position finale."""
    j = table_vide()
    placer(j, DEFENSE, cote * math.radians(85))
    lancer(j, j.Bb[DEFENSE, ph.B_X] + cote * 30, j.joueurs_y(DEFENSE)[0], 0, 0)
    enregistrer(j, 0.5, DEFENSE, lambda j, t: j.tourner(DEFENSE, -cote * 12.0))
    return j.Bb[DEFENSE, ph.B_TH], j.balle[0] - j.Bb[DEFENSE, ph.B_X]


def dessiner_coupe(chemin, angle_passe):
    """Vue de côté, calculée par le simulateur : géométrie du pied et de la balle."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon
    thd, xd = _pose(+1)
    thr, xr = _pose(-1)
    vues = [(0.0, HX + R, "vertical : arrête la balle"),
            (thd, xd, "%+.0f° : pied posé, bloque devant" % math.degrees(thd)),
            (thr, xr, "%+.0f° : pied posé, bloque derrière" % math.degrees(thr)),
            (math.radians(angle_passe), 0.0, "%d° : la balle passe dessous" % angle_passe)]
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.4))
    for a, (th, xb, txt) in zip(ax, vues):
        u = np.array([math.sin(th), -math.cos(th)]); tt = np.array([math.cos(th), math.sin(th)])
        o = np.array([0, H_AXE])
        coins = [o + au * u + at * tt for au, at in ((-TETE, -HX), (-TETE, HX), (PIED, HX), (PIED, -HX))]
        a.add_patch(Circle((xb, R), R, fc="#42a5f5"))
        a.add_patch(Polygon(coins, fc="#e53935", alpha=0.85))
        a.plot(0, H_AXE, "ko", ms=4)
        a.axhline(0, color="#2e7d32", lw=3)
        a.annotate("", xy=(70, 100), xytext=(30, 100), arrowprops=dict(arrowstyle="->"))
        a.text(50, 104, "attaque", ha="center", fontsize=7)
        a.set_xlim(-85, 85); a.set_ylim(-5, 112); a.set_aspect("equal"); a.set_title(txt, fontsize=9)
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Coupe d'un joueur (CAO : 23,1 x 94 mm, axe à 64 mm) et de la balle (35 mm), positions calculées", fontsize=10)
    fig.tight_layout()
    fig.savefig(chemin, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vitesse", action="store_true")
    a = ap.parse_args()
    ph.compiler()
    if a.vitesse:
        test_vitesse()
        return
    print("Tests de la physique v3\n")
    cas = [test_rebond_bande(), test_rebond_pied(), test_passe_dessous()]
    test_angle_limite()
    cas.append(test_arret_gardien())
    test_but(); test_poteau()
    cas.append(test_tir())
    cas += [test_blocage_devant(), test_blocage_derriere(), test_blocage_en_appuyant()]
    test_balle_rapide_rebondit()
    test_symetrie()
    test_robustesse()
    test_vitesse(5.0)
    ok = sum(1 for r in RESULTATS if r[1])
    print("\n%d / %d tests réussis" % (ok, len(RESULTATS)))
    try:
        dessiner(cas, os.path.join(DOSSIER, "tests_physique.png"))
        dessiner_coupe(os.path.join(DOSSIER, "coupe_joueur.png"), ANGLE_PASSE)
        print("Images : tests_physique.png, coupe_joueur.png")
    except ImportError:
        print("(matplotlib absent : pas d'image)")


if __name__ == "__main__":
    main()
