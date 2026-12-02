# ============================================================
# TESTS DES GESTES v3 + mesure de la nouvelle référence (stratégie à règles).
#   python tests_gestes.py              tests des gestes + matchs de référence
#   python tests_gestes.py --rapide     seulement les tests des gestes
# ============================================================
import argparse
import math
import time

import physique as ph
import gestes as G
from jeu import Jeu, parametres, L, W, R, HY, BUT_Y0, BUT_Y1
from tests_physique import table_vide, placer, lancer, lever, verifier, RESULTATS

GARDIEN, DEFENSE, MILIEU, ATTAQUE = 0, 1, 2, 3


def jouer_geste(j, camp, fabrique, duree=1.5, camera=False):
    """Lance le geste (fabrique(balle) -> type, kwargs) et simule par images de 1/56 s.
    Renvoie (geste, but, trajectoire)."""
    gs = G.Gestes(j, camp)
    traj, but = [], None
    if camera:                                     # la caméra a besoin de 2 images pour la vitesse
        for _ in range(3):
            j.mesure_balle(camp); j.avancer()
    lance = False
    for _ in range(int(duree * 56)):
        if camera:
            x, y, vx, vy, _, _ = j.mesure_balle(camp)
            balle = (x + vx * 0.035, y + vy * 0.035, vx, vy)
        else:
            balle = j.vers_camp(camp, *j.balle)
        if not lance:
            t, kw = fabrique(balle)
            g = gs.lancer(t, balle, **kw)
            lance = True
            if g is None:
                return gs.dernier, None, traj
        gs.pas(balle, getattr(j, "_contacts_prec", []))
        but, c = j.avancer()
        j._contacts_prec = c
        traj.append((j.t, *j.balle))
        if but:
            break
    return gs.actif or gs.dernier, but, traj


def _blocage(nom, barre, cote_geste, depuis_devant, camera=False):
    j = table_vide()
    placer(j, barre, 0.0)
    yj = j.joueurs_y(barre)[0]
    X = j.Bb[barre, ph.B_X]
    sg = 1 if depuis_devant else -1
    lancer(j, X + sg * 250, yj + 30, -sg * 600, -60)
    g, _, _ = jouer_geste(j, "robot", lambda b: (G.ARRET, dict(cote=cote_geste)), camera=camera)
    ok = g.resultat == "réussi" and j.bloquee_par() == barre
    cote_reel = (j.balle[0] - X) * 1
    verifier(nom, ok and (cote_reel > 0) == (cote_geste > 0),
             "%s, balle %s du pied" % (g.resultat, "devant" if cote_reel > 0 else "derrière"))


def test_arrets():
    _blocage("Arrêt + blocage devant", ATTAQUE, +1, True)
    _blocage("Arrêt + blocage derrière (passe dessous)", ATTAQUE, -1, True)
    _blocage("Arrêt + blocage derrière (balle de derrière)", MILIEU, -1, False)
    _blocage("Blocage devant, avec la caméra", DEFENSE, +1, True, camera=True)
    # balle rapide : arrêt simple
    j = table_vide()
    placer(j, GARDIEN, 0.0)
    lancer(j, 180, 292 + 40, -3000, -60)          # après la défense : c'est au gardien
    g, but, _ = jouer_geste(j, "robot", lambda b: (G.ARRET, dict(cote=0)))
    verifier("Arrêt d'un tir à 3 m/s (gardien)", but != "humain" and g.resultat == "réussi",
             "%s, %s" % (g.resultat, "but encaissé" if but == "humain" else "pas de but"))


def _tir(nom, barre, d, cible, camera=False, attendu_y=None):
    j = table_vide()
    placer(j, barre, 0.0)
    yj = j.joueurs_y(barre)[1 if j.nj[barre] > 1 else 0]
    X = j.Bb[barre, ph.B_X]
    lancer(j, X + d, yj + 10, 0, 0)
    g, but, traj = jouer_geste(j, "robot", lambda b: (G.TIR, dict(cible=cible, puissance=1.0)),
                               duree=1.5, camera=camera)
    vmax = max(math.hypot(t[3], t[4]) for t in traj) if traj else 0
    y_ligne = traj[-1][2] if traj else float("nan")
    ok = but == "robot"
    if attendu_y is not None:
        ok = ok and abs(y_ligne - attendu_y) < 45
    verifier(nom, ok, "%s, %s, balle à %.1f m/s, arrive en y = %.0f" % (
        g.resultat, "but" if but == "robot" else "pas de but", vmax / 1000, y_ligne))


def test_relance():
    """v3 : pas de tour complet. Balle DERRIÈRE le pied : tir impossible, relance vers l'arrière."""
    j = table_vide()
    placer(j, ATTAQUE, 0.0)
    yj = j.joueurs_y(ATTAQUE)[1]
    X = j.Bb[ATTAQUE, ph.B_X]
    lancer(j, X - 35, yj + 5, 0, 0)
    g, but, traj = jouer_geste(j, "robot", lambda b: (G.TIR, dict(cible=0.0, puissance=1.0)))
    verifier("Tir, balle derrière le pied -> impossible (v3)", g is not None and g.resultat == "impossible",
             g.resultat if g is not None else "-")
    j = table_vide()
    placer(j, ATTAQUE, 0.0)
    placer(j, MILIEU, 0.0)                          # le milieu attend la balle, pied en bas
    lancer(j, X - 35, yj + 5, 0, 0)
    g, but, traj = jouer_geste(j, "robot", lambda b: (G.PASSE, dict(cible=0.0, puissance=0.3)))
    xm = j.Bb[MILIEU, ph.B_X]
    arrive = any(t[1] <= xm + 40 for t in traj)
    vmin = min(t[3] for t in traj) if traj else 0
    amax = max(abs(math.degrees(t)) for t in [j.Bb[ATTAQUE, ph.B_TH]])
    verifier("Relance attaque -> milieu (balle derrière)", g.nom_complet == "relance" and g.resultat == "réussi"
             and arrive and but is None, "%s %s, vitesse %.1f m/s vers l'arrière, %s" % (
                 g.nom_complet, g.resultat, -vmin / 1000, "arrive au milieu" if arrive else "n'arrive pas"))


def test_balle_de_derriere():
    """v3.2 : balle qui arrive DE DERRIÈRE (elle avance vers le pied) : le tir arme tôt, la balle passe
    sous le pied armé, puis il frappe vers l'avant. Jamais renvoyée vers notre but."""
    for vx in (300.0, 450.0):
        j = table_vide()
        placer(j, ATTAQUE, 0.0)
        yj = j.joueurs_y(ATTAQUE)[1]
        X = j.Bb[ATTAQUE, ph.B_X]
        lancer(j, X - 110, yj + 5, vx, 0)                # plus près de l'attaque que du milieu
        g, but, traj = jouer_geste(j, "robot", lambda b: (G.TIR, dict(cible=0.0, puissance=1.0)), duree=2.0)
        vmin = min(t[3] for t in traj) if traj else 0
        vmax = max(t[3] for t in traj) if traj else 0
        verifier("Balle de derrière à %.1f m/s : passe sous le pied armé, frappée vers l'avant" % (vx / 1000),
                 g is not None and g.barre == ATTAQUE and vmin > -100 and vmax > 1500,
                 "%s, vitesse mini %.0f mm/s, maxi %.1f m/s%s" % (
                     g.resultat if g is not None else "-", vmin, vmax / 1000,
                     ", but" if but == "robot" else ""))
    for vx in (500.0, 850.0):                           # trop près pour armer : on contourne
        j = table_vide()
        placer(j, ATTAQUE, 0.0)
        yj = j.joueurs_y(ATTAQUE)[1]
        X = j.Bb[ATTAQUE, ph.B_X]
        lancer(j, X - 60, yj + 5, vx, 0)
        g, but, traj = jouer_geste(j, "robot", lambda b: (G.TIR, dict(cible=0.0, puissance=1.0)), duree=2.0)
        vmin = min(t[3] for t in traj) if traj else 0
        vmax = max(t[3] for t in traj) if traj else 0
        verifier("Balle de derrière tout près à %.2f m/s : passe sous le pied levé, jamais renvoyée" % (vx / 1000),
                 g is not None and vmin > -100,
                 "%s, vitesse mini %.0f mm/s, maxi %.1f m/s%s" % (
                     g.resultat if g is not None else "-", vmin, vmax / 1000,
                     ", but" if but == "robot" else ""))
    j = table_vide()                                    # relance d'une balle qui avance : refusée
    placer(j, ATTAQUE, 0.0)
    yj = j.joueurs_y(ATTAQUE)[1]
    X = j.Bb[ATTAQUE, ph.B_X]
    lancer(j, X - 30, yj + 5, 600, 0)
    g, but, traj = jouer_geste(j, "robot", lambda b: (G.PASSE, dict(cible=0.0, puissance=0.3)))
    vmin = min(t[3] for t in traj) if traj else 0
    verifier("Pas de relance d'une balle qui avance", vmin > -100,
             "%s, vitesse mini %.0f mm/s" % (g.resultat if g is not None else "-", vmin))


def test_butee():
    """v3 : le robot ne dépasse jamais ±85° (angle visé) ni la butée de 90°."""
    j = table_vide()
    for i in range(4):
        placer(j, i, 0.0)
    pire = 0.0
    for cible in (3.0, -3.0, 1.0, -1.0, 2.9):           # rad : bien au-delà de 90°
        for i in range(4):
            j.viser_angle(i, cible)
        for _ in range(40):
            j.avancer()
            pire = max(pire, max(abs(j.Bb[i, ph.B_TH]) for i in range(4)))
    verifier("Butée : angle maxi atteint par le robot", math.degrees(pire) <= 85.5,
             "%.1f°" % math.degrees(pire))
    # frappes à pleine puissance des 4 barres : jamais dans la butée
    pire = 0.0
    for b in range(4):
        j = table_vide()
        placer(j, b, 0.0)
        yj = j.joueurs_y(b)[0]
        lancer(j, j.Bb[b, ph.B_X] + 35, yj + 5, 0, 0)
        gs = G.Gestes(j, "robot")
        gs.lancer(G.DEGAGEMENT, j.vers_camp("robot", *j.balle))
        for _ in range(60):
            gs.pas(j.vers_camp("robot", *j.balle), [])
            j.avancer()
            pire = max(pire, abs(j.Bb[b, ph.B_TH]))
    verifier("Butée : frappes à pleine puissance", math.degrees(pire) < 86, "angle maxi %.1f°" % math.degrees(pire))


def test_tirs():
    _tir("Tir, balle devant le pied", ATTAQUE, 40, 0.0)
    test_relance()
    test_balle_de_derriere()
    _tir("Tir visé poteau gauche", ATTAQUE, 40, -0.8, attendu_y=BUT_Y0 + R + 0.1 * (BUT_Y1 - BUT_Y0 - 2 * R))
    _tir("Tir visé poteau droit", ATTAQUE, 40, 0.8, attendu_y=BUT_Y1 - R - 0.1 * (BUT_Y1 - BUT_Y0 - 2 * R))
    _tir("Tir du milieu, avec la caméra", MILIEU, 40, 0.0, camera=True)
    # tir depuis une balle bloquée : arrêt puis tir
    j = table_vide()
    placer(j, ATTAQUE, 0.0)
    yj = j.joueurs_y(ATTAQUE)[1]
    lancer(j, j.Bb[ATTAQUE, ph.B_X] + 250, yj + 20, -600, 0)
    g1, _, _ = jouer_geste(j, "robot", lambda b: (G.ARRET, dict(cote=+1)))
    g2, but, _ = jouer_geste(j, "robot", lambda b: (G.TIR, dict(cible=0.0, puissance=1.0)))
    verifier("Bloquer puis tirer", g1.resultat == "réussi" and but == "robot",
             "arrêt %s, tir %s, %s" % (g1.resultat, g2.resultat, "but" if but else "pas de but"))


def test_passe():
    j = table_vide()
    placer(j, DEFENSE, 0.0)
    yj = j.joueurs_y(DEFENSE)[0]
    lancer(j, j.Bb[DEFENSE, ph.B_X] + 40, yj, 0, 0)
    xm = j.Bb[MILIEU, ph.B_X]
    cible = 0.0                                     # milieu du terrain en y
    g, _, traj = jouer_geste(j, "robot", lambda b: (G.PASSE, dict(cible=cible, puissance=0.3)))
    k = next((n for n, t in enumerate(traj) if t[1] >= xm), None)
    y_arr = traj[k][2] if k is not None else None
    v_arr = math.hypot(traj[k][3], traj[k][4]) if k is not None else 0
    ok = g.resultat == "réussi" and y_arr is not None and abs(y_arr - W / 2) < 60 and v_arr < 2000
    verifier("Passe défense -> milieu", ok, "%s, arrive au milieu en y = %s à %.1f m/s" % (
        g.resultat, "%.0f" % y_arr if y_arr else "-", v_arr / 1000))


def test_degagement():
    j = table_vide()
    placer(j, GARDIEN, 0.0)
    lancer(j, j.Bb[GARDIEN, ph.B_X] + 35, 300, 0, 0)
    g, _, traj = jouer_geste(j, "robot", lambda b: (G.DEGAGEMENT, {}))
    verifier("Dégagement du gardien", g.resultat == "réussi" and traj[-1][1] > 500,
             "%s, balle en x = %.0f" % (g.resultat, traj[-1][1]))


def test_humain_miroir():
    """Le même geste joué par l'adversaire (repère miroir) doit marcher pareil."""
    j = table_vide()
    i = 4 + ATTAQUE
    placer(j, i, 0.0)
    yj = j.joueurs_y(i)[1]
    lancer(j, j.Bb[i, ph.B_X] - 40, yj - 10, 0, 0)       # devant le pied adverse (il attaque vers -x)
    g, but, _ = jouer_geste(j, "humain", lambda b: (G.TIR, dict(cible=0.0, puissance=1.0)))
    verifier("Tir de l'adversaire (repère miroir)", but == "humain", "%s, %s" % (g.resultat, but))


# ---------------------------------------------------------------- variantes v2.1
def test_variantes():
    # tir en bande depuis la défense, sans gardien adverse
    for cote_bande in (-1, 1):
        j = table_vide()
        placer(j, DEFENSE, 0.0)
        yj = j.joueurs_y(DEFENSE)[1 if cote_bande > 0 else 0]
        lancer(j, j.Bb[DEFENSE, ph.B_X] + 40, yj, 0, 0)
        g, but, traj = jouer_geste(j, "robot", lambda b: (G.TIR, dict(cible=0.5 * cote_bande, puissance=1.0, cote=1)),
                                   duree=2.0)
        bande = any(a[4] * b[4] < 0 and abs(a[4]) > 200 for a, b in zip(traj, traj[1:]))   # vy change de signe
        verifier("Tir en bande (%s) depuis la défense" % ("bas" if cote_bande < 0 else "haut"),
                 but == "robot" and bande, "%s, %s, rebond %s" % (
                     g.resultat if g else "-", "but" if but else "pas de but", "oui" if bande else "non"))
    # tir latéral : balle bloquée devant l'attaquant, emmenée vers un poteau puis tirée
    for cible in (-0.8, 0.8):
        j = table_vide()
        placer(j, ATTAQUE, 0.0)
        yj = j.joueurs_y(ATTAQUE)[1]
        lancer(j, j.Bb[ATTAQUE, ph.B_X] + 250, yj, -600, 0)
        jouer_geste(j, "robot", lambda b: (G.ARRET, dict(cote=+1)))
        y0 = j.balle[1]
        g, but, traj = jouer_geste(j, "robot", lambda b: (G.TIR, dict(cible=cible, puissance=1.0, cote=-1)))
        y_ligne = traj[-1][2] if traj else y0
        verifier("Tir latéral vers %s" % ("poteau gauche" if cible < 0 else "poteau droit"),
                 but == "robot" and abs(y_ligne - y0) > 30,
                 "%s, %s, balle déplacée de %.0f mm" % (g.resultat if g else "-", "but" if but else "pas de but",
                                                        y_ligne - y0))
    # passe latérale (tic-tac) sur l'attaque : la balle change de couloir
    j = table_vide()
    placer(j, ATTAQUE, 0.0)
    yj = j.joueurs_y(ATTAQUE)[1]
    lancer(j, j.Bb[ATTAQUE, ph.B_X] + 5, yj + 40, 0, 0)
    y0 = j.balle[1]
    g, _, traj = jouer_geste(j, "robot", lambda b: (G.PASSE, dict(cible=0.6, puissance=0.5, cote=-1)), duree=1.0)
    dy = j.balle[1] - y0
    verifier("Passe latérale (tic-tac)", g is not None and g.resultat == "réussi" and dy > 40,
             "%s, balle déplacée de %.0f mm" % (g.resultat if g else "impossible", dy))
    # passe en bande défense -> milieu
    j = table_vide()
    placer(j, DEFENSE, 0.0)
    yj = j.joueurs_y(DEFENSE)[0]
    lancer(j, j.Bb[DEFENSE, ph.B_X] + 40, yj, 0, 0)
    xm = j.Bb[MILIEU, ph.B_X]
    g, _, traj = jouer_geste(j, "robot", lambda b: (G.PASSE, dict(cible=-0.5, puissance=0.5, cote=1)), duree=1.5)
    k = next((n for n, t in enumerate(traj) if t[1] >= xm), None)
    tt = traj[:k or len(traj)]
    bande = any(a[4] * b[4] < 0 and abs(a[4]) > 200 for a, b in zip(tt, tt[1:]))   # vy change de signe
    verifier("Passe en bande défense -> milieu", g is not None and k is not None and bande,
             "%s, %s, rebond %s" % (g.resultat if g else "impossible",
                                   "arrive au milieu en y = %.0f" % traj[k][2] if k is not None else "n'arrive pas",
                                   "oui" if bande else "non"))


# ---------------------------------------------------------------- matchs
def match(niveau, points, graine=0, comme_robot=False, aleatoire=False):
    """Règles (robot) contre règles (humain, niveau donné). Renvoie (robot, humain, nuls)."""
    import random
    rng = random.Random(graine)
    r = {"robot": 0, "humain": 0, None: 0}
    for k in range(points):
        p = parametres(rng=rng, difficulte=1.0) if aleatoire else parametres()
        j = Jeu(p, graine=graine * 100000 + k, adversaire_comme_robot=comme_robot)
        rob = G.StrategieRegles(j, "robot", 1.0, graine=k)
        adv = G.StrategieRegles(j, "humain", niveau, graine=k + 7, camera=comme_robot or None)
        c = []
        while True:
            rob.jouer(c); adv.jouer(c)
            but, c = j.avancer()
            if but or j.fini():
                r[but] += 1
                break
    return r["robot"], r["humain"], r[None]


def references(points=300):
    print("\nRéférence : stratégie à règles (robot) contre adversaire à règles")
    print("%-34s %8s %8s %8s %10s" % ("adversaire", "marqués", "encaiss.", "sans but", "diff/point"))
    t0 = time.time()
    for niv in (0.3, 0.6, 0.9):
        a, b, n = match(niv, points)
        print("%-34s %8d %8d %8d %+10.3f" % ("règles niveau %.1f" % niv, a, b, n, (a - b) / points))
    a, b, n = match(1.0, points, comme_robot=True)
    print("%-34s %8d %8d %8d %+10.3f" % ("lui-même (miroir exact)", a, b, n, (a - b) / points))
    print("(%.0f s)" % (time.time() - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapide", action="store_true")
    ap.add_argument("--points", type=int, default=300)
    a = ap.parse_args()
    ph.compiler()
    print("Tests des gestes v3\n")
    test_butee(); test_arrets(); test_tirs(); test_passe(); test_degagement(); test_humain_miroir()
    test_variantes()
    ok = sum(1 for r in RESULTATS if r[1])
    print("\n%d / %d tests réussis" % (ok, len(RESULTATS)))
    if not a.rapide:
        references(a.points)


if __name__ == "__main__":
    main()
