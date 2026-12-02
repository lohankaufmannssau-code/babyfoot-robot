# ============================================================
# IA_REELLE v3 : l'IA entraînée dans le simulateur v3 joue sur la VRAIE table.   [29/11]
#
# Pas besoin de PyTorch sur le Pi : le réseau (256 x 256) est exporté depuis le PC
# en simples tableaux (exporter_ia.py -> ia_babyfoot.npz), et calculé ici avec numpy.
#
# Interface v2.1 (la même que environnement.py, à ne pas changer) : 64 entrées, 16 sorties.
# v3 : TOUT est utilisé, comme dans le simulateur :
#   sorties 0-3   position visée des 4 barres
#   sorties 4-7   angle visé des pieds (borné à ±85° : butée à 90°, plus de tour complet)
#   sorties 8-15  gestes (arrêt, passe / relance, tir, dégagement et leurs variantes)
# Les gestes sont exécutés par LE MÊME CODE que dans le simulateur (simu/gestes.py),
# branché sur la vraie table par JeuReel : ce que l'IA a appris à faire là-bas se fait ici.
# Les angles partent au processus moteurs par m.rot_angle / m.rot_force (comme frappes.py).
#
# Calme (en plus de ce que l'entraînement v3 a appris) : une barre loin de la balle (et que la
# balle ne vient pas chercher) ne bouge que si l'IA demande un VRAI changement (> 25 mm, > 20°).
#
# Fichiers nécessaires dans codev5 : ia_babyfoot.npz, et le dossier simu/ (physique.py, jeu.py,
# gestes.py, table_babyfoot.json, config_physique.json, copiés du simulateur v3).
# moteurs.py patché par patch_ia_v3.py publie les angles mesurés (m.rot_mesure) ; sans ce
# patch, l'angle des pieds est estimé à partir des commandes.
# ============================================================
import math
import os
import sys
import time

import numpy as np

import adversaires as ADV
import config_axes as ca
import vision

DOSSIER = os.path.dirname(os.path.abspath(__file__))
FICHIER = os.path.join(DOSSIER, "ia_babyfoot.npz")
sys.path.insert(0, os.path.join(DOSSIER, "simu"))
import physique as ph            # noqa: E402  (simu/ : le simulateur v3, sans numba = python pur)
import gestes as G               # noqa: E402

# ----- Géométrie du simulateur (table_babyfoot.json, CAO) : mm, X depuis NOTRE but -----
L_T, W_T = 1045.0, 585.0           # terrain
R = 17.5                           # rayon de la balle
HY = 17.5                          # demi-largeur d'un joueur
ORDRE = ["gardien", "defense", "milieu", "attaque"]
X_ROBOT = {"gardien": 62.75, "defense": 194.25, "milieu": 457.25, "attaque": 719.25}
BASE_ROBOT = {"gardien": [292.4], "defense": [171.0, 414.0],
              "milieu": [86.5, 193.5, 292.5, 391.5, 498.5], "attaque": [123.75, 296.75, 461.25]}
COURSE_ROBOT = {"gardien": 200, "defense": 268, "milieu": 108, "attaque": 180}
NOMS_ADV = ["gardien adv.", "defense adv.", "milieu adv.", "attaque adv."]   # ordre du simulateur
# ----- Physique de référence (config_physique.json v3) -----
DECELERATION = 300.0               # mm/s² (balle)
V_MAX_BARRE, A_MAX_BARRE = 1400.0, 16000.0
W_MAX = {"gardien": 22.7, "defense": 26.2, "milieu": 25.3, "attaque": 28.8}   # rad/s (mesuré le 25/11)
A_ROT = 700.0                      # rad/s²
ANGLE_MAX_DEG = 85.0               # comme moteurs.ANGLE_MAX_DEG
RETARD_CAMERA = 0.035              # s : la balle est vue avec ce retard (le simulateur compense pareil)
# ----- Utilisation -----
V_TIR = -500.0                     # mm/s : balle qui fonce vers notre but -> consigne urgente
AGE_MAX_BALLE = 0.5                # s sans balle : plus de consigne (les barres attendent, pieds en bas)
FORCE_MIN, FORCE_MAX = 200, 1000   # ‰ de PWM du moteur DC
FORCE_REPOS = 400                  # ‰ : pieds tenus à 0 hors partie (comme frappes.py)
# ----- Calme (barres loin de la balle) : mêmes distances que les pénalités de l'entraînement -----
PRES_MM, LOIN_MM, ARRIVEE_S = 110.0, 330.0, 0.5
ZONE_MORTE_LOIN_MM = 1000.0   # [calme strict] barre loin : translation figée
SEUIL_LOIN = 0.7               # [calme strict] 0 = balle à portée, 1 = loin (>330 mm et ne vient pas)
#         # barre loin de la balle : on ne la bouge que pour plus que ça
ZONE_MORTE_LOIN_DEG = 45.0     # [calme strict] seulement les grands gestes (lever / baisser les pieds)
ZONE_MORTE_PRES_DEG = 3.0          # (la translation près de la balle : déjà filtrée par moteurs.py)
# ----- Petits « capteurs » calculés (le simulateur les connaît, la vraie table non) -----
BLOQUEE_V_MAX = 60.0               # mm/s : balle presque immobile...
BLOQUEE_D = (12.0, 48.0)           # ... à cette distance de l'axe d'une barre...
BLOQUEE_ANGLE = 0.55               # ... dont le pied penche vers elle de plus que ça (rad) -> bloquée
CONTACT_DV = 400.0                 # mm/s : changement brusque de vitesse près d'une barre = contact


def _limites(bases, course=None):
    smin, smax = HY - min(bases), W_T - HY - max(bases)
    if course:
        smin, smax = max(smin, -course / 2), min(smax, course / 2)
    return smin, smax


LIM_ROBOT = {n: _limites(BASE_ROBOT[n], COURSE_ROBOT[n]) for n in ORDRE}
LIM_ADV = {n: _limites(ADV.BARRES[n][1]) for n in NOMS_ADV}


class Reseau:
    """Le réseau de décision de l'IA (PPO, partie « politique »), en numpy."""

    def __init__(self, fichier=FICHIER):
        d = np.load(fichier)
        n = int(d["n_couches"])
        self.couches = [(d["W%d" % k].astype(np.float64), d["b%d" % k].astype(np.float64)) for k in range(n)]
        self.Wa, self.ba = d["Wa"].astype(np.float64), d["ba"].astype(np.float64)
        act = str(d["activation"])
        self.act = np.tanh if act == "tanh" else (lambda x: np.maximum(x, 0.0))
        self.version = str(d["version"]) if "version" in d else "v2"
        if "test_obs" in d:                            # vérifie qu'on calcule comme sur le PC
            err = np.abs(self.calculer_lot(d["test_obs"]) - d["test_act"]).max()
            print("IA %s chargée (%d couches %s) : écart avec le PC = %.1e %s" % (
                self.version, n, act, err, "OK" if err < 1e-3 else "<-- PROBLÈME"))

    def calculer_lot(self, obs):
        h = np.asarray(obs, dtype=np.float64)
        for W, b in self.couches:
            h = self.act(h @ W.T + b)
        return np.clip(h @ self.Wa.T + self.ba, -1.0, 1.0)

    def __call__(self, obs):
        return self.calculer_lot(obs[None, :])[0]


def predire(x, y, vx, vy, s_barres):
    """Comme Jeu.predire : pour nos 4 barres (temps avant le croisement, y de croisement, atteignable)."""
    v = math.hypot(vx, vy)
    res = []
    for n, nom in enumerate(ORDRE):
        dxr = X_ROBOT[nom] - x
        if abs(vx) < 1e-6 or dxr / vx <= 0 or v < 1e-6:
            res.append((math.inf, y, 0.0))
            continue
        chemin = abs(dxr) * v / abs(vx)
        if chemin > v * v / (2 * DECELERATION):
            res.append((math.inf, y, 0.0))
            continue
        t = (v - math.sqrt(max(0.0, v * v - 2 * DECELERATION * chemin))) / DECELERATION
        yc = (y + vy / v * chemin - R) % (2 * (W_T - 2 * R))
        yc = R + (2 * (W_T - 2 * R) - yc if yc > W_T - 2 * R else yc)
        smin, smax = LIM_ROBOT[nom]
        s = s_barres[n]
        atteint = 0.0
        for yb in BASE_ROBOT[nom]:
            s_vise = min(smax, max(smin, yc - yb))
            if abs(yb + s_vise - yc) > HY + R * 0.5:
                continue
            d = abs(s_vise - s)
            tt = 2 * math.sqrt(d / A_MAX_BARRE) if d < V_MAX_BARRE ** 2 / A_MAX_BARRE \
                else d / V_MAX_BARRE + V_MAX_BARRE / A_MAX_BARRE
            if tt <= t:
                atteint = 1.0
                break
        res.append((t, yc, atteint))
    return res


def poids_loin(x, pred):
    """Pour chaque barre : 0 = balle à portée ou qui arrive, 1 = balle loin (comme l'entraînement)."""
    res = []
    for n, nom in enumerate(ORDRE):
        f = min(1.0, max(0.0, (abs(x - X_ROBOT[nom]) - PRES_MM) / (LOIN_MM - PRES_MM)))
        if pred[n][0] < ARRIVEE_S:
            f *= pred[n][0] / ARRIVEE_S
        res.append(f)
    return res


# ---------------------------------------------------------------- la vraie table, vue par gestes.py
class JeuReel:
    """Ce que les gestes du simulateur demandent au « jeu », fourni par la vraie table.
    Barres 0..3 = robot (gardien, défense, milieu, attaque), repère du simulateur (mm, rad)."""

    def __init__(self):
        self.Bb = np.zeros((8, ph.B_NCOL))
        for n, nom in enumerate(ORDRE):
            self.Bb[n, ph.B_X] = X_ROBOT[nom]
            self.Bb[n, ph.B_SMIN], self.Bb[n, ph.B_SMAX] = LIM_ROBOT[nom]
            self.Bb[n, ph.B_VMAX], self.Bb[n, ph.B_AMAX] = V_MAX_BARRE, A_MAX_BARRE
            self.Bb[n, ph.B_WMAX], self.Bb[n, ph.B_AROT] = W_MAX[nom], A_ROT
            self.Bb[n, ph.B_THLIM] = math.radians(90.0)
        self.angle_max = math.radians(ANGLE_MAX_DEG)
        self.t = 0.0
        self.balle = (L_T / 2, W_T / 2, 0.0, 0.0)
        self.t_lent = None                      # depuis quand la balle est presque immobile
        self.cible_s = [0.0] * 4                # demandé par les gestes / l'IA pendant cette image
        self.cible_rot = [("angle", 0.0, 0.0)] * 4

    # ----- état
    def barres_du_camp(self, camp="robot"):
        return range(0, 4)

    def x_camp(self, i, camp="robot"):
        return self.Bb[i, ph.B_X]

    def limitee(self, i):
        return True

    def base_camp(self, i, camp="robot"):
        return np.array(BASE_ROBOT[ORDRE[i]])

    def etat_barre(self, i, camp="robot"):
        b = self.Bb[i]
        return b[ph.B_S], b[ph.B_SMIN], b[ph.B_SMAX], b[ph.B_V], b[ph.B_TH], b[ph.B_OM], \
            self.base_camp(i) + b[ph.B_S]

    def predire(self, camp, x, y, vx, vy):
        return predire(x, y, vx, vy, [self.Bb[n, ph.B_S] for n in range(4)])

    def bloquee_par(self):
        """La vraie table n'a pas de capteur : balle presque immobile, juste devant ou derrière
        l'axe d'une barre, alignée avec un joueur, et pied penché vers elle -> bloquée par ce pied."""
        if self.t_lent is None or self.t - self.t_lent < 0.1:
            return None
        x, y = self.balle[0], self.balle[1]
        for n in range(4):
            d = x - self.Bb[n, ph.B_X]
            if not BLOQUEE_D[0] < abs(d) < BLOQUEE_D[1]:
                continue
            if self.Bb[n, ph.B_TH] * math.copysign(1.0, d) < BLOQUEE_ANGLE:
                continue
            if min(abs(y - yj) for yj in self.etat_barre(n)[6]) < HY + 0.5 * R:
                return n
        return None

    # ----- commandes (gardées pour cette image, envoyées ensuite aux moteurs)
    def viser_camp(self, i, camp, s):
        self.cible_s[i] = min(self.Bb[i, ph.B_SMAX], max(self.Bb[i, ph.B_SMIN], s))

    def viser(self, i, s):
        self.viser_camp(i, "robot", s)

    def viser_angle(self, i, theta, w_max=0.0):
        theta = (theta + math.pi) % (2 * math.pi) - math.pi
        self.cible_rot[i] = ("angle", max(-self.angle_max, min(self.angle_max, theta)), w_max)

    def tourner(self, i, omega):
        self.cible_rot[i] = ("vitesse", omega, 0.0)


# ---------------------------------------------------------------- pilote
class PiloteIA:
    """Appelé par vision.run à chaque image : construit les 64 entrées, calcule la décision,
    fait avancer les gestes, publie les positions (Consigne de chaque barre) et les angles
    (m.rot_angle / m.rot_force)."""

    def __init__(self, consignes, positions, noms, fichier=FICHIER, m=None):
        self.reseau = Reseau(fichier)
        if self.reseau.version == "v2":
            print("ATTENTION : ia_babyfoot.npz est une IA v2 (tours complets, barres en tout ou rien).")
        self.consignes = consignes
        self.positions = positions          # mp.Array partagé (pas), ordre de 'noms'
        self.noms = list(noms)
        self.m = m                          # processus moteurs (rotation) ; None = positions seules
        self.cal = {n: ca.calibration(n) for n in self.noms}
        self.jeu = JeuReel()
        self.gestes = G.Gestes(self.jeu, "robot")
        self.t0 = time.monotonic()
        self.balle = (L_T / 2, W_T / 2, 0.0, 0.0)
        self.t_vue = -1e9
        self.s_prec = {}
        self.v_barre = {n: 0.0 for n in ORDRE}
        self.th_prec = {}
        self.om_barre = {n: 0.0 for n in ORDRE}
        self.th_estime = {n: 0.0 for n in ORDRE}   # sans m.rot_mesure : angle estimé
        self.t_prec = None
        self.v_balle_prec = None
        self.pieds_adv = {n: 1.0 for n in NOMS_ADV}
        self.s_publie = {}                  # dernière position envoyée (mm, repère simulateur)
        self.rot_envoye = {}                # dernier (angle °, force) envoyé
        self.derniere_action = None

    # ----- mesures de nos barres
    def s_barre(self, nom):
        """Décalage de la barre dans le repère du simulateur : y(J1) mesuré - y(J1) de la CAO."""
        if nom not in self.noms:
            return 0.0
        y1 = ca.pas_vers_mm(self.cal[nom], self.positions[self.noms.index(nom)])
        return y1 - BASE_ROBOT[nom][0]

    def angle_barre(self, nom, dt):
        """Angle du pied (rad, + = vers le but adverse) : mesuré par l'encodeur si moteurs.py le
        publie (patch_ia_v3.py), sinon estimé à partir de ce qu'on lui a demandé."""
        mes = getattr(self.m, "rot_mesure", None) if self.m is not None else None
        if mes is not None and nom in self.noms:
            a = mes[self.noms.index(nom)]
            if a == a:
                return math.radians(a)
        cible = math.radians(self.rot_envoye.get(nom, (0.0, 0))[0])
        if dt is not None:                                # rampe à vitesse maxi vers la cible
            pas = W_MAX[nom] * 0.7 * dt
            th = self.th_estime[nom]
            self.th_estime[nom] = th + max(-pas, min(pas, cible - th))
        return self.th_estime[nom]

    def observation(self, balle, pts, adversaires, maintenant):
        o = np.zeros(64, dtype=np.float64)
        # ----- balle
        if balle is not None:
            vit = vision.calculer_vitesse(pts) if len(pts) >= 3 else None
            vx, vy = vit if vit else (0.0, 0.0)
            self.balle = (balle[0], balle[1], vx, vy)
            self.t_vue = maintenant
            vue, age = 1.0, 0.0
        else:
            vue, age = 0.0, min(1.0, maintenant - self.t_vue)
        x, y, vx, vy = self.balle
        J = self.jeu
        J.t = maintenant - self.t0
        J.balle = self.balle
        if math.hypot(vx, vy) < BLOQUEE_V_MAX and vue:
            J.t_lent = J.t if J.t_lent is None else J.t_lent
        else:
            J.t_lent = None
        # ----- nos barres
        dt = None if self.t_prec is None else max(1e-3, maintenant - self.t_prec)
        occupee = self.gestes.barre_occupee()
        for n, nom in enumerate(ORDRE):
            s = self.s_barre(nom)
            th = self.angle_barre(nom, dt)
            if dt is not None and nom in self.s_prec:
                self.v_barre[nom] = 0.5 * self.v_barre[nom] + 0.5 * (s - self.s_prec[nom]) / dt
                self.om_barre[nom] = 0.5 * self.om_barre[nom] + 0.5 * (th - self.th_prec[nom]) / dt
            self.s_prec[nom], self.th_prec[nom] = s, th
            J.Bb[n, ph.B_S], J.Bb[n, ph.B_V] = s, self.v_barre[nom]
            J.Bb[n, ph.B_TH], J.Bb[n, ph.B_OM] = th, self.om_barre[nom]
            smin, smax = LIM_ROBOT[nom]
            o[7 + 6 * n:13 + 6 * n] = ((s - smin) / (smax - smin) * 2 - 1, self.v_barre[nom] / 1500,
                                       math.sin(th), math.cos(th), self.om_barre[nom] / 40,
                                       1.0 if n == occupee else 0.0)
        self.t_prec = maintenant
        k = J.bloquee_par()
        o[0:7] = (x / L_T * 2 - 1, y / W_T * 2 - 1, vx / 3000, vy / 3000, vue, age, 0.0 if k is None else 1.0)
        # ----- barres adverses (adversaires.py) : position, pied en bas, disponible
        for n, nom in enumerate(NOMS_ADV):
            r = (adversaires or {}).get(nom)
            if not r or r.get("lateral_mm") is None:
                continue                                   # inconnue : 0, 0, 0
            if r["etat"] == "en_bas":
                self.pieds_adv[nom] = 1.0
            elif r["etat"] == "leves":
                self.pieds_adv[nom] = 0.0
            smin, smax = LIM_ADV[nom]
            o[31 + 3 * n:34 + 3 * n] = ((r["lateral_mm"] - smin) / (smax - smin) * 2 - 1,
                                        self.pieds_adv[nom], 1.0)
        # ----- prédicteur
        self.pred = predire(x, y, vx, vy, [J.Bb[n, ph.B_S] for n in range(4)])
        for n, (t, yc, ok) in enumerate(self.pred):
            o[43 + 3 * n:46 + 3 * n] = (min(t, 1.0), yc / W_T * 2 - 1, ok)
        return np.clip(o, -5, 5)

    def _contacts(self):
        """Contacts balle-joueur devinés : changement brusque de la vitesse près d'une barre."""
        x, y, vx, vy = self.balle
        res = []
        if self.v_balle_prec is not None:
            dv = math.hypot(vx - self.v_balle_prec[0], vy - self.v_balle_prec[1])
            if dv > CONTACT_DV:
                n = min(range(4), key=lambda k: abs(x - X_ROBOT[ORDRE[k]]))
                if abs(x - X_ROBOT[ORDRE[n]]) < 60:
                    res.append({"barre": n, "camp": "robot", "nom": ORDRE[n], "nouveau": True})
        self.v_balle_prec = (vx, vy)
        return res

    # ----- envoi aux moteurs
    def _rotation(self, nom, commande, th):
        """Commande de gestes.py / de l'IA -> (angle visé en degrés, force en ‰)."""
        genre, a, w = commande
        if genre == "vitesse":
            # « tourner » (pied qui se pose doucement sur la balle) : vers la verticale s'il y va
            # (la balle l'arrête), sinon vers la butée ; force selon la vitesse demandée
            deg = 0.0 if a * th < 0 else (math.copysign(ANGLE_MAX_DEG, a) if abs(a) > 1e-6 else 0.0)
            force = FORCE_MAX * abs(a) / W_MAX[nom]
        else:
            deg = math.degrees(a)
            force = FORCE_MAX if w <= 0 else FORCE_MAX * w / W_MAX[nom]
        deg = max(-ANGLE_MAX_DEG, min(ANGLE_MAX_DEG, deg))
        return deg, int(max(FORCE_MIN, min(FORCE_MAX, force)))

    def _envoyer(self, urgent, poids):
        occupee = self.gestes.barre_occupee()
        J = self.jeu
        for n, nom in enumerate(ORDRE):
            if nom not in self.noms:
                continue
            libre_loin = n != occupee and poids[n] >= SEUIL_LOIN   # [calme strict]
            # ----- position (un geste : toujours ; barre loin : seulement un vrai changement)
            s = J.cible_s[n]
            prec = self.s_publie.get(nom)
            if libre_loin and prec is not None and abs(s - prec) < ZONE_MORTE_LOIN_MM:
                s = prec                                    # on garde l'ancienne (republiée : fraîche)
            self.s_publie[nom] = s
            self.consignes[nom].publier(BASE_ROBOT[nom][0] + s, urgent)
            # ----- rotation
            if self.m is None:
                continue
            deg, force = self._rotation(nom, J.cible_rot[n], J.Bb[n, ph.B_TH])
            prec = self.rot_envoye.get(nom)
            if n != occupee and prec is not None:
                zone = ZONE_MORTE_LOIN_DEG if libre_loin else ZONE_MORTE_PRES_DEG
                if abs(deg - prec[0]) < zone:
                    deg, force = prec
            k = self.m.noms.index(nom)
            self.m.rot_force[k] = force
            self.m.rot_angle[k] = float(deg)
            self.rot_envoye[nom] = (deg, force)

    def repos(self):
        """Hors partie : geste abandonné, pieds verticaux tenus doucement."""
        if self.gestes.actif is not None:
            self.gestes.abandonner()
        if self.m is not None:
            for nom in ORDRE:
                if nom in self.m.noms:
                    k = self.m.noms.index(nom)
                    self.m.rot_force[k] = FORCE_REPOS
                    self.m.rot_angle[k] = 0.0
                    self.rot_envoye[nom] = (0.0, FORCE_REPOS)

    def __call__(self, balle, pts, adversaires=None):
        maintenant = time.monotonic()
        o = self.observation(balle, pts, adversaires, maintenant)
        a = self.reseau(o)
        self.derniere_action = a
        if maintenant - self.t_vue > AGE_MAX_BALLE:
            self.repos()                                    # balle partie : les barres attendent
            return
        x, y, vx, vy = self.balle
        b = (x + vx * RETARD_CAMERA, y + vy * RETARD_CAMERA, vx, vy)   # comme environnement.compenser
        self.gestes.pas(b, self._contacts())
        # ----- comme environnement.appliquer_action : gestes d'abord, puis les barres libres
        choix = int(np.argmax(a[8:13]))
        if choix != G.AUCUN and self.gestes.actif is None:
            cote = 1 if a[15] > 0.33 else (-1 if a[15] < -0.33 else 0)
            self.gestes.lancer(choix, b, cible=float(a[13]), puissance=(float(a[14]) + 1) / 2, cote=cote)
        occupee = self.gestes.barre_occupee()
        for n, nom in enumerate(ORDRE):
            if n == occupee:
                continue
            smin, smax = LIM_ROBOT[nom]
            self.jeu.viser(n, smin + (a[n] + 1) / 2 * (smax - smin))
            self.jeu.viser_angle(n, a[4 + n] * math.pi / 2)
        g = self.gestes.actif
        if g is not None and getattr(g, "_annonce", None) is None:
            g._annonce = True
            print("IA : %s (%s)" % (g.nom_complet, ORDRE[g.barre]))
        self._envoyer(balle is not None and vx < V_TIR, poids_loin(x, self.pred))


def disponible(fichier=FICHIER):
    return os.path.exists(fichier)
