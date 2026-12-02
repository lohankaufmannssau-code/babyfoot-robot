# ============================================================
# JEU v3 : une partie de babyfoot simulée, au-dessus du noyau physique.
#   - réglages lus dans config_physique.json (tirés au hasard selon la difficulté)
#   - commandes des barres : position visée, angle visé, ou vitesse de rotation visée
#   - caméra (sous le terrain) : retard, bruit, images perdues
#   - semelles adverses vues par la caméra
#   - prédicteur : où et quand la balle va croiser chacune de nos barres
#   - vue « miroir » : chaque camp voit la table comme s'il était le robot
#     (x vers le but adverse), ce qui permet à la même IA de jouer les deux côtés.
# v3 : - le robot a une BUTÉE de rotation (±90°) et ne vise jamais plus loin que ±85°
#        (moteurs.ANGLE_MAX_DEG sur le Pi) : plus de tour complet ;
#      - vitesse et accélération de rotation PAR BARRE (moteurs DC mesurés le 25/11).
# ============================================================
import json
import math
import os
import random

import numpy as np

import physique as ph
from physique import (L, W, R, HX, HY, PIED, TETE, H_AXE, BUT_Y0, BUT_Y1, ORDRE, NJ_MAX, TABLE,
                      B_X, B_SENS, B_SMIN, B_SMAX, B_S, B_V, B_SC, B_TH, B_OM, B_THC, B_MODE,
                      B_OMC, B_VMAX, B_AMAX, B_WMAX, B_AROT, B_TC, B_EV, B_THLIM, B_NCOL,
                      A_X, A_Y, A_VX, A_VY, A_PIN, A_PINJ,
                      P_DT, P_DEC, P_VMAXB, P_PX, P_PY, P_EB, P_EJ, P_EP, P_NZ, P_ADH, P_VBLOC, P_NCOL,
                      E_BARRE, E_NOUVEAU, E_BLOC, E_DEBUT_BLOC, E_VX0, E_VY0, E_VX1, E_VY1,
                      E_MAX, E_NCOL)

DOSSIER = os.path.dirname(os.path.abspath(__file__))
CAMPS = ("robot", "humain")


# ---------------------------------------------------------------- réglages
def charger_config(chemin=None):
    with open(chemin or os.path.join(DOSSIER, "config_physique.json"), encoding="utf-8") as f:
        return json.load(f)


def parametres(cfg=None, rng=None, difficulte=0.0):
    """Valeurs à utiliser pour un point. difficulte 0 = valeurs de référence,
    1 = tirées au hasard dans toute la plage 'variation' (plage réduite de 75 % si 'mesure')."""
    cfg = cfg or charger_config()
    p = dict(cfg["simulation"])
    d = max(0.0, min(1.0, difficulte))
    for section, contenu in cfg.items():
        if not isinstance(contenu, dict) or section == "simulation":
            continue
        for nom, v in contenu.items():
            if not isinstance(v, dict) or "valeur" not in v:
                continue
            val = float(v["valeur"])
            if rng is not None and d > 0 and "variation" in v:
                a, b = v["variation"]
                if v.get("mesure"):
                    a, b = val + 0.25 * (a - val), val + 0.25 * (b - val)
                val = val + (rng.uniform(a, b) - val) * d
            p[section + "." + nom] = val
    return p


# ---------------------------------------------------------------- partie
class Jeu:
    """Barres 0..3 = robot (gardien, défense, milieu, attaque), 4..7 = humain (même ordre)."""

    def __init__(self, params=None, graine=None, adversaire_comme_robot=False):
        self.p = params or parametres()
        self.rng = random.Random(graine)
        self.adversaire_comme_robot = adversaire_comme_robot
        self.Bb = np.zeros((8, B_NCOL))
        self.base = np.zeros((8, NJ_MAX))
        self.nj = np.zeros(8, dtype=np.int64)
        self.noms = []
        for c, camp in enumerate(CAMPS):
            for k, nom in enumerate(ORDRE):
                i = 4 * c + k
                b = TABLE["barres"][camp][nom]
                ys = np.array(b["joueurs_y_mm"], dtype=float)
                self.base[i, :len(ys)] = ys
                self.nj[i] = len(ys)
                self.noms.append((camp, nom))
                smin, smax = HY - ys.min(), W - HY - ys.max()
                course = b.get("course_mm")
                if course is None and adversaire_comme_robot:
                    course = TABLE["barres"]["robot"][nom]["course_mm"]
                if course:
                    smin, smax = max(smin, -course / 2), min(smax, course / 2)
                m = "robot" if (camp == "robot" or adversaire_comme_robot) else "humain"
                self.Bb[i, B_X] = b["x_mm"]
                self.Bb[i, B_SENS] = 1.0 if camp == "robot" else -1.0
                self.Bb[i, B_SMIN], self.Bb[i, B_SMAX] = smin, smax
                self.Bb[i, B_VMAX] = self.p[m + ".translation_v_max_mm_s"]
                self.Bb[i, B_AMAX] = self.p[m + ".translation_a_max_mm_s2"]
                # v3 : vitesse de rotation propre à chaque barre si elle est donnée (moteurs mesurés)
                self.Bb[i, B_WMAX] = self.p.get(m + ".rotation_w_max_" + nom + "_rad_s",
                                                self.p[m + ".rotation_w_max_rad_s"])
                self.Bb[i, B_AROT] = self.p.get(m + ".rotation_a_max_" + nom + "_rad_s2",
                                                self.p[m + ".rotation_a_max_rad_s2"])
                butee = self.p.get(m + ".rotation_butee_deg", 0.0)
                self.Bb[i, B_THLIM] = math.radians(butee) if butee > 0 else 0.0
        self.angle_max = math.radians(self.p.get("robot.rotation_angle_max_deg", 85.0))   # v3
        self.P = np.zeros(P_NCOL)
        p = self.p
        self.P[P_DT] = p["dt"]
        self.P[P_DEC] = p["balle.deceleration_mm_s2"]
        self.P[P_VMAXB] = p["balle.vitesse_max_mm_s"]
        self.P[P_EB] = p["contacts.restitution_bande"]
        self.P[P_EJ] = p["contacts.restitution_joueur"]
        self.P[P_EP] = p["contacts.restitution_blocage"]
        self.P[P_NZ] = p["contacts.pente_blocage"]
        self.P[P_ADH] = p["contacts.adherence_blocage_mm_s2"]
        self.P[P_VBLOC] = p["contacts.vitesse_max_blocage_mm_s"]
        self.A = np.array([L / 2, W / 2, 0.0, 0.0, -1.0, -1.0])
        self.E = np.zeros((E_MAX, E_NCOL))
        self.nE = np.zeros(1, dtype=np.int64)
        self.periode = 1.0 / p["frequence_commande_hz"]
        self.score = [0, 0]
        self.engager()

    # ----------------------------------------------------- remise en jeu
    def engager(self, mode=None, pos=None, vel=None):
        """'centre' (balle lancée par le trou latéral), 'aleatoire' (n'importe où),
        ou position / vitesse imposées (tests)."""
        Bb = self.Bb
        for col in (B_S, B_V, B_SC, B_TH, B_OM, B_THC, B_MODE, B_OMC):
            Bb[:, col] = 0.0
        Bb[:, B_TC] = 1.0
        self.t = 0.0
        self.t_immobile = 0.0
        pm = self.p["balle.pente_max_mm_s2"]
        self.P[P_PX] = self.rng.uniform(-pm, pm)
        self.P[P_PY] = self.rng.uniform(-pm, pm)
        rng = self.rng
        if pos is None:
            mode = mode or ("centre" if rng.random() < 0.5 else "aleatoire")
            if mode == "centre":
                bas = rng.random() < 0.5
                pos = (L / 2 + rng.uniform(-30, 30), R + 1 if bas else W - R - 1)
                v, a = rng.uniform(300, 900), rng.uniform(-0.6, 0.6)
                vel = (v * math.sin(a), v * math.cos(a) * (1 if bas else -1))
            else:
                pos = (rng.uniform(R, L - R), rng.uniform(R, W - R))
                v, a = rng.uniform(0, 2500), rng.uniform(0, 2 * math.pi)
                vel = (v * math.cos(a), v * math.sin(a))
        self.A[:] = (pos[0], pos[1], (vel or (0, 0))[0], (vel or (0, 0))[1], -1, -1)
        self.dernier_contact = None
        self.histo = []
        self._noter()
        self._cam = {c: None for c in CAMPS}       # dernière mesure de la balle par camp
        self._adv = {c: [(0.0, 1.0)] * 4 for c in CAMPS}

    # ----------------------------------------------------- commandes (repère de la table)
    def viser(self, i, s):
        """Décalage visé de la barre i (mm, borné à sa course)."""
        self.Bb[i, B_SC] = min(self.Bb[i, B_SMAX], max(self.Bb[i, B_SMIN], s))

    def viser_angle(self, i, theta, w_max=0.0):
        """Angle visé du pied (rad, + = vers l'avant de son camp). Le moteur prend le plus court chemin.
        v3 : barre avec butée -> angle ramené dans [-pi, pi] puis borné à ±angle_max (85°) ;
        w_max > 0 : vitesse maxi pour y aller (frappe dosée, freinage automatique avant la cible)."""
        self.Bb[i, B_MODE] = 0.0
        self.Bb[i, B_OMC] = w_max
        if self.Bb[i, B_THLIM] > 0:
            theta = (theta + math.pi) % (2 * math.pi) - math.pi
            theta = max(-self.angle_max, min(self.angle_max, theta))
        self.Bb[i, B_THC] = theta

    def limitee(self, i):
        """v3 : la barre i a une butée de rotation (pas de tour complet)."""
        return self.Bb[i, B_THLIM] > 0

    def tourner(self, i, omega):
        """Vitesse de rotation visée (rad/s) : pour les tirs et les tours complets."""
        self.Bb[i, B_MODE] = 1.0
        self.Bb[i, B_OMC] = omega

    # ----------------------------------------------------- simulation
    def avancer(self, duree=None):
        """Simule 'duree' secondes (par défaut une période de commande).
        Renvoie (but, contacts) ; but = 'robot', 'humain' (camp qui a marqué) ou None ;
        contacts = liste de dict par contact balle-joueur."""
        duree = self.periode if duree is None else duree
        n = max(1, int(round(duree / self.p["dt"])))
        v_avant = math.hypot(self.A[A_VX], self.A[A_VY])
        but, faits = ph.avancer(n, self.A, self.Bb, self.base, self.nj, self.P, self.E, self.nE)
        self.t += faits * self.p["dt"]
        contacts = []
        for k in range(int(self.nE[0])):
            e = self.E[k]
            i = int(e[E_BARRE])
            contacts.append(dict(barre=i, camp=CAMPS[i // 4], nom=ORDRE[i % 4],
                                 nouveau=bool(e[E_NOUVEAU]), bloc=bool(e[E_BLOC]),
                                 debut_blocage=bool(e[E_DEBUT_BLOC]),
                                 v_avant=(e[E_VX0], e[E_VY0]), v_apres=(e[E_VX1], e[E_VY1])))
            self.dernier_contact = i
        v = math.hypot(self.A[A_VX], self.A[A_VY])
        immobile = v < 20 and v_avant < 20
        self.t_immobile = self.t_immobile + faits * self.p["dt"] if immobile else 0.0
        if but:
            but = "robot" if but == 1 else "humain"
            self.score[0 if but == "robot" else 1] += 1
        else:
            but = None
        # angle ramené dans [-pi, pi] (la physique ne voit que cos / sin ; le moteur
        # en mode angle prend déjà le plus court chemin)
        self.Bb[:, B_TH] = (self.Bb[:, B_TH] + math.pi) % (2 * math.pi) - math.pi
        self._noter()
        return but, contacts

    def fini(self):
        return self.t > self.p["duree_max_point_s"] or self.t_immobile > self.p["balle_morte_s"]

    # ----------------------------------------------------- état
    @property
    def balle(self):
        return self.A[A_X], self.A[A_Y], self.A[A_VX], self.A[A_VY]

    def bloquee_par(self):
        """Indice de la barre qui bloque la balle sous un pied, ou None."""
        k = int(self.A[A_PIN])
        return None if k < 0 else k

    def joueurs_y(self, i):
        return self.base[i, :self.nj[i]] + self.Bb[i, B_S]

    def pied_en_bas(self, i):
        """Le pied descend assez pour toucher la balle (c'est aussi ce que voit la caméra
        du dessous : la semelle peinte près de la vitre)."""
        th = self.Bb[i, B_TH]
        c, s = math.cos(th), math.sin(th)
        z_bas = H_AXE - max(PIED * c, -TETE * c) - HX * abs(s)
        return z_bas < 2 * R

    def _noter(self):
        Bb = self.Bb
        self.histo.append((self.t, self.A[A_X], self.A[A_Y],
                           tuple(Bb[:, B_S]), tuple(self.pied_en_bas(i) for i in range(8))))
        if len(self.histo) > 30:
            self.histo.pop(0)

    def _image(self, retard):
        t = self.t - retard
        for h in reversed(self.histo):
            if h[0] <= t + 1e-9:
                return h
        return self.histo[0]

    # ----------------------------------------------------- repère d'un camp (miroir)
    @staticmethod
    def vers_camp(camp, x, y, vx=0.0, vy=0.0):
        """Coordonnées vues par un camp : x vers SON but adverse."""
        if camp == "robot":
            return x, y, vx, vy
        return L - x, W - y, -vx, -vy

    def barres_du_camp(self, camp):
        return range(0, 4) if camp == "robot" else range(4, 8)

    def etat_barre(self, i, camp):
        """(s, smin, smax, v, theta, omega, joueurs y) de la barre i dans le repère de 'camp'."""
        b = self.Bb[i]
        ys = self.joueurs_y(i)
        if camp == "robot":
            return b[B_S], b[B_SMIN], b[B_SMAX], b[B_V], b[B_TH], b[B_OM], ys
        return -b[B_S], -b[B_SMAX], -b[B_SMIN], -b[B_V], b[B_TH], b[B_OM], W - ys

    def x_camp(self, i, camp):
        """x de la barre i vu par 'camp'."""
        return self.Bb[i, B_X] if camp == "robot" else L - self.Bb[i, B_X]

    def balle_retardee(self, camp, retard):
        """Position réelle de la balle il y a 'retard' secondes, repère du camp, avec une
        vitesse estimée sur 2 images (perception d'un joueur humain : temps de réaction)."""
        h1 = self._image(retard)
        h0 = self._image(retard + 0.02)
        dt = h1[0] - h0[0]
        x, y, _, _ = self.vers_camp(camp, h1[1], h1[2])
        if dt > 1e-6:
            x0, y0, _, _ = self.vers_camp(camp, h0[1], h0[2])
            return x, y, (x - x0) / dt, (y - y0) / dt
        return x, y, 0.0, 0.0

    def viser_camp(self, i, camp, s):
        self.viser(i, s if camp == "robot" else -s)

    def base_camp(self, i, camp):
        b = self.base[i, :self.nj[i]]
        return b if camp == "robot" else W - b

    # ----------------------------------------------------- capteurs
    def mesure_balle(self, camp="robot"):
        """Balle vue par la caméra, dans le repère du camp : (x, y, vx, vy, vue, age).
        age = temps depuis la dernière image où la balle était vue."""
        p = self.p
        h = self._image(p["camera.retard_s"])
        m = self._cam[camp]
        if self.rng.random() < p["camera.perte_image"]:
            if m is None:
                return L / 2, W / 2, 0.0, 0.0, 0, 1.0
            return m[0], m[1], m[2], m[3], 0, min(1.0, self.t - m[4])
        b = p["camera.bruit_mm"]
        x = h[1] + self.rng.gauss(0, b)
        y = h[2] + self.rng.gauss(0, b)
        x, y, _, _ = self.vers_camp(camp, x, y)
        vx = vy = 0.0
        if m is not None and h[0] - m[5] > 1e-6:
            dt = h[0] - m[5]
            vx, vy = (x - m[0]) / dt, (y - m[1]) / dt
            # léger lissage (la vraie vision fait pareil)
            vx, vy = 0.5 * vx + 0.5 * m[2], 0.5 * vy + 0.5 * m[3]
        elif m is not None:
            vx, vy = m[2], m[3]
        self._cam[camp] = (x, y, vx, vy, self.t, h[0])
        return x, y, vx, vy, 1, 0.0

    def mesure_adversaires(self, camp="robot"):
        """Barres adverses vues par la caméra (semelles peintes), dans le repère du camp :
        [(s, pied_en_bas), ...] avec retard, bruit et détections ratées."""
        p = self.p
        h = self._image(p["camera.retard_s"])
        autres = range(4, 8) if camp == "robot" else range(0, 4)
        for k, i in enumerate(autres):
            if self.rng.random() >= p["camera.perte_adversaires"]:
                s = h[3][i] + self.rng.gauss(0, p["camera.bruit_adversaires_mm"])
                # repère du camp : la barre adverse vue en miroir quand on est l'humain
                s_camp = s if camp == "robot" else -s
                self._adv[camp][k] = (s_camp, 1.0 if h[4][i] else 0.0)
        return list(self._adv[camp])

    # ----------------------------------------------------- prédicteur
    def predire(self, camp, x, y, vx, vy):
        """Pour chacune des 4 barres du camp : (temps avant que la balle croise sa ligne,
        y de croisement, atteignable). Repère du camp. temps = inf si elle ne la croise pas."""
        dec = self.p["balle.deceleration_mm_s2"]
        v = math.hypot(vx, vy)
        res = []
        for i in self.barres_du_camp(camp):
            X = self.Bb[i, B_X] if camp == "robot" else L - self.Bb[i, B_X]
            dxr = X - x
            if abs(vx) < 1e-6 or dxr / vx <= 0 or v < 1e-6:
                res.append((math.inf, y, 0.0))
                continue
            chemin = abs(dxr) * v / abs(vx)
            if dec > 0 and chemin > v * v / (2 * dec):
                res.append((math.inf, y, 0.0))
                continue
            t = (v - math.sqrt(max(0.0, v * v - 2 * dec * chemin))) / dec if dec > 0 else chemin / v
            yc = (y + vy / v * chemin - R) % (2 * (W - 2 * R))
            yc = R + (2 * (W - 2 * R) - yc if yc > W - 2 * R else yc)
            s, smin, smax, _, _, _, _ = self.etat_barre(i, camp)
            atteint = 0.0
            vmax, amax = self.Bb[i, B_VMAX], self.Bb[i, B_AMAX]
            for yb in self.base_camp(i, camp):
                s_vise = min(smax, max(smin, yc - yb))
                if abs(yb + s_vise - yc) > HY + R * 0.5:
                    continue
                d = abs(s_vise - s)
                tt = 2 * math.sqrt(d / amax) if d < vmax * vmax / amax else d / vmax + vmax / amax
                if tt <= t:
                    atteint = 1.0
                    break
            res.append((t, yc, atteint))
        return res
