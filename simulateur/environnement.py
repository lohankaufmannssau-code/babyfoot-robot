# ============================================================
# ENVIRONNEMENT v3 : l'IA joue le robot (interface FIGÉE v2.0 : 64 entrées, 16 sorties).
#
# NE PAS MODIFIER le sens ou l'ordre des entrées / sorties : une IA entraînée en dépend.
# Une information pas encore disponible vaut 0 (et son indicateur « disponible » aussi) ;
# les 9 entrées réservées restent à 0 tant qu'on n'en a pas besoin.
#
# ENTRÉES (64), toutes dans le repère du camp qui joue (x vers le but adverse) :
#   0-6    balle : x, y, vx, vy, vue (0/1), temps depuis la dernière vue, bloquée sous un de nos pieds
#   7-30   nos 4 barres (gardien, défense, milieu, attaque) x 6 :
#          position, vitesse, sin θ, cos θ, vitesse de rotation, geste en cours sur cette barre
#   31-42  4 barres adverses x 3 : position, pied en bas, disponible
#   43-54  prédicteur, pour nos 4 barres x 3 : temps avant que la balle croise la ligne,
#          y de croisement, atteignable
#   55-63  réservées (0)
# SORTIES (16, chacune entre -1 et +1) :
#   0-3    position visée des 4 barres (-1 = un bout de la course, +1 = l'autre)
#   4-7    angle visé des 4 pieds (-1 = -90° en arrière, +1 = +90° en avant)
#   8-12   choix du geste : aucun, arrêt, passe, tir, dégagement (le plus haut est exécuté)
#   13-15  paramètres : cible en y, puissance, et la sortie 15 qui vaut
#          pour l'arrêt : côté du blocage (devant / derrière / auto)
#          pour le tir et la passe (v2.1) : variante (< -0,33 latéral, > +0,33 en bande, sinon direct)
#
# v3 (même interface, l'IA v2 se reprend telle quelle) :
#   - les angles visés 4-7 sont bornés à ±85° pour le robot (butée), plus de tour complet ;
#   - PÉNALITÉS DE MOUVEMENT (config_entrainement.json, « mouvement ») : chaque barre du robot
#     paie ce qu'elle bouge (translation, rotation, changements de sens), d'autant plus que la
#     balle est LOIN d'elle et ne vient pas vers elle. Près de la balle, ou quand la balle arrive
#     sur sa ligne, bouger ne coûte presque rien. -> l'IA arrête de suivre la balle pour rien.
# v3.2 (01/12) : pénalités de mouvement plus fortes (rotations surtout), coût par geste lancé loin
#   de la balle, pénalité quand un de nos pieds RENVOIE vers notre but une balle qui avançait, et une
#   petite récompense permanente quand la balle avance (avant, elle tombait à 0 en fin d'étape 4).
# ============================================================
import json
import math
import os
import random

import numpy as np

import physique as ph
import gestes as G
from jeu import Jeu, parametres, charger_config, L, W, R, BUT_Y0, BUT_Y1

DOSSIER = os.path.dirname(os.path.abspath(__file__))
INTERFACE = "2.1"     # 2.1 : même taille que 2.0, la sortie 15 choisit aussi la variante de tir / passe
N_OBS, N_ACT = 64, 16


def charger_entrainement(chemin=None):
    with open(chemin or os.path.join(DOSSIER, "config_entrainement.json"), encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- interface
def observation(jeu, camp, gestes, mesure, obs_adversaire=True):
    """Les 64 entrées de l'IA pour 'camp'. mesure = jeu.mesure_balle(camp)."""
    o = np.zeros(N_OBS, dtype=np.float32)
    x, y, vx, vy, vue, age = mesure
    k = jeu.bloquee_par()
    o[0:7] = (x / L * 2 - 1, y / W * 2 - 1, vx / 3000, vy / 3000, vue, age,
              1.0 if (k is not None and k in jeu.barres_du_camp(camp)) else 0.0)
    occupee = gestes.barre_occupee()
    for n, i in enumerate(jeu.barres_du_camp(camp)):
        s, smin, smax, v, th, om, _ = jeu.etat_barre(i, camp)
        o[7 + 6 * n:13 + 6 * n] = ((s - smin) / max(1e-6, smax - smin) * 2 - 1, v / 1500,
                                   math.sin(th), math.cos(th), om / 40, 1.0 if i == occupee else 0.0)
    if obs_adversaire:
        autres = range(4, 8) if camp == "robot" else range(0, 4)
        for n, (i, (s, bas)) in enumerate(zip(autres, jeu.mesure_adversaires(camp))):
            _, smin, smax, _, _, _, _ = jeu.etat_barre(i, camp)
            o[31 + 3 * n:34 + 3 * n] = ((s - smin) / max(1e-6, smax - smin) * 2 - 1, bas, 1.0)
    for n, (t, yc, ok) in enumerate(jeu.predire(camp, x, y, vx, vy)):
        o[43 + 3 * n:46 + 3 * n] = (min(t, 1.0), yc / W * 2 - 1, ok)
    return np.clip(o, -5, 5)


def poids_loin(jeu, camp, x, pred, r):
    """Pour chaque barre du camp : 0 = balle à portée (ou qui arrive sur sa ligne), 1 = balle loin."""
    res = []
    for n, i in enumerate(jeu.barres_du_camp(camp)):
        f = (abs(x - jeu.x_camp(i, camp)) - r["pres_mm"]) / (r["loin_mm"] - r["pres_mm"])
        f = min(1.0, max(0.0, f))
        t = pred[n][0]
        if t < r["arrivee_s"]:
            f *= t / r["arrivee_s"]
        res.append(f)
    return res


class Calme:
    """v3.1 : lissage des consignes des barres LOIN de la balle (le même est fait sur le Pi).
    Près de la balle (ou quand elle arrive) : consigne directe. Loin : la consigne ne suit l'IA
    que lentement (alpha_loin par image, ~0,2 s), donc un ordre qui change sans arrêt (barre qui
    hésite, « tout ou rien ») ne fait presque plus bouger la barre."""

    def __init__(self, jeu, camp, r):
        self.jeu, self.camp, self.r = jeu, camp, r
        self.alpha = r.get("lissage_loin", 1.0)
        self.s = [None] * 4
        self.th = [None] * 4
        self.f = [0.0] * 4

    def regler(self, balle):
        x, y, vx, vy = balle
        self.f = poids_loin(self.jeu, self.camp, x, self.jeu.predire(self.camp, x, y, vx, vy), self.r)

    def oublier(self, n):
        self.s[n] = self.th[n] = None

    def filtrer(self, n, s, th):
        if self.s[n] is None:                        # barre qui redevient libre : on part de là où elle est
            i = list(self.jeu.barres_du_camp(self.camp))[n]
            s0, _, _, _, th0, _, _ = self.jeu.etat_barre(i, self.camp)
            self.s[n], self.th[n] = s0, max(-math.pi / 2, min(math.pi / 2, th0))
        a = 1.0 - (1.0 - self.alpha) * self.f[n]
        self.s[n] += a * (s - self.s[n])
        self.th[n] += a * (th - self.th[n])
        return self.s[n], self.th[n]


def appliquer_action(jeu, camp, gestes, a, balle, calme=None, barrieres=None):
    """Applique les 16 sorties : gestes d'abord, puis positions / angles des barres libres.
    calme (v3.1) : lissage des barres loin de la balle (robot seulement).
    barrieres (v3.3) : règles dures (gestes.Barrieres) : barres loin de la balle en défense calme."""
    a = np.clip(np.asarray(a, dtype=float), -1, 1)
    choix = int(np.argmax(a[8:13]))
    if barrieres is not None:
        x, y, vx, vy = balle
        barrieres.regler(poids_loin(jeu, camp, x, jeu.predire(camp, x, y, vx, vy), barrieres.r_loin))
        if not barrieres.geste_ok():
            choix = G.AUCUN                           # v3.3 : geste refusé (balle loin de tout)
    if choix != G.AUCUN and gestes.actif is None:
        cote = 1 if a[15] > 0.33 else (-1 if a[15] < -0.33 else 0)
        gestes.lancer(choix, balle, cible=float(a[13]), puissance=(float(a[14]) + 1) / 2, cote=cote)
    occupee = gestes.barre_occupee()
    if calme is not None:
        calme.regler(balle)
    for n, i in enumerate(jeu.barres_du_camp(camp)):
        if i == occupee:
            if calme is not None:
                calme.oublier(n)
            if barrieres is not None:
                barrieres.oublier(n)
            continue
        _, smin, smax, _, _, _, _ = jeu.etat_barre(i, camp)
        s, th = smin + (a[n] + 1) / 2 * (smax - smin), a[4 + n] * math.pi / 2
        if calme is not None:
            s, th = calme.filtrer(n, s, th)
        if barrieres is not None:
            s, th = barrieres.filtrer(n, i, s, th, balle)
        jeu.viser_camp(i, camp, s)
        jeu.viser_angle(i, th)
    return choix


class Mouvement:
    """v3 : mesure ce que bougent les 4 barres du robot. pas() renvoie la pénalité de l'image
    (positive, à retirer de la récompense) et cumule des statistiques par point."""

    def __init__(self, jeu, reglages):
        self.j, self.r = jeu, reglages
        Bb = jeu.Bb
        self.s = [Bb[i, ph.B_S] for i in range(4)]
        self.th = [Bb[i, ph.B_TH] for i in range(4)]
        self.v = [Bb[i, ph.B_V] for i in range(4)]
        self.stats = {"mm": 0.0, "mm_loin": 0.0, "deg_loin": 0.0, "aller_retours": 0, "penalite": 0.0,
                      "gestes": 0, "gestes_loin": 0.0}

    def poids(self):
        """Pour chaque barre : 0 = balle à portée (bouger est utile), 1 = balle loin (vraie balle)."""
        x, y, vx, vy = self.j.balle
        return poids_loin(self.j, "robot", x, self.j.predire("robot", x, y, vx, vy), self.r)

    def geste(self, barre):
        """v3.2 : coût d'un geste lancé : faible près de la balle, plein quand elle est loin."""
        n = barre % 4
        f = self.poids()[n]
        self.stats["gestes"] += 1
        self.stats["gestes_loin"] += f
        pen = self.r.get("geste", 0.0) * (self.r.get("part_pres_geste", 0.2) + (1 - self.r.get("part_pres_geste", 0.2)) * f)
        self.stats["penalite"] += pen
        return pen

    def pas(self, occupee=None):
        j, r, Bb = self.j, self.r, self.j.Bb
        pen = 0.0
        for n, f in enumerate(self.poids()):
            s, th, v = Bb[n, ph.B_S], Bb[n, ph.B_TH], Bb[n, ph.B_V]
            ds = abs(s - self.s[n])
            dth = abs((th - self.th[n] + math.pi) % (2 * math.pi) - math.pi)
            ar = self.v[n] * v < 0 and max(abs(self.v[n]), abs(v)) > r["aller_retour_mm_s"]
            self.s[n], self.th[n], self.v[n] = s, th, v
            self.stats["mm"] += ds
            self.stats["mm_loin"] += f * ds
            self.stats["deg_loin"] += f * math.degrees(dth)
            if n == occupee:                         # un geste choisi par l'IA : son mouvement est voulu
                continue
            w = r["part_pres"] + (1 - r["part_pres"]) * f
            pen += r["translation_par_100mm"] * w * ds / 100.0
            pen += r["rotation_par_90deg"] * w * dth / (math.pi / 2)
            if ar:
                self.stats["aller_retours"] += 1
                pen += r["aller_retour"] * (r["part_pres_aller_retour"] + (1 - r["part_pres_aller_retour"]) * f)
        self.stats["penalite"] += pen
        return pen


def compenser(mesure, retard=0.035):
    """Position estimée de la balle MAINTENANT (la caméra a ~35 ms de retard)."""
    x, y, vx, vy = mesure[:4]
    return x + vx * retard, y + vy * retard, vx, vy


def y_arrivee(x, y, vx, vy, x_cible):
    if vx == 0 or (x_cible - x) / vx <= 0:
        return None
    yy = (y + vy * (x_cible - x) / vx - R) % (2 * (W - 2 * R))
    return R + (2 * (W - 2 * R) - yy if yy > W - 2 * R else yy)


def cadre(y):
    return y is not None and BUT_Y0 + 0.3 * R < y < BUT_Y1 - 0.3 * R


# ---------------------------------------------------------------- adversaires
class AdversaireRegles:
    def __init__(self, jeu, niveau, graine=None):
        self.niveau = niveau
        self.s = G.StrategieRegles(jeu, "humain", niveau, graine=graine)

    def jouer(self, contacts):
        self.s.jouer(contacts)


class AdversaireIA:
    """Une IA (elle-même ou une ancienne version) qui joue l'adversaire, en miroir :
    elle voit la table exactement comme le robot voit la sienne."""

    def __init__(self, jeu, modele, obs_adversaire=True):
        self.jeu, self.modele, self.obs_adv = jeu, modele, obs_adversaire
        self.g = G.Gestes(jeu, "humain")
        self.niveau = None

    def jouer(self, contacts):
        m = self.jeu.mesure_balle("humain")
        balle = compenser(m)
        self.g.pas(balle, contacts)
        o = observation(self.jeu, "humain", self.g, m, self.obs_adv)
        a, _ = self.modele.predict(o, deterministic=True)
        appliquer_action(self.jeu, "humain", self.g, a, balle)


# ---------------------------------------------------------------- environnement
try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    gym = None

if gym is not None:
    class BabyfootEnv(gym.Env):
        """Un épisode = un point. L'IA joue le robot.
        etape : '1', '2' ou '3' (config_entrainement.json) ; les réglages de l'étape peuvent être
        forcés (niveau, difficulte, auto_jeu) pour l'évaluation."""
        metadata = {"render_modes": []}

        def __init__(self, etape="1", graine=None, niveau=None, difficulte=None, auto_jeu=None,
                     obs_adversaire=True, config=None):
            super().__init__()
            self.cfg = config or charger_entrainement()
            self.cfg_phys = charger_config()
            e = self.cfg["etapes"][str(etape)]
            self.etape = e
            self.niveaux = (niveau, niveau) if niveau is not None else tuple(e["niveau"])
            self.difficulte = e["difficulte"][0] if difficulte is None else difficulte
            self.bonus = e["bonus"][0]
            self.auto_jeu = e["auto_jeu"] if auto_jeu is None else auto_jeu
            self.obs_adv = obs_adversaire
            self.rec = self.cfg["recompenses"]
            self.mvt_reglages = self.cfg.get("mouvement")          # v3 (absent : pas de pénalité)
            self.action_space = spaces.Box(-1.0, 1.0, (N_ACT,), dtype=np.float32)
            self.observation_space = spaces.Box(-5.0, 5.0, (N_OBS,), dtype=np.float32)
            self.rng = random.Random(graine)
            self.adversaires = []          # chemins des IA adverses (auto-jeu)
            self._modeles = {}
            self.jeu = None

        # ----- réglages pendant l'entraînement (appelés par entrainer.py)
        def regler(self, difficulte=None, bonus=None):
            if difficulte is not None:
                self.difficulte = float(difficulte)
            if bonus is not None:
                self.bonus = float(bonus)

        def regler_adversaires(self, chemins):
            self.adversaires = list(chemins)

        def _modele(self, chemin):
            if chemin not in self._modeles:
                from stable_baselines3 import PPO
                import torch
                torch.set_num_threads(1)
                self._modeles[chemin] = PPO.load(chemin, device="cpu")
                if len(self._modeles) > 10:
                    self._modeles.pop(next(iter(self._modeles)))
            return self._modeles[chemin]

        # ----- épisode
        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            if seed is not None:
                self.rng = random.Random(seed)
            rng = self.rng
            p = parametres(self.cfg_phys, rng, self.difficulte)
            auto = bool(self.adversaires) and rng.random() < self.auto_jeu
            self.jeu = j = Jeu(p, graine=rng.randrange(1 << 30), adversaire_comme_robot=auto)
            if auto:
                self.adv = AdversaireIA(j, self._modele(rng.choice(self.adversaires)), self.obs_adv)
            else:
                self.adv = AdversaireRegles(j, rng.uniform(*self.niveaux), rng.randrange(1 << 30))
            self.g = G.Gestes(j, "robot")
            self.contacts = []
            self.x_prec = j.balle[0]
            self.possession = None
            self.mesure = j.mesure_balle("robot")
            self.mvt = Mouvement(j, self.mvt_reglages) if self.mvt_reglages else None
            self.calme = Calme(j, "robot", self.mvt_reglages) \
                if self.mvt_reglages and self.mvt_reglages.get("lissage_loin", 1.0) < 1.0 else None
            rb = self.cfg.get("barrieres")                 # v3.3 : règles dures
            self.barrieres = G.Barrieres(j, "robot", rb) if rb and rb.get("actif") else None
            return observation(j, "robot", self.g, self.mesure, self.obs_adv), {}

        def step(self, action):
            j, rc = self.jeu, self.rec
            balle = compenser(self.mesure)
            self.g.pas(balle, self.contacts)
            avant = self.g.actif
            choix = appliquer_action(j, "robot", self.g, action, balle, self.calme, self.barrieres)
            nouveau_geste = self.g.actif is not None and self.g.actif is not avant
            self.adv.jouer(self.contacts)
            but, self.contacts = j.avancer()
            # ----- récompenses
            b = self.bonus
            x, y, _, _ = j.balle
            r = b * rc["avance_terrain_complet"] * (x - self.x_prec) / L
            r += rc.get("avance_permanente", 0.0) * (x - self.x_prec) / L     # v3.2 : jamais à zéro
            self.x_prec = x
            info = {"but": but, "arret": 0, "tir_cadre": 0, "passe": 0, "blocage": 0,
                    "geste": choix if choix else 0, "renvoi": 0}
            for c in self.contacts:
                if c["camp"] != "robot":
                    self.possession = None
                    continue
                (vx0, vy0), (vx1, vy1) = c["v_avant"], c["v_apres"]
                if c["debut_blocage"]:
                    r += b * rc["blocage"]; info["blocage"] = 1
                if not c["nouveau"]:
                    continue
                if vx0 > rc.get("renvoi_v_mm_s", 150.0) and vx1 < -rc.get("renvoi_v_mm_s", 150.0):
                    # v3.2 : balle qui AVANÇAIT (venue de derrière) renvoyée vers notre but par un de nos pieds
                    r -= rc.get("renvoi_arriere", 0.0); info["renvoi"] = 1
                if self.possession is not None and c["barre"] > self.possession:
                    r += b * rc["passe"]; info["passe"] = 1
                self.possession = c["barre"]
                if vx0 < -500 and cadre(y_arrivee(x, y, vx0, vy0, 0.0)) and vx1 > -100:
                    r += b * rc["arret_tir_cadre"]; info["arret"] = 1
                if vx1 > 800:
                    r += rc["frappe"] * b
                    if cadre(y_arrivee(x, y, vx1, vy1, L)):
                        r += b * rc["tir_cadre"] + rc.get("tir_cadre_permanent", 0.0); info["tir_cadre"] = 1
            if but == "robot":
                r += rc["but_marque"]
            elif but == "humain":
                r += rc["but_encaisse"]
            if self.mvt is not None:                 # v3 : pas multiplié par le bonus (permanent)
                r -= self.mvt.pas(self.g.barre_occupee())
                if nouveau_geste and self.g.actif.barre is not None:
                    r -= self.mvt.geste(self.g.actif.barre)   # v3.2 : un geste lancé loin de la balle coûte
            if self.g.dernier is not None and self.g.dernier.fini:
                info["geste_fini"] = (self.g.dernier.nom_complet, self.g.dernier.resultat)
                self.g.dernier = None
            termine = but is not None
            tronque = (not termine) and j.fini()
            if (termine or tronque) and self.mvt is not None:
                info["mouvement"] = dict(self.mvt.stats, duree=j.t)
            self.mesure = j.mesure_balle("robot")
            return observation(j, "robot", self.g, self.mesure, self.obs_adv), float(r), termine, tronque, info
