# ============================================================
# FRAPPES v2 : frappes simples pour la stratégie à règles (niveaux 1 et 2).   [23/11]
#
# La rotation est limitée à ±90° (la bague rentrerait dans la courroie) : pas de tour
# complet. Les angles sont en degrés, + = pied vers le but ADVERSE, 0 = pieds verticaux.
#
#   FRAPPE AVANT  balle juste DEVANT le pied : le pied s'arme en arrière (-80°), puis
#                 balaie vers l'avant à pleine puissance (+75°), et revient à 0.
#   RELANCE       balle juste DERRIÈRE le pied (milieu et attaque seulement) : aucune
#                 barre ne peut l'atteindre par devant (zone morte entre deux barres).
#                 Le pied s'arme en avant, puis frappe vers l'arrière pour renvoyer la
#                 balle à la barre de derrière, qui pourra tirer.
#   PIEDS LEVÉS   quand une de nos barres frappe, les barres DEVANT elle lèvent les pieds
#                 (+75°) pour laisser passer le tir.
#
# Appelé par vision.run à chaque image (comme l'IA) : frappeur((X, Y) ou None, historique, adv).
# Il ne touche qu'à la rotation ; la translation reste aux règles (strategie.py).
# Les angles passent au processus moteurs par m.rot_angle / m.rot_force.
# ============================================================
import math
import time

import config_axes as ca
import vision

# ----- Réglages -----
ARME_DEG = 80.0             # pied armé (en arrière pour une frappe avant)
FRAPPE_DEG = 75.0           # fin du balayage (le frein s'arrête vers 78°)
FORCE_ARME = 1000           # ‰ de PWM pour armer (le frein s'arrête sur la cible)
FORCE_FRAPPE = 1000         # ‰ : pleine puissance pour frapper
FORCE_REPOS = 400           # ‰ : maintien à 0
LEVE_DEG = 75.0             # pieds levés pour laisser passer un tir
ZONE_ARME = (-5.0, 110.0)   # mm : balle devant la barre (X balle - X barre) -> on arme
ZONE_FRAPPE = (0.0, 45.0)   # mm : balle à portée du pied -> on frappe
ZONE_RELANCE = (-45.0, -8.0)   # mm : balle juste derrière le pied -> relance vers l'arrière
BARRES_RELANCE = ("milieu", "attaque")   # jamais vers notre but pour le gardien / la défense
ALIGNE_MM = 28.0            # mm : |y balle - y joueur| maxi pour frapper
V_MAX_ARME = 1200.0         # mm/s : balle plus rapide -> pied vertical (il bloque)
V_MAX_RELANCE = 250.0       # mm/s : relance seulement sur une balle presque arrêtée
VX_DANGER = -400.0          # mm/s : balle qui part vers notre but -> pied vertical
T_ARME_MIN = 0.08           # s : temps pour que le pied soit armé avant de frapper
T_ARME_MAX = 2.0            # s : armé trop longtemps -> retour
T_SANS_CIBLE = 0.4          # s : balle sortie de la zone -> retour
T_BALAYAGE = 0.09           # s : temps du balayage jusqu'à la verticale (mesuré)
T_FRAPPE = 0.30             # s : durée du balayage
T_RETOUR = 0.25             # s : retour à 0 (pause avant de pouvoir réarmer)
T_LEVE = 0.45               # s : pieds levés pendant un tir d'une barre de derrière
X_DEFAUT = {"gardien": 62.75, "defense": 194.25, "milieu": 457.25, "attaque": 719.25}   # CAO


class _Barre:
    def __init__(self, nom):
        self.nom = nom
        self.cal = ca.calibration(nom)
        self.x = (self.cal or {}).get("x_ligne") or X_DEFAUT[nom]
        self.decalages = (self.cal or {}).get("decalages") or [0.0]
        self.etat, self.t0, self.t_cible = "repos", 0.0, 0.0
        self.sens = 1               # +1 = frappe vers l'avant, -1 = relance vers l'arrière
        self.leve_jusqua = 0.0

    def ecart_y(self, y_balle, pas):
        """Plus petit écart en y entre la balle et un joueur de la barre (mm)."""
        y1 = ca.pas_vers_mm(self.cal, pas)
        return min(abs(y_balle - (y1 + d)) for d in self.decalages)


class Frappeur:
    """frappeur = Frappeur(m) ; m = moteurs.ProcessusMoteurs (rot_angle, rot_force, positions, noms)."""

    def __init__(self, m, noms=None):
        self.m = m
        self.noms = [n for n in (noms or m.noms) if ca.calibration(n) is not None]
        self.barres = {n: _Barre(n) for n in self.noms}

    def _commander(self, nom, angle, force):
        k = self.m.noms.index(nom)
        self.m.rot_force[k] = int(force)
        self.m.rot_angle[k] = float(angle)

    def repos(self):
        for n in self.noms:
            self.barres[n].etat = "repos"
            self.barres[n].leve_jusqua = 0.0
            self._commander(n, 0.0, FORCE_REPOS)

    def _lever_devant(self, nom, t):
        """Une barre frappe vers l'avant : celles qui sont devant elle lèvent les pieds."""
        x = self.barres[nom].x
        for b in self.barres.values():
            if b.x > x and b.etat in ("repos", "retour"):
                b.leve_jusqua = t + T_LEVE

    def __call__(self, balle, pts, adversaires=None):
        t = time.monotonic()
        vx = vy = 0.0
        if balle is not None and pts and len(pts) >= 3:
            v = vision.calculer_vitesse(pts)
            if v:
                vx, vy = v
        vitesse = math.hypot(vx, vy)
        rapide = vitesse > V_MAX_ARME or vx < VX_DANGER
        for nom in self.noms:
            b = self.barres[nom]
            cible = frappable = relance = relancable = False
            if balle is not None and not rapide:
                dx = balle[0] - b.x
                pas = self.m.positions[self.m.noms.index(nom)]
                aligne = b.ecart_y(balle[1] + vy * T_BALAYAGE, pas) < ALIGNE_MM   # y au contact
                dx_contact = dx + min(0.0, vx) * T_BALAYAGE      # où sera la balle quand le pied arrive
                cible = ZONE_ARME[0] < dx < ZONE_ARME[1]
                frappable = aligne and ZONE_FRAPPE[0] < dx and dx_contact < ZONE_FRAPPE[1]
                relance = (nom in BARRES_RELANCE and vitesse < V_MAX_RELANCE
                           and ZONE_RELANCE[0] < dx < ZONE_RELANCE[1])
                relancable = relance and aligne
            if cible or relance:
                b.t_cible = t
            age = t - b.t0
            if b.etat == "repos":
                if cible:
                    b.etat, b.t0, b.sens = "arme", t, 1
                    self._commander(nom, -ARME_DEG, FORCE_ARME)
                elif relancable:
                    b.etat, b.t0, b.sens = "arme", t, -1          # pied armé EN AVANT
                    self._commander(nom, ARME_DEG, FORCE_ARME)
                elif t < b.leve_jusqua:
                    self._commander(nom, LEVE_DEG, FORCE_REPOS)   # laisser passer le tir
                else:
                    self._commander(nom, 0.0, FORCE_REPOS)
            elif b.etat == "arme":
                pret = frappable if b.sens > 0 else relancable
                if pret and age > T_ARME_MIN:
                    b.etat, b.t0 = "frappe", t
                    print("FRAPPE %s %s : balle dx=%+.0f mm, ecart joueur %.0f mm, vitesse %.0f mm/s" % (
                        nom, "avant" if b.sens > 0 else "arriere", balle[0] - b.x, b.ecart_y(balle[1], pas), vitesse))
                    self._commander(nom, b.sens * FRAPPE_DEG, FORCE_FRAPPE)
                    if b.sens > 0:
                        self._lever_devant(nom, t)
                elif rapide or t - b.t_cible > T_SANS_CIBLE or age > T_ARME_MAX:
                    print("  %s : armé puis abandon (%s)" % (nom, "balle rapide" if rapide else "balle partie" if t - b.t_cible > T_SANS_CIBLE else "trop long"))
                    b.etat, b.t0 = "retour", t
                    self._commander(nom, 0.0, FORCE_REPOS)
            elif b.etat == "frappe":
                if age > T_FRAPPE:
                    b.etat, b.t0 = "retour", t
                    self._commander(nom, 0.0, FORCE_REPOS)
            elif b.etat == "retour":
                if age > T_RETOUR:
                    b.etat = "repos"
