# ============================================================
# GESTES v3 : les 4 gestes tout faits (arrêt, passe, tir, dégagement) et la
# stratégie à règles construite dessus.
#
# Tout se passe dans le REPÈRE DU CAMP qui joue (x vers son but adverse) : le même
# code sert au robot, à l'adversaire à règles, et plus tard à l'IA des deux côtés.
#
# Un geste prend la main sur UNE barre jusqu'à sa fin : réussi, échoué (balle partie)
# ou plus d'une seconde. Les autres barres restent libres.
#
# Ce que la physique v2 a appris (voir tests_physique.py) :
#   - un pied incliné ne bloque pas une balle qui roule vers lui, il l'arrête ;
#     pour la coincer, le pied attend levé (±80°), la laisse passer sous sa pointe,
#     puis se POSE dessus -> le moteur cale, la balle est bloquée ;
#   - pour frapper une balle qui est DEVANT le pied, il faut que le pied revienne de
#     derrière : soit un tour complet vers l'avant (balle devant), soit un simple
#     balayage vers l'avant (balle derrière) ;
#   - pour viser, on frappe la balle avec le bord du pied : la normale du contact
#     part en biais et la balle aussi.
#
# v3 : le ROBOT ne peut plus faire de tour complet (butée à ±90°, angles visés ±85°) :
#   - balle DEVANT le pied : armé en arrière à -80°, balayage vers l'avant jusqu'à +75°
#     (le moteur est coupé assez tôt pour que le freinage s'arrête avant la butée) ;
#   - balle DERRIÈRE le pied : plus de tir possible ; le milieu et l'attaque peuvent faire
#     une RELANCE (passe vers l'arrière, à la barre de derrière, qui pourra tirer) :
#     armé en avant à +80°, balayage vers l'arrière ;
#   - ce sont les gestes de frappes.py sur le vrai robot.
# L'humain (adversaire à règles) garde les tours complets.
# ============================================================
import math
import random

import physique as ph
from jeu import L, W, R, HY, BUT_Y0, BUT_Y1, ORDRE

AUCUN, ARRET, PASSE, TIR, DEGAGEMENT = range(5)
NOMS = ["aucun", "arrêt", "passe", "tir", "dégagement"]
DUREE_MAX = 1.0                 # s : un geste ne dure jamais plus
ANGLE_ATTENTE = math.radians(80)    # pied levé : la balle passe dessous (limite : 73°)
ANGLE_ARME = math.radians(100)      # humain (tours complets)
ARME_BUTEE = math.radians(80)       # v3, robot : pied armé à ±80° (frappes.ARME_DEG)
FIN_BUTEE = math.radians(75)        # v3, robot : fin du balayage (frappes.FRAPPE_DEG)
RANGS_RELANCE = (2, 3)              # v3 : milieu et attaque peuvent relancer vers l'arrière
SEUIL_CONTOURNER = 0.35             # v3 : rad : pied plus incliné que ça du côté de la balle -> contourner
V_ARRIVE_DERRIERE = 150.0           # v3.2 : mm/s : balle derrière le pied qui AVANCE vers lui...
T_ARMER_DERRIERE = 0.15             # ... et qui arrive dans plus que ça : on arme vers l'arrière tout de
                                    # suite (le pied armé est au-dessus d'elle, elle passe dessous), puis
                                    # on frappe vers l'avant. Plus près : pied levé vers l'avant, barre
                                    # décalée, armé à côté de la balle, réaligné, frappe (« contourner »).
ECART_CONTOURNER = HY + R + 6.0     # v3 : mm : décalage pour que le joueur passe à côté de la balle
V_POSE = 12.0                   # rad/s : le pied se pose DOUCEMENT (plus vite, il chasse la balle)
V_BLOCAGE = 1300.0              # mm/s : au-delà, on arrête la balle sans chercher à la bloquer
ZONE_POSE = (18.0, 42.0)        # mm : distance balle / axe où le pied se pose sur la balle


def _borne(v, a, b):
    return a if v < a else b if v > b else v


def _ecart_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def poser(jeu, i, cote):
    """Abaisse doucement le pied (levé côté 'cote') : posé sur la balle, le moteur cale."""
    th = jeu.Bb[i, ph.B_TH]
    if th * cote > 0.15:
        jeu.tourner(i, -cote * V_POSE)
    else:
        jeu.viser_angle(i, 0.0)


class Barrieres:
    """v3.3 : RÈGLES DURES autour de l'IA (même code dans le simulateur et sur le Pi).
    L'IA ne décide que pour les barres proches de la balle :
      - barre LOIN de la balle (f >= seuil_loin, f = 0 balle à portée ou qui arrive, 1 = loin) :
        pieds verticaux, et position de DÉFENSE calculée ici : si la barre est entre la balle et
        notre but, un joueur se met sur la ligne balle -> centre de notre but ; sinon la barre
        ne bouge pas. Déplacement doux : zone morte + vitesse limitée (jamais d'allers-retours).
      - gestes : refusés si toutes les barres sont loin de la balle (pas de rafales d'« arrêt »).
    f vient de poids_loin (simulateur) / ia_reelle.poids_loin (Pi)."""

    def __init__(self, jeu, camp="robot", r=None):
        r = r or {}
        self.jeu, self.camp = jeu, camp
        self.seuil_loin = r.get("seuil_loin", 0.75)
        self.geste_f_max = r.get("geste_f_max", 0.6)
        self.v_max = r.get("v_max_loin_mm_s", 400.0)
        self.zone_morte = r.get("zone_morte_mm", 15.0)
        self.actif = r.get("actif", True)
        self.f = [0.0] * 4
        self.s = [None] * 4
        self.t = None
        self.dt = 0.02
        self.libres = [True] * 4                     # pour les statistiques
        self.r_loin = {"pres_mm": r.get("pres_mm", 110.0), "loin_mm": r.get("loin_mm", 330.0),
                       "arrivee_s": r.get("arrivee_s", 0.5)}

    def regler(self, f):
        self.f = list(f)
        t = self.jeu.t
        if self.t is not None and t > self.t:
            self.dt = min(0.1, t - self.t)
        self.t = t

    def geste_ok(self):
        return (not self.actif) or min(self.f) < self.geste_f_max

    def oublier(self, n):
        self.s[n] = None

    def filtrer(self, n, i, s, th, balle):
        """(s, th) demandés par l'IA pour la barre n (indice i) -> (s, th) appliqués."""
        if not self.actif or self.f[n] < self.seuil_loin:
            self.libres[n] = True
            self.s[n] = None
            return s, th
        self.libres[n] = False
        j, c = self.jeu, self.camp
        s0, smin, smax, _, _, _, _ = j.etat_barre(i, c)
        if self.s[n] is None:
            self.s[n] = s0
        x, y = balle[0], balle[1]
        xb = j.x_camp(i, c)
        if xb < x - R and x > 1.0:                   # barre entre la balle et notre but : couvrir le tir
            y_ligne = y + (W / 2 - y) * (x - xb) / x
            cible, _, _ = choisir_joueur(j, i, c, y_ligne)
        else:                                        # balle derrière la barre : on ne bouge pas
            cible = self.s[n]
        ecart = cible - self.s[n]
        if abs(ecart) > self.zone_morte:
            pas = self.v_max * self.dt
            self.s[n] += max(-pas, min(pas, ecart))
        self.s[n] = max(smin, min(smax, self.s[n]))
        return self.s[n], 0.0


def choisir_joueur(jeu, i, camp, y_vise, actuel=None):
    """Décalage de la barre i qui amène un de ses joueurs sur y_vise (repère du camp).
    Renvoie (décalage, erreur restante en mm, indice du joueur)."""
    s, smin, smax, _, _, _, _ = jeu.etat_barre(i, camp)
    meilleur = None
    for k, yb in enumerate(jeu.base_camp(i, camp)):
        sv = _borne(y_vise - yb, smin, smax)
        manque = abs(yb + sv - y_vise)
        score = 10 * manque + abs(sv - s) + (0 if actuel in (None, k) else 15)
        if meilleur is None or score < meilleur[0]:
            meilleur = (score, sv, manque, k)
    return meilleur[1], meilleur[2], meilleur[3]


def barre_qui_a_la_balle(jeu, camp, balle, portee=55.0, v_max=900.0):
    """La barre du camp qui « a » la balle : celle qui la bloque, sinon celle dont un
    joueur peut l'atteindre (balle lente, à moins de 'portee' mm de l'axe)."""
    k = jeu.bloquee_par()
    if k is not None:
        return k if k in jeu.barres_du_camp(camp) else None     # bloquée par l'adversaire
    x, y, vx, vy = balle
    if math.hypot(vx, vy) > v_max:
        return None
    meilleur = None
    for i in jeu.barres_du_camp(camp):
        dx = x - jeu.x_camp(i, camp)
        d = abs(dx)
        # v3 : une barre à butée préfère une balle DEVANT elle (derrière : seulement une relance)
        score = d + (40.0 if (jeu.limitee(i) and dx < -8) else 0.0)
        p_i = portee
        if jeu.limitee(i) and dx < -8 and vx > V_ARRIVE_DERRIERE:
            p_i = 250.0                              # v3.2 : balle qui arrive de derrière
        if d < p_i and choisir_joueur(jeu, i, camp, y)[1] < HY and (meilleur is None or score < meilleur[0]):
            meilleur = (score, i)
    return None if meilleur is None else meilleur[1]


# ---------------------------------------------------------------- les gestes
class Geste:
    type = AUCUN
    nom = None

    @property
    def nom_complet(self):
        return self.nom or NOMS[self.type]

    def __init__(self, jeu, camp, barre):
        self.jeu, self.camp, self.barre = jeu, camp, barre
        self.t0 = jeu.t
        self.fini = barre is None
        self.resultat = "impossible" if barre is None else None
        self.touche = False

    def terminer(self, resultat):
        self.fini, self.resultat = True, resultat

    def _contacts(self, contacts):
        for c in contacts:
            if c["barre"] == self.barre:
                self.touche = True

    def pas(self, balle, contacts):
        raise NotImplementedError


class Arret(Geste):
    """Place un joueur de la prochaine barre que la balle va croiser sur son point de
    passage. Balle lente : le pied attend levé côté 'cote' (+1 devant, -1 derrière) et se
    pose sur la balle quand elle arrive dessous. Balle rapide : pied vertical, simple arrêt."""
    type = ARRET

    def __init__(self, jeu, camp, balle, cote=0):
        x, y, vx, vy = balle
        barre, t_min = None, math.inf
        for i, (t, yc, _) in zip(jeu.barres_du_camp(camp), jeu.predire(camp, x, y, vx, vy)):
            if 0.0 < t < t_min:
                barre, t_min = i, t
        super().__init__(jeu, camp, barre)
        self.approche = 1 if vx < 0 else -1          # +1 : la balle arrive par devant
        self.cote = cote or self.approche
        self.pose = None                             # instant où le pied s'est posé

    def pas(self, balle, contacts):
        j, i, c = self.jeu, self.barre, self.camp
        self._contacts(contacts)
        x, y, vx, vy = balle
        if j.bloquee_par() == i:
            return self.terminer("réussi")
        X = j.x_camp(i, c)
        d = x - X                                    # + = balle devant la barre
        t, yc, _ = j.predire(c, x, y, vx, vy)[i % 4]
        j.viser_camp(i, c, choisir_joueur(j, i, c, yc if t < math.inf else y)[0])
        v = math.hypot(vx, vy)
        if self.pose is None and self.touche and vx * self.approche >= -100:
            return self.terminer("réussi")           # balle stoppée ou renvoyée
        if self.pose is None and v > V_BLOCAGE:
            j.viser_angle(i, 0.0)                    # balle rapide : on l'arrête, c'est tout
        elif self.pose is None:
            df = d + vx * 0.04                       # où sera la balle quand le pied arrive
            if ZONE_POSE[0] < self.cote * df < ZONE_POSE[1]:
                poser(j, i, self.cote)               # le pied se pose sur la balle
                self.pose = j.t
            else:
                j.viser_angle(i, self.cote * ANGLE_ATTENTE)
        elif j.t - self.pose > 0.25:
            return self.terminer("échoué")
        else:
            poser(j, i, self.cote)
        if d * self.approche < -80 and self.pose is None:
            return self.terminer("échoué")           # la balle est passée
        if j.t - self.t0 > DUREE_MAX:
            self.terminer("temps")


class Frappe(Geste):
    """Tir, passe ou dégagement par la barre qui a la balle.
    cible_x, cible_y : point visé (repère du camp) ; puissance 0..1."""
    type = TIR

    def __init__(self, jeu, camp, balle, barre, cible_x, cible_y, puissance=1.0, viser=True,
                 arriere=False):
        super().__init__(jeu, camp, barre)
        self.cible = (cible_x, cible_y)
        self.puissance = _borne(puissance, 0.0, 1.0)
        self.viser = viser
        self.phase = "lever"
        self.sens = 1                                # v3 : +1 frappe vers l'avant, -1 relance vers l'arrière
        self.limite = barre is not None and jeu.limitee(barre)
        if barre is not None and self.limite:
            # v3 (robot, butée ±90°) : on arme toujours du côté opposé à la balle
            d = balle[0] - jeu.x_camp(barre, camp)
            cote = 1 if d >= 0 else -1
            vxb = balle[2] if len(balle) > 2 else 0.0
            force_dessus = False
            if cote < 0 and not arriere and vxb > V_ARRIVE_DERRIERE:
                cote = 1                             # v3.2 : balle qui arrive de derrière
                # assez loin : on arme tôt vers l'arrière (elle passe sous le pied armé) ;
                # trop près : on lève le pied vers l'AVANT (elle passe dessous), on décale la barre,
                # on arme à côté d'elle, on se réaligne et on frappe (comme « contourner »)
                force_dessus = (-d - R) / vxb <= T_ARMER_DERRIERE
            if cote < 0:
                if not arriere or barre % 4 not in RANGS_RELANCE or vxb > V_ARRIVE_DERRIERE:
                    # v3.2 : jamais de relance d'une balle qui AVANCE (elle repartait vers notre but)
                    self.barre, self.fini, self.resultat = None, True, "impossible"
                    return                           # balle derrière : pas de tir sans tour complet
                self.sens = -1
            th = jeu.Bb[barre, ph.B_TH]
            # pied posé sur la balle ou levé de son côté : pour aller s'armer de l'autre côté, il
            # passerait À TRAVERS la balle -> on le lève au-dessus, on décale la barre pour que le
            # joueur passe À CÔTÉ de la balle, on arme, on se réaligne, on frappe (« contourner »)
            self.dessus = force_dessus or jeu.bloquee_par() == barre or th * cote > SEUIL_CONTOURNER
            self.arme = -cote * ARME_BUTEE
            self.course = ARME_BUTEE + FIN_BUTEE
        elif barre is not None:
            d = balle[0] - jeu.x_camp(barre, camp)
            cote = 1 if d >= 0 else -1               # balle devant (+1) ou derrière (-1) le pied
            th = jeu.Bb[barre, ph.B_TH]
            # on arme du côté opposé à la balle, sauf si le pied est déjà au-dessus d'elle
            # (balle bloquée) : on finit alors de le lever de ce côté-là.
            dessus = jeu.bloquee_par() == barre or th * cote > 0.5
            self.dessus = dessus
            self.t_lever, self.th_lever = jeu.t, th
            self._armer((cote if dessus else -cote) * ANGLE_ARME)

    def _armer(self, arme):
        self.arme = arme
        # frappe toujours vers l'avant : depuis l'arrière c'est un simple balayage,
        # depuis l'avant il faut faire le tour complet pour revenir derrière la balle
        self.course = (ANGLE_ARME + math.radians(70)) if arme < 0 \
            else (2 * math.pi - ANGLE_ARME + math.radians(70))

    def _decalage(self, x, y):
        if not self.viser:
            return 0.0
        a = math.atan2(self.cible[1] - y, self.cible[0] - x)
        a = _borne(a, -math.radians(50), math.radians(50))
        if abs(a) < math.radians(6):
            return 0.0
        # la balle est frappée par le bord du joueur : décalage = demi-largeur + R sin(a)
        return math.copysign(HY + R * min(0.75, math.sin(abs(a))), a)

    def _vise(self, x, y):
        sv, manque, _ = choisir_joueur(self.jeu, self.barre, self.camp, y - self._decalage(x, y))
        if manque > 0.5 * HY:                        # balle trop près d'une bande pour viser : tir droit
            sv, manque, _ = choisir_joueur(self.jeu, self.barre, self.camp, y)
        return sv, manque

    def _pas_butee(self, balle, contacts):
        """v3 : frappe d'une barre à butée (robot) : jamais de tour complet."""
        j, i, c = self.jeu, self.barre, self.camp
        x, y, vx, vy = balle
        s, smin, smax, v, th, _, _ = j.etat_barre(i, c)
        sens = self.sens                             # côté de la balle = sens de la frappe
        if self.phase in ("lever", "ecarter", "armer", "placer"):
            d = x - j.x_camp(i, c)
            arrive = sens > 0 and vx > V_ARRIVE_DERRIERE and -250 < d < 0     # v3.2 : arrive de derrière
            if (abs(d) > 70 and not arrive) or (math.hypot(vx, vy) > 1500 and j.bloquee_par() != i):
                j.viser_angle(i, 0.0)
                return self.terminer("échoué")      # la balle est partie
            sv, manque = self._vise(x, y)
            if self.phase == "lever" and self.dessus:
                # pied au-dessus de la balle, doucement tant qu'il appuie dessus
                lent = j.bloquee_par() == i and sens * th < 1.2
                j.viser_angle(i, sens * j.angle_max, 6.0 if lent else 0.0)
                j.viser_camp(i, c, s)                # on ne traîne pas la balle
                if sens * th > j.angle_max - 0.12:
                    choix = [e for e in (sv + ECART_CONTOURNER, sv - ECART_CONTOURNER) if smin <= e <= smax]
                    if not choix:
                        j.viser_angle(i, 0.0)
                        return self.terminer("échoué")
                    self.s_ecart = min(choix, key=lambda e: abs(e - s))
                    self.phase = "ecarter"
            elif self.phase == "lever":
                j.viser_angle(i, self.arme)          # pied du côté opposé à la balle : on arme
                j.viser_camp(i, c, sv)
                if abs(th - self.arme) < 0.25:
                    self.phase = "placer"
            elif self.phase == "ecarter":
                j.viser_angle(i, sens * j.angle_max)
                j.viser_camp(i, c, self.s_ecart)
                if abs(s - self.s_ecart) < 4.0 and abs(v) < 300:
                    self.phase = "armer"
            elif self.phase == "armer":              # le joueur passe à côté de la balle
                j.viser_angle(i, self.arme)
                j.viser_camp(i, c, self.s_ecart)
                if abs(th - self.arme) < 0.25:
                    self.phase = "placer"
            if self.phase == "placer":
                j.viser_angle(i, self.arme)
                j.viser_camp(i, c, sv)
                tol = 4.0 if self.viser else 12.0
                if manque > HY:
                    j.viser_angle(i, 0.0)
                    return self.terminer("échoué")  # aucun joueur ne peut atteindre la balle
                if abs(s - sv) < tol + manque and abs(v) < 250 and (sens < 0 or d > -(R + 25)):
                    # v3.2 : balle qui arrive de derrière : on attend, armé, qu'elle soit sous le pied
                    self.phase = "frappe"
                    self.phi, self.th_prec = 0.0, th
                    self.t_cale, self.phi_cale = j.t, 0.0
                    self.touche = False
        elif self.phase == "frappe":
            self._contacts(contacts)
            w = j.Bb[i, ph.B_WMAX] * (0.35 + 0.65 * self.puissance)
            # balayage en mode angle jusqu'à ±75° : la physique freine toute seule avant la cible
            # (comme le frein de moteurs.py), jamais dans la butée
            j.viser_angle(i, sens * FIN_BUTEE, w)
            self.phi += sens * _ecart_angle(th - self.th_prec)
            self.th_prec = th
            if sens * th > FIN_BUTEE - 0.1:
                self.phase = "retour"
            elif j.t - self.t_cale > 0.08:
                if self.phi - self.phi_cale < 0.2:   # le pied est calé contre la balle
                    self.phase = "retour"
                self.t_cale, self.phi_cale = j.t, self.phi
        if self.phase == "retour":
            d = x - j.x_camp(i, c)
            if abs(d) < 45:
                # balle encore sous la barre : on ne redescend pas le pied dessus
                j.viser_angle(i, math.copysign(ANGLE_ATTENTE, th or 1.0))
                return self.terminer("réussi" if self.touche else "échoué")
            j.viser_angle(i, 0.0)
            if abs(th) < 0.25:
                return self.terminer("réussi" if self.touche else "échoué")
        if j.t - self.t0 > DUREE_MAX:
            j.viser_angle(i, 0.0)
            self.terminer("temps")

    def pas(self, balle, contacts):
        if self.limite:
            return self._pas_butee(balle, contacts)
        j, i, c = self.jeu, self.barre, self.camp
        x, y, vx, vy = balle
        s, _, _, v, th, _, _ = j.etat_barre(i, c)
        if self.phase in ("lever", "placer"):
            d = x - j.x_camp(i, c)
            if abs(d) > 70 or (math.hypot(vx, vy) > 1500 and j.bloquee_par() != i):
                j.viser_angle(i, 0.0)
                return self.terminer("échoué")      # la balle est partie
            sv, manque, _ = choisir_joueur(j, i, c, y - self._decalage(x, y))
            if manque > 0.5 * HY:                    # balle trop près d'une bande pour viser : tir droit
                sv, manque, _ = choisir_joueur(j, i, c, y)
            j.viser_camp(i, c, sv)
            if self.phase == "lever" and self.dessus:
                # pied posé sur la balle : on le lève DOUCEMENT pour ne pas la pousser
                j.tourner(i, math.copysign(6.0, self.arme))
                if j.t - self.t_lever > 0.15:
                    if abs(_ecart_angle(th - self.th_lever)) < math.radians(5):
                        self._armer(-self.arme)      # le pied ne se lève pas de ce côté : l'autre
                    self.t_lever, self.th_lever = j.t, th
            else:
                j.viser_angle(i, self.arme)
            if self.phase == "lever" and abs(_ecart_angle(th - self.arme)) < 0.25:
                self.phase = "placer"
                j.viser_angle(i, self.arme)
            tol = 4.0 if self.viser else 12.0
            if self.phase == "placer" and manque > HY:
                j.viser_angle(i, 0.0)
                return self.terminer("échoué")      # aucun joueur ne peut atteindre la balle
            if self.phase == "placer" and abs(s - sv) < tol + manque and abs(v) < 250:
                self.phase = "frappe"
                self.phi, self.th_prec = 0.0, th
                self.t_cale, self.phi_cale = j.t, 0.0
                self.touche = False
        elif self.phase == "frappe":
            self._contacts(contacts)
            w = j.Bb[i, ph.B_WMAX] * (0.35 + 0.65 * self.puissance)
            j.tourner(i, w)
            self.phi += _ecart_angle(th - self.th_prec)
            self.th_prec = th
            if self.phi > self.course:
                self.phase = "retour"
            elif j.t - self.t_cale > 0.08:
                if self.phi - self.phi_cale < 0.2:   # le pied est calé contre la balle
                    self.phase = "retour"
                self.t_cale, self.phi_cale = j.t, self.phi
        if self.phase == "retour":
            d = x - j.x_camp(i, c)
            if abs(d) < 45:
                # balle encore sous la barre : on ne redescend pas le pied dessus
                j.viser_angle(i, math.copysign(ANGLE_ATTENTE, _ecart_angle(th) or 1.0))
                return self.terminer("réussi" if self.touche else "échoué")
            j.viser_angle(i, 0.0)
            if abs(_ecart_angle(th)) < 0.25:
                return self.terminer("réussi" if self.touche else "échoué")
        if j.t - self.t0 > DUREE_MAX:
            j.viser_angle(i, 0.0)
            self.terminer("temps")


class Tir(Frappe):
    type = TIR

    def __init__(self, jeu, camp, balle, barre, cible=0.0, puissance=1.0):
        """cible -1..1 : d'un poteau à l'autre du but adverse."""
        y = BUT_Y0 + R + (cible + 1) / 2 * (BUT_Y1 - BUT_Y0 - 2 * R)
        super().__init__(jeu, camp, balle, barre, L, y, 0.6 + 0.4 * puissance)


class Passe(Frappe):
    type = PASSE

    def __init__(self, jeu, camp, balle, barre, cible=0.0, puissance=0.3):
        """Vers la barre suivante du camp ; cible -1..1 : d'une bande à l'autre.
        v3 : balle DERRIÈRE le pied d'une barre à butée -> relance vers la barre de derrière."""
        if barre is not None and jeu.limitee(barre) and balle[0] < jeu.x_camp(barre, camp):
            precedente = barre - 1
            if barre % 4 not in RANGS_RELANCE:
                barre = None
            cx = jeu.x_camp(precedente, camp) if barre is not None else 0.0
            Frappe.__init__(self, jeu, camp, balle, barre, cx, balle[1], 0.05 + 0.25 * puissance,
                            viser=False, arriere=True)
            self.receveur = precedente
            self.nom = "relance"
            return
        suivante = None if barre is None else barre + 1
        if barre is not None and suivante not in jeu.barres_du_camp(camp):
            barre = None                             # l'attaque ne fait pas de passe
        cx = jeu.x_camp(suivante, camp) if barre is not None else L
        y = R + (cible + 1) / 2 * (W - 2 * R)
        super().__init__(jeu, camp, balle, barre, cx, y, 0.15 + 0.45 * puissance)
        self.receveur = suivante


class Degagement(Frappe):
    type = DEGAGEMENT

    def __init__(self, jeu, camp, balle, barre):
        super().__init__(jeu, camp, balle, barre, L, balle[1], 1.0, viser=False)


# ---------------------------------------------------------------- variantes (v2.1)
# Choisies par le paramètre « variante » (sortie 15 de l'IA, qui sert de « côté » pour l'arrêt) :
#   tir   : < -0,33 tir latéral (pull / push shot)   > +0,33 tir en bande    sinon tir direct
#   passe : < -0,33 passe latérale (tic-tac)          > +0,33 passe en bande  sinon passe directe
ANGLE_MAX_VISEE = math.radians(48)       # au-delà, le bord du pied ne donne pas assez d'angle


def point_miroir(y_cible, bande):
    """Point visé « derrière » une bande pour que la balle rebondisse vers y_cible
    (le centre de la balle rebondit à R de la bande)."""
    return 2 * R - y_cible if bande < 0 else 2 * (W - R) - y_cible


class TirEnBande(Frappe):
    """Tir qui rebondit sur une bande avant d'entrer dans le but (surtout depuis la défense)."""
    type = TIR
    nom = "tir_bande"

    def __init__(self, jeu, camp, balle, barre, cible=0.0, puissance=1.0):
        # cible < 0 : bande du bas (y = 0), sinon bande du haut ; on vise le milieu du but
        y_but = (BUT_Y0 + BUT_Y1) / 2
        ym = point_miroir(y_but, -1 if cible < 0 else 1)
        if barre is not None:
            a = math.atan2(ym - balle[1], L - balle[0])
            if abs(a) > ANGLE_MAX_VISEE:
                barre = None                         # trop près du but : angle impossible
        super().__init__(jeu, camp, balle, barre, L, ym, 0.6 + 0.4 * puissance)


class PasseEnBande(Frappe):
    """Passe vers la barre suivante en passant par une bande (contourne un défenseur)."""
    type = PASSE
    nom = "passe_bande"

    def __init__(self, jeu, camp, balle, barre, cible=0.0, puissance=0.3):
        suivante = None if barre is None else barre + 1
        if barre is not None and suivante not in jeu.barres_du_camp(camp):
            barre = None
        cx = jeu.x_camp(suivante, camp) if barre is not None else L
        bande = -1 if cible < 0 else 1
        y_rec = R + 20 + abs(cible) * (W / 2 - R - 20)        # distance du receveur à la bande
        y_rec = y_rec if bande < 0 else W - y_rec
        ym = point_miroir(y_rec, bande)
        if barre is not None:
            dx = cx - balle[0]
            a = math.atan2(ym - balle[1], dx)
            if abs(a) > ANGLE_MAX_VISEE:             # trop pentu : on rapproche le point de rebond
                ym = balle[1] + math.copysign(math.tan(ANGLE_MAX_VISEE) * dx, ym - balle[1])
                atteint = ym < R if bande < 0 else ym > W - R
                if not atteint:
                    barre = None                     # même comme ça, la bande est hors d'atteinte
        super().__init__(jeu, camp, balle, barre, cx, ym, 0.25 + 0.45 * puissance)
        self.receveur = suivante


class TirLateral(Geste):
    """Pull / push shot : la balle bloquée sous le pied est emmenée sur le côté avec la
    barre jusqu'au couloir visé, puis tirée droit d'un seul mouvement. Surprend le gardien."""
    type = TIR
    nom = "tir_lateral"

    def __init__(self, jeu, camp, balle, barre, cible=0.0, puissance=1.0):
        if barre is not None and jeu.bloquee_par() != barre:
            barre = None                             # il faut la balle bloquée sous le pied
        if barre is not None and jeu.limitee(barre) and balle[0] < jeu.x_camp(barre, camp):
            barre = None                             # v3 : bloquée derrière le pied : pas de tir
        super().__init__(jeu, camp, barre)
        self.y_vise = BUT_Y0 + R + (cible + 1) / 2 * (BUT_Y1 - BUT_Y0 - 2 * R)
        self.puissance = puissance
        self.tir = None
        self.t_glisse = jeu.t

    def pas(self, balle, contacts):
        j, i, c = self.jeu, self.barre, self.camp
        if self.tir is None:
            x, y, vx, vy = balle
            s, smin, smax, _, _, _, _ = j.etat_barre(i, c)
            if j.bloquee_par() != i:
                return self.terminer("échoué")       # la balle a glissé
            ecart = self.y_vise - y
            sv = _borne(s + ecart, smin, smax)
            j.viser_camp(i, c, sv)                   # la balle suit la barre
            _, _, _, v_barre, _, _, _ = j.etat_barre(i, c)
            arrivee = (abs(ecart) < 6 or abs(sv - s) < 1) and abs(v_barre) < 40   # balle arrêtée dans son couloir
            if arrivee or j.t - self.t_glisse > 0.5:
                self.tir = Frappe(j, c, balle, i, L, y, 0.6 + 0.4 * self.puissance, viser=False)
                if self.tir.fini:                    # v3 : la balle a glissé derrière le pied
                    j.viser_angle(i, 0.0)
                    return self.terminer("échoué")
        else:
            self.tir.pas(balle, contacts)
            if self.tir.fini:
                self.touche = self.tir.touche
                return self.terminer(self.tir.resultat)
        if j.t - self.t0 > DUREE_MAX:
            j.viser_angle(i, 0.0)
            self.terminer("temps")


class PasseLaterale(Geste):
    """Tic-tac : un joueur, placé à côté de la balle, la pousse avec le CÔTÉ du pied vers un
    autre joueur de la même barre (pour changer de couloir avant un tir ou une passe)."""
    type = PASSE
    nom = "passe_laterale"

    def __init__(self, jeu, camp, balle, barre, cible=0.0, puissance=0.5):
        if barre is not None and (abs(balle[0] - jeu.x_camp(barre, camp)) > 24
                                  or math.hypot(balle[2], balle[3]) > 400):
            barre = None                             # balle pas assez près de l'axe
        super().__init__(jeu, camp, barre)
        self.y_vise = R + (cible + 1) / 2 * (W - 2 * R)
        self.sens = 1 if self.y_vise > balle[1] else -1
        self.v = 300 + 700 * _borne(puissance, 0.0, 1.0)     # mm/s de la barre au moment du choc
        self.phase = "placer"

    def pas(self, balle, contacts):
        j, i, c = self.jeu, self.barre, self.camp
        x, y, vx, vy = balle
        s, smin, smax, v, th, _, _ = j.etat_barre(i, c)
        self._contacts(contacts)
        if self.phase == "placer":
            # joueur juste à côté de la balle, du côté opposé à la direction de la passe
            sv, manque, _ = choisir_joueur(j, i, c, y - self.sens * (HY + R + 4))
            if manque > 3:
                j.viser_angle(i, 0.0)
                return self.terminer("échoué")       # pas de joueur de ce côté-là
            j.viser_camp(i, c, sv)
            proche = abs(s - sv) < 2.5
            j.viser_angle(i, 0.0 if proche else ANGLE_ATTENTE)   # pied levé pendant le placement
            if proche and abs(_ecart_angle(th)) < 0.1 and abs(v) < 50:
                self.phase = "pousser"
                self.touche = False
                self.t_pousse = j.t
        elif self.phase == "pousser":
            j.viser_angle(i, 0.0)
            # cible loin dans le sens de la passe : la barre accélère et frappe la balle de côté
            j.viser_camp(i, c, s + self.sens * max(30.0, self.v * 0.06))
            if self.touche and j.t - self.t_pousse > 0.08:
                j.viser_camp(i, c, s)
                return self.terminer("réussi")
            if j.t - self.t_pousse > 0.4:
                return self.terminer("échoué")
        if j.t - self.t0 > DUREE_MAX:
            self.terminer("temps")


# ---------------------------------------------------------------- gestion par camp
class Gestes:
    """Lance et fait avancer les gestes d'un camp (un seul à la fois)."""

    def __init__(self, jeu, camp):
        self.jeu, self.camp = jeu, camp
        self.actif = None
        self.dernier = None

    def lancer(self, type_geste, balle, cible=0.0, puissance=0.5, cote=0):
        """Lance un geste s'il n'y en a pas déjà un. Renvoie le geste, ou None si impossible.
        cote : pour l'arrêt, côté du blocage ; pour le tir et la passe, la variante
        (< -0,33 latéral, > +0,33 en bande, sinon direct)."""
        if self.actif is not None or type_geste == AUCUN:
            return None
        j, c = self.jeu, self.camp
        if type_geste == ARRET:
            g = Arret(j, c, balle, cote)
        else:
            k = barre_qui_a_la_balle(j, c, balle)
            variante = 1 if cote > 0.33 else (-1 if cote < -0.33 else 0)
            if type_geste == TIR:
                g = (TirEnBande if variante > 0 else TirLateral if variante < 0 else Tir)(
                    j, c, balle, k, cible, puissance)
            elif type_geste == PASSE:
                g = (PasseEnBande if variante > 0 else PasseLaterale if variante < 0 else Passe)(
                    j, c, balle, k, cible, puissance)
            else:
                g = Degagement(j, c, balle, k)
        if g.fini:
            self.dernier = g
            return None
        self.actif = g
        return g

    def pas(self, balle, contacts=()):
        g = self.actif
        if g is None:
            return
        g.pas(balle, contacts)
        if g.fini:
            self.dernier, self.actif = g, None

    def barre_occupee(self):
        return None if self.actif is None else self.actif.barre

    def abandonner(self):
        if self.actif is not None:
            self.jeu.viser_angle(self.actif.barre, 0.0)
            self.actif.terminer("abandonné")
            self.dernier, self.actif = self.actif, None


# ---------------------------------------------------------------- stratégie à règles
class StrategieRegles:
    """Stratégie « à la main » qui utilise les gestes. Référence que l'IA doit battre,
    et adversaire pendant l'entraînement.
    niveau 0..1 (adversaire) : temps de réaction, précision, envie de jouer la balle.
    Le robot voit la balle par la caméra (retard, bruit) ; l'adversaire voit la vraie
    balle avec un temps de réaction."""

    def __init__(self, jeu, camp="robot", niveau=1.0, graine=None, camera=None, variantes=True):
        self.jeu, self.camp, self.niveau = jeu, camp, niveau
        self.variantes = variantes
        self.camera = (camp == "robot") if camera is None else camera   # sinon : vraie balle + réaction
        self.g = Gestes(jeu, camp)
        self.rng = random.Random(graine)
        self.actuel = [None] * 4
        self.reaction = 0.25 - 0.15 * niveau
        self.bruit = 25.0 * (1 - niveau)
        self.avance = 0.035                     # retard caméra supposé (valeur nominale)

    def percevoir(self):
        j, c = self.jeu, self.camp
        if self.camera:
            x, y, vx, vy, _, _ = j.mesure_balle(c)
            av = self.avance
        else:
            x, y, vx, vy = j.balle_retardee(c, self.reaction)
            av = self.reaction * 0.5           # un humain anticipe un peu
        return x + vx * av, y + vy * av, vx, vy

    def jouer(self, contacts=()):
        j, c, rng = self.jeu, self.camp, self.rng
        balle = self.percevoir()
        x, y, vx, vy = balle
        self.g.pas(balle, contacts)
        if self.g.actif is None:
            k = barre_qui_a_la_balle(j, c, balle)
            if k is not None:
                derriere = j.limitee(k) and x < j.x_camp(k, c)          # v3 : pas de tour complet
                if derriere and rng.random() < 0.15 + 0.85 * self.niveau:
                    if k % 4 in RANGS_RELANCE and vx <= V_ARRIVE_DERRIERE:  # v3.2 : pas une balle qui avance
                        self.g.lancer(PASSE, balle, 0.0, 0.3, 0)            # relance vers l'arrière
                elif rng.random() < 0.15 + 0.85 * self.niveau:
                    rang = k % 4
                    y_rel = (y - R) / (W - 2 * R) * 2 - 1
                    # variantes (tir en bande, tir latéral, passes en bande / tic-tac) : d'autant
                    # plus souvent que l'adversaire est fort, pour que l'IA apprenne à les contrer
                    v = 0
                    if self.variantes and rng.random() < 0.35 * self.niveau:
                        v = rng.choice((-1, 1))
                    if rang == 3:
                        essais = [(TIR, rng.uniform(-0.9, 0.9), 1.0, v)]
                    elif rang == 2:
                        essais = [(TIR, rng.uniform(-0.8, 0.8), 1.0, v)] if rng.random() < 0.5 else \
                            [(PASSE, y_rel, 0.4, v)]
                    elif rang == 1 and rng.random() < 0.5:
                        essais = [(PASSE, y_rel, 0.5, v)]
                    elif rang == 1 and v > 0:
                        essais = [(TIR, rng.uniform(-1, 1), 1.0, 1)]       # tir en bande depuis la défense
                    else:
                        essais = [(DEGAGEMENT, 0.0, 1.0, 0)]
                    if v:
                        essais.append((essais[0][0], essais[0][1], essais[0][2], 0))   # sinon : geste direct
                    for t, cible, puiss, var in essais:
                        if self.g.lancer(t, balle, cible, puiss, var) is not None:
                            break
            elif vx < -150 or (vx < 0 and math.hypot(vx, vy) < V_BLOCAGE):
                if rng.random() < 0.3 + 0.7 * self.niveau:
                    self.g.lancer(ARRET, balle, cote=0)
        # les barres libres suivent la balle ; devant une frappe en cours, elles se lèvent
        g = self.g.actif
        frappe = (isinstance(g, Frappe) and g.phase in ("placer", "frappe")) or \
            (isinstance(g, TirLateral) and g.tir is not None)
        for n, i in enumerate(j.barres_du_camp(c)):
            if g is not None and i == g.barre:
                continue
            t, yc, _ = j.predire(c, x, y, vx, vy)[n]
            y_vise = yc if t < math.inf else y
            y_vise += rng.gauss(0, self.bruit) if self.bruit > 0 else 0.0
            sv, _, self.actuel[n] = choisir_joueur(j, i, c, y_vise, self.actuel[n])
            j.viser_camp(i, c, sv)
            devant = frappe and j.x_camp(i, c) > j.x_camp(g.barre, c) and \
                i != getattr(g, "receveur", None)
            j.viser_angle(i, math.radians(90) if devant else 0.0)
