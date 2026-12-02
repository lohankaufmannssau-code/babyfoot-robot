# ============================================================
# BUTS_CAMERA : détecte un but avec la caméra (en plus des capteurs de but).   [23/11]
#
# Principe : la balle est vue pour la dernière fois TOUT PRÈS d'une ligne de but, en face
# de la cage, puis elle disparaît et ne revient pas pendant DISPARITION_S -> elle est
# tombée dans la cage. La cage est annoncée à l'interface exactement comme un capteur
# (ui._balle_dans), donc l'anti-rebond est commun : capteur + caméra = un seul but.
#
# Appelé à chaque image par vision.run (avec les frappes / l'IA, voir ensemble()).
# Repère vision : X depuis NOTRE but (cage « robot » en X = 0, cage « joueurs » en X = longueur).
# ============================================================
import time

import vision

LARGEUR_CAGE_MM = 176.0     # ouverture du but (CAO)
MARGE_Y_MM = 35.0           # tolérance en y autour de l'ouverture
ZONE_X_MM = 60.0            # dernière position vue à moins de ça de la ligne de but
V_TIR = 300.0               # mm/s : balle lancée vers la cage...
ANTICIPATION_S = 0.20       # ... qui aurait franchi la ligne dans ce temps -> compte aussi (tir rapide, flou)
VERIF_INFO_S = 3.0          # [double verif] balle vue il y a plus que ça : la caméra ne sait pas -> capteur cru
VERIF_EN_JEU_S = 0.3        # [double verif] balle vue il y a moins que ça ...
VERIF_LOIN_MM = 250.0       # [double verif] ... à plus que ça des deux lignes de but -> faux déclenchement
DISPARITION_S = 1.0         # s sans revoir la balle -> but (balle vue tout près de la ligne)
DISPARITION_LOIN_S = 1.8    # s : idem si elle a été perdue plus loin (tir rapide : arrêt possible derrière)
V_SORTIE_MIN = 20.0         # mm/s vers la cage (sauf si la balle était déjà sur la ligne)
SUR_LA_LIGNE_MM = 30.0
PROCHE_CAGE_MM = 120.0      # balle perdue à moins de ça de la ligne, en face de la cage...
DISPARITION_LONGUE_S = 3.0  # ... et jamais revue pendant ce temps -> but aussi (balle lente, déviée)
APRES_BUT_S = 3.0           # s : pas de nouveau but juste après un but (balle remise en jeu)
IMAGES_EN_JEU = 15          # détections d'affilée ailleurs, QUI BOUGENT (> 30 mm) = balle en jeu -> pas de but
RAYON_RETOUR_MM = 150.0     # une détection à moins de ça de la candidate = la balle est revenue


MESSAGES_VERIF = False      # [double verif] True = écrire dans le terminal ce que la vérification décide


def _dire(*a):
    if MESSAGES_VERIF:
        print(*a)


class DetecteurButs:
    def __init__(self, ui):
        self.ui = ui
        _, _, (self.L, largeur) = vision.charger_calibration()
        yc = vision.charger_centre_but(largeur)
        self.y0 = yc - LARGEUR_CAGE_MM / 2 - MARGE_Y_MM
        self.y1 = yc + LARGEUR_CAGE_MM / 2 + MARGE_Y_MM
        self.candidate = None           # (t, X, Y, cage, durée) : balle vue en train d'entrer dans une cage
        self.t_but = -1e9
        self.suite = []                 # positions des détections d'affilée
        self.vue = None                 # [double verif] (t, X, Y) dernière balle vue (suivie, pas une tache isolée)
        self.remise_en_jeu = True       # [double verif] après un but : False tant que la balle n'est pas revue en jeu

    def _cage(self, X, Y, vx, vy=0.0):
        """Cage vers laquelle la balle est en train d'entrer, ou None."""
        if vx < -V_TIR and X + vx * ANTICIPATION_S < 0:          # tir rapide : où passe-t-elle la ligne ?
            Y = Y + vy * (-X / vx)
            return "robot" if self.y0 < Y < self.y1 else None
        if vx > V_TIR and X + vx * ANTICIPATION_S > self.L:
            Y = Y + vy * ((self.L - X) / vx)
            return "joueurs" if self.y0 < Y < self.y1 else None
        if not (self.y0 < Y < self.y1):
            return None
        if X < ZONE_X_MM and (vx < -V_SORTIE_MIN or X < SUR_LA_LIGNE_MM):
            return "robot"
        if X > self.L - ZONE_X_MM and (vx > V_SORTIE_MIN or X > self.L - SUR_LA_LIGNE_MM):
            return "joueurs"
        return None

    def _en_jeu(self):
        """La balle est vue en continu ET elle bouge (une tache immobile prise pour la balle ne compte pas)."""
        if len(self.suite) < IMAGES_EN_JEU:
            return False
        xs, ys = [p[0] for p in self.suite], [p[1] for p in self.suite]
        return max(xs) - min(xs) + max(ys) - min(ys) > 30.0

    def __call__(self, balle, pts, adversaires=None):
        """Une balle qui entre dans une cage devient une « candidate ». Si pendant DISPARITION_S
        AUCUNE détection ne revient près d'elle, c'est un but. Les détections loin de là (pieds,
        taches pris pour la balle ailleurs sur le terrain) ne l'annulent PAS."""
        t = time.monotonic()
        if balle is not None:
            if self.suite and abs(balle[0] - self.suite[-1][0]) + abs(balle[1] - self.suite[-1][1]) > 80:
                self.suite = []                        # saut : pas la même balle (tache ailleurs)
            self.suite = (self.suite + [balle])[-IMAGES_EN_JEU:]
            b = getattr(self, "brut", None)                  # [double verif] 2 détections d'affilée
            if b is not None and 0 < t - b[0] < 0.1 and abs(balle[0] - b[1]) < 250:   # cohérentes
                self.vue = (t, balle[0], balle[1], (balle[0] - b[1]) / (t - b[0]))  # (pas une tache isolée)
            self.brut = (t, balle[0], balle[1])
            if t - self.t_but > APRES_BUT_S and self._en_jeu():   # balle revue en jeu, qui bouge
                self.remise_en_jeu = True
            vx = vy = 0.0
            if pts and len(pts) >= 3:
                v = vision.calculer_vitesse(pts)
                if v:
                    vx, vy = v
            if self.candidate is not None:
                tc, Xc, Yc, _, _ = self.candidate
                if (abs(balle[0] - Xc) < RAYON_RETOUR_MM and abs(balle[1] - Yc) < RAYON_RETOUR_MM) \
                        or self._en_jeu():
                    self.candidate = None              # la balle est revenue / en jeu : pas de but
                else:
                    return                             # détection ailleurs : on l'ignore
            if t - self.t_but < APRES_BUT_S:
                return
            cage = self._cage(balle[0], balle[1], vx, vy)
            if cage is not None:
                loin = min(balle[0], self.L - balle[0]) > ZONE_X_MM
                self.candidate = (t, balle[0], balle[1], cage, DISPARITION_LOIN_S if loin else DISPARITION_S)
            elif self.y0 < balle[1] < self.y1 and min(balle[0], self.L - balle[0]) < PROCHE_CAGE_MM \
                    and len(self.suite) >= 3:                       # (pas sur une détection isolée)
                cage = "robot" if balle[0] < self.L / 2 else "joueurs"     # tout près d'une cage, même lente
                self.candidate = (t, balle[0], balle[1], cage, DISPARITION_LONGUE_S)
            else:
                self.candidate = None
            return
        self.suite = []
        if self.candidate is not None and t - self.candidate[0] > self.candidate[4]:
            tc, X, Y, cage, _ = self.candidate
            self.candidate = None
            self.t_but = tc
            print("Caméra : balle entrée dans la cage %s (vue en dernier x=%.0f y=%.0f)." % (cage, X, Y))
            self.remise_en_jeu = False                    # [double verif] capteurs ignorés jusqu'à la remise en jeu
            self.ui._balle_dans(cage)


    def verifier(self, cage_capteur):                    # [double verif]
        """Appelé quand un CAPTEUR se déclenche. -> cage retenue, ou None = faux déclenchement."""
        t = time.monotonic()
        if not self.remise_en_jeu or t - self.t_but < APRES_BUT_S:
            _dire("Capteur cage %s ignoré : balle pas encore remise en jeu depuis le dernier but "
                  "(quelqu'un récupère la balle ?)." % cage_capteur)
            return None
        if self.vue is None or t - self.vue[0] > VERIF_INFO_S:
            _dire("But capteur (cage %s) : caméra sans info récente -> on suit le capteur." % cage_capteur)
            cage = cage_capteur
        else:
            tv, X, Y, vx = self.vue
            X = X + vx * min(t - tv, 0.5)                 # tir rapide : où est-elle maintenant ?
            pres = min(X, self.L - X)
            if pres > VERIF_LOIN_MM and t - self.vue[0] < VERIF_EN_JEU_S:
                _dire("But capteur (cage %s) REFUSÉ : la caméra voit la balle en jeu (x=%.0f y=%.0f)."
                      % (cage_capteur, X, Y))
                return None
            cage = "robot" if X < self.L / 2 else "joueurs"
            if cage != cage_capteur:
                _dire("But : le capteur dit cage %s, la caméra a vu la balle près de la cage %s "
                      "(x=%.0f y=%.0f) -> on suit la caméra (capteurs inversés ?)." % (cage_capteur, cage, X, Y))
            else:
                _dire("But cage %s : capteur + caméra d'accord." % cage)
        self.candidate = None                             # la caméra ne recompte pas ce but
        self.remise_en_jeu = False                        # capteurs ignorés jusqu'à la remise en jeu
        self.t_but = t
        return cage


def ensemble(*fonctions):
    """Plusieurs « pilotes » appelés à chaque image (ex. frappes + buts caméra)."""
    fs = [f for f in fonctions if f is not None]
    if not fs:
        return None

    def appeler(balle, pts, adversaires=None):
        for f in fs:
            f(balle, pts, adversaires)
    return appeler
