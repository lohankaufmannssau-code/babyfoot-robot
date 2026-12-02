# ============================================================
# STRATEGIE : pour chaque barre, où envoyer le joueur J1 (mm) pour que
# LE BON joueur se place devant la balle.
#
#   1. FiltreConsigne (vision.py) donne la position visée sur la ligne de la
#      barre : point d'impact si tir, sinon y de la balle (placement en angle
#      pour le gardien uniquement).
#   2. On choisit le joueur k qui peut atteindre ce point (zone couverte par
#      J1 + décalage du joueur) avec le moins de déplacement. Hystérésis :
#      on ne change de joueur que si c'est nettement mieux (évite les
#      aller-retours quand la balle est entre deux joueurs).
#   3. On publie y(J1) = y_visé - décalage(k) dans la Consigne de la barre.
# ============================================================
import config_axes as ca
import vision

HYSTERESIS_MM = 15.0         # avantage du joueur actuel avant de changer de joueur
POIDS_HORS_ZONE = 10.0       # pénalité par mm hors de portée

# ----- Frappe (moteurs de rotation, voir rotation.py) -----
FRAPPE_AUTO = True           # False = barres qui ne frappent jamais
SENS_ATTAQUE = +1            # le robot attaque vers les X croissants (son but est en X = 0)
DEVANT_MAX_MM = 45.0         # balle jusqu'à 45 mm DEVANT la ligne de la barre
DERRIERE_MAX_MM = 5.0        # ... et jusqu'à 5 mm derrière (balle sous le pied)
ALIGNEMENT_MM = 18.0         # écart en y maxi entre le pied et la balle


class Barre:
    def __init__(self, nom, consigne, positions, index, largeur, frappeur=None):
        self.nom = nom
        self.frappeur = frappeur            # rotation.Frappeur ou None
        self.consigne = consigne
        self.positions = positions          # mp.Array partagé (pas)
        self.index = index
        self.cal = ca.calibration(nom)
        if nom == "gardien":
            x = vision.charger_x_gardien()
            placement = None                # = vision.PLACEMENT_ANGLE
            y_centre = vision.charger_centre_but(largeur)
        else:
            x = self.cal["x_ligne"]
            placement = 0.0                 # pas de placement en angle hors gardien
            y_centre = None
        self.x_ligne = x
        self.filtre = vision.FiltreConsigne(x, largeur, y_centre, placement=placement)
        self.decalages = self.cal["decalages"]
        self.y_min, self.y_max = self.cal["y_min"], self.cal["y_max"]
        self.joueur = 0                     # index du joueur actif (0 = J1)
        self.y_vise = None

    def y1_actuel(self):
        """y (mm) de J1 d'après la position du moteur."""
        return ca.pas_vers_mm(self.cal, self.positions[self.index])

    def y_joueurs(self):
        y1 = self.y1_actuel()
        return [y1 + d for d in self.decalages]

    def choisir(self, y_vise):
        """-> (k, y1) : joueur choisi et position de J1 à atteindre."""
        y1_act = self.y1_actuel()
        meilleur = None
        for k, d in enumerate(self.decalages):
            y1 = y_vise - d
            y1_borne = min(self.y_max, max(self.y_min, y1))
            score = POIDS_HORS_ZONE * abs(y1 - y1_borne) + abs(y1_borne - y1_act)
            if k != self.joueur:
                score += HYSTERESIS_MM
            if meilleur is None or score < meilleur[0]:
                meilleur = (score, k, y1_borne)
        return meilleur[1], meilleur[2]

    def mettre_a_jour(self, X, Y, points):
        y_vise, urgent = self.filtre.mettre_a_jour(X, Y, points)
        self.y_vise = y_vise
        self.joueur, y1 = self.choisir(y_vise)
        self.consigne.publier(y1, urgent)
        if FRAPPE_AUTO and self.frappeur is not None and self.balle_devant(X, Y):
            if self.frappeur.frapper():
                print("FRAPPE %s (balle x=%.0f y=%.0f)" % (self.nom, X, Y))
        return y1, urgent

    def balle_devant(self, X, Y):
        """Balle juste devant un pied (position RÉELLE du moteur, pas la consigne) ?"""
        dx = (X - self.x_ligne) * SENS_ATTAQUE
        if not (-DERRIERE_MAX_MM <= dx <= DEVANT_MAX_MM):
            return False
        return any(abs(Y - yj) <= ALIGNEMENT_MM for yj in self.y_joueurs())


def creer_barres(consignes, positions, noms, frappeurs=None):
    _, _, (_, largeur) = vision.charger_calibration()
    frappeurs = frappeurs or {}
    return [Barre(n, consignes[n], positions, i, largeur, frappeurs.get(n)) for i, n in enumerate(noms)]
