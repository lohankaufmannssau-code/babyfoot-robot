# ============================================================
# MOTEUR : translation du gardien — tourne dans un PROCESSUS SÉPARÉ
# (sur son propre cœur CPU : la vision ne peut plus le ralentir).
#
# Convention unique :
#   pos = 0          -> point où le fin de course (GPIO 17) se relâche
#   pos augmente quand on S'ÉLOIGNE du fin de course.
#
# Fonctionnement :
#   1. référencement : avance doucement vers le fin de course, se dégage,
#      pos = 0, puis va au centre et attend le feu vert de main.py
#   2. suivi fluide : cible lissée (filtre passe-bas), seuil de démarrage,
#      puis suivi continu avec rampe d'accélération.
#
# Processus séparé : pas de GIL partagé avec la vision -> attente active
# précise entre les pas -> impulsions régulières -> mouvement fluide et rapide.
# ============================================================
import json
import math
import multiprocessing as mp
import os
import time

try:
    import RPi.GPIO as GPIO
except ImportError:          # sur PC : mode simulation
    GPIO = None

# ----- GPIO (déclarées dans broches.py) -----
import broches
PIN_PUL, PIN_DIR, PIN_FIN_COURSE = broches.AXES["gardien"]   # 23, 18, 17 (pull-up interne)
NIVEAU_APPUYE = 1            # mesuré : lecture inversée (regler_moteur.py)

# ----- Sens -----
# Niveau de DIR qui ÉLOIGNE la barre du fin de course.
NIVEAU_DIR_ELOIGNE = 0               # inversé après le changement d'alimentation (test 2)

# ----- Mécanique -----
MICROPAS = 1                         # switchs du driver : 1 = 200, 2 = 400, 4 = 800 pas/tour
PAS_PAR_MM = 2.5 * MICROPAS          # mesuré (test 4) : 200 pas = 80 mm
COURSE_PAS = 500 * MICROPAS          # butée mécanique vers ~505 pas (mesurée à la calibration)
MARGE_PAS = 10 * MICROPAS            # distance mini aux extrémités

# ----- Correspondance terrain (mm) -> pas -----
# Faite VISUELLEMENT par calibrer_gardien.py -> calibration_gardien.json
# (plusieurs points : position moteur <-> y du gardien vu par la caméra).
FICHIER_CALIB_GARDIEN = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "calibration_gardien.json")
# Valeurs de secours si le fichier n'existe pas encore :
Y_BUTEE_MM = 190.0                   # y du gardien quand pos = 0
SENS_Y = +1                          # +1 si y augmente en s'éloignant du fin de course


def _charger_calib_gardien():
    """Liste de points (pas, y_mm) triés par pas. Accepte l'ancien format à 2 points."""
    try:
        with open(FICHIER_CALIB_GARDIEN, "r") as f:
            c = json.load(f)
        if "points" in c:
            pts = [(float(p), float(y)) for p, y in c["points"]]
        else:
            pts = [(float(c["p1"]), float(c["y1"])), (float(c["p2"]), float(c["y2"]))]
        # calibration faite avec un autre micropas : on convertit les pas
        facteur = MICROPAS / float(c.get("micropas", 1))
        pts = [(p * facteur, y) for p, y in pts]
        pts.sort()
        if len(pts) >= 2:
            print("Calibration gardien chargée : " +
                  ", ".join(f"{p:.0f} pas = {y:.1f} mm" for p, y in pts))
            return pts
    except (OSError, ValueError, KeyError, TypeError):
        pass
    print("ATTENTION : pas de calibration_gardien.json -> lancer calibrer_gardien.py")
    return [(0.0, Y_BUTEE_MM), (float(PAS_PAR_MM), Y_BUTEE_MM + SENS_Y)]


def interpoler(x, xs, ys):
    """Interpolation linéaire par morceaux (prolongée aux extrémités). xs croissants."""
    if x <= xs[0]:
        i = 0
    elif x >= xs[-1]:
        i = len(xs) - 2
    else:
        i = next(k for k in range(len(xs) - 1) if xs[k] <= x <= xs[k + 1])
    x0, x1, y0, y1 = xs[i], xs[i + 1], ys[i], ys[i + 1]
    return y0 + (x - x0) * (y1 - y0) / (x1 - x0)


CAL_POINTS = _charger_calib_gardien()
_CAL_PAS = [p for p, _ in CAL_POINTS]
_CAL_Y = [y for _, y in CAL_POINTS]
_inv = sorted(zip(_CAL_Y, _CAL_PAS))          # pour y -> pas (y croissants)
_CAL_Y_TRI = [y for y, _ in _inv]
_CAL_PAS_TRI = [p for _, p in _inv]

# ----- Dynamique -----
V_DEPART = 300 * MICROPAS            # pas/s : démarrage sans rampe (au-dessus de la zone de résonance)
V_MAX = 3500 * MICROPAS              # pas/s (testé sans perte à 32 V jusqu'à ~4900)
ACCEL = 40000 * MICROPAS             # pas/s² (80 % de 50000, testé à 32 V)
ZONE_MORTE_PAS = 2 * MICROPAS        # précision d'arrivée (~0,8 mm)
LARGEUR_IMPULSION = 10e-6            # s, PUL à l'état haut
DELAI_DIR = 50e-6                    # s, attente après changement de DIR

# ----- Référencement -----
V_RECHERCHE = 300 * MICROPAS         # pas/s vers le fin de course (150 = zone de résonance)
V_DEGAGEMENT = 50 * MICROPAS         # pas/s pour se dégager (précision)
PAS_MAX_RECHERCHE = COURSE_PAS + 150 * MICROPAS

# ----- Suivi (fluidité / anti-vibrations) -----
TAU_LENT = 0.15                      # s : lissage quand la balle bouge peu (anti-vibrations)
TAU_RAPIDE = 0.02                    # s : lissage quand l'écart est grand (tir : réactivité)
ECART_RAPIDE_MM = 15.0               # au-delà de cet écart : filtre rapide + départ immédiat
SEUIL_DEMARRAGE_MM = 8.0             # à l'arrêt, on ne repart que si l'écart dépasse ça
REPOS_MIN = 0.2                      # s : après un arrêt, pas de petite correction avant ce délai
REPLANIFIER_EN_MOUVEMENT = True      # True : suivi continu fluide / False : mouvements complets
AGE_MAX_CONSIGNE = 0.3               # s : consigne plus vieille = ignorée
DELAI_SANS_BALLE = 2.0               # s : CF11

# ----- Recalage automatique (corrige les pas perdus en jeu) -----
RECALAGE_AUTO = True                 # recalage sur le fin de course quand la balle a disparu
RECALAGE_APRES = 4.0                 # s sans balle avant de lancer un recalage
RECALAGE_RECHERCHE_MAX = 200         # pas max (x MICROPAS) cherchés au-delà de la position supposée
CPU_MOTEUR = 3                       # cœur réservé au moteur (la vision prend les autres)


def attendre_jusqua(t):
    """Attente précise : sommeil pour les longues attentes, attente active à la fin."""
    dt = t - time.perf_counter()
    if dt > 0.002:
        time.sleep(dt - 0.001)
    while time.perf_counter() < t:
        pass


class Consigne:
    """Boîte aux lettres en MÉMOIRE PARTAGÉE entre le processus vision et le moteur."""

    def __init__(self):
        # [y_mm, instant, urgent] ; instant 0 = rien ; urgent 1 = tir détecté
        self._donnees = mp.Array("d", [0.0, 0.0, 0.0])

    def publier(self, y_mm, urgent=False):
        with self._donnees.get_lock():
            self._donnees[0] = y_mm
            self._donnees[1] = time.monotonic()
            self._donnees[2] = 1.0 if urgent else 0.0

    def lire(self):
        """(y en mm, urgent) ou (None, False) si rien de récent."""
        with self._donnees.get_lock():
            y, t, u = self._donnees[0], self._donnees[1], self._donnees[2]
        if t == 0.0 or time.monotonic() - t > AGE_MAX_CONSIGNE:
            return None, False
        return y, u > 0.5


class Axe:
    def __init__(self, v_max=V_MAX, accel=ACCEL):
        self.simulation = GPIO is None
        self.pos = 0
        self.v = 0.0              # vitesse signée (pas/s), + = s'éloigne du fin de course
        self.sens_dir = 0
        self.v_max = v_max
        self.accel = accel
        self.reference = False
        if not self.simulation:
            GPIO.setmode(GPIO.BCM)
            GPIO.setwarnings(False)
            GPIO.setup(PIN_DIR, GPIO.OUT, initial=GPIO.LOW)
            GPIO.setup(PIN_PUL, GPIO.OUT, initial=GPIO.LOW)
            GPIO.setup(PIN_FIN_COURSE, GPIO.IN, pull_up_down=GPIO.PUD_UP)

    # ---------- bas niveau ----------
    def fin_course_appuye(self):
        if self.simulation:
            return self.pos <= -5          # simulation : contact 5 pas avant 0
        return GPIO.input(PIN_FIN_COURSE) == NIVEAU_APPUYE

    def _regler_sens(self, sens):
        if sens == self.sens_dir:
            return
        if not self.simulation:
            niveau = NIVEAU_DIR_ELOIGNE if sens > 0 else 1 - NIVEAU_DIR_ELOIGNE
            GPIO.output(PIN_DIR, GPIO.HIGH if niveau else GPIO.LOW)
            time.sleep(DELAI_DIR)
        self.sens_dir = sens

    def _impulsion(self, sens):
        self._regler_sens(sens)
        if not self.simulation:
            GPIO.output(PIN_PUL, GPIO.HIGH)
            t = time.perf_counter() + LARGEUR_IMPULSION
            while time.perf_counter() < t:   # 10 µs seulement : négligeable
                pass
            GPIO.output(PIN_PUL, GPIO.LOW)
        self.pos += sens

    # ---------- conversions ----------
    @staticmethod
    def borner(cible_pas):
        return max(MARGE_PAS, min(COURSE_PAS - MARGE_PAS, int(round(cible_pas))))

    @staticmethod
    def mm_vers_pas(y_mm):
        """Interpolation entre les points de calibration visuelle."""
        return interpoler(y_mm, _CAL_Y_TRI, _CAL_PAS_TRI)

    @staticmethod
    def pas_vers_mm(pas):
        return interpoler(pas, _CAL_PAS, _CAL_Y)

    # ---------- référencement ----------
    def referencer(self, arret=None):
        """Va doucement sur le fin de course, se dégage, pos = 0."""
        # Déjà appuyé au démarrage : on se dégage d'abord
        n = 0
        while self.fin_course_appuye():
            self._impulsion(+1)
            n += 1
            if n > 30 * MICROPAS:
                raise RuntimeError(
                    "Le fin de course est lu APPUYÉ alors que la barre s'en éloigne : "
                    f"lecture inversée -> mettre NIVEAU_APPUYE = {1 - NIVEAU_APPUYE} dans moteur.py")
            time.sleep(1.0 / V_DEGAGEMENT)
        # Recherche
        for _ in range(PAS_MAX_RECHERCHE):
            if arret is not None and arret.is_set():
                raise KeyboardInterrupt
            if self.fin_course_appuye():
                break
            self._impulsion(-1)
            time.sleep(1.0 / V_RECHERCHE)
        else:
            raise RuntimeError("Fin de course jamais atteint : sens (NIVEAU_DIR_ELOIGNE) ou câblage ?")
        # Dégagement lent : le point de relâchement est plus répétable que l'appui
        n = 0
        while self.fin_course_appuye():
            self._impulsion(+1)
            n += 1
            if n > 100 * MICROPAS:
                raise RuntimeError("Le fin de course ne se relâche pas.")
            time.sleep(1.0 / V_DEGAGEMENT)
        self.pos = 0
        self.v = 0.0
        self.reference = True

    # ---------- profil de vitesse ----------
    def pas_suivant(self, cible_pas):
        """
        Fait AU PLUS un pas vers cible_pas avec rampe.
        Retourne la période avant le prochain pas (s), ou None si arrêté.
        """
        cible = self.borner(cible_pas)
        err = cible - self.pos

        if self.v == 0.0:
            if abs(err) <= ZONE_MORTE_PAS:
                return None
            self.v = math.copysign(V_DEPART, err)
        else:
            sens = 1 if self.v > 0 else -1
            d_arret = (self.v * self.v - V_DEPART * V_DEPART) / (2 * self.accel)
            d_mur = (COURSE_PAS - MARGE_PAS - self.pos) if sens > 0 else (self.pos - MARGE_PAS)
            freiner = (err * sens <= 0) or (abs(err) <= d_arret + 1) or (d_mur <= d_arret + 1)
            vabs = abs(self.v)
            if freiner:
                if vabs <= V_DEPART + 1e-6:
                    self.v = 0.0
                    return None
                vabs = math.sqrt(max(V_DEPART ** 2, vabs * vabs - 2 * self.accel))
            else:
                vabs = min(self.v_max, math.sqrt(vabs * vabs + 2 * self.accel))
            self.v = sens * vabs

        sens = 1 if self.v > 0 else -1
        suivant = self.pos + sens
        if (sens < 0 and suivant < MARGE_PAS) or (sens > 0 and suivant > COURSE_PAS - MARGE_PAS):
            self.v = 0.0
            return None
        # Sécurité : on touche le fin de course alors qu'on ne devrait pas -> re-référence
        if sens < 0 and self.fin_course_appuye():
            print(f"Fin de course touché à pos={self.pos} : pas perdus, re-référence à 0.")
            self.pos = 0
            self.v = 0.0
            return None
        self._impulsion(sens)
        return 1.0 / abs(self.v)

    def arrive(self, cible_pas):
        return self.v == 0.0 and abs(self.borner(cible_pas) - self.pos) <= ZONE_MORTE_PAS

    def aller_a(self, cible_pas, v_max=None, arret=None):
        """Mouvement complet bloquant avec rampe."""
        ancien = self.v_max
        if v_max:
            self.v_max = v_max
        try:
            while not self.arrive(cible_pas):
                if arret is not None and arret.is_set():
                    return
                periode = self.pas_suivant(cible_pas)
                if periode is not None:
                    # Jamais de rattrapage : en cas de retard on ralentit, on ne
                    # rafale pas (une rafale = décrochage = pas perdus)
                    attendre_jusqua(time.perf_counter() + periode)
        finally:
            self.v_max = ancien

    def recaler(self, consigne=None, arret=None):
        """
        Recalage rapide pendant le jeu : approche rapide, fin lente jusqu'au contact,
        dégagement lent -> pos = 0, puis retour au centre.
        Retourne le nombre de pas corrigés, ou None si abandonné (tir pendant le recalage).
        """
        def tir_en_cours():
            if consigne is None:
                return False
            y, urgent = consigne.lire()
            return y is not None and urgent

        # 1) approche rapide jusqu'à ~2 mm de la position supposée du contact
        cible = MARGE_PAS // 2
        while not self.arrive(cible):
            if (arret is not None and arret.is_set()) or tir_en_cours():
                return None
            periode = self.pas_suivant(cible)
            if periode is not None:
                attendre_jusqua(time.perf_counter() + periode)
            elif self.pos == 0 and self.fin_course_appuye():
                break                     # contact touché en route (pas perdus) : on finit
        # 2) fin lente jusqu'au contact (au-delà des marges, c'est voulu ici)
        self.v = 0.0
        n = 0
        while not self.fin_course_appuye():
            if n > RECALAGE_RECHERCHE_MAX * MICROPAS or (arret is not None and arret.is_set()):
                return None
            if tir_en_cours():
                return None
            self._impulsion(-1)
            n += 1
            time.sleep(1.0 / V_RECHERCHE)
        # 3) dégagement lent : le point de relâchement = 0
        n = 0
        while self.fin_course_appuye():
            self._impulsion(+1)
            n += 1
            if n > 100 * MICROPAS:
                raise RuntimeError("Recalage : le fin de course ne se relâche pas.")
            time.sleep(1.0 / V_DEGAGEMENT)
        ecart = self.pos                  # 0 si aucun pas perdu depuis le dernier recalage
        self.pos = 0
        self.v = 0.0
        # 4) retour au centre à pleine vitesse
        self.aller_a(COURSE_PAS // 2, arret=arret)
        return ecart

    def compter_jusquau_contact(self):
        """Depuis MARGE_PAS, recule lentement jusqu'au contact. Retourne le nb de pas."""
        self.aller_a(MARGE_PAS, v_max=300 * MICROPAS)
        n = 0
        while not self.fin_course_appuye() and n < 300 * MICROPAS:
            self._impulsion(-1)
            n += 1
            time.sleep(1.0 / V_DEGAGEMENT)
        return n

    def liberer(self):
        if not self.simulation:
            GPIO.output(PIN_PUL, GPIO.LOW)
            GPIO.cleanup()


class ProcessusMoteur(mp.Process):
    """
    Utilisation (main.py) :
        m = ProcessusMoteur(consigne); m.start()
        m.pret.wait()            # référencement fini
        m.go.set()               # lancer le suivi
        m.arret.set()            # tout arrêter
        m.pos_partagee.value     # position actuelle en pas (affichage)
    """

    def __init__(self, consigne):
        super().__init__(name="moteur", daemon=True)
        self.consigne = consigne
        self.pret = mp.Event()
        self.go = mp.Event()
        self.arret = mp.Event()
        self.erreurs = mp.Queue()
        self.pos_partagee = mp.Value("i", 0, lock=False)
        self.axe = None
        self.reference_controle = None

    def lire_erreur(self):
        try:
            return self.erreurs.get_nowait()
        except Exception:
            return None

    def run(self):
        # --- ce code tourne dans le processus moteur ---
        # Ctrl+C est géré par main.py (qui met 'arret') : le moteur l'ignore
        # pour pouvoir finir proprement (contrôle des pas perdus, GPIO libérés).
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            os.sched_setaffinity(0, {CPU_MOTEUR})
        except (AttributeError, OSError):
            pass
        try:
            os.nice(-10)
        except (OSError, PermissionError):
            pass
        try:
            self.axe = Axe()
            print("Référencement : recherche du fin de course...")
            self.axe.referencer(self.arret)
            self.reference_controle = self.axe.compter_jusquau_contact()
            self.axe.referencer(self.arret)
            self.axe.aller_a(COURSE_PAS // 2, v_max=400 * MICROPAS, arret=self.arret)
            self.pos_partagee.value = self.axe.pos
            print(f"Référencement OK, gardien au centre (y = {Axe.pas_vers_mm(self.axe.pos):.0f} mm).")
            self.pret.set()
            while not self.go.is_set():
                if self.arret.wait(0.05):
                    return
            self._suivi()
            self._controle_final()
        except KeyboardInterrupt:
            pass
        except Exception as e:            # remonté à main.py
            self.erreurs.put(str(e))
            self.pret.set()
            self.arret.set()              # arrête aussi la vision -> l'erreur s'affiche tout de suite
        finally:
            if self.axe is not None:
                self.axe.liberer()
            print("Moteur : GPIO libérés.")

    def _controle_final(self):
        """En quittant : combien de pas ont été perdus pendant la partie ?"""
        if self.reference_controle is None:
            return
        print("Contrôle des pas perdus (retour lent au fin de course)...")
        self.axe.v = 0.0
        ecart = self.axe.compter_jusquau_contact() - self.reference_controle
        if abs(ecart) <= 6 * MICROPAS:
            print(f"Contrôle OK : {ecart:+d} pas d'écart, aucun pas perdu.")
        else:
            print(f"ATTENTION : {ecart:+d} pas d'écart ({ecart / PAS_PAR_MM:+.0f} mm) "
                  "-> pas perdus pendant le jeu : baisser V_MAX / ACCEL.")

    def _suivi(self):
        """
        Suivi fluide :
          - TIR (signal urgent de la vision) : aucun filtre, départ immédiat
          - sinon, la cible reçue de la vision passe par un filtre passe-bas adaptatif
            (TAU_LENT pour les petits écarts, TAU_RAPIDE pour les tirs)
          - à l'arrêt, on ne démarre que si l'écart > SEUIL_DEMARRAGE_MM
            (et pas avant REPOS_MIN après un arrêt, sauf grand écart)
          - en mouvement, on suit la cible filtrée en continu (la rampe ajuste
            la vitesse), jusqu'à arriver à moins de ZONE_MORTE_PAS
        """
        axe = self.axe
        seuil_pas = SEUIL_DEMARRAGE_MM * PAS_PAR_MM
        grand_pas = ECART_RAPIDE_MM * PAS_PAR_MM
        cible_f = float(axe.pos)         # cible filtrée (pas)
        cible_mvt = None                 # cible du mouvement en cours (None = arrêté)
        t_prec = time.monotonic()
        t_arret = t_prec                 # instant du dernier arrêt
        derniere_vue = t_prec
        immobile_signale = False
        recale_pendant_absence = False   # un seul recalage par disparition de la balle

        while not self.arret.is_set():
            maintenant = time.monotonic()
            y, urgent = self.consigne.lire()
            if y is not None:
                brute = float(Axe.borner(Axe.mm_vers_pas(y)))
                if urgent:
                    # TIR : aucun filtre, on vise directement le point d'impact
                    cible_f = brute
                else:
                    # Filtre adaptatif : lent pour les petits écarts, rapide pour les grands
                    tau = TAU_RAPIDE if abs(brute - cible_f) > grand_pas else TAU_LENT
                    a = 1.0 - math.exp(-(maintenant - t_prec) / tau)
                    cible_f += a * (brute - cible_f)
                derniere_vue = maintenant
                immobile_signale = False
                recale_pendant_absence = False
            else:
                if not immobile_signale and maintenant - derniere_vue > DELAI_SANS_BALLE:
                    print("Pas de balle depuis 2 s : gardien immobilisé (CF11).")
                    immobile_signale = True
                if (RECALAGE_AUTO and not recale_pendant_absence and cible_mvt is None
                        and axe.v == 0.0 and maintenant - derniere_vue > RECALAGE_APRES):
                    recale_pendant_absence = True
                    ecart = axe.recaler(self.consigne, self.arret)
                    if ecart is None:
                        print("Recalage abandonné (tir détecté).")
                    else:
                        print(f"Recalage : {ecart:+d} pas corrigés ({ecart / PAS_PAR_MM:+.0f} mm).")
                    self.pos_partagee.value = axe.pos
                    cible_f = float(axe.pos)
                    t_arret = time.monotonic()
                    t_prec = time.monotonic()
                    continue
            t_prec = maintenant

            if cible_mvt is None:
                # À l'arrêt : petits écarts ignorés, et pas de petite correction
                # juste après un arrêt (sinon aller-retours = vibrations)
                ecart = abs(cible_f - axe.pos)
                repose = (maintenant - t_arret) >= REPOS_MIN
                if (urgent and ecart > ZONE_MORTE_PAS) or ecart > grand_pas \
                        or (ecart > seuil_pas and repose):
                    cible_mvt = cible_f
                else:
                    time.sleep(0.002)
                    continue
            elif REPLANIFIER_EN_MOUVEMENT:
                cible_mvt = cible_f

            periode = axe.pas_suivant(cible_mvt)
            self.pos_partagee.value = axe.pos
            if periode is None:
                if axe.arrive(cible_mvt):
                    cible_mvt = None     # arrivé : retour à l'arrêt
                    t_arret = time.monotonic()
                continue
            # Pas suivant au plus tôt une période APRÈS ce pas : jamais de rafale
            attendre_jusqua(time.perf_counter() + periode)
