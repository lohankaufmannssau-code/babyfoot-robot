# ============================================================
# LUMIERE : effets de la bande LED (MOSFET IRLZ24N, grille sur GPIO 24).     [24/11]
#
#   menu        respiration lente
#   flash()     un flash (compte à rebours 3-2-1)
#   fixe()      allumée fixe : PENDANT LE JEU (la caméra a besoin d'une lumière stable)
#   but()       stroboscope ~1,5 s, puis retour à fixe
#   victoire()  stroboscope, puis respiration
#   eteindre()  bande éteinte (fin du programme)
#
# Chaque effet tourne dans un fil à part et remplace le précédent. Sans GPIO (essai sur PC)
# ou si la broche est indisponible, tout est simplement ignoré.
# ============================================================
import threading
import time

BROCHE_LED = 24             # GPIO de la grille du MOSFET
STROBO_HZ = 15              # flashs par seconde pour les buts et la victoire
DUREE_BUT_S = 1.5
DUREE_VICTOIRE_STROBO_S = 3.0
RESPIRATION_S = 1.8         # durée d'une montée (et d'une descente) au menu

try:
    from gpiozero import PWMLED
except ImportError:
    PWMLED = None


class Lumiere:
    def __init__(self, broche=BROCHE_LED):
        self.led = None
        try:
            if PWMLED is not None:
                self.led = PWMLED(broche, frequency=200)
        except Exception as e:
            print("Lumière : bande LED indisponible (%s)." % e)
        self._num = 0                    # numéro de l'effet en cours (un nouveau arrête l'ancien)
        self._verrou = threading.Lock()

    # ---------- interne ----------
    def _nouveau(self):
        with self._verrou:
            self._num += 1
            return self._num

    def _actif(self, n):
        return n == self._num

    def _lancer(self, fonction):
        if self.led is None:
            return
        n = self._nouveau()
        try:
            self.led.off()               # arrête un pulse() en cours
        except Exception:
            pass
        threading.Thread(target=fonction, args=(n,), daemon=True).start()

    def _strobo(self, n, duree):
        demi = 0.5 / STROBO_HZ
        t_fin = time.monotonic() + duree
        while self._actif(n) and time.monotonic() < t_fin:
            self.led.on()
            time.sleep(demi)
            if not self._actif(n):           # un autre effet a pris la main
                return
            self.led.off()
            time.sleep(demi)

    # ---------- effets ----------
    def fixe(self):
        def f(n):
            self.led.on()
        self._lancer(f)

    def menu(self):
        def f(n):
            self.led.pulse(fade_in_time=RESPIRATION_S, fade_out_time=RESPIRATION_S, background=True)
        self._lancer(f)

    def flash(self, duree=0.25):
        def f(n):
            self.led.on()
            time.sleep(duree)
            if self._actif(n):
                self.led.value = 0.15        # pénombre entre deux chiffres
        self._lancer(f)

    def but(self):
        def f(n):
            self._strobo(n, DUREE_BUT_S)
            if self._actif(n):
                self.led.on()            # retour à fixe : le jeu reprend
        self._lancer(f)

    def victoire(self):
        def f(n):
            self._strobo(n, DUREE_VICTOIRE_STROBO_S)
            if self._actif(n):
                self.led.pulse(fade_in_time=0.6, fade_out_time=0.6, background=True)
        self._lancer(f)

    def eteindre(self):
        if self.led is None:
            return
        self._nouveau()
        try:
            self.led.off()
            self.led.close()
        except Exception:
            pass
        self.led = None
