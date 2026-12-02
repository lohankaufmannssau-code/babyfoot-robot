# ============================================================
# MOTEURS : translation des 4 barres dans UN SEUL processus (cœur CPU_MOTEUR).
#
# Version ESP32 : les impulsions PUL/DIR ne sont plus faites par le Pi mais par
# l'ESP32 (esp32_babyfoot.ino, câble USB, voir lien_esp32.py). Le Pi lui envoie
# la POSITION VISÉE de chaque courroie (en pas) ; l'ESP32 fait la rampe
# d'accélération et compte les pas. Les FINS DE COURSE restent sur le Pi.
#
# Tout le reste ne change pas (mêmes règles que moteur.py) :
#   - référencement sur le fin de course, pos = 0 au relâchement
#   - filtre passe-bas, seuil de démarrage, repos après un arrêt
#   - TIR (urgent) : départ immédiat, sans filtre
#   - recalage automatique quand la balle a disparu
#   - contrôle des pas perdus en quittant
# moteur.py n'est PAS modifié : on lui emprunte ses constantes et Consigne.
#
# Rotation (moteurs DC + encodeurs + capteurs Hall)                      [rotation 20/11]
#   - au démarrage, APRÈS la translation : chaque barre cherche son 0 sur le capteur
#     Hall. Le Hall est BAS seulement autour du 0 (pieds verticaux) : la barre doit partir
#     pieds à peu près verticaux (sinon le programme attend qu'on les remette à la main),
#     tourne lentement jusqu'à un bord du creux, puis jusqu'à l'autre ; 0 = milieu.
#     Jamais plus de ±40° autour du départ.
#   - pendant le jeu : barre tenue à 0 (MAINTIEN_ROTATION), pas encore de frappe.
#   - à l'arrêt du programme : chaque barre revient à 0 avant de couper.
#   - barre qui ne bouge pas (moteur DC muet, barre bloquée) : laissée libre, le reste continue.
#   Le réglage de la boucle de position est fait ICI (Pi), pas dans l'ESP32 : pas de reflash.
# Translation : contact avec le fin de course plus doux (approche lente).   [douceur 20/11]
# ============================================================
import math
import multiprocessing as mp
import os
import time

import broches
import config_axes as ca
import lien_esp32 as L
import moteur as m              # constantes communes + Consigne

GPIO = m.GPIO
MP = m.MICROPAS

# Voie de l'ESP32 de chaque barre (ordre du firmware : gardien, défense, milieu, attaque)
VOIE_ESP = {"gardien": 0, "defense": 1, "milieu": 2, "attaque": 3}
PERIODE_ENVOI = 0.01            # s : consignes envoyées à l'ESP32 100 fois/s (chien de garde : 150 ms)
ATTENTE_MAX = 30.0              # s : un mouvement de référencement ne doit jamais durer plus

# ---------- [douceur] translation : approche du fin de course ----------
V_RECHERCHE_REF = 250 * MP      # pas/s : première recherche du fin de course (avant : 300)
V_CONTACT = 70 * MP             # pas/s : vitesse au moment du contact (douce)
RECUL_AVANT_CONTACT = 25 * MP   # pas : on recule de ça avant la 2e approche, lente

# ---------- [rotation] ----------
ROTATION_ACTIVE = True          # False = rotation en roue libre comme avant
MAINTIEN_ROTATION = True        # pendant le jeu : barre tenue à 0 (pieds en bas)
ROTATION_BARRES = ("gardien", "defense", "milieu", "attaque")   # milieu : moteur DC cassé -> ignoré
COMPTES_PAR_TOUR = 1350         # encodeur : comptes pour 1 tour de barre (mesuré ~1300-1400)
SEUIL_HALL = {"gardien": 1500, "defense": 1500, "milieu": 1500, "attaque": 1500}  # 0 : Hall < seuil
HYST_HALL = 100                 # sortie du creux : Hall > SEUIL + HYST
MAX_RECHERCHE_DEG = 40          # on ne tourne jamais plus que ça autour du départ
ATTENTE_VERTICALE_S = 20        # s : temps laissé pour remettre les pieds verticaux à la main
DECALAGE_ZERO_DEG = {"gardien": 0.0, "defense": 0.0, "milieu": 0.0, "attaque": 0.0}  # retouche du 0
V_ROT_RECHERCHE = 240.0  # [demarrage]         # comptes/s (~32°/s) pendant la recherche
ROT_KP = 3.0                    # ‰ de PWM par compte d'erreur (en plus du minimum)
ROT_PWM_MIN = 150               # ‰ : en dessous le moteur ne démarre pas (frottements)
ROT_PWM_MAX = 400               # ‰ : force maxi (barre tenue / recherche)
ROT_TOLERANCE = 8               # comptes (~2°) : assez près, moteur coupé
ROT_BLOCAGE_ECART = 120         # comptes : si la barre reste à plus de ça de sa cible...
ROT_BLOCAGE_S = 1.5             # ... pendant ce temps -> bloquée : laissée libre
ROT_REPRISE_S = 2.0             # [reprise] puis on réessaie au bout de ce temps
SENS_AVANT = {"gardien": 1, "defense": 1, "milieu": 1, "attaque": 1}  # [frappes] -1 si + tourne vers NOTRE but
ANGLE_MAX_DEG = 85.0            # [frappes] jamais plus loin que ça du 0 (butée à 90°)
ROT_DECEL = 30000.0 * COMPTES_PAR_TOUR / 360   # [frein] comptes/s² : freinage plein pot (mesuré ~30000°/s²)
ROT_LATENCE = 0.02              # [frein] s : retard Pi -> ESP32 -> moteur
ANGLE_SECURITE_DEG = 88.0       # [frein] au-delà, freinage plein pot quoi qu'il arrive
V_FREIN_MIN = 400.0 * COMPTES_PAR_TOUR / 360   # [frein] comptes/s : frein seulement au-dessus de 400°/s


class LienMoteurs:
    """Positions visées des 4 courroies, envoyées ensemble à l'ESP32."""

    def __init__(self, accel, accels=None):
        self.esp = L.LienESP32()
        t0 = time.monotonic()
        while self.esp.etat is None:
            if time.monotonic() - t0 > 3.0:
                raise RuntimeError("L'ESP32 ne répond pas (câble sur le port « USB » ? firmware flashé ?)")
            time.sleep(0.05)
        time.sleep(1.5)                                    # [demarrage] l'ESP32 a pu redémarrer à l'ouverture du port
        self.esp.reglages(accel_pas_s2=accel, accels=accels)
        time.sleep(0.1)                                    # [demarrage]
        self.esp.reglages(accel_pas_s2=accel, accels=accels)     # [accel] une accélération par barre
        self.cible = [0, 0, 0, 0]       # pas, repère de l'ESP32
        self.vmax = [0, 0, 0, 0]        # pas/s
        self.t_envoi = 0.0
        self.rot_cible = [None] * 4     # [rotation] comptes visés (repère ESP32) ou None = roue libre
        self.rot_zero = [None] * 4      # [rotation] comptes du 0 trouvé au référencement
        self.t_loin = [None] * 4        # [rotation] depuis quand la barre est loin de sa cible
        self.rot_bloquee = [False] * 4
        self.t_bloque = [0.0] * 4        # [reprise]
        self.rot_pwm_max = [ROT_PWM_MAX] * 4   # [frappes] force maxi par barre
        self.rot_vit = [0.0] * 4        # [frein] vitesse de rotation mesurée (comptes/s)
        self._rot_prec = None
        self.esp.zero(translation=range(4))
        self._attendre_zero(range(4))

    def pos(self, voie):
        return self.esp.etat["lin_pos"][voie]

    def viser(self, voie, cible, vmax):
        self.cible[voie] = int(cible)
        self.vmax[voie] = int(vmax)

    def envoyer(self, force=False):
        """Envoie les 4 cibles (au plus toutes les PERIODE_ENVOI, sauf force)."""
        t = time.monotonic()
        rapide = any(abs(v) > 1000 for v in self.rot_vit)          # [frein] barre qui tourne vite :
        if force or t - self.t_envoi >= (0.003 if rapide else PERIODE_ENVOI):   # envois plus serrés
            self.t_envoi = t
            pos = list(self.esp.etat["rot_pos"])                    # [frein] vitesses de rotation
            if self._rot_prec is not None and t - self._rot_prec[0] > 1e-3:
                dt = t - self._rot_prec[0]
                self.rot_vit = [0.5 * v + 0.5 * (p - q) / dt for v, p, q in zip(self.rot_vit, pos, self._rot_prec[1])]
            self._rot_prec = (t, pos)
            self.esp.consigne([(self.cible[i], self.vmax[i]) + self._rot(i, t) for i in range(4)])

    def _rot(self, i, t):
        """[rotation] Commande du moteur DC i : PWM proportionnel à l'écart (calculé sur le Pi)."""
        c = self.rot_cible[i]
        if c is None:
            self.t_loin[i] = None
            return (L.ROT_LIBRE, 0, 0)
        err = c - self.esp.etat["rot_pos"][i]
        if abs(err) > ROT_BLOCAGE_ECART:                # bloquée ? (moteur muet, main, butée)
            if self.t_loin[i] is None:
                self.t_loin[i] = t
            elif t - self.t_loin[i] > ROT_BLOCAGE_S:
                self.rot_cible[i] = None
                self.rot_bloquee[i] = True
                self.t_bloque[i] = t             # [reprise]
                print("Rotation voie %d : bloquée (écart %d comptes) -> roue libre." % (i + 1, err))
                return (L.ROT_LIBRE, 0, 0)
        else:
            self.t_loin[i] = None
        v = self.rot_vit[i]                                        # [frein] lancée trop vite pour s'arrêter
        if abs(v) > V_FREIN_MIN and v * err > 0 \
                and abs(err) < v * v / (2 * ROT_DECEL) + abs(v) * ROT_LATENCE:         # sur la cible :
            return (L.ROT_PWM, int(-math.copysign(1000, v)), 1000)                     # freinage plein pot
        z = self.rot_zero[i]
        if z is not None and abs(self.esp.etat["rot_pos"][i] - z) > ANGLE_SECURITE_DEG * COMPTES_PAR_TOUR / 360 \
                and v * (self.esp.etat["rot_pos"][i] - z) > V_FREIN_MIN:   # [frein] fonce vers la butée
            return (L.ROT_PWM, int(-math.copysign(1000, v)), 1000)
        if abs(err) <= ROT_TOLERANCE:
            return (L.ROT_PWM, 0, 1000)
        pwm = min(self.rot_pwm_max[i], ROT_PWM_MIN + ROT_KP * abs(err))
        return (L.ROT_PWM, int(math.copysign(pwm, err)), 1000)

    def rot_pos(self, voie):
        return self.esp.etat["rot_pos"][voie]

    def hall(self, voie):
        return self.esp.etat["hall"][voie]

    def zero(self, voie):
        """La position actuelle de cette courroie devient 0 (côté ESP32 et côté Pi)."""
        self.cible[voie] = 0
        self.esp.zero(translation=[voie])
        self._attendre_zero([voie])

    def _attendre_zero(self, voies):
        t0 = time.monotonic()
        while any(self.pos(v) != 0 for v in voies) and time.monotonic() - t0 < 0.5:
            self.envoyer()
            time.sleep(0.002)

    def fermer(self):
        try:
            self.esp.stop()
        finally:
            self.esp.fermer()


class AxeMulti:
    """Même interface qu'avant (pos, v, referencer, aller_a, recaler...), mais les pas sont faits par l'ESP32."""

    def __init__(self, nom, lien, facteur_vitesse=None):
        self.nom = nom
        self.lien = lien
        self.voie = VOIE_ESP[nom]
        r = ca.reglages(nom)
        self.cal = ca.calibration(nom)
        if self.cal is None:
            raise RuntimeError("%s : pas de %s" % (nom, ca.fichier_calibration(nom)))
        self.pin_fdc = broches.AXES[nom][2]          # PUL / DIR sont maintenant sur l'ESP32
        self.niveau_appuye = r["niveau_appuye"]
        # +1 : un pas « positif » de l'ESP32 met DIR à 1 ; on veut pos > 0 = loin du fin de course
        self.sens = 1 if r["niveau_dir_eloigne"] else -1
        self.pas_par_mm = r["pas_par_mm"] * MP
        self.course = int(r["course_pas"]) * MP
        self.pas_max_recherche = self.course + 150 * MP
        self.v_max = r["v_max"] * MP
        self.accel = r["accel"] * MP
        self.facteur_vitesse = facteur_vitesse        # mp.Value (1.0 = pleine vitesse) ou None
        self.simulation = GPIO is None
        self.reference = False
        if not self.simulation:
            GPIO.setmode(GPIO.BCM)
            GPIO.setwarnings(False)
            GPIO.setup(self.pin_fdc, GPIO.IN, pull_up_down=GPIO.PUD_UP)

    # ---------- état ----------
    @property
    def pos(self):
        return self.sens * self.lien.pos(self.voie)

    @property
    def v(self):
        """0.0 à l'arrêt (cible atteinte), 1.0 en mouvement (la rampe est sur l'ESP32)."""
        return 0.0 if self.lien.pos(self.voie) == self.lien.cible[self.voie] else 1.0

    def fin_course_appuye(self):
        if self.simulation:
            return self.pos <= -5
        for _ in range(3):                  # [anti-parasites] 3 lectures identiques (~0,3 ms)
            if GPIO.input(self.pin_fdc) != self.niveau_appuye:
                return False
            time.sleep(0.0001)
        return True

    # ---------- bas niveau ----------
    def _viser_brut(self, pos_cible, v_max):
        """Position visée SANS bornes (référencement / recalage)."""
        self.lien.viser(self.voie, self.sens * int(round(pos_cible)), v_max)
        self.lien.envoyer(force=True)

    def stop(self):
        self._viser_brut(self.pos, 300 * MP)

    def viser(self, cible_pas, v_max=None):
        """Jeu : position visée bornée à la course (comme pas_suivant avant)."""
        v = v_max or self.v_max
        if self.facteur_vitesse is not None:
            v = max(300 * MP, v * self.facteur_vitesse.value)
        cible = self.sens * self.borner(cible_pas)
        if cible != self.lien.cible[self.voie] or int(v) != self.lien.vmax[self.voie]:
            self.lien.viser(self.voie, cible, v)

    def _attendre(self, condition, arret=None, timeout=ATTENTE_MAX):
        """Attend condition() en gardant l'ESP32 nourri. False si délai dépassé."""
        t0 = time.monotonic()
        while not condition():
            if arret is not None and arret.is_set():
                self.stop()
                raise KeyboardInterrupt
            if time.monotonic() - t0 > timeout:
                return False
            self.lien.envoyer()
            time.sleep(0.001)
        return True

    def _attendre_arret(self):
        self._attendre(lambda: self.v == 0.0, timeout=2.0)

    # ---------- conversions ----------
    def borner(self, cible_pas):
        return max(m.MARGE_PAS, min(self.course - m.MARGE_PAS, int(round(cible_pas))))

    def mm_vers_pas(self, y_mm):
        return ca.mm_vers_pas(self.cal, y_mm)

    def pas_vers_mm(self, pas):
        return ca.pas_vers_mm(self.cal, pas)

    def centre(self):
        return self.course // 2

    # ---------- référencement ----------
    def _degager(self, max_pas):
        """Avance lentement jusqu'au relâchement du fin de course, puis s'arrête."""
        self._viser_brut(self.pos + max_pas, m.V_DEGAGEMENT)
        ok = self._attendre(lambda: not self.fin_course_appuye(), timeout=max_pas / m.V_DEGAGEMENT + 2)
        self.stop()
        self._attendre_arret()
        return ok

    def referencer(self, arret=None):
        if self.fin_course_appuye():
            if not self._degager(30 * MP):
                raise RuntimeError("%s : fin de course lu APPUYÉ alors que la barre s'en éloigne "
                                   "(niveau_appuye inversé ?)" % self.nom)
        self._viser_brut(self.pos - self.pas_max_recherche, V_RECHERCHE_REF)
        trouve = self._attendre(self.fin_course_appuye, arret,
                                timeout=self.pas_max_recherche / V_RECHERCHE_REF + 2)
        self.stop()
        if not trouve:
            raise RuntimeError("%s : fin de course jamais atteint (sens ou câblage ?)" % self.nom)
        self._attendre_arret()
        # [douceur] on recule un peu, puis 2e approche lente : contact doux et précis
        self._viser_brut(self.pos + RECUL_AVANT_CONTACT, V_RECHERCHE_REF)
        self._attendre(lambda: self.v == 0.0 and not self.fin_course_appuye(), arret, timeout=3.0)
        self.toucher_doucement(arret)
        self.reference = True

    def toucher_doucement(self, arret=None):
        """[douceur] Approche lente jusqu'au contact, dégagement lent : pos = 0 au relâchement."""
        distance = RECUL_AVANT_CONTACT + 60 * MP
        self._viser_brut(self.pos - distance, V_CONTACT)
        if not self._attendre(self.fin_course_appuye, arret, timeout=distance / V_CONTACT + 2):
            self.stop()
            raise RuntimeError("%s : fin de course perdu à l'approche lente." % self.nom)
        self.stop()
        self._attendre_arret()
        if not self._degager(100 * MP):
            raise RuntimeError("%s : le fin de course ne se relâche pas." % self.nom)
        self.lien.zero(self.voie)

    def arrive(self, cible_pas):
        return self.v == 0.0 and abs(self.borner(cible_pas) - self.pos) <= m.ZONE_MORTE_PAS

    def aller_a(self, cible_pas, v_max=None, arret=None):
        self.viser(cible_pas, v_max)
        self.lien.envoyer(force=True)
        try:
            self._attendre(lambda: self.arrive(cible_pas), arret)
        except KeyboardInterrupt:
            return

    def recaler(self, tir_en_cours, arret=None):
        """Comme moteur.Axe.recaler. tir_en_cours() : True = abandon (une barre doit bouger)."""
        # 1) approche rapide jusqu'à la marge
        self.viser(m.MARGE_PAS // 2)
        self.lien.envoyer(force=True)
        while not self.arrive(m.MARGE_PAS // 2):
            if (arret is not None and arret.is_set()) or tir_en_cours():
                self.stop()
                return None
            if self.fin_course_appuye():
                break
            self.lien.envoyer()
            time.sleep(0.001)
        self.stop()
        self._attendre_arret()
        # 2) fin lente jusqu'au contact
        depart = self.pos
        self._viser_brut(self.pos - m.RECALAGE_RECHERCHE_MAX * MP, V_CONTACT)       # [douceur]
        while not self.fin_course_appuye():
            if (arret is not None and arret.is_set()) or tir_en_cours() \
                    or depart - self.pos > m.RECALAGE_RECHERCHE_MAX * MP:
                self.stop()
                return None
            self.lien.envoyer()
            time.sleep(0.001)
        self.stop()
        self._attendre_arret()
        # 3) dégagement lent : le point de relâchement = 0
        if not self._degager(100 * MP):
            raise RuntimeError("%s : recalage, le fin de course ne se relâche pas." % self.nom)
        ecart = self.pos
        self.lien.zero(self.voie)
        # 4) retour au centre
        self.aller_a(self.centre(), arret=arret)
        return ecart

    def compter_jusquau_contact(self):
        self.aller_a(m.MARGE_PAS, v_max=300 * MP)
        depart = self.pos
        self._viser_brut(self.pos - 300 * MP, m.V_DEGAGEMENT)
        self._attendre(self.fin_course_appuye, timeout=300 * MP / m.V_DEGAGEMENT + 2)
        self.stop()
        self._attendre_arret()
        return depart - self.pos


# ---------- [rotation] recherche du 0 sur le capteur Hall ----------
# Profil mesuré le 20/11 (gardien) : Hall BAS (~1000) seulement autour du 0 (≈ -11°..+17°),
# HAUT (~2000) partout ailleurs, des deux côtés. Le 0 = milieu de ce « creux ».
def _au_zero_hall(lien, nom, voie):
    return lien.hall(voie) < SEUIL_HALL.get(nom, 1500)


def _tourner_jusqua_sortie(lien, nom, voie, but, arret):
    """Tourne lentement vers but (comptes) jusqu'à la sortie du creux du Hall.
    Retourne la position de sortie, ou None (but atteint sans sortir, ou barre bloquée)."""
    seuil = SEUIL_HALL.get(nom, 1500) + HYST_HALL
    dans_creux = _au_zero_hall(lien, nom, voie)       # (on peut partir juste au bord : on y rentre d'abord)
    p_entree = None                                   # position d'entrée dans le creux (si on y rentre ici)
    cible = float(lien.rot_pos(voie))
    sens = 1 if but > cible else -1
    t_prec = time.monotonic()
    while True:
        if arret is not None and arret.is_set():
            raise KeyboardInterrupt
        t = time.monotonic()
        pas = V_ROT_RECHERCHE * (t - t_prec)
        t_prec = t
        cible = but if abs(but - cible) <= pas else cible + sens * pas
        lien.rot_cible[voie] = cible
        lien.envoyer()
        time.sleep(0.004)
        if lien.rot_bloquee[voie]:
            return None
        if not dans_creux:                            # entrée nette dans le creux (sous SEUIL - HYST)
            dans_creux = lien.hall(voie) < SEUIL_HALL.get(nom, 1500) - HYST_HALL
            p_entree = lien.rot_pos(voie)
        elif lien.hall(voie) > seuil and (p_entree is None
                                          or abs(lien.rot_pos(voie) - p_entree) > 5 * COMPTES_PAR_TOUR / 360):
            return lien.rot_pos(voie)
        if cible == but and abs(lien.rot_pos(voie) - but) <= 2 * ROT_TOLERANCE:
            return None


def _chercher_creux(lien, nom, voie, arret, amplitudes=(25, 50, 75), force=250):   # [creux auto]
    """Pieds pas verticaux : allers-retours de plus en plus grands autour du départ, force réduite,
    jusqu'à entrer dans le creux du Hall (pieds verticaux). True si trouvé."""
    cpd = COMPTES_PAR_TOUR / 360.0
    depart = float(lien.rot_pos(voie))
    force_avant = lien.rot_pwm_max[voie]
    lien.rot_pwm_max[voie] = force
    try:
        for amp in amplitudes:
            for sens in (1, -1):
                but = depart + sens * amp * cpd
                cible = float(lien.rot_pos(voie))
                t_prec = time.monotonic()
                lien.rot_bloquee[voie] = False
                lien.t_loin[voie] = None
                while True:
                    if arret is not None and arret.is_set():
                        raise KeyboardInterrupt
                    if _au_zero_hall(lien, nom, voie):
                        lien.rot_cible[voie] = float(lien.rot_pos(voie))
                        return True
                    t = time.monotonic()
                    pas = V_ROT_RECHERCHE * (t - t_prec)
                    t_prec = t
                    cible = but if abs(but - cible) <= pas else cible + (1 if but > cible else -1) * pas
                    lien.rot_cible[voie] = cible
                    lien.envoyer()
                    time.sleep(0.004)
                    if lien.rot_bloquee[voie]:
                        break
                    if cible == but and abs(lien.rot_pos(voie) - but) <= 2 * ROT_TOLERANCE:
                        break
        return False
    finally:
        lien.rot_pwm_max[voie] = force_avant
        lien.rot_bloquee[voie] = False
        lien.t_loin[voie] = None


def referencer_rotation(lien, nom, voie, arret=None):
    """Cherche le 0 : la barre doit partir pieds à peu près verticaux (dans le creux du Hall).
    Elle tourne un peu d'un côté jusqu'au bord du creux, puis de l'autre ; 0 = milieu.
    Jamais plus de ±MAX_RECHERCHE_DEG autour du départ. Retourne les comptes du 0, ou None."""
    cpd = COMPTES_PAR_TOUR / 360.0
    lien.rot_bloquee[voie] = False
    t0 = time.monotonic()
    if not _au_zero_hall(lien, nom, voie) and _chercher_creux(lien, nom, voie, arret):   # [creux auto]
        print("  %s : pieds remis à la verticale tout seuls." % nom)
    if not _au_zero_hall(lien, nom, voie):
        print("  %s : pieds pas verticaux (Hall %d) -> remets-les à la verticale à la main, "
              "j'attends %d s..." % (nom, lien.hall(voie), ATTENTE_VERTICALE_S))
        while not _au_zero_hall(lien, nom, voie):
            if arret is not None and arret.is_set():
                raise KeyboardInterrupt
            if time.monotonic() - t0 > ATTENTE_VERTICALE_S:
                print("  %s : toujours pas vertical -> rotation laissée libre." % nom)
                return None
            lien.envoyer()
            time.sleep(0.02)
        time.sleep(1.0)                                # laisser le temps de lâcher la barre
    depart = lien.rot_pos(voie)
    haut = _tourner_jusqua_sortie(lien, nom, voie, depart + MAX_RECHERCHE_DEG * cpd, arret)
    if haut is not None:
        bas = _tourner_jusqua_sortie(lien, nom, voie, depart - MAX_RECHERCHE_DEG * cpd, arret)
    if lien.rot_bloquee[voie]:
        print("  %s : la barre ne tourne pas (moteur DC ?) -> rotation laissée libre." % nom)
        return None
    if haut is None or bas is None:
        lien.rot_cible[voie] = depart
        print("  %s : bord du creux du Hall pas trouvé à ±%d° -> retour au départ, rotation libre." % (
            nom, MAX_RECHERCHE_DEG))
        t1 = time.monotonic()
        while abs(lien.rot_pos(voie) - depart) > ROT_TOLERANCE and time.monotonic() - t1 < 3.0:
            lien.envoyer()
            time.sleep(0.004)
        lien.rot_cible[voie] = None
        return None
    zero = int(round((haut + bas) / 2 + DECALAGE_ZERO_DEG.get(nom, 0.0) * cpd))
    lien.rot_cible[voie] = zero
    t1 = time.monotonic()
    while abs(lien.rot_pos(voie) - zero) > ROT_TOLERANCE and time.monotonic() - t1 < 3.0:
        lien.envoyer()
        time.sleep(0.004)
    print("  %s : 0 trouvé (creux du Hall large de %.0f°, 0 à %+.0f° du départ)." % (
        nom, (haut - bas) / cpd, (zero - depart) / cpd))
    return zero


def rotation_au_zero(lien, voies, duree_max=4.0):
    """Ramène les barres listées à leur 0 (fin du programme)."""
    voies = [v for v in voies if lien.rot_zero[v] is not None and not lien.rot_bloquee[v]]
    for v in voies:
        lien.rot_cible[v] = lien.rot_zero[v]
        lien.rot_pwm_max[v] = ROT_PWM_MAX
    t0 = time.monotonic()
    while time.monotonic() - t0 < duree_max:
        lien.envoyer()
        if all(abs(lien.rot_pos(v) - lien.rot_zero[v]) <= ROT_TOLERANCE or lien.rot_bloquee[v] for v in voies):
            break
        time.sleep(0.004)
    time.sleep(0.2)


class _Suivi:
    """État du suivi d'UN axe (mêmes règles que ProcessusMoteur._suivi du gardien)."""

    def __init__(self, axe, consigne):
        self.axe = axe
        self.consigne = consigne
        self.seuil_pas = m.SEUIL_DEMARRAGE_MM * axe.pas_par_mm
        self.grand_pas = m.ECART_RAPIDE_MM * axe.pas_par_mm
        maintenant = time.monotonic()
        self.cible_f = float(axe.pos)
        self.cible_mvt = None
        self.t_prec = maintenant
        self.t_arret = maintenant
        self.derniere_vue = maintenant
        self.recale = False
        self.urgent = False

    def lire_consigne(self, maintenant):
        """Met à jour la cible filtrée. Retourne True si la balle est vue pour cette barre."""
        axe = self.axe
        y, urgent = self.consigne.lire()
        self.urgent = urgent
        if y is not None:
            brute = float(axe.borner(axe.mm_vers_pas(y)))
            if urgent:
                self.cible_f = brute
            else:
                tau = m.TAU_RAPIDE if abs(brute - self.cible_f) > self.grand_pas else m.TAU_LENT
                a = 1.0 - math.exp(-(maintenant - self.t_prec) / tau)
                self.cible_f += a * (brute - self.cible_f)
            self.derniere_vue = maintenant
            self.recale = False
        self.t_prec = maintenant
        # Décision de départ (à l'arrêt) / suivi continu (en mouvement)
        if self.cible_mvt is None:
            ecart = abs(self.cible_f - axe.pos)
            repose = (maintenant - self.t_arret) >= m.REPOS_MIN
            if (urgent and ecart > m.ZONE_MORTE_PAS) or ecart > self.grand_pas \
                    or (ecart > self.seuil_pas and repose):
                self.cible_mvt = self.cible_f
        elif m.REPLANIFIER_EN_MOUVEMENT:
            self.cible_mvt = self.cible_f
        return y is not None

    def commander(self):
        """Envoie la cible à l'ESP32 (qui fait la rampe) ; détecte l'arrivée et le fin de course."""
        axe = self.axe
        if self.cible_mvt is None:
            return
        # Sécurité : fin de course touché en allant vers lui -> pas perdus, re-référence à 0
        if axe.fin_course_appuye() and self.cible_mvt < axe.pos:
            print("%s : fin de course touché à pos=%d : pas perdus, re-référence à 0." % (axe.nom, axe.pos))
            axe.stop()
            axe.lien.zero(axe.voie)
            self.recaler_apres(0)
            return
        axe.viser(self.cible_mvt)
        if axe.arrive(self.cible_mvt):
            self.cible_mvt = None
            self.t_arret = time.monotonic()

    def recaler_apres(self, cible_pas):
        self.cible_f = float(cible_pas)
        self.cible_mvt = None
        self.t_arret = self.t_prec = time.monotonic()


class ProcessusMoteurs(mp.Process):
    """
    Utilisation (main.py) :
        m = ProcessusMoteurs({"gardien": Consigne(), "defense": Consigne(), ...}); m.start()
        m.pret.wait(); m.go.set(); ...; m.arret.set()
        m.positions[m.noms.index("defense")]   # position actuelle (pas)
        m.facteur_vitesse.value = 0.5          # vitesse maxi réduite (niveau facile)
    """

    def __init__(self, consignes):
        super().__init__(name="moteurs", daemon=True)
        self.noms = list(consignes)
        self.consignes = consignes
        self.pret = mp.Event()
        self.go = mp.Event()
        self.arret = mp.Event()
        self.pause = mp.Event()          # [decompte] mis = pas de recalage (barres immobiles)
        self.erreurs = mp.Queue()
        self.positions = mp.Array("i", len(self.noms), lock=False)
        self.facteur_vitesse = mp.Value("d", 1.0, lock=False)
        # [frappes] angle demandé par la vision pour chaque barre (degrés, + = vers l'avant ; nan = roue libre)
        self.rot_angle = mp.Array("d", [0.0 if MAINTIEN_ROTATION else float("nan")] * len(self.noms), lock=False)
        self.rot_force = mp.Array("i", [ROT_PWM_MAX] * len(self.noms), lock=False)
        self.rot_mesure = mp.Array("d", [float("nan")] * len(self.noms), lock=False)   # [ia v3] angle mesuré (°)
        self.axes = []
        self.controles = {}
        self.lien = None

    def lire_erreur(self):
        try:
            return self.erreurs.get_nowait()
        except Exception:
            return None

    def _tir_en_cours(self):
        """Abandon d'un recalage dès qu'une barre reçoit un tir."""
        for c in self.consignes.values():
            y, urgent = c.lire()
            if y is not None and urgent:
                return True
        return False

    def _publier(self):
        for i, a in enumerate(self.axes):
            self.positions[i] = a.pos
            z = self.lien.rot_zero[a.voie] if self.lien is not None else None   # [ia v3]
            if z is not None:                                                     # [ia v3]
                self.rot_mesure[i] = SENS_AVANT.get(a.nom, 1) * (self.lien.rot_pos(a.voie) - z) \
                    * 360.0 / COMPTES_PAR_TOUR                                        # [ia v3]

    def run(self):
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            os.sched_setaffinity(0, {m.CPU_MOTEUR})
        except (AttributeError, OSError):
            pass
        try:
            os.nice(-10)
        except (OSError, PermissionError):
            pass
        try:
            accels = [min(ca.reglages(n)["accel"] for n in self.noms) * MP] * 4     # [accel]
            for n in self.noms:
                accels[VOIE_ESP[n]] = ca.reglages(n)["accel"] * MP
            print("Accélérations (pas/s²) :", {n: accels[VOIE_ESP[n]] for n in self.noms})
            self.lien = LienMoteurs(min(accels), accels)
            self.axes = [AxeMulti(n, self.lien, self.facteur_vitesse) for n in self.noms]
            for a in self.axes:
                print("Référencement %s..." % a.nom)
                try:                                          # [demarrage]
                    a.referencer(self.arret)
                except RuntimeError as e:                     # [demarrage] 1 seul nouvel essai
                    if "jamais atteint" not in str(e):
                        raise
                    print("  %s : pas de fin de course, on renvoie les réglages à l'ESP32 et on réessaie..." % a.nom)
                    self.lien.esp.reglages(accel_pas_s2=min(accels), accels=accels)
                    time.sleep(0.2)
                    a.referencer(self.arret)
                self.controles[a.nom] = a.compter_jusquau_contact()
                if not a._degager(100 * MP):                  # [douceur] déjà au contact (lent) :
                    raise RuntimeError("%s : le fin de course ne se relâche pas." % a.nom)
                self.lien.zero(a.voie)                        # pas de 2e recherche rapide
                a.aller_a(a.centre(), v_max=400 * MP, arret=self.arret)
                print("  %s au centre (J1 y = %.0f mm)." % (a.nom, a.pas_vers_mm(a.pos)))
            if ROTATION_ACTIVE:                               # [rotation] puis le 0 de rotation
                for a in self.axes:
                    if a.nom not in ROTATION_BARRES:
                        continue
                    print("Rotation %s : recherche du 0 (capteur Hall)..." % a.nom)
                    zero = referencer_rotation(self.lien, a.nom, a.voie, self.arret)
                    self.lien.rot_zero[a.voie] = zero
                    if not MAINTIEN_ROTATION:
                        self.lien.rot_cible[a.voie] = None
            self._publier()
            self.pret.set()
            while not self.go.is_set():
                self._appliquer_rotation()                   # [frappes]
                self.lien.envoyer()
                if self.arret.wait(0.005):
                    return
            self._suivi()
            self._controle_final()
        except KeyboardInterrupt:
            pass
        except Exception as e:
            self.erreurs.put(str(e))
            self.pret.set()
            self.arret.set()
        finally:
            if self.lien is not None:
                if ROTATION_ACTIVE:                           # [rotation] retour à 0 avant de couper
                    try:
                        print("Rotation : retour des barres à 0...")
                        rotation_au_zero(self.lien, [a.voie for a in self.axes])
                    except Exception as e:
                        print("Rotation : retour à 0 impossible (%s)." % e)
                self.lien.fermer()
            if GPIO is not None:
                GPIO.cleanup()
            print("Moteurs : ESP32 arrêté, GPIO libérés.")

    def _controle_final(self):
        print("Contrôle des pas perdus (retour lent aux fins de course)...")
        for a in self.axes:
            ecart = a.compter_jusquau_contact() - self.controles[a.nom]
            if abs(ecart) <= 6 * MP:
                print("  %s : %+d pas, OK." % (a.nom, ecart))
            else:
                print("  ATTENTION %s : %+d pas (%+.0f mm) perdus pendant le jeu." % (a.nom, ecart, ecart / a.pas_par_mm))

    def _appliquer_rotation(self):
        """[frappes] Angles demandés par la vision -> cibles des moteurs DC (barres dont le 0 est connu)."""
        for k, a in enumerate(self.axes):
            v = a.voie
            if self.lien.rot_zero[v] is None:
                continue
            if self.lien.rot_bloquee[v]:                     # [reprise] bloquée : on réessaie après 2 s
                if time.monotonic() - self.lien.t_bloque[v] < ROT_REPRISE_S:
                    continue
                self.lien.rot_bloquee[v] = False
                self.lien.t_loin[v] = None
                print("Rotation %s : on réessaie." % a.nom)
            ang = self.rot_angle[k]
            if ang != ang:                                    # nan : roue libre
                self.lien.rot_cible[v] = None
                continue
            ang = max(-ANGLE_MAX_DEG, min(ANGLE_MAX_DEG, ang))
            self.lien.rot_cible[v] = self.lien.rot_zero[v] + SENS_AVANT.get(a.nom, 1) * ang * COMPTES_PAR_TOUR / 360.0
            self.lien.rot_pwm_max[v] = max(0, min(1000, self.rot_force[k]))

    def _suivi(self):
        suivis = [_Suivi(a, self.consignes[a.nom]) for a in self.axes]
        immobile_signale = False
        while not self.arret.is_set():
            maintenant = time.monotonic()
            vue = [s.lire_consigne(maintenant) for s in suivis]
            if any(vue):
                immobile_signale = False
            else:
                absence = maintenant - max(s.derniere_vue for s in suivis)
                if not immobile_signale and absence > m.DELAI_SANS_BALLE:
                    print("Pas de balle depuis 2 s : barres immobilisées (CF11).")
                    immobile_signale = True
                # recalage : une barre à la fois, seulement si toutes sont à l'arrêt
                if m.RECALAGE_AUTO and absence > m.RECALAGE_APRES and not self.pause.is_set() \
                        and all(s.cible_mvt is None and s.axe.v == 0.0 for s in suivis):
                    s = next((s for s in suivis if not s.recale), None)
                    if s is not None:
                        s.recale = True
                        ecart = s.axe.recaler(self._tir_en_cours, self.arret)
                        if ecart is None:
                            print("Recalage %s abandonné." % s.axe.nom)
                            for x in suivis:      # balle revenue : pas d'autre recalage
                                x.recale = True
                        else:
                            print("Recalage %s : %+d pas corrigés." % (s.axe.nom, ecart))
                        s.recaler_apres(s.axe.pos)
                        self._publier()
                        continue
            self._appliquer_rotation()                       # [frappes]
            for s in suivis:
                s.commander()
            self.lien.envoyer(force=any(s.urgent for s in suivis))   # tir : envoyé sans attendre
            self._publier()
            time.sleep(0.001)
