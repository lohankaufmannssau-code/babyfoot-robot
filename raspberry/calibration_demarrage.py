# ============================================================
# CALIBRATION_DEMARRAGE : photo du TERRAIN VIDE à chaque démarrage de main.py, AVANT le transfo.   [01/12]
#
# Les écrans guident :
# (une grande lettre par ligne, le texte monte en boucle)
#   1. « RETIRE LA BALLE, APPUIE »     -> appui court : on calibre  (appui long : on garde l'ancienne)
#   2. « BOUGE LES BARRES » + 15 s     -> bouge TOUTES les barres (translations, pieds levés/baissés) :
#                                         le transfo est coupé, elles bougent librement à la main
#   3. « ALLUME LE TRANSFO, APPUIE »   -> le programme continue (référencement des barres, menu)
# Même calcul que etalonner_fond.py (fond_terrain.npz). En plus : si la caméra a bougé, le cadre
# lumineux n'est plus au même endroit -> calibration_terrain.json est recalée toute seule.
# ============================================================
import json
import os
import shutil
import threading
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import broches
import detection_difference as dd
import interface as I
import vision

DUREE_S = 15.0


POLICE_GRANDE = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
MOT_PAR_MOT = False           # True : un mot à la fois, lettres empilées (T/E/S/T), qui change
                              # tout seul ; False : tout le message défile en continu
S_PAR_LETTRE = 0.35           # mot par mot : temps d'affichage d'un mot = 0,35 s par lettre (1,2 s mini)
PX_PAR_IMAGE = 5             # défilement : le texte monte de 5 px à chaque image (plus = plus rapide)
S_PAR_IMAGE = 0.01            # pause entre deux images (les écrans sont lents, c'est surtout eux qui limitent)
VERS_LE_HAUT = True           # True : les lettres montent (on lit de haut en bas) ; False : elles descendent
ECART_PX = 40                 # blanc entre deux passages du message
ZONE_CHIFFRE_PX = 30          # compte à rebours : zone fixe en bas de l'écran


def _sans_accents(texte):
    """É -> E, À -> A... (les accents obligeraient à prendre des lettres plus petites)."""
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFD", texte) if unicodedata.category(c) != "Mn")


def _police(taille):
    try:
        return ImageFont.truetype(POLICE_GRANDE, taille)
    except OSError:
        return I._police(taille)


class _Ecrans:
    """Une GRANDE lettre par ligne ; le message défile verticalement (fil séparé)."""

    def __init__(self):
        self.devs = []
        for port in (broches.I2C_ECRAN_ROBOT, broches.I2C_ECRAN_JOUEURS):
            try:
                self.devs.append(I.creer_ecran(port))
            except Exception as e:
                print("Écran bus %d : %s" % (port, e))
        self.larg = I.LARGEUR - I.DECALAGE_X            # largeur utile (30 px)
        d = ImageDraw.Draw(Image.new("1", (1, 1)))
        lettres = set(_sans_accents(RETIRE + BOUGE + TRANSFO + "CALCULOK").replace(" ", ""))
        for taille in range(40, 8, -1):                 # plus grande police où toutes les lettres tiennent
            self.pol = _police(taille)
            if max(d.textbbox((0, 0), c, font=self.pol)[2] - d.textbbox((0, 0), c, font=self.pol)[0]
                   for c in lettres) <= self.larg - 1:
                break
        b = d.textbbox((0, 0), "E", font=self.pol)
        self.pas = b[3] - b[1] + 5                      # hauteur d'une ligne (pas d'accents)
        self.decalage = 0                               # défilement : px déjà montés
        self.verrou = threading.Lock()
        self.bande, self.chiffre, self.t0 = None, None, time.monotonic()
        self.stop = threading.Event()
        self.fil = threading.Thread(target=self._boucle, daemon=True)
        self.fil.start()

    def _colonne(self, texte, pol=None):
        """Texte écrit en colonne : une lettre par ligne, centrée ; un espace = une ligne vide."""
        pol = pol or self.pol
        texte = _sans_accents(texte)
        d = ImageDraw.Draw(Image.new("1", (1, 1)))
        hauteurs = [self.pas for c in texte]
        img = Image.new("1", (self.larg, max(1, sum(hauteurs))), 0)
        dr = ImageDraw.Draw(img)
        y = 0
        for c, h in zip(texte, hauteurs):
            if c != " ":
                b = d.textbbox((0, 0), c, font=pol)
                dr.text(((self.larg - (b[2] - b[0])) // 2 - b[0], y + h - 2 - b[3]), c, font=pol, fill=255)
            y += h
        return img

    def _chiffre(self, texte):
        """Compte à rebours : chiffres côte à côte, le plus grand possible dans la zone du bas."""
        d = ImageDraw.Draw(Image.new("1", (1, 1)))
        for taille in range(30, 8, -1):
            pol = _police(taille)
            b = d.textbbox((0, 0), texte, font=pol)
            if b[2] - b[0] <= self.larg and b[3] - b[1] <= ZONE_CHIFFRE_PX - 4:
                break
        img = Image.new("1", (self.larg, ZONE_CHIFFRE_PX), 0)
        ImageDraw.Draw(img).text(((self.larg - (b[2] - b[0])) // 2 - b[0],
                                  (ZONE_CHIFFRE_PX - (b[3] - b[1])) // 2 + 1 - b[1]), texte, font=pol, fill=255)
        return img

    def _mot(self, mot, hauteur):
        """Un mot en colonne, lettres aussi grandes que possible dans largeur x hauteur."""
        d = ImageDraw.Draw(Image.new("1", (1, 1)))
        for taille in range(40, 6, -1):
            pol = _police(taille)
            b = d.textbbox((0, 0), "E", font=pol)
            pas = b[3] - b[1] + 3
            larg = max(d.textbbox((0, 0), c, font=pol)[2] - d.textbbox((0, 0), c, font=pol)[0] for c in mot)
            if larg <= self.larg - 1 and pas * len(mot) <= hauteur:
                break
        img = Image.new("1", (self.larg, hauteur), 0)
        dr = ImageDraw.Draw(img)
        y = (hauteur - pas * len(mot)) // 2
        for c in mot:
            b = d.textbbox((0, 0), c, font=pol)
            dr.text(((self.larg - (b[2] - b[0])) // 2 - b[0], y + pas - 2 - b[3]), c, font=pol, fill=255)
            y += pas
        return img

    def _mots(self, texte, hauteur):
        """[(image, durée)] : un écran par mot."""
        return [(self._mot(m, hauteur), max(1.2, S_PAR_LETTRE * len(m))) for m in _sans_accents(texte).split()]

    def message(self, texte, chiffre=None):
        """texte : défile (mot par mot ou en continu) ; chiffre : affiché fixe en bas."""
        with self.verrou:
            cle = (texte, chiffre is not None)
            if self.bande is None or cle != self.bande[0]:
                if MOT_PAR_MOT:
                    h = I.HAUTEUR - (ZONE_CHIFFRE_PX + 3 if chiffre is not None else 0)
                    self.bande = (cle, self._mots(texte, h))
                else:
                    self.bande = (cle, self._colonne(texte))
                self.t0 = time.monotonic()
                self.decalage = 0
            self.chiffre = None if chiffre is None else self._chiffre(chiffre)

    def _image(self):
        with self.verrou:
            if self.bande is None:
                return None
            bande, chiffre, t = self.bande[1], self.chiffre, time.monotonic() - self.t0
        H = I.HAUTEUR - (ZONE_CHIFFRE_PX + 3 if chiffre is not None else 0)    # hauteur qui défile
        col = Image.new("1", (self.larg, I.HAUTEUR), 0)
        if isinstance(bande, list):                     # mot par mot
            total = sum(du for _, du in bande) + (0.6 if len(bande) > 1 else 0)   # petit blanc en fin
            r = t % total
            for img_mot, du in bande:
                if r < du:
                    col.paste(img_mot, (0, 0))
                    break
                r -= du
        else:
            if bande.height <= H:                       # message court : centré, fixe
                col.paste(bande, (0, (H - bande.height) // 2))
            else:                                       # défilement fluide en boucle
                boucle = bande.height + ECART_PX
                y = self.decalage % boucle
                y0 = -y if VERS_LE_HAUT else y - bande.height
                for k in (-1, 0, 1):
                    col.paste(bande, (0, y0 + k * boucle))
                col.paste(Image.new("1", (self.larg, I.HAUTEUR - H), 0), (0, H))
        if chiffre is not None:
            ImageDraw.Draw(col).line((0, H + 1, self.larg - 1, H + 1), fill=255)   # trait de séparation
            col.paste(chiffre, (0, I.HAUTEUR - ZONE_CHIFFRE_PX))
        img = I.image_vide()
        img.paste(col, (I.DECALAGE_X, 0))
        return img.rotate(90, expand=True)

    def _envoyer(self, img):
        """Les 2 écrans sont sur 2 bus I2C différents : on leur envoie l'image EN MÊME TEMPS."""
        def un(dev):
            try:
                dev.display(img)
            except Exception:
                pass
        fils = [threading.Thread(target=un, args=(dev,)) for dev in self.devs[1:]]
        for f in fils:
            f.start()
        if self.devs:
            un(self.devs[0])
        for f in fils:
            f.join()

    def _boucle(self):
        avant = None
        while not self.stop.is_set():
            img = self._image()
            if img is not None and img.tobytes() != avant:    # on n'envoie que si ça change
                avant = img.tobytes()
                self._envoyer(img)
            self.decalage += PX_PAR_IMAGE
            time.sleep(S_PAR_IMAGE)

    def fermer(self):
        self.stop.set()
        self.fil.join(1.0)


RETIRE = "CALIB CAMERA RETIRE LA BALLE PUIS APPUIE"
BOUGE = "BOUGE LES BARRES"
TRANSFO = "ALLUME LE TRANSFO PUIS APPUIE"


def _attendre_appui(bouton, ecrans, texte):
    """-> 'court' ou 'long' (2 s)."""
    long_ = [False]
    bouton.when_held = lambda: long_.__setitem__(0, True)
    while bouton.is_pressed:                     # bouton encore appuyé d'avant : on attend qu'il soit lâché
        time.sleep(0.02)
    ecrans.message(texte)
    while not bouton.is_pressed:
        time.sleep(0.02)
    while bouton.is_pressed and not long_[0]:
        time.sleep(0.02)
    while bouton.is_pressed:
        time.sleep(0.02)
    return "long" if long_[0] else "court"


# ----- Recalage du TERRAIN (homographie H) si la caméra a bougé   [01/12]
# Intérieur du cadre lumineux mesuré le 25/11 (image 450x300) et sa position en mm sur le terrain.
# On retrouve ce cadre dans l'image du jour et on recalcule H : même repère en mm qu'avant,
# donc les calibrations des barres restent bonnes.
CADRE_REF_PX = (19, 51, 419, 268)                  # x0, y0, x1, y1
CADRE_MM = [[41.8, 59.8], [981.9, 42.1], [981.9, 547.6], [41.8, 565.8]]
ECART_MIN_PX = 2                                   # en dessous : on ne touche à rien (~5 mm)
ECART_MAX_PX = 150                                 # au-dessus : mesure douteuse, on ne touche à rien
ECHELLE_MIN = 0.55                                 # caméra montée : le terrain peut rapetisser jusque-là


def _interieur(gris):
    """Comme dd.zone_depuis_bande, mais cherche le cadre plus loin vers le centre
    (caméra montée plus haut : le terrain est plus petit dans l'image). None si introuvable."""
    h, w = gris.shape
    clair = gris > 200
    lig = clair[:, int(w * 0.3):int(w * 0.7)].mean(1)            # bandes du haut et du bas d'abord
    haut = [i for i in range(int(h * 0.4)) if lig[i] > 0.35]
    bas = [i for i in range(int(h * 0.6), h) if lig[i] > 0.35]
    if not (haut and bas):
        return None
    col = clair[max(haut):min(bas)].mean(0)                       # puis côtés, entre ces deux bandes
    gauche = [i for i in range(int(w * 0.3)) if col[i] > 0.5]
    droite = [i for i in range(int(w * 0.7), w) if col[i] > 0.5]
    if not (gauche and droite and haut and bas):
        return None
    z = np.zeros((h, w), np.uint8)
    z[max(haut) + 2:min(bas) - 2, max(gauche) + 2:min(droite) - 2] = 255
    return z


def _recaler_terrain(sombre):
    """-> texte pour le terminal. Modifie calibration_terrain.json seulement si le cadre a bougé."""
    z = _interieur(sombre)
    if z is None:
        return "cadre lumineux non trouvé : calibration du terrain gardée"
    ys, xs = np.nonzero(z)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    r0, s0, r1, s1 = CADRE_REF_PX
    kx, ky = (x1 - x0) / (r1 - r0), (y1 - y0) / (s1 - s0)
    if not (ECHELLE_MIN < kx < 1.15 and abs(ky / kx - 1) < 0.08):    # caméra montée : cadre plus petit,
        return "cadre de taille bizarre (%d x %d px) : calibration du terrain gardée" % (x1 - x0, y1 - y0)  # mêmes proportions
    with open(vision.FICHIER_TERRAIN, encoding="utf-8") as f:
        calib = json.load(f)
    deja = calib.get("cadre_px")                       # cadre utilisé pour la H actuelle
    if deja is not None and max(abs(a - b) for a, b in zip(deja, (x0, y0, x1, y1))) < ECART_MIN_PX:
        return "caméra pas bougée (cadre %s)" % [x0, y0, x1, y1]
    if deja is None:                                    # pas encore de cadre mémorisé avec cette grille :
        calib["cadre_px"] = [x0, y0, x1, y1]           # on le mémorise, sans toucher à la grille
        with open(vision.FICHIER_TERRAIN, "w", encoding="utf-8") as f:
            json.dump(calib, f, indent=4)
        os.sync()
        return "cadre lumineux mémorisé %s (grille inchangée)" % [x0, y0, x1, y1]
    ecart = max(abs(a - b) for a, b in zip(deja, (x0, y0, x1, y1)))
    if ecart > ECART_MAX_PX:
        return "cadre trop loin de l'original (%d px) : calibration du terrain gardée" % ecart
    k = 1.0 / (vision.ECHELLE_TRAITEMENT * dd.ECHELLE)     # image 450x300 -> 1800x1200

    def coins(c):
        a, b, c_, d = c
        return np.float32([[a * k, b * k], [c_ * k, b * k], [c_ * k, d * k], [a * k, d * k]])
    # correction RELATIVE : nouvelle image -> ancienne image, puis l'ancienne calibration (H actuelle).
    # Garde tout ce que la H actuelle sait (ex. calage sur les joueurs par caler_grille.py).
    T = cv2.getPerspectiveTransform(coins((x0, y0, x1, y1)), coins(deja))
    H = np.array(calib["H"], dtype=np.float64) @ T
    secours = vision.FICHIER_TERRAIN + ".avant_recalage"
    if not os.path.exists(secours):
        shutil.copyfile(vision.FICHIER_TERRAIN, secours)
    shutil.copyfile(vision.FICHIER_TERRAIN, vision.FICHIER_TERRAIN + ".precedent")
    calib["H"] = H.tolist()
    calib["cadre_px"] = [x0, y0, x1, y1]
    with open(vision.FICHIER_TERRAIN, "w", encoding="utf-8") as f:
        json.dump(calib, f, indent=4)
    os.sync()
    return "CAMÉRA BOUGÉE : cadre %s (avant %s) -> terrain recalé (calibration_terrain.json)" % (
        [x0, y0, x1, y1], list(deja))


def _calculer(picam2, ecrans, expo):
    E = vision.ECHELLE_TRAITEMENT
    pile, gris, n, t0 = [], [], 0, time.monotonic()
    while True:
        reste = DUREE_S - (time.monotonic() - t0)
        if reste <= 0:
            break
        img = picam2.capture_array()
        petit = cv2.resize(img, None, fx=E, fy=E, interpolation=cv2.INTER_AREA)
        n += 1
        if n % 2 == 0:
            b_, g_ = dd.preparer(petit)
            pile.append(b_)
            gris.append(g_)
        ecrans.message(BOUGE, "%d" % int(reste + 0.99))
    ecrans.message("CALCUL")
    ref = np.percentile(np.stack(pile), 97, axis=0).astype(np.float32)
    gris = np.stack(gris)
    sombre = np.percentile(gris, 3, axis=0).astype(np.float32)
    print("Calibration caméra : " + _recaler_terrain(sombre))
    interieur = _interieur(np.median(gris, axis=0))
    if interieur is None:
        print("Calibration caméra : cadre lumineux non trouvé -> zone prise dans la calibration du terrain.")
        H, H_INV, (TW, TH) = vision.charger_calibration()
        m = vision.MARGE_TERRAIN_MM
        coins = [vision.mm_vers_pixel(H_INV, X, Y) for X, Y in ((m, m), (TW - m, m), (TW - m, TH - m), (m, TH - m))]
        interieur = np.zeros(ref.shape, np.uint8)
        k = E * dd.ECHELLE
        cv2.fillPoly(interieur, [np.array([[int(px * k), int(py * k)] for px, py in coins], np.int32)], 255)
    zone, bord, bande = dd.zones(interieur, sombre)
    np.savez_compressed(dd.FICHIER_FOND, ref=ref, zone=zone, sombre=sombre, bord=bord, bande=bande, expo=expo)
    print("Calibration caméra : terrain vide enregistré (%d images)." % len(pile))


def calibrer():
    """À appeler au tout début de main.py, AVANT le processus moteurs (transfo encore coupé).
    Tourne dans un PROCESSUS À PART : quand il se termine, bouton, bande LED, écrans et caméra sont
    forcément tous libérés (sinon le processus moteurs, lancé juste après, en hérite -> « GPIO busy »)."""
    import multiprocessing as mp
    p = mp.get_context("fork").Process(target=_calibrer, name="calibration")
    p.start()
    try:
        p.join()
    except KeyboardInterrupt:
        p.terminate()
        p.join(3)
        raise
    if p.exitcode != 0:
        print("Calibration caméra : problème (code %s) -> on continue avec l'ancien terrain vide." % p.exitcode)


def _calibrer():
    from gpiozero import Button
    import lumiere
    ecrans = _Ecrans()
    bouton = Button(broches.BOUTON, pull_up=True, bounce_time=0.05, hold_time=I.DUREE_APPUI_LONG)
    led = lumiere.Lumiere()
    led.fixe()                                   # éclairage comme en jeu
    picam2 = None
    try:
        if _attendre_appui(bouton, ecrans, RETIRE) == "long":
            print("Calibration caméra : passée (appui long), on garde l'ancien terrain vide.")
        else:
            r = vision.charger_reglages()
            expo = r["exposition"] if r["exposition"] <= 8000 else 6000
            picam2 = vision.ouvrir_camera(expo)
            print("Calibration caméra : bouge toutes les barres pendant %d s..." % DUREE_S)
            _calculer(picam2, ecrans, expo)
        _attendre_appui(bouton, ecrans, TRANSFO)
        ecrans.message("OK")
        time.sleep(0.5)
    finally:
        if picam2 is not None:
            try:
                picam2.stop()
                picam2.close()
            except Exception:
                pass
        ecrans.fermer()
        led.eteindre()
        bouton.close()
        try:                                     # libère vraiment les GPIO (menu)
            from gpiozero import Device
            if Device.pin_factory is not None:
                Device.pin_factory.close()
        except Exception:
            pass
