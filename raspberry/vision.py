# ============================================================
# VISION : détection de la balle — tourne dans le PROCESSUS PRINCIPAL
# (le moteur tourne dans son propre processus, voir moteur.py).
#
# Chaîne de filtrage de la consigne envoyée au moteur :
#   1. position balle lissée (FILTRE)
#   2. TIR : trajectoire (direction seule) tracée sur les points APRÈS le départ
#      du tir -> point d'impact sur la ligne du gardien, envoyé en URGENT
#   3. sinon (balle lente / immobile) : le gardien se place en face d'elle,
#      avec hystérésis SEUIL_CONSIGNE_MM (quelques mm ne font pas bouger la barre)
# ============================================================
import os
import time
import json
import cv2
import numpy as np
from collections import deque
import threading                                      # [fps]
from picamera2 import Picamera2
from adversaires import DetecteurAdversaires          # [adversaires]
import detection_difference                             # [diff]
from suivi_balle import SuiviBalle                    # [suivi2]

DOSSIER = os.path.dirname(os.path.abspath(__file__))
FICHIER_REGLAGES = os.path.join(DOSSIER, "reglages_balle.json")
FICHIER_TERRAIN = os.path.join(DOSSIER, "calibration_terrain.json")
FICHIER_PLOTS = os.path.join(DOSSIER, "plots_terrain.json")

# ---------- Caméra ----------
LARGEUR, HAUTEUR = 1800, 1200        # taille de l'image (la calibration H est dans ce repère)
MODE_CAPTEUR = (2304, 1296)          # Camera Module 3 Wide : mode plein champ ~56 img/s
FPS_CIBLE = 56
ECHELLE_TRAITEMENT = 0.5             # détection sur une image réduite (0.5 = 4x moins de pixels)
AFFICHAGE = True                    # True = fenêtres caméra/masque/réglages (pour régler)
if not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):   # [demarrage] pas d'écran
    AFFICHAGE = False
AFFICHER_UNE_IMAGE_SUR = 2           # si AFFICHAGE : 1 image sur N (l'affichage coûte cher)
ADVERSAIRES = False                   # [adversaires] détecter aussi les barres adverses
ADV_UNE_IMAGE_SUR = 2                # [adversaires] 1 image sur N (~20 ms de calcul par passage)
JOURNAL = True                       # enregistre chaque image dans journal.csv (diagnostic)
FICHIER_JOURNAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "journal.csv")
EXPO_MIN = 200
EXPO_MAX = 20000
AIRE_MIN = 150
PAS_GRILLE_MM = 50
MARGE_TERRAIN_MM = 8         # [film] on ignore cette bande le long des bords du terrain
RONDEUR_MIN = 0.55           # [film] 1 = cercle parfait ; les pieds flous / bords sont bien moins ronds
TAILLE_MIN_BORD, RONDEUR_MIN_BORD = 0.2, 0.5   # [bord] balle coupée par le bord du terrain
TAILLE_MIN, TAILLE_MAX = 0.35, 2.5   # [film] aire de la tache / aire attendue d'une balle de 35 mm

# ---------- Filtrage / prédiction ----------
HISTORIQUE = 6               # images gardées (affichage de la vitesse, trajectoire)
FILTRE = 0.3                 # lissage position balle en suivi (0 = figé, 1 = brut)
FILTRE_PREDICTION = 0.8      # lissage du point d'impact prédit (1 = aucun lissage)
# Trajectoire (on trace la DIRECTION du tir, sur les points APRÈS son départ) :
V_MIN_TIR = 220.0            # mm/s vers le but (~4 mm/image) pour compter comme "tir"
V_TIR_FRANC = 560.0          # mm/s (~10 mm/image) : au-delà, 2 images suffisent (sinon 3)
RAPPORT_ACCEL = 0.5          # points plus lents que 50 % du dernier = avant le tir -> exclus
N_POINTS_TRAJ = 4            # nb max de points pour tracer la droite
PERTE_MAX = 3                # images sans balle tolérées (flou pendant un tir) avant remise à zéro
# Placement quand la balle n'est pas tirée :
#   1.0 = entre la balle et le centre du but (comme un vrai gardien : moins de chemin sur un tir)
#   0.0 = en face de la balle
PLACEMENT_ANGLE = 1.0
X_LIGNE_BUT = 0.0            # mm : X de la ligne de but (côté gardien)
HORIZON_PREDICTION = 1.0     # s : longueur de la trajectoire dessinée (affichage)
SEUIL_CONSIGNE_MM = 5.0      # hystérésis (le moteur filtre aussi : seuil de démarrage + lissage)
X_GARDIEN_DEFAUT = 37.0      # mm, si plots_terrain.json absent


def charger_reglages():
    reglages = {
        "exposition": 5000,
        "h_min": 90, "h_max": 135,
        "s_min": 40, "s_max": 255,
        "v_min": 25, "v_max": 255,
        "sombre": 0,
        "neon": 0,
    }
    if os.path.exists(FICHIER_REGLAGES):
        with open(FICHIER_REGLAGES, "r") as f:
            reglages.update(json.load(f))
        print("Réglages précédents chargés.")
    else:
        print("Pas de fichier de réglages : valeurs par défaut.")
    reglages["exposition"] = max(EXPO_MIN, min(int(reglages["exposition"]), EXPO_MAX))
    return reglages


def charger_calibration():
    if not os.path.exists(FICHIER_TERRAIN):
        raise FileNotFoundError(f"Calibration introuvable : {FICHIER_TERRAIN}")
    with open(FICHIER_TERRAIN, "r") as f:
        calib = json.load(f)
    H = np.array(calib["H"], dtype=np.float64)
    return H, np.linalg.inv(H), calib["terrain_mm"]


def charger_x_gardien():
    """Ligne du gardien : calibration visuelle d'abord, sinon plots_terrain.json."""
    try:
        with open(os.path.join(DOSSIER, "calibration_gardien.json"), "r") as f:
            return float(json.load(f)["x_gardien"])
    except (OSError, ValueError, KeyError):
        pass
    try:
        with open(FICHIER_PLOTS, "r") as f:
            pts = json.load(f)["plots"]["gardien"]
        return sum(p[0] for p in pts) / len(pts)
    except (OSError, ValueError, KeyError, ZeroDivisionError):
        return X_GARDIEN_DEFAUT


def charger_centre_but(largeur):
    """Centre de la zone couverte par le gardien (calibration), sinon milieu du terrain."""
    try:
        with open(os.path.join(DOSSIER, "calibration_gardien.json"), "r") as f:
            c = json.load(f)
        return (float(c["y_min"]) + float(c["y_max"])) / 2
    except (OSError, ValueError, KeyError):
        return largeur / 2


def pixel_vers_mm(H, x, y):
    p = H @ np.array([x, y, 1.0])
    return p[0] / p[2], p[1] / p[2]


def mm_vers_pixel(H_INV, X, Y):
    p = H_INV @ np.array([X, Y, 1.0])
    return int(p[0] / p[2]), int(p[1] / p[2])


def calculer_grille(H_INV, terrain_w, terrain_h):
    """Calculée UNE fois (avant : recalculée à chaque image)."""
    lignes, textes = [], []
    for X in range(0, terrain_w + 1, PAS_GRILLE_MM):
        p1, p2 = mm_vers_pixel(H_INV, X, 0), mm_vers_pixel(H_INV, X, terrain_h)
        lignes.append((p1, p2, (80, 80, 80), 1))
        textes.append((str(X), (p1[0] + 2, p1[1] + 14)))
    for Y in range(0, terrain_h + 1, PAS_GRILLE_MM):
        p1, p2 = mm_vers_pixel(H_INV, 0, Y), mm_vers_pixel(H_INV, terrain_w, Y)
        lignes.append((p1, p2, (80, 80, 80), 1))
        textes.append((str(Y), (p1[0] + 2, p1[1] - 2)))
    o = mm_vers_pixel(H_INV, 0, 0)
    lignes.append((o, mm_vers_pixel(H_INV, terrain_w, 0), (0, 255, 255), 2))
    lignes.append((o, mm_vers_pixel(H_INV, 0, terrain_h), (0, 255, 255), 2))
    return lignes, textes


def dessiner_grille(img, grille):
    lignes, textes = grille
    for p1, p2, couleur, ep in lignes:
        cv2.line(img, p1, p2, couleur, ep)
    for txt, pos in textes:
        cv2.putText(img, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)


def calculer_vitesse(points):
    """Vitesse (mm/s) par moindres carrés : bien moins sensible au bruit que 2 points."""
    if len(points) < 3:
        return None
    pts = np.array(points)
    t = pts[:, 0] - pts[-1, 0]
    if t[-1] - t[0] <= 0:
        return None
    vX = np.polyfit(t, pts[:, 1], 1)[0]
    vY = np.polyfit(t, pts[:, 2], 1)[0]
    return vX, vY


def predire_y_gardien(points, x_gardien, largeur):
    """
    Point d'impact sur la ligne du gardien à partir de la TRAJECTOIRE seule.
    points : historique [(t, X, Y), ...], le plus récent à la fin (trous possibles).
    On remonte depuis le point le plus récent tant que la balle avançait vite vers
    le but : les positions d'AVANT le tir (immobile ou lente) sont exclues.
    Retourne y_impact (rebonds compris) ou None si pas de tir vers le but.
    """
    if len(points) < 2 or points[-1][1] <= x_gardien:
        return None
    segment = [points[-1]]
    v_ref = None                                       # vitesse vers le but la plus récente
    for p in reversed(points[:-1]):
        q = segment[0]
        dt = q[0] - p[0]
        if dt <= 0:
            break
        vx = (p[1] - q[1]) / dt                        # > 0 : la balle avance vers le but
        if vx < V_MIN_TIR:
            break
        if v_ref is None:
            v_ref = vx
        elif vx < RAPPORT_ACCEL * v_ref:
            break                                      # point d'avant le tir : on s'arrête
        segment.insert(0, p)
        if len(segment) >= N_POINTS_TRAJ:
            break
    if len(segment) < 2:
        return None
    if len(segment) == 2 and v_ref < V_TIR_FRANC:
        return None                                    # mouvement faible : on attend une 3e image
    Xs = np.array([p[1] for p in segment])
    Ys = np.array([p[2] for p in segment])
    pente = np.polyfit(Xs, Ys, 1)[0]                   # dY/dX : direction de la trajectoire
    y = Ys[-1] + pente * (x_gardien - Xs[-1])
    y = y % (2 * largeur)                              # "dépliage" des rebonds sur les bandes
    return 2 * largeur - y if y > largeur else y


class FiltreConsigne:
    """Transforme les mesures brutes en une consigne stable pour le moteur."""

    def __init__(self, x_gardien, largeur, y_centre=None, placement=None):
        self.x_gardien = x_gardien
        self.placement = PLACEMENT_ANGLE if placement is None else placement   # [4 barres]
        self.largeur = largeur
        self.y_centre = largeur / 2 if y_centre is None else y_centre
        self.y_lisse = None
        self.pred_lisse = None
        self.consigne = None
        self.mode = "-"

    def reset(self):
        self.y_lisse = None
        self.pred_lisse = None

    def mettre_a_jour(self, X, Y, points):
        """Retourne (consigne_mm, urgent). urgent = tir vers le but détecté."""
        self.y_lisse = Y if self.y_lisse is None else FILTRE * Y + (1 - FILTRE) * self.y_lisse

        pred = predire_y_gardien(points, self.x_gardien, self.largeur)
        if pred is not None:
            self.pred_lisse = pred if self.pred_lisse is None else \
                FILTRE_PREDICTION * pred + (1 - FILTRE_PREDICTION) * self.pred_lisse
            brute = self.pred_lisse
            self.mode = "TIR -> impact"
        else:
            self.pred_lisse = None
            brute = self.y_lisse
            self.mode = "suivi"
            if self.placement > 0 and X > self.x_gardien + 20:
                # Gardien sur la droite balle -> centre du but, à hauteur de sa ligne
                k = (self.x_gardien - X_LIGNE_BUT) / (X - X_LIGNE_BUT)
                y_angle = self.y_centre + (self.y_lisse - self.y_centre) * k
                brute = self.placement * y_angle + (1 - self.placement) * self.y_lisse
                self.mode = "placement"

        urgent = pred is not None
        if urgent:
            self.consigne = brute            # tir : pas d'hystérésis, chaque mm compte
        elif self.consigne is None or abs(brute - self.consigne) > SEUIL_CONSIGNE_MM:
            self.consigne = brute            # suivi : petits mouvements ignorés
        return self.consigne, urgent


class FilAdversaires(threading.Thread):                       # [fps]
    """Détection des adversaires dans un fil à part : la boucle balle ne l'attend plus."""
    def __init__(self, adv, sortie):
        super().__init__(daemon=True)
        self.adv, self.sortie = adv, sortie
        self.entree, self.verrou, self.evt = None, threading.Lock(), threading.Event()

    def proposer(self, petit, balle, t):          # dernière image seulement (les anciennes sont sautées)
        with self.verrou:
            self.entree = (petit, balle, t)
        self.evt.set()

    def run(self):
        while True:
            self.evt.wait()
            self.evt.clear()
            with self.verrou:
                e, self.entree = self.entree, None
            if e is not None:
                res = self.adv.mettre_a_jour(*e)
                if self.sortie is not None:
                    self.sortie.update(res)


BARRE_MM = 14.0              # [barres] tache à moins de ça d'une ligne de barre = peut-être un pied
COULEUR_MIN_SUR_BARRE = 0.4  # [barres] ... alors au moins 40 % de la tache doit avoir la couleur de la balle
SUIVI_PERTE_S = 0.5          # [suivi] balle perdue depuis moins que ça : on la cherche près de sa position
SUIVI_FENETRE_MM = 70.0
SUIVI_RAYON_MIN = 0.6        # [suivi] disque trouvé >= 60 % du rayon de la balle


def lignes_des_barres():
    """[barres] X (mm) de toutes les barres (les nôtres + les adverses)."""
    xs = []
    try:
        import adversaires as _adv
        xs += [b[0] for b in _adv.BARRES.values()]
    except Exception:
        pass
    try:
        import config_axes as _ca
        for n in ("defense", "milieu", "attaque"):
            c = _ca.calibration(n)
            if c and c.get("x_ligne"):
                xs.append(float(c["x_ligne"]))
    except Exception:
        pass
    xs.append(charger_x_gardien())
    return xs


def chercher_pres(masque, derniere, H_INV, E, aire_balle):
    """[suivi] Plus grand disque du masque près de la dernière position connue -> contour, ou None."""
    r = float(np.sqrt(aire_balle / np.pi))
    px, py = mm_vers_pixel(H_INV, derniere[1], derniere[2])
    px, py = int(px * E), int(py * E)
    d = int(SUIVI_FENETRE_MM / 17.5 * r)
    h, w = masque.shape
    x0, y0, x1, y1 = max(0, px - d), max(0, py - d), min(w, px + d), min(h, py + d)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    dist = cv2.distanceTransform(masque[y0:y1, x0:x1], cv2.DIST_L2, 5)
    _, vmax, _, (mx, my) = cv2.minMaxLoc(dist)
    if vmax < SUIVI_RAYON_MIN * r:
        return None
    return cv2.ellipse2Poly((x0 + mx, y0 + my), (int(r), int(r)), 0, 0, 360, 20).reshape(-1, 1, 2)


def rien(x):
    pass


def ouvrir_camera(exposition):
    """Caméra en mode capteur rapide si possible, sinon configuration d'origine."""
    picam2 = Picamera2()
    try:
        config = picam2.create_video_configuration(
            main={"size": (LARGEUR, HAUTEUR), "format": "RGB888"},
            sensor={"output_size": MODE_CAPTEUR},
            controls={"FrameRate": FPS_CIBLE},
            buffer_count=4, queue=False)
        picam2.configure(config)
    except Exception as e:
        print(f"Mode capteur rapide impossible ({e}) -> configuration d'origine.")
        config = picam2.create_video_configuration(
            main={"size": (LARGEUR, HAUTEUR), "format": "RGB888"}, buffer_count=4)
        picam2.configure(config)
    print("Capteur caméra :", picam2.camera_configuration().get("sensor"))
    picam2.start()
    time.sleep(2)
    picam2.set_controls({"AeEnable": False, "ExposureTime": exposition})
    _f = os.path.join(DOSSIER, "reglages_camera.json")                     # [image] mise au point + gain
    if os.path.exists(_f):
        with open(_f) as _h:
            _r = json.load(_h)
        _c = {}
        if _r.get("lentille") is not None:
            _c.update({"AfMode": 0, "LensPosition": float(_r["lentille"])})
        if _r.get("gain"):
            _c["AnalogueGain"] = float(_r["gain"])
        if _c:
            picam2.set_controls(_c)
            print("Caméra : mise au point %s, gain %s (reglages_camera.json)" % (_r.get("lentille"), _r.get("gain")))
    return picam2


def run(consigne=None, arret=None, position_gardien=None, barres=None, adversaires=None, pilote=None,
        attendre=None, pieds=None):
    """
    Boucle de vision (processus principal).
    consigne : moteur.Consigne partagée avec le moteur (None = vision seule).
    arret    : Event, mis à 1 quand on quitte (touche q / Échap).
    position_gardien : fonction -> y (mm) où le MOTEUR pense être (point bleu).
    barres   : liste de strategie.Barre (4 barres) ou None (gardien seul).
    adversaires : dict rempli à chaque mesure avec l'état des barres adverses
                  (voir adversaires.py), ou None.                      # [adversaires]
    pilote   : fonction appelée à chaque image : pilote((X, Y) ou None, historique, adversaires)
               (l'IA, voir ia_reelle.py), ou None.                   # [ia]
    """
    reglages = charger_reglages()
    H, H_INV, (TERRAIN_W, TERRAIN_H) = charger_calibration()
    X_GARDIEN = charger_x_gardien()
    grille = calculer_grille(H_INV, TERRAIN_W, TERRAIN_H)
    filtre = FiltreConsigne(X_GARDIEN, TERRAIN_H, charger_centre_but(TERRAIN_H))
    picam2 = ouvrir_camera(reglages["exposition"])
    if attendre is not None:                 # [decompte] caméra prête pendant le 3-2-1, on démarre à « GO »
        attendre()

    if AFFICHAGE:
        cv2.namedWindow("Detection balle", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Detection balle", 900, 600)
        cv2.namedWindow("Masque", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Masque", 900, 600)
        cv2.namedWindow("Reglages", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Reglages", 500, 400)
        cv2.createTrackbar("Exposition /100", "Reglages", reglages["exposition"] // 100, EXPO_MAX // 100, rien)
        cv2.createTrackbar("H min", "Reglages", reglages["h_min"], 179, rien)
        cv2.createTrackbar("H max", "Reglages", reglages["h_max"], 179, rien)
        cv2.createTrackbar("S min", "Reglages", reglages["s_min"], 255, rien)
        cv2.createTrackbar("S max", "Reglages", reglages["s_max"], 255, rien)
        cv2.createTrackbar("V min", "Reglages", reglages["v_min"], 255, rien)
        cv2.createTrackbar("V max", "Reglages", reglages["v_max"], 255, rien)
        cv2.createTrackbar("Sombre %", "Reglages", reglages["sombre"], 100, rien)   # [led] 0 = arrêt
        cv2.createTrackbar("Neon seuil", "Reglages", reglages["neon"], 255, rien)   # [neon] 0 = sombre partout
        cv2.createTrackbar("Enregistrer reglages", "Reglages", 0, 1, rien)
    else:
        print("Vision lancée SANS affichage (AFFICHAGE = False). Ctrl+C pour arrêter.")

    E = ECHELLE_TRAITEMENT
    aire_min = AIRE_MIN * E * E
    historique = deque(maxlen=HISTORIQUE)
    noyau = np.ones((3, 3), np.uint8)
    adv = DetecteurAdversaires(H_INV, TERRAIN_W, TERRAIN_H, E) if ADVERSAIRES else None   # [adversaires]
    if adv is not None and not adv.actif:
        adv = None
    fil_adv = FilAdversaires(adv, adversaires) if adv is not None else None   # [fps]
    if fil_adv is not None:
        fil_adv.start()
    zone_terrain = None                                              # [film]
    zone_interieur = None                                            # [bord]
    cx0, cy0 = mm_vers_pixel(H_INV, TERRAIN_W / 2, TERRAIN_H / 2)   # [film]
    cx1, cy1 = mm_vers_pixel(H_INV, TERRAIN_W / 2 + 17.5, TERRAIN_H / 2)
    aire_balle = np.pi * (np.hypot(cx1 - cx0, cy1 - cy0) * E) ** 2  # [film] aire attendue (image réduite)
    taille_fond = int(3 * 2 * np.sqrt(aire_balle / np.pi)) | 1     # [led] voisinage ~3 balles
    _d_neon = int(2.5 * 2 * np.sqrt(aire_balle / np.pi)) | 1        # [neon] zone autour d'un néon
    noyau_neon = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_d_neon, _d_neon))
    d_ouv = max(3, int(0.35 * 2 * np.sqrt(aire_balle / np.pi)) | 1)   # [film] ~1/3 du diametre de la balle
    noyau_ouv = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d_ouv, d_ouv))   # coupe les queues fines (barres)

    def rondeur(c):                                                  # [film]
        p = cv2.arcLength(c, True)
        return 4 * np.pi * cv2.contourArea(c) / (p * p) if p > 0 else 0.0

    xs_barres = lignes_des_barres()                                  # [barres]
    t_vraie = 0.0                                                    # [suivi] dernière VRAIE détection

    def sur_une_barre(c):                                            # [barres] pied pris pour la balle ?
        mo = cv2.moments(c)
        if mo["m00"] <= 0:
            return False
        X_, _ = pixel_vers_mm(H, mo["m10"] / mo["m00"] / E, mo["m01"] / mo["m00"] / E)
        if min(abs(X_ - xb) for xb in xs_barres) > BARRE_MM:
            return False
        x, y, w, h = cv2.boundingRect(c)
        dedans = np.zeros((h, w), np.uint8)
        cv2.drawContours(dedans, [c - [x, y]], -1, 255, -1)
        n = cv2.countNonZero(dedans)
        coul = cv2.countNonZero(cv2.bitwise_and(dedans, masque_couleur[y:y + h, x:x + w]))
        return n == 0 or coul / n < COULEUR_MIN_SUR_BARRE

    def balle_possible(c):                                           # [bord]
        a = cv2.contourArea(c) / aire_balle
        if sur_une_barre(c):                                         # [barres]
            return False
        pts = c[:, 0, :]
        if np.any(zone_interieur[pts[:, 1], pts[:, 0]] == 0):       # tache coupée par le bord : critères souples
            return TAILLE_MIN_BORD <= a <= TAILLE_MAX and rondeur(c) >= RONDEUR_MIN_BORD
        return TAILLE_MIN <= a <= TAILLE_MAX and rondeur(c) >= RONDEUR_MIN
    suivi = SuiviBalle(pixel_vers_mm, H, E, aire_balle, rondeur, pieds)   # [suivi2]
    diff = detection_difference.DetecteurDifference.charger(np.sqrt(aire_balle / np.pi))   # [diff] None = curseurs couleur
    expo_appliquee = reglages["exposition"]
    t_fps, n_fps, fps = time.monotonic(), 0, 0.0
    n_image = 0
    h_min, h_max = reglages["h_min"], reglages["h_max"]
    s_min, s_max = reglages["s_min"], reglages["s_max"]
    v_min, v_max = reglages["v_min"], reglages["v_max"]
    sombre = reglages["sombre"]                                     # [led]
    neon = reglages["neon"]                                         # [neon]
    exposition_active = expo_appliquee
    journal = []                     # (t, vue, X, Y, aire, urgent, consigne, y_moteur)
    perdues = 0                      # images consécutives sans balle
    t_debut = time.monotonic()

    try:
        while arret is None or not arret.is_set():
            image = picam2.capture_array()
            n_image += 1
            afficher = (n_image % AFFICHER_UNE_IMAGE_SUR == 0)

            # ---------- DÉTECTION (sur image réduite) ----------
            petit = cv2.resize(image, None, fx=E, fy=E, interpolation=cv2.INTER_AREA)
            if diff is not None:                 # [diff] balle = différence avec le terrain vide
                masque = diff.masque(petit)
                masque_couleur = masque  # [diff] le disque = la balle (test barres)
            else:
                hsv = cv2.cvtColor(petit, cv2.COLOR_RGB2HSV)
                masque = cv2.inRange(hsv, np.array([h_min, s_min, v_min]),
                                     np.array([h_max, s_max, v_max]))
                masque_couleur = masque.copy()       # [barres] couleur seule, avant le « sombre »
                if sombre > 0:                       # [led] + tout ce qui est plus sombre que « sombre » % de son voisinage
                    gris = cv2.cvtColor(petit, cv2.COLOR_RGB2GRAY).astype(np.uint16)
                    fond = cv2.blur(gris, (taille_fond, taille_fond))
                    m_sombre = ((gris * 100) < (fond * sombre)).astype(np.uint8) * 255
                    if neon > 0:                     # [neon] silhouette sombre seulement autour des néons
                        zone_neon = cv2.dilate((gris >= neon).astype(np.uint8) * 255, noyau_neon)
                        m_sombre &= zone_neon
                    masque |= m_sombre
                masque = cv2.morphologyEx(masque, cv2.MORPH_OPEN, noyau_ouv)
                masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, noyau)
            if zone_terrain is None or zone_terrain.shape != masque.shape:          # [film]
                m = MARGE_TERRAIN_MM
                coins = [mm_vers_pixel(H_INV, X_, Y_) for X_, Y_ in
                         ((m, m), (TERRAIN_W - m, m), (TERRAIN_W - m, TERRAIN_H - m), (m, TERRAIN_H - m))]
                zone_terrain = np.zeros(masque.shape, np.uint8)
                cv2.fillPoly(zone_terrain, [np.array([[int(px * E), int(py * E)] for px, py in coins], np.int32)], 255)
                zone_interieur = cv2.erode(zone_terrain, np.ones((7, 7), np.uint8))   # [bord]
            masque = cv2.bitwise_and(masque, zone_terrain)                          # [film] bords ignorés
            contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = [c for c in contours if cv2.contourArea(c) >= aire_min]
            contours = [c for c in contours if balle_possible(c)]                   # [film] + [bord]

            if contours:
                t_vraie = time.monotonic()
            elif historique and time.monotonic() - t_vraie < SUIVI_PERTE_S:
                c_ = chercher_pres(masque, historique[-1], H_INV, E, aire_balle)   # [suivi] collée à une barre
                if c_ is not None:
                    contours = [c_]
            if diff is None:                     # [diff] le détecteur suit déjà la balle
                contours = suivi.choisir(contours, time.monotonic())        # [suivi2] la balle, pas un pied
            balle = None
            if contours:
                contour = max(contours, key=rondeur)                                # [film] la plus ronde
                (xs, ys), rs = cv2.minEnclosingCircle(contour)
                x, y, rayon = xs / E, ys / E, rs / E          # retour au repère 1800x1200
                if rayon > 5:
                    X, Y = pixel_vers_mm(H, x, y)
                    historique.append((time.monotonic(), X, Y))
                    pts = list(historique)
                    y_consigne, urgent = filtre.mettre_a_jour(X, Y, pts)   # trajectoire seule
                    vitesse = calculer_vitesse(pts) if AFFICHAGE else None  # affichage uniquement
                    if consigne is not None:
                        consigne.publier(y_consigne, urgent)   # envoyé AVANT tout affichage
                    for b in (barres or []):                   # [4 barres]
                        b.mettre_a_jour(X, Y, pts)
                    balle = (x, y, rayon, X, Y, vitesse, y_consigne)

            if balle is None:
                perdues += 1
                if perdues > PERTE_MAX:  # balle vraiment perdue : on repart de zéro
                    historique.clear()
                    filtre.reset()
                    for b in (barres or []):                   # [4 barres]
                        b.filtre.reset()
                # sinon (flou pendant un tir) : on garde la trajectoire, et le moteur
                # continue vers la dernière consigne envoyée
            else:
                perdues = 0

            if fil_adv is not None:                                                # [fps] calcul en parallèle
                fil_adv.proposer(petit, (balle[3], balle[4]) if balle is not None else None,
                                 time.monotonic())

            if pilote is not None:                                                 # [ia]
                pilote((balle[3], balle[4]) if balle is not None else None, list(historique), adversaires)

            if JOURNAL:
                y_mot = position_gardien() if position_gardien is not None else None
                if balle is not None:
                    journal.append((time.monotonic() - t_debut, 1, balle[3], balle[4],
                                    cv2.contourArea(contour) / (E * E), int(urgent), balle[6], y_mot))
                else:
                    aire_max = max((cv2.contourArea(c) for c in contours), default=0) / (E * E)
                    journal.append((time.monotonic() - t_debut, 0, None, None, aire_max, 0, None, y_mot))

            n_fps += 1
            if time.monotonic() - t_fps >= 2.0:
                fps = n_fps / (time.monotonic() - t_fps)
                t_fps, n_fps = time.monotonic(), 0
                if not AFFICHAGE:
                    etat = f"balle y = {balle[4]:.0f} mm [{filtre.mode}]" if balle else "pas de balle"
                    print(f"{fps:.0f} img/s   {etat}" + ("   |  " + adv.resume() if adv else ""))   # [adversaires]

            if not (AFFICHAGE and afficher):
                continue

            # ---------- RÉGLAGES (lus une image sur N) ----------
            exposition_active = cv2.getTrackbarPos("Exposition /100", "Reglages") * 100
            if exposition_active >= EXPO_MIN and exposition_active != expo_appliquee:
                picam2.set_controls({"ExposureTime": exposition_active})
                expo_appliquee = exposition_active
            h_min = cv2.getTrackbarPos("H min", "Reglages")
            h_max = cv2.getTrackbarPos("H max", "Reglages")
            s_min = cv2.getTrackbarPos("S min", "Reglages")
            s_max = cv2.getTrackbarPos("S max", "Reglages")
            v_min = cv2.getTrackbarPos("V min", "Reglages")
            v_max = cv2.getTrackbarPos("V max", "Reglages")
            sombre = cv2.getTrackbarPos("Sombre %", "Reglages")                  # [led]
            neon = cv2.getTrackbarPos("Neon seuil", "Reglages")                  # [neon]

            # ---------- AFFICHAGE ----------
            dessiner_grille(image, grille)
            if adv is not None:
                adv.dessiner(image, mm_vers_pixel)                                # [adversaires]
            if balle is not None:
                x, y, rayon, X, Y, vitesse, y_consigne = balle
                cv2.circle(image, (int(x), int(y)), int(rayon), (0, 255, 0), 2)
                cv2.circle(image, mm_vers_pixel(H_INV, X_GARDIEN, y_consigne), 12, (0, 0, 255), 3)
                cv2.putText(image, f"pos ({X:.0f}, {Y:.0f}) mm   consigne {y_consigne:.0f} mm [{filtre.mode}]",
                            (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                if vitesse:
                    vX, vY = vitesse
                    cv2.putText(image, f"vitesse ({vX:.0f}, {vY:.0f}) mm/s",
                                (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    points_pred = []
                    for k in range(0, 21):
                        t = k * (HORIZON_PREDICTION / 20)
                        Xp, Yp = X + vX * t, Y + vY * t
                        if 0 <= Xp <= TERRAIN_W and 0 <= Yp <= TERRAIN_H:
                            points_pred.append(mm_vers_pixel(H_INV, Xp, Yp))
                    for a, b in zip(points_pred, points_pred[1:]):
                        cv2.line(image, a, b, (255, 0, 255), 2)

            # Diagnostic : point BLEU = où le moteur pense être, ROUGE = consigne
            if position_gardien is not None:
                y_g = position_gardien()
                if y_g is not None:
                    cv2.circle(image, mm_vers_pixel(H_INV, X_GARDIEN, y_g), 12, (255, 0, 0), -1)
                    cv2.putText(image, f"moteur y = {y_g:.0f} mm", (20, 130),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

            cv2.putText(image, f"{fps:.0f} img/s", (20, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            if cv2.getTrackbarPos("Enregistrer reglages", "Reglages") == 1:
                with open(FICHIER_REGLAGES, "w") as f:
                    json.dump({
                        "exposition": int(exposition_active),
                        "h_min": h_min, "h_max": h_max,
                        "s_min": s_min, "s_max": s_max,
                        "v_min": v_min, "v_max": v_max,
                        "sombre": sombre,
                        "neon": neon,
                    }, f, indent=4)
                print(f"Réglages enregistrés dans {FICHIER_REGLAGES}")
                cv2.setTrackbarPos("Enregistrer reglages", "Reglages", 0)

            cv2.imshow("Detection balle", image)
            cv2.imshow("Masque", masque)

            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        if arret is not None:
            arret.set()
        if JOURNAL and journal:
            with open(FICHIER_JOURNAL, "w") as f:
                f.write("t_s;balle_vue;X_mm;Y_mm;aire_px;tir;consigne_mm;moteur_mm\n")
                for ligne in journal:
                    f.write(";".join("" if c is None else (f"{c:.4f}" if isinstance(c, float) else str(c))
                                     for c in ligne) + "\n")
            print(f"Journal : {len(journal)} images enregistrées dans {FICHIER_JOURNAL}")
        picam2.stop()
        if AFFICHAGE:
            cv2.destroyAllWindows()
        print("Caméra libérée.")


if __name__ == "__main__":
    import lumiere                         # [lumiere] bande allumée pendant les réglages
    _led = lumiere.Lumiere()
    _led.fixe()
    try:
        run()      # vision seule, sans moteur
    finally:
        _led.eteindre()
