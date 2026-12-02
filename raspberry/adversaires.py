# ============================================================
# ADVERSAIRES : détection des barres adverses par la caméra du dessous (à travers le film).
# Même méthode que test_adversaires.py (réglages validés sur le babyfoot le 10/11),
# mais rangée dans une classe pour être appelée par vision.py à chaque image.
#
# Pour chaque barre adverse on obtient :
#   etat        "en_bas"    : pieds vus près du sol (ils peuvent toucher la balle)
#               "incertain" : pas vus depuis moins de 0,25 s -> dernière position gardée
#               "leves"     : pieds levés OU trop inclinés pour être vus
#   lateral_mm  décalage latéral de la barre (mm, 0 = position d'étalonnage) ou None
#   y_joueurs   Y (mm) de chaque joueur de la barre, ou None
#   x_pied_mm   X (mm, depuis NOTRE but) de la semelle : avance / recule quand le pied tourne
#   angle_deg   angle approximatif du pied (indicatif seulement)
#
# L'étalonnage (adversaires_etalonnage.json) se fait avec test_adversaires.py, touche c.
# Limite connue : dans un des deux sens de rotation, le pied n'est plus visible dès ~45°
# (semelle décollée = ombre floue) -> il est alors annoncé « leves ».
# ============================================================
import json
import os

import cv2
import numpy as np

DOSSIER = os.path.dirname(os.path.abspath(__file__))
FICHIER_ETALONNAGE = os.path.join(DOSSIER, "adversaires_etalonnage.json")

# Barres ADVERSES (repère vision : X depuis NOTRE but, mm) : (X barre, Y des joueurs, course totale)
BARRES = {
    "attaque adv.": (325.75, [123.75, 288.25, 461.25], 220),
    "milieu adv.": (587.75, [86.5, 193.5, 292.5, 391.5, 498.5], 116),
    "defense adv.": (850.75, [171.0, 414.0], 310),
    "gardien adv.": (982.25, [292.6], 240),
}
DEMI_LARGEUR_PIED = 17.5      # mm (35 mm de large)
DEMI_BANDE = 9.0              # mm : bande mesurée de part et d'autre de la ligne des pieds
PIED_MM = 59.0                # un pied incliné de θ décale son ombre d'environ PIED_MM * sin(θ)
DX_MAX = 50.0                 # mm : recherche de l'ombre jusqu'à ~ ±58°
PAS_DX = 3.0
SAUT_S_MAX = 60.0             # mm : déplacement latéral maximal entre deux mesures
SAUT_DX_MAX = 15.0            # mm : déplacement de l'ombre maximal entre deux mesures
SEUIL_RELATIF = 0.70          # pied en bas si contraste > 70 % du contraste étalonné
MAINTIEN_S = 0.25             # s : on garde la dernière position sûre pendant ce temps
RAYON_BALLE_MASQUE = 32.0     # mm : zone retirée autour de la balle
MARGE_BUT = 12.0              # mm : on ne mesure pas au-delà des lignes de but (buts noirs)
NOYAU_SEMELLES_MM = 55.0      # mm : longueur de l'élément du « chapeau noir »


def angle_estime(dx):
    """Angle du pied (degrés) déduit du décalage x de son ombre (indicatif)."""
    return float(np.degrees(np.arcsin(np.clip(dx / PIED_MM, -1, 1))))


class _Suivi:
    """Suit une barre adverse d'une mesure à l'autre et refuse les détections douteuses."""

    def __init__(self, contraste_ref):
        self.ref = contraste_ref
        self.s = self.dx = None
        self.t_sur = -1e9
        self.etat = "leves"
        self.contraste = 0.0

    def mettre_a_jour(self, noir, p, t):
        fenetre = (self.s, self.dx) if self.s is not None and t - self.t_sur < MAINTIEN_S else None
        s, dx, c = _chercher(noir, p, fenetre)
        self.contraste = c
        if c >= SEUIL_RELATIF * self.ref:
            self.s, self.dx, self.t_sur, self.etat = s, dx, t, "en_bas"
        elif self.s is not None and t - self.t_sur < MAINTIEN_S:
            self.etat = "incertain"
        else:
            self.etat = "leves"          # la position latérale reste la dernière connue


def _chercher(noir, p, fenetre=None):
    """Meilleure (position latérale s, décalage x, contraste moyen)."""
    n = noir.shape[1]
    idx = np.clip((p["base"][None, :] + p["s_val"][:, None]).astype(int), 0, n - 1)
    par_joueur = noir[:, idx]                                # (nb x, nb s, nb joueurs)
    score = par_joueur.sum(axis=2)
    if fenetre is not None:
        s_p, dx_p = fenetre
        hors = (np.abs(p["dxr"][:, None] - dx_p) > SAUT_DX_MAX) | \
               (np.abs(p["s_val"][None, :] - s_p) > SAUT_S_MAX)
        score = np.where(hors, -1e9, score)
    ix, is_ = np.unravel_index(np.argmax(score), score.shape)
    return int(p["s_val"][is_]), float(p["dxr"][ix]), float(par_joueur[ix, is_].mean())


class DetecteurAdversaires:
    """
    Usage (dans vision.py) :
        adv = DetecteurAdversaires(H_INV, TERRAIN_W, TERRAIN_H, E)
        if adv.actif: resultat = adv.mettre_a_jour(petit, balle_mm_ou_None, time.monotonic())
    petit : image RÉDUITE d'un facteur E (celle de la détection de balle).
    """

    def __init__(self, H_INV, TW, TH, echelle):
        self.H_INV, self.TW, self.TH, self.E = H_INV, float(TW), float(TH), echelle
        self.actif = os.path.exists(FICHIER_ETALONNAGE)
        if not self.actif:
            print("Adversaires : pas d'étalonnage (%s) -> détection désactivée.\n"
                  "  Lance test_adversaires.py, pieds adverses verticaux, balle retirée, touche c."
                  % FICHIER_ETALONNAGE)
            return
        with open(FICHIER_ETALONNAGE) as f:
            e = json.load(f)
        self.inverser = e.get("inverser", False)
        decal, refs = e.get("decalages_x", {}), e.get("contrastes", {})
        y0 = self._px(TW / 2, TH / 2)[1]
        y1 = self._px(TW / 2, TH / 2 + 100)[1]
        self.px_par_mm = abs(y1 - y0) / 100 * echelle
        k = max(5, int(NOYAU_SEMELLES_MM * self.px_par_mm))
        self.noyau = cv2.getStructuringElement(cv2.MORPH_RECT, (1, k))
        self.prep = self._preparer(decal)
        self.suivis = {nom: _Suivi(refs.get(nom, 25.0)) for nom in BARRES}
        print("Adversaires : étalonnage chargé", {n: round(r, 1) for n, r in refs.items()})

    def _px(self, X, Y):
        p = self.H_INV @ np.array([X, Y, 1.0])
        return p[0] / p[2], p[1] / p[2]

    def _preparer(self, decalages_x):
        ys = np.arange(0, int(self.TH) + 1, dtype=float)
        bande = np.arange(-DEMI_BANDE, DEMI_BANDE + 0.1, 3.0)
        dxr = np.arange(-DX_MAX, DX_MAX + 0.1, PAS_DX)
        prep = {}
        for nom, (X, base, course) in BARRES.items():
            x0 = X + decalages_x.get(nom, 0.0)
            Xs = x0 + dxr[:, None, None] + bande[None, None, :] + 0 * ys[None, :, None]
            Xs = np.clip(Xs, MARGE_BUT, self.TW - MARGE_BUT)
            Ys = ys[None, :, None] + 0 * Xs
            q = self.H_INV @ np.vstack([Xs.ravel(), Ys.ravel(), np.ones(Xs.size)])
            px = ((q[0] / q[2]) * self.E).astype(np.int32).reshape(Xs.shape)
            py = ((q[1] / q[2]) * self.E).astype(np.int32).reshape(Xs.shape)
            base = np.array(base, dtype=float)
            if self.inverser:
                base = self.TH - base
            smin = max(-course / 2, DEMI_LARGEUR_PIED - base.min())
            smax = min(course / 2, self.TH - DEMI_LARGEUR_PIED - base.max())
            s_val = np.arange(int(np.floor(smin)), int(np.ceil(smax)) + 1)
            prep[nom] = dict(x0=x0, base=base, px=px, py=py, s_val=s_val, dxr=dxr)
        return prep

    def _noirceur(self, bh, p, balle):
        h, w = bh.shape
        prof = bh[np.clip(p["py"], 0, h - 1), np.clip(p["px"], 0, w - 1)].astype(np.float32).mean(axis=2)
        noir = prof - np.median(prof, axis=1, keepdims=True)
        if balle is not None:                                # la balle n'est pas un pied
            xb, yb = balle
            lignes = np.abs(p["x0"] + p["dxr"] - xb) < RAYON_BALLE_MASQUE
            y0, y1 = int(max(0, yb - RAYON_BALLE_MASQUE)), int(min(noir.shape[1], yb + RAYON_BALLE_MASQUE))
            if y1 > y0:
                noir[np.ix_(lignes, np.arange(y0, y1))] = 0.0
        return cv2.blur(noir, (24, 1))

    def mettre_a_jour(self, petit, balle, t):
        """petit : image réduite (RGB) ; balle : (X, Y) mm ou None ; t : time.monotonic()."""
        gris = cv2.cvtColor(petit, cv2.COLOR_RGB2GRAY)
        bh = cv2.morphologyEx(gris, cv2.MORPH_BLACKHAT, self.noyau)
        for nom, p in self.prep.items():
            self.suivis[nom].mettre_a_jour(self._noirceur(bh, p, balle), p, t)
        return self.resultat()

    def resultat(self):
        res = {}
        for nom, sv in self.suivis.items():
            vu = sv.s is not None
            res[nom] = {
                "etat": sv.etat,
                "lateral_mm": sv.s if vu else None,
                "y_joueurs": [float(y + sv.s) for y in self.prep[nom]["base"]] if vu else None,
                "x_pied_mm": BARRES[nom][0] + sv.dx if vu and sv.etat != "leves" else None,
                "angle_deg": angle_estime(sv.dx) if vu and sv.etat != "leves" else None,
                "contraste": sv.contraste,
            }
        return res

    def dessiner(self, image, mm_vers_pixel):
        """Cases sur l'image pleine taille (affichage) : vert / jaune / gris."""
        for nom, sv in self.suivis.items():
            if sv.s is None:
                continue
            coul = {"en_bas": (0, 220, 0), "incertain": (0, 220, 220), "leves": (150, 150, 150)}[sv.etat]
            X = self.prep[nom]["x0"] + sv.dx
            for yb in self.prep[nom]["base"]:
                y = yb + sv.s
                cv2.rectangle(image, mm_vers_pixel(self.H_INV, X - 12, y - DEMI_LARGEUR_PIED),
                              mm_vers_pixel(self.H_INV, X + 12, y + DEMI_LARGEUR_PIED), coul, 3)

    def resume(self):
        """Texte court pour la console."""
        abr = {"en_bas": "bas", "incertain": "?", "leves": "levé"}
        return "  ".join("%s %s%s" % (nom.split()[0][:3], abr[sv.etat],
                                      " %+d" % sv.s if sv.s is not None else "")
                         for nom, sv in self.suivis.items())
