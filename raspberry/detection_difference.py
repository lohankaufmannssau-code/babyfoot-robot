# ============================================================
# DETECTION_DIFFERENCE : trouve la balle en la comparant au TERRAIN VIDE.   [25/11 v2]
#
# Méthode des robots de babyfoot à caméra dessous (KiRo / StarKick) : pas de réglage de couleur.
#   1. etalonner_fond.py filme le terrain SANS balle (barres en mouvement) et garde, pour chaque
#      pixel, « le plus bleu » et « le plus sombre » qu'il ait jamais été -> fond_terrain.npz.
#   2. En jeu, la balle est ce qui est PLUS BLEU que ce maximum. On additionne cet excès sur un
#      carré de la taille de la balle (les petits reflets s'effacent, la balle ressort).
#   3. [v2] AU-DELÀ de la bande LED (le terrain la dépasse), la balle n'est qu'une ombre sur fond
#      clair : là, on cherche aussi ce qui est PLUS SOMBRE que le terrain vide.
#   4. Suivi : près de la dernière position, un score plus faible suffit (balle dans l'ombre,
#      contre un pied) ; ailleurs il faut un score franc (pas de fausse balle).
#   5. Le fond se met à jour très lentement (dérive des néons), jamais sous la balle.
# Réglé sur video_terrain.avi du 25/11 (2 vidéos).
# ============================================================
import os
import time

import cv2
import numpy as np

DOSSIER = os.path.dirname(os.path.abspath(__file__))
FICHIER_FOND = os.path.join(DOSSIER, "fond_terrain.npz")

ECHELLE = 0.5           # calcul sur l'image réduite /2 (450x300) : ~2-3 ms
SEUIL_NOUVELLE = 8.0    # score pour trouver la balle n'importe où
SEUIL_SUIVI = 5.0       # score suffisant près de la dernière position
IMAGES_SUIVI = 10       # pendant combien d'images on cherche d'abord près de la dernière position
IMMOBILE_S = 3.0        # tache qui ne bouge plus depuis ça : le fond l'absorbe peu à peu (fausse balle figée)
VITESSE_IMMOBILE = 0.003  # (une vraie balle arrêtée longtemps finit aussi par s'effacer, ~10 s)
FAIBLE_MAX = 20         # images d'affilée avec un score faible (< SEUIL_NOUVELLE) acceptées au plus
ECART_SAUT = 2.0        # une tache ailleurs plus forte de ça que la balle suivie = c'est elle, la balle
VITESSE_FOND = 0.0003   # adaptation du fond (~1 min)
DEBORD_PX = 22          # le terrain dépasse la bande LED de ça (image /2) : la balle peut y aller
BANDE_PX = 8            # largeur de la bande LED (image /2) : là, les pieds font aussi des ombres
SOMBRE_MARGE = 25       # niveaux de gris : plus sombre que le terrain vide de plus que ça...
SOMBRE_DIV = 4.0        # ... converti en score (comme le « bleu »)
BANDE_MARGE = 85        # SUR la bande LED : la balle y est une ombre très noire, bien plus que les pieds
TIGE_BOUT_PX = 20       # [tiges] dans le terrain, au bout des barres (butées) : le « bleu » aussi seulement en suivi
TIGE_DEMI_PX = 8       # [tiges] autour des barres qui traversent la bande LED (haut/bas) : pas d'« ombre »
NEON_CLAIR = 150        # [néon] dans le terrain, là où le terrain vide est TOUJOURS clair = un néon...
NEON_MARGE = 85         # ... la balle y est une ombre très noire (comme sur la bande LED)
CLAIR_MIN = 90          # critère « ombre » seulement là où le terrain vide est clair


def preparer(petit):
    """Image (900x600, ordre BGR) -> (carte « bleu » B-(V+R)/2, niveaux de gris), en 450x300."""
    g = cv2.resize(petit, None, fx=ECHELLE, fy=ECHELLE, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (3, 3), 0).astype(np.float32)
    return g[..., 0] - (g[..., 1] + g[..., 2]) * 0.5, g.mean(axis=2)


def zone_depuis_bande(gris):
    """Intérieur du cadre lumineux (bande LED autour du terrain), ou None si introuvable.
    gris : fond moyen en niveaux de gris (450x300)."""
    h, w = gris.shape
    clair = gris > 200
    col = clair[int(h * 0.25):int(h * 0.75)].mean(0)
    lig = clair[:, int(w * 0.17):int(w * 0.83)].mean(1)
    gauche = [i for i in range(int(w * 0.15)) if col[i] > 0.6]
    droite = [i for i in range(int(w * 0.85), w) if col[i] > 0.6]
    haut = [i for i in range(int(h * 0.3)) if lig[i] > 0.35]
    bas = [i for i in range(int(h * 0.7), h) if lig[i] > 0.35]
    if not (gauche and droite and haut and bas):
        return None
    z = np.zeros((h, w), np.uint8)
    z[max(haut) + 2:min(bas) - 2, max(gauche) + 2:min(droite) - 2] = 255
    return z


def zones(interieur, sombre_ref):
    """-> (zone de recherche, zone « ombre » au-delà de la bande, bande LED elle-même)."""
    ys, xs = np.nonzero(interieur)
    h, w = interieur.shape
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    zone = np.zeros((h, w), np.uint8)
    zone[max(0, y0 - DEBORD_PX):min(h, y1 + DEBORD_PX), max(0, x0 - DEBORD_PX):min(w, x1 + DEBORD_PX)] = 255
    dedans = np.zeros((h, w), np.uint8)                 # intérieur + bande LED
    dedans[max(0, y0 - BANDE_PX):y1 + BANDE_PX, max(0, x0 - BANDE_PX):x1 + BANDE_PX] = 255
    bord = (zone > 0) & (dedans == 0) & (sombre_ref > CLAIR_MIN)    # critère « ombre » : AU-DELÀ de la bande
    yc, dy = (y0 + y1) // 2, int(0.2 * (y1 - y0))      # devant les BUTS : non (gardien, balle qui rentre)
    bord[yc - dy:yc + dy, :x0] = False
    bord[yc - dy:yc + dy, x1:] = False
    zone[yc - dy:yc + dy, :x0] = 0                      # bouche des buts : la balle qui y entre doit disparaître
    zone[yc - dy:yc + dy, x1 + 1:] = 0
    milieu = np.zeros((h, w), np.uint8)
    milieu[y0 + 2:y1 - 2, x0 + 2:x1 - 2] = 255
    milieu[:, :x0 + 2] = 255                            # bandes des BUTS (gauche/droite) : non (gardien)
    milieu[:, x1 - 2:] = 255
    bande = (dedans > 0) & (milieu == 0) & (sombre_ref > CLAIR_MIN)  # bandes des 2 côtés longs
    return zone, bord.astype(np.uint8) * 255, bande.astype(np.uint8) * 255


class DetecteurDifference:
    def __init__(self, ref, zone, rayon_petit, sombre_ref=None, bord=None, bande=None):
        self.ref = ref.astype(np.float32)
        self.zone = (zone > 0).astype(np.float32)
        self.sombre_ref = None if sombre_ref is None else sombre_ref.astype(np.float32)
        self.bord = None if bord is None else (bord > 0).astype(np.float32)
        self.bande = None if bande is None else (bande > 0).astype(np.float32)
        self.sans_bleu = None if bande is None else self.bande.copy()   # bande LED : pas de critère « bleu »
        self.tiges = None
        self.bouts = None
        if sombre_ref is not None and self.bord is not None:
            self._sans_tiges(sombre_ref, zone)
        self.neon = None                                # [néon] reflets des néons dans le terrain
        if sombre_ref is not None and bord is not None:
            n = (zone > 0) & (bord == 0) & (sombre_ref > NEON_CLAIR)
            if bande is not None:
                n &= bande == 0
            self.neon = n.astype(np.float32)
        r = rayon_petit * ECHELLE                       # rayon de la balle dans l'image /2
        self.k = max(5, int(1.5 * r) | 1)              # carré ~ 3/4 du diamètre
        self.g = max(15, int(4 * r))                    # fenêtre de suivi
        self.r_exclu = max(8, int(2.3 * r))
        self.r_masque = int(rayon_petit) + 1
        self.prec = None
        self.age = 99
        self.score = 0.0
        self.faibles = 0
        self.ancre = None               # (x, y, t) : où la tache suivie s'est arrêtée

    def _sans_tiges(self, sombre_ref, zone):
        """[tiges] Là où une barre traverse la bande LED (en haut et en bas), ses butées bougent et font
        des ombres -> pas de critère « ombre » dans ces colonnes, au-dessus et au-dessous du terrain."""
        ys = np.nonzero(zone.any(axis=1))[0]
        if len(ys) == 0:
            return
        y0, y1 = ys.min() + DEBORD_PX, ys.max() - DEBORD_PX
        h, w = sombre_ref.shape
        cols = np.zeros(w, bool)
        for lignes in (slice(max(0, y0 - BANDE_PX), y0), slice(y1, min(h, y1 + BANDE_PX))):
            p = sombre_ref[lignes].mean(axis=0)
            creux = np.concatenate([[False], p < 0.8 * np.median(p), [False]]).astype(int)
            debuts, fins = np.nonzero(np.diff(creux) == 1)[0], np.nonzero(np.diff(creux) == -1)[0]
            for d, f in zip(debuts, fins):              # chaque creux = une barre : on exclut autour de son milieu
                c = (d + f) // 2
                cols[max(0, c - TIGE_DEMI_PX):c + TIGE_DEMI_PX + 1] = True
        cols[:int(w * 0.08)] = False                    # (pas les coins : les buts sont gérés à part)
        cols[int(w * 0.92):] = False
        self.tiges = np.zeros_like(sombre_ref, dtype=np.float32)   # zones retirées : gardées pour le SUIVI
        self.bouts = np.zeros_like(sombre_ref, dtype=np.float32)   # bouts des barres, côté terrain
        self.bouts[:y0 + TIGE_BOUT_PX, :] = 1           # le long des 2 côtés longs (bouts des barres, ombre des
        self.bouts[y1 - TIGE_BOUT_PX:, :] = 1           # joueurs penchés) : « bleu » seulement en suivi
        for m in (self.bord, self.bande):
            if m is not None:
                for lignes in (slice(0, y0), slice(y1, h)):
                    self.tiges[lignes][:, cols] = np.maximum(self.tiges[lignes][:, cols], m[lignes][:, cols])
                    m[lignes, cols] = 0

    @classmethod
    def charger(cls, rayon_petit):
        if not os.path.exists(FICHIER_FOND):
            return None
        d = np.load(FICHIER_FOND)
        if "sombre" not in d:
            print("fond_terrain.npz ancien : relance etalonner_fond.py (touche f) pour détecter aussi sur les côtés.")
            return cls(d["ref"], d["zone"], rayon_petit)
        print("Détection par différence avec le terrain vide (%s)." % os.path.basename(FICHIER_FOND))
        return cls(d["ref"], d["zone"], rayon_petit, d["sombre"], d["bord"], d["bande"] if "bande" in d else None)

    def detecter(self, petit):
        """-> (x, y) de la balle dans l'image 900x600, ou None."""
        b, gris = preparer(petit)
        d = b - self.ref
        s = np.clip(d, 0, 30)
        s_bouts = None
        if self.bouts is not None:                      # [tiges] bouts des barres : bleu gardé pour le suivi
            s_bouts = s * self.bouts
            s = s * (1.0 - self.bouts)
        if self.neon is not None:                       # [néon] sur un néon, le « bleu » n'est pas fiable
            s = s * (1.0 - self.neon)                   # (bout des néons pris pour la balle)
        if self.sans_bleu is not None:                  # sur la bande LED non plus (reflets bleutés des butées) :
            s = s * (1.0 - self.sans_bleu)              # là, la balle est trouvée par son ombre
        if self.bord is not None:                       # [v2] ombre de la balle au-delà / sur la bande LED
            ecart = self.sombre_ref - gris
            s = np.maximum(s, np.clip((ecart - SOMBRE_MARGE) / SOMBRE_DIV, 0, 30) * self.bord)
            if self.bande is not None:
                s = np.maximum(s, np.clip((ecart - BANDE_MARGE) / SOMBRE_DIV, 0, 30) * self.bande)
        sc = cv2.boxFilter(s, -1, (self.k, self.k)) * self.zone
        sc_suivi = sc
        if self.neon is not None or self.tiges is not None or s_bouts is not None:                       # [néon] ombre de la balle sur un néon : seulement en
            ecart = self.sombre_ref - gris              # SUIVI (balle qui arrive d'ailleurs), un pied qui
            pas_pied = (b > -8).astype(np.float32)      # cache le néon ferait sinon une fausse balle
            s_n = s if s_bouts is None else np.maximum(s, s_bouts)
            if self.neon is not None:
                s_n = np.maximum(s_n, np.clip((ecart - NEON_MARGE) / SOMBRE_DIV, 0, 30) * self.neon * pas_pied)
            if self.tiges is not None:                  # [tiges] balle suivie qui arrive sur une barre (bande)
                s_n = np.maximum(s_n, np.clip((ecart - BANDE_MARGE) / SOMBRE_DIV, 0, 30) * self.tiges * pas_pied)
            sc_suivi = cv2.boxFilter(s_n, -1, (self.k, self.k)) * self.zone
        pos = None
        if self.prec is not None and self.age < IMAGES_SUIVI and self.faibles < FAIBLE_MAX:
            x0, y0 = self.prec
            ya, xa = max(0, y0 - self.g), max(0, x0 - self.g)
            sub = sc_suivi[ya:y0 + self.g, xa:x0 + self.g]
            if sub.size:
                y, x = np.unravel_index(sub.argmax(), sub.shape)
                if sub[y, x] >= SEUIL_SUIVI:
                    pos = (x + xa, y + ya, float(sub[y, x]))
        y, x = np.unravel_index(sc.argmax(), sc.shape)
        v = float(sc[y, x])
        loin = pos is not None and abs(x - pos[0]) + abs(y - pos[1]) > 2 * self.k
        if v >= SEUIL_NOUVELLE and (pos is None or (loin and (v > pos[2] + ECART_SAUT or pos[2] < SEUIL_NOUVELLE))):
            pos = (x, y, v)             # une tache franche ailleurs, plus forte que celle suivie : c'est la balle
        m = np.full_like(self.ref, VITESSE_FOND)        # fond : mise à jour lente, sauf sous la balle...
        if pos is not None:
            t = time.monotonic()
            if self.ancre is None or abs(pos[0] - self.ancre[0]) + abs(pos[1] - self.ancre[1]) > 4:
                self.ancre = (pos[0], pos[1], t)
            vitesse = VITESSE_IMMOBILE if t - self.ancre[2] > IMMOBILE_S else 0.0   # ... sauf si elle est figée
            cv2.circle(m, (int(pos[0]), int(pos[1])), self.r_exclu, vitesse, -1)
        self.ref += (d > 0) * m * d
        if pos is None:
            self.age += 1
            self.score = 0.0
            return None
        self.faibles = self.faibles + 1 if pos[2] < SEUIL_NOUVELLE else 0
        self.prec, self.age, self.score = (int(pos[0]), int(pos[1])), 0, pos[2]
        return pos[0] / ECHELLE, pos[1] / ECHELLE

    def masque(self, petit):
        """Masque 900x600 : un disque de la taille de la balle là où elle est (vide sinon)."""
        mq = np.zeros(petit.shape[:2], np.uint8)
        p = self.detecter(petit)
        if p is not None:
            cv2.circle(mq, (int(p[0]), int(p[1])), self.r_masque, 255, -1)
        return mq
