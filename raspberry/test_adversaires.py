# ============================================================
# TEST : détection des barres ADVERSES par la caméra du dessous (à travers le film).
# À lancer dans le dossier codev3, sur le bureau du Pi :
#   DISPLAY=:0 python3 test_adversaires.py
# Touches : q = quitter   s = enregistrer une image (adversaires_XXX.png)   i = inverser le sens Y
#           b = voir l'image « semelles » (ce que le programme cherche vraiment)
#           c = ÉTALONNER (tous les pieds adverses en bas, VERTICAUX, balle hors du terrain) :
#               trouve où tombent les ombres des pieds verticaux et leur contraste normal
#
# Principe (pas besoin de couleur) :
#   - on connaît le x de chaque barre adverse et l'écart fixe entre ses joueurs (CAO) ;
#   - on mesure la « noirceur » le long de chaque barre ;
#   - on fait glisser le motif des joueurs dans les DEUX axes : en travers (position de la
#     barre) et le long du terrain (l'ombre avance / recule quand le pied tourne -> angle).
# Garde-fous contre les fausses détections :
#   - recherche limitée à la course réelle de la barre et à ±36° d'angle ;
#   - suivi : d'une image à l'autre, la barre ne peut bouger que d'une distance réaliste ;
#   - la balle est retirée de l'image avant la recherche ;
#   - un résultat trop peu contrasté (pied trop incliné / levé) n'est PAS pris : on garde
#     la dernière position sûre pendant 0,25 s, puis la barre est déclarée « pieds levés ».
# Affichage : VERT = trouvé, JAUNE = position gardée (incertain), GRIS = pieds levés.
# Ne modifie aucun fichier existant.
# ============================================================
import json
import os
import time

import cv2
import numpy as np

import vision as V

# Barres ADVERSES (repère vision : X depuis NOTRE but, mm ; CAO table_babyfoot.json)
# course : déplacement latéral possible de la barre (mm, total) — nos courses + une marge
BARRES = {
    "attaque adv.": (325.75, [123.75, 288.25, 461.25], 220),
    "milieu adv.": (587.75, [86.5, 193.5, 292.5, 391.5, 498.5], 116),
    "defense adv.": (850.75, [171.0, 414.0], 310),
    "gardien adv.": (982.25, [292.6], 240),
}
DEMI_LARGEUR_PIED = 17.5      # mm (35 mm de large)
DEMI_BANDE = 9.0              # mm : bande mesurée de part et d'autre de la ligne des pieds
PIED_MM = 59.0                # un pied incliné de θ décale son ombre d'environ PIED_MM * sin(θ)
DX_MAX = 50.0                 # mm : au-delà (~ 37°), l'ombre est trop pâle pour être fiable
PAS_DX = 3.0
SAUT_S_MAX = 60.0             # mm : déplacement latéral maximal d'une image à l'autre
SAUT_DX_MAX = 15.0            # mm : déplacement de l'ombre maximal d'une image à l'autre
SEUIL_RELATIF = 0.70          # pied en bas si contraste > 45 % du contraste étalonné
MAINTIEN_S = 0.25             # s : on garde la dernière position sûre pendant ce temps
RAYON_BALLE_MASQUE = 32.0     # mm : zone retirée autour de la balle
MARGE_BUT = 12.0              # mm : on ne mesure pas au-delà des lignes de but (buts noirs)
FICHIER_ETALONNAGE = "adversaires_etalonnage.json"
ECHELLE = 0.5                 # calcul sur l'image réduite


def projeter(H_INV, X, Y):
    """mm -> pixels de l'image réduite, pour des tableaux de points."""
    p = H_INV @ np.vstack([X.ravel(), Y.ravel(), np.ones(X.size)])
    return ((p[0] / p[2]) * ECHELLE).astype(np.int32).reshape(X.shape), \
           ((p[1] / p[2]) * ECHELLE).astype(np.int32).reshape(X.shape)


def preparer(H_INV, TW, TH, inverser, decalages_x=None, dx_max=DX_MAX):
    """Points de mesure de chaque barre pour chaque position x essayée."""
    decalages_x = decalages_x or {}
    ys = np.arange(0, int(TH) + 1, dtype=float)
    bande = np.arange(-DEMI_BANDE, DEMI_BANDE + 0.1, 3.0)
    dxr = np.arange(-dx_max, dx_max + 0.1, PAS_DX)
    prep = {}
    for nom, (X, base, course) in BARRES.items():
        x0 = X + decalages_x.get(nom, 0.0)
        Xs = x0 + dxr[:, None, None] + bande[None, None, :] + 0 * ys[None, :, None]
        Xs = np.clip(Xs, MARGE_BUT, TW - MARGE_BUT)
        Ys = ys[None, :, None] + 0 * Xs
        px, py = projeter(H_INV, Xs, Ys)
        base = np.array(base, dtype=float)
        if inverser:
            base = TH - base
        smin = max(-course / 2, DEMI_LARGEUR_PIED - base.min())
        smax = min(course / 2, TH - DEMI_LARGEUR_PIED - base.max())
        s_val = np.arange(int(np.floor(smin)), int(np.ceil(smax)) + 1)
        prep[nom] = dict(x0=x0, base=base, px=px, py=py, s_val=s_val, dxr=dxr)
    return prep


def semelles(gris, px_par_mm):
    """Fait ressortir les petites taches sombres (semelles, balle) et efface les longues lignes
    sombres des barres : « chapeau noir » avec un élément vertical de ~90 mm."""
    k = max(5, int(55 * px_par_mm))
    return cv2.morphologyEx(gris, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k)))


def noirceur(bh, p, balles=()):
    """Matrice (positions x essayées, y en mm) : plus c'est grand, plus il y a une semelle."""
    h, w = bh.shape
    prof = bh[np.clip(p["py"], 0, h - 1), np.clip(p["px"], 0, w - 1)].astype(np.float32).mean(axis=2)
    noir = prof - np.median(prof, axis=1, keepdims=True)
    for (xb, yb) in balles:                                  # la balle n'est pas un pied
        lignes = np.abs(p["x0"] + p["dxr"] - xb) < RAYON_BALLE_MASQUE
        y0, y1 = int(max(0, yb - RAYON_BALLE_MASQUE)), int(min(noir.shape[1], yb + RAYON_BALLE_MASQUE))
        noir[np.ix_(lignes, np.arange(y0, y1))] = 0.0
    return cv2.blur(noir, (24, 1))                           # moyenne sur la largeur d'un pied


def chercher(noir, p, fenetre=None):
    """Meilleure (position latérale s, décalage x) ; fenetre = (s_prec, dx_prec) pour le suivi."""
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
    c = par_joueur[ix, is_]
    return int(p["s_val"][is_]), float(p["dxr"][ix]), float(c.mean()), list(c)


class Suivi:
    """Suit une barre adverse d'une image à l'autre et refuse les détections douteuses."""

    def __init__(self, contraste_ref=25.0):
        self.ref = contraste_ref
        self.s = self.dx = None
        self.t_sur = -1e9
        self.etat = "leves"

    def mettre_a_jour(self, noir, p, t):
        fenetre = (self.s, self.dx) if self.s is not None and t - self.t_sur < MAINTIEN_S else None
        s, dx, c, cj = chercher(noir, p, fenetre)
        if c >= SEUIL_RELATIF * self.ref:
            self.s, self.dx, self.t_sur, self.etat = s, dx, t, "trouve"
        elif self.s is not None and t - self.t_sur < MAINTIEN_S:
            self.etat = "garde"                              # incertain : on garde la dernière
        else:
            if fenetre is not None or self.etat != "leves":
                self.etat = "leves"
            # pieds levés : la position latérale reste la dernière connue (ou rien)
        return c, cj


def angle_estime(dx):
    """Angle du pied (degrés) déduit du décalage x de son ombre (+ = vers notre but)."""
    return float(np.degrees(np.arcsin(np.clip(dx / PIED_MM, -1, 1))))


def balle_mm(petit, reglages, H, aire_balle):
    """Balle (pour la retirer de l'image) avec les réglages de vision.py ; None si absente."""
    hsv = cv2.cvtColor(petit, cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, np.array([reglages["h_min"], reglages["s_min"], reglages["v_min"]]),
                    np.array([reglages["h_max"], reglages["s_max"], reglages["v_max"]]))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    meilleur = None
    for c in cs:
        a = cv2.contourArea(c)
        per = cv2.arcLength(c, True)
        if per <= 0 or not 0.35 <= a / aire_balle <= 2.5:
            continue
        rond = 4 * np.pi * a / per ** 2
        if rond > 0.45 and (meilleur is None or rond > meilleur[0]):
            (x, y), _ = cv2.minEnclosingCircle(c)
            meilleur = (rond, x / ECHELLE, y / ECHELLE)
    return None if meilleur is None else V.pixel_vers_mm(H, meilleur[1], meilleur[2])


def etalonner(bh, H_INV, TW, TH, inverser):
    """TOUS les pieds adverses en bas et VERTICAUX, balle hors du terrain."""
    prep = preparer(H_INV, TW, TH, inverser, {}, 75.0)
    decal, refs = {}, {}
    for nom, p in prep.items():
        s, dx, c, _ = chercher(noirceur(bh, p), p)
        decal[nom], refs[nom] = dx, max(c, 5.0)
        print("  %s : ombre du pied vertical à %+d mm de la barre, contraste %.1f" % (nom, dx, c))
    return decal, refs


def main():
    reglages = V.charger_reglages()
    H, H_INV, (TW, TH) = V.charger_calibration()
    cx0, cy0 = V.mm_vers_pixel(H_INV, TW / 2, TH / 2)
    cx1, cy1 = V.mm_vers_pixel(H_INV, TW / 2 + 17.5, TH / 2)
    aire_balle = np.pi * (np.hypot(cx1 - cx0, cy1 - cy0) * ECHELLE) ** 2
    cy2 = V.mm_vers_pixel(H_INV, TW / 2, TH / 2 + 100)[1]
    px_par_mm = abs(cy2 - cy0) / 100 * ECHELLE
    voir_bh = False
    inverser, decal, refs = False, {}, {}
    if os.path.exists(FICHIER_ETALONNAGE):
        with open(FICHIER_ETALONNAGE) as f:
            e = json.load(f)
        inverser, decal, refs = e.get("inverser", False), e.get("decalages_x", {}), e.get("contrastes", {})
        print("Étalonnage chargé :", decal, refs)
    else:
        print("Pas encore étalonné : tous les pieds adverses en bas et verticaux, balle retirée, puis c.")
    prep = preparer(H_INV, TW, TH, inverser, decal)
    suivis = {nom: Suivi(refs.get(nom, 25.0)) for nom in BARRES}
    picam2 = V.ouvrir_camera(reglages["exposition"])
    cv2.namedWindow("Adversaires", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Adversaires", 1100, 740)
    n_img, t0 = 0, time.monotonic()
    try:
        while True:
            image = picam2.capture_array()
            t = time.monotonic()
            petit = cv2.resize(image, None, fx=ECHELLE, fy=ECHELLE, interpolation=cv2.INTER_AREA)
            gris = cv2.cvtColor(petit, cv2.COLOR_RGB2GRAY)
            bh = semelles(gris, px_par_mm)
            b = balle_mm(petit, reglages, H, aire_balle)
            balles = [b] if b is not None else []
            infos = {}
            for nom, p in prep.items():
                infos[nom] = suivis[nom].mettre_a_jour(noirceur(bh, p, balles), p, t)
            dt_ms = (time.monotonic() - t) * 1000

            if voir_bh:
                aff = cv2.resize(cv2.cvtColor(np.clip(bh.astype(np.int32) * 4, 0, 255).astype(np.uint8),
                                              cv2.COLOR_GRAY2BGR), (image.shape[1], image.shape[0]))
            else:
                aff = image.copy()
            if b is not None:
                cv2.circle(aff, V.mm_vers_pixel(H_INV, *b), 30, (255, 0, 255), 2)
            for k, (nom, sv) in enumerate(suivis.items()):
                c, cj = infos[nom]
                coul = {"trouve": (0, 220, 0), "garde": (0, 220, 220), "leves": (150, 150, 150)}[sv.etat]
                if sv.s is not None:
                    X = prep[nom]["x0"] + sv.dx
                    for yb in prep[nom]["base"]:
                        y = yb + sv.s
                        cv2.rectangle(aff, V.mm_vers_pixel(H_INV, X - 12, y - DEMI_LARGEUR_PIED),
                                      V.mm_vers_pixel(H_INV, X + 12, y + DEMI_LARGEUR_PIED), coul, 3)
                txt = "%s : %s  lateral %s  pied X %s  contraste %5.1f / %.0f" % (
                    nom, {"trouve": "EN BAS", "garde": "garde ", "leves": "LEVES "}[sv.etat],
                    "%+4d mm" % sv.s if sv.s is not None else "  ?   ",
                    "%4.0f mm (~%+3.0f deg)" % (BARRES[nom][0] + sv.dx, angle_estime(sv.dx)) if sv.etat != "leves" and sv.dx is not None else "   -   ",
                    c, sv.ref)
                cv2.putText(aff, txt, (20, 40 + 34 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2)
            cv2.putText(aff, "calcul %.1f ms   Y %s   (c = etalonner, b = vue semelles, s = image, i = inverser Y, q = quitter)" % (
                dt_ms, "inverse" if inverser else "normal"), (20, aff.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imshow("Adversaires", aff)
            n_img += 1
            if n_img % 30 == 0:
                print(" | ".join("%s %s %s" % (nom, sv.etat, "%+d mm %+.0f°" % (sv.s, angle_estime(sv.dx))
                                                 if sv.s is not None else "")
                                 for nom, sv in suivis.items()))
            touche = cv2.waitKey(1) & 0xFF
            if touche in (ord("q"), 27):
                break
            if touche == ord("b"):
                voir_bh = not voir_bh
            if touche == ord("s"):
                nom_f = "adversaires_%03d.png" % (n_img % 1000)
                cv2.imwrite(nom_f, aff)
                print("Image enregistrée :", nom_f)
            if touche in (ord("i"), ord("c")):
                if touche == ord("i"):
                    inverser = not inverser
                else:
                    print("Étalonnage...")
                    decal, refs = etalonner(bh, H_INV, TW, TH, inverser)
                    with open(FICHIER_ETALONNAGE, "w") as f:
                        json.dump({"inverser": inverser, "decalages_x": decal, "contrastes": refs}, f, indent=1)
                    print("Enregistré dans", FICHIER_ETALONNAGE)
                prep = preparer(H_INV, TW, TH, inverser, decal)
                suivis = {nom: Suivi(refs.get(nom, 25.0)) for nom in BARRES}
    finally:
        picam2.stop()
        cv2.destroyAllWindows()
        print("%.0f img/s en moyenne" % (n_img / max(1e-6, time.monotonic() - t0)))


if __name__ == "__main__":
    main()
