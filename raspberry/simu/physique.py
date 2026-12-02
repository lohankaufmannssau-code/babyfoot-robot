# ============================================================
# PHYSIQUE v3 : noyau de calcul du simulateur (compilé par Numba).
#
# Repère : X le long du terrain (0 = ligne de but ROBOT, le robot attaque vers +X),
#          Y en travers (0..585), Z vers le haut (0 = surface du terrain). mm, s, rad.
#
# Ce qui change par rapport à la v1 :
#   - le joueur est une vraie boîte 3D (23,1 x 35 x 94 mm, axe à 64 mm) qui tourne
#     autour de sa barre ; la balle est une sphère posée sur le terrain. Le contact est
#     calculé exactement pour chaque angle : pied levé -> la balle passe dessous,
#     pied incliné -> il touche la balle plus haut, etc. Plus de « rayon de pied » ni
#     d'« angle bloqué » réglés à la main.
#   - BLOCAGE déduit de la géométrie : quand le pied appuie sur la balle par le haut
#     (devant OU derrière la barre), la balle est coincée contre le terrain, le moteur
#     cale, et la balle suit le pied tant que l'adhérence le permet.
#   - rotation libre (tours complets), en mode « angle visé » ou « vitesse visée ».
#   - v3 : butée de rotation par barre (B_THLIM) : le robot ne dépasse jamais ±90°.
#   - tout est dans des tableaux numpy -> Numba compile la boucle à 1 ms.
#
# Sans Numba installé, le même code tourne en Python pur (environ 100 fois plus lent).
# ============================================================
import json
import math
import os

import numpy as np

try:
    from numba import njit
    NUMBA = True
except ImportError:                     # repli : Python pur
    NUMBA = False

    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

DOSSIER = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(DOSSIER, "table_babyfoot.json"), encoding="utf-8") as _f:
    TABLE = json.load(_f)

# ---------------------------------------------------------------- géométrie (CAO)
L = TABLE["terrain"]["longueur_mm"]
W = TABLE["terrain"]["largeur_mm"]
H_AXE = TABLE["terrain"]["hauteur_axe_barres_mm"]          # hauteur de l'axe des barres
R = TABLE["balle"]["diametre_mm"] / 2
BUT_Y0, BUT_Y1 = TABLE["buts"]["y_min_mm"], TABLE["buts"]["y_max_mm"]
HX = TABLE["joueur"]["epaisseur_x_mm"] / 2                  # demi-épaisseur du joueur
HY = TABLE["joueur"]["largeur_y_mm"] / 2                    # demi-largeur
PIED = TABLE["joueur"]["pied_sous_axe_mm"]                  # du centre de l'axe au bout du pied
TETE = TABLE["joueur"]["tete_au_dessus_axe_mm"]
ORDRE = ["gardien", "defense", "milieu", "attaque"]
NJ_MAX = 5

# ---------------------------------------------------------------- colonnes des tableaux
# Barres : une ligne par barre (0..3 robot, 4..7 humain)
(B_X, B_SENS, B_SMIN, B_SMAX, B_S, B_V, B_SC, B_TH, B_OM, B_THC, B_MODE, B_OMC,
 B_VMAX, B_AMAX, B_WMAX, B_AROT, B_TC, B_EV, B_THLIM, B_NCOL) = range(20)
# B_THLIM (v3) : butée de rotation (rad, 0 = pas de butée : tours complets possibles).
# Le robot a une butée à ±90° (la bague rentrerait dans la courroie) ; l'humain n'en a pas.
# Balle
(A_X, A_Y, A_VX, A_VY, A_PIN, A_PINJ, A_NCOL) = range(7)
# Paramètres physiques
(P_DT, P_DEC, P_VMAXB, P_PX, P_PY, P_EB, P_EJ, P_EP, P_NZ, P_ADH, P_VBLOC, P_NCOL) = range(12)
# Événements (contacts balle-joueur pendant un appel)
(E_BARRE, E_NOUVEAU, E_BLOC, E_DEBUT_BLOC, E_VX0, E_VY0, E_VX1, E_VY1, E_NCOL) = range(9)
E_MAX = 64
W_BLOC = 15.0          # rad/s : au-delà, un pied qui appuie sur la balle ne cale pas, il la chasse


# ---------------------------------------------------------------- noyau
@njit(cache=True)
def _barres(Bb, dt):
    """Un pas de dynamique pour toutes les barres : translation à rampe trapézoïdale,
    rotation à accélération bornée (moteur DC + encodeur)."""
    for i in range(Bb.shape[0]):
        # translation : vitesse visée = rampe de freinage, accélération bornée
        e = Bb[i, B_SC] - Bb[i, B_S]
        a = Bb[i, B_AMAX]
        vv = math.sqrt(2.0 * a * abs(e))
        if vv > Bb[i, B_VMAX]:
            vv = Bb[i, B_VMAX]
        if e < 0:
            vv = -vv
        dv = vv - Bb[i, B_V]
        lim = a * dt
        if dv > lim:
            dv = lim
        elif dv < -lim:
            dv = -lim
        Bb[i, B_V] += dv
        Bb[i, B_S] += Bb[i, B_V] * dt
        if Bb[i, B_S] < Bb[i, B_SMIN]:
            Bb[i, B_S] = Bb[i, B_SMIN]
            Bb[i, B_V] = 0.0
        elif Bb[i, B_S] > Bb[i, B_SMAX]:
            Bb[i, B_S] = Bb[i, B_SMAX]
            Bb[i, B_V] = 0.0
        # rotation
        ar = Bb[i, B_AROT]
        wm = Bb[i, B_WMAX]
        butee = Bb[i, B_THLIM]
        if Bb[i, B_MODE] == 0.0:                       # angle visé (le plus court chemin)
            e = Bb[i, B_THC] - Bb[i, B_TH]
            if butee <= 0.0:                           # v3 : avec butée, pas de passage par l'arrière
                e = (e + math.pi) % (2.0 * math.pi) - math.pi
            wv = 0.95 * math.sqrt(2.0 * ar * abs(e))
            if Bb[i, B_OMC] > 0.0 and Bb[i, B_OMC] < wm:   # v3 : vitesse maxi demandée (frappe dosée)
                wm = Bb[i, B_OMC]
            if wv > wm:
                wv = wm
            if e < 0:
                wv = -wv
        else:                                          # vitesse visée (tir, tour complet)
            wv = Bb[i, B_OMC]
            if wv > wm:
                wv = wm
            elif wv < -wm:
                wv = -wm
        dw = wv - Bb[i, B_OM]
        lim = ar * dt
        if dw > lim:
            dw = lim
        elif dw < -lim:
            dw = -lim
        Bb[i, B_OM] += dw
        Bb[i, B_TH] += Bb[i, B_OM] * dt
        if butee > 0.0:                                # v3 : butée (choc sans rebond)
            if Bb[i, B_TH] > butee:
                Bb[i, B_TH] = butee
                if Bb[i, B_OM] > 0.0:
                    Bb[i, B_OM] = 0.0
            elif Bb[i, B_TH] < -butee:
                Bb[i, B_TH] = -butee
                if Bb[i, B_OM] < 0.0:
                    Bb[i, B_OM] = 0.0
        Bb[i, B_TC] += dt


@njit(cache=True)
def _evenement(E, nE, i, nouveau, bloc, debut, vx0, vy0, vx1, vy1, Bb):
    k = int(Bb[i, B_EV])
    if k >= 0 and not nouveau:                         # même contact qui continue
        E[k, E_VX1] = vx1
        E[k, E_VY1] = vy1
        if bloc:
            E[k, E_BLOC] = 1.0
        if debut:
            E[k, E_DEBUT_BLOC] = 1.0
        return
    if nE[0] >= E.shape[0]:
        return
    k = nE[0]
    nE[0] += 1
    E[k, E_BARRE] = i
    E[k, E_NOUVEAU] = 1.0 if nouveau else 0.0
    E[k, E_BLOC] = 1.0 if bloc else 0.0
    E[k, E_DEBUT_BLOC] = 1.0 if debut else 0.0
    E[k, E_VX0] = vx0
    E[k, E_VY0] = vy0
    E[k, E_VX1] = vx1
    E[k, E_VY1] = vy1
    Bb[i, B_EV] = k


@njit(cache=True)
def _contacts(A, Bb, base, nj, P, E, nE):
    """Contacts balle (sphère posée sur le terrain) / joueurs (boîtes qui tournent)."""
    dt = P[P_DT]
    pin_avant = int(A[A_PIN])
    pin, pinj = -1, -1
    for i in range(Bb.shape[0]):
        X = Bb[i, B_X]
        if abs(A[A_X] - X) > PIED + R + 2.0:
            continue
        th = Bb[i, B_TH]
        sens = Bb[i, B_SENS]
        c, s = math.cos(th), math.sin(th)
        ux, uz = sens * s, -c          # axe du corps, de la barre vers le pied
        tx, tz = sens * c, s           # épaisseur du joueur
        for j in range(nj[i]):
            yj = base[i, j] + Bb[i, B_S]
            ry = A[A_Y] - yj
            if abs(ry) > HY + R:
                continue
            rx = A[A_X] - X
            rz = R - H_AXE
            # point du joueur le plus proche du centre de la balle (dans le repère du joueur)
            au = rx * ux + rz * uz
            if au < -TETE:
                au = -TETE
            elif au > PIED:
                au = PIED
            at = rx * tx + rz * tz
            if at < -HX:
                at = -HX
            elif at > HX:
                at = HX
            ay = ry
            if ay < -HY:
                ay = -HY
            elif ay > HY:
                ay = HY
            dx = rx - (au * ux + at * tx)
            dy = ry - ay
            dz = rz - (au * uz + at * tz)
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            # balle déjà bloquée par ce pied : petite tolérance pour qu'elle reste bloquée
            if d >= (R + 1.0 if pin_avant == i else R):
                continue
            if d < 1e-6:                               # centre dans le joueur (très rare)
                sg = 1.0 if rx * tx >= 0 else -1.0
                nx, ny, nz = sg * tx, 0.0, sg * tz
                pen = R
            else:
                nx, ny, nz = dx / d, dy / d, dz / d     # normale : du joueur vers la balle
                pen = max(0.0, R - d)
            # vitesse du point de contact du pied (rotation + translation de la barre)
            om = Bb[i, B_OM]
            gx = au * tx - at * ux                      # vitesse du point par rad/s
            gz = au * tz - at * uz
            vfx, vfy, vfz = om * gx, Bb[i, B_V], om * gz
            vx0, vy0 = A[A_VX], A[A_VY]
            vn = (vx0 - vfx) * nx + (vy0 - vfy) * ny + (0.0 - vfz) * nz
            nh2 = nx * nx + ny * ny
            nh = math.sqrt(nh2)
            vx, vy = vx0, vy0
            # le pied appuie sur la balle par le haut ; une balle qui arrive trop vite rebondit
            # (un contact surtout sur le côté du joueur n'est pas un blocage)
            # Un pied qui tourne vite ne cale pas sur la balle : l'inertie de la barre la
            # chasse (c'est comme ça qu'on sort une balle coincée sous un joueur).
            bloc = nz < -P[P_NZ] and abs(ny) < 0.7 and abs(om) < W_BLOC and \
                (pin_avant == i or abs(vn) < P[P_VBLOC])
            if bloc:
                # la balle qui arrive contre le pied incliné est amortie (rebond faible)
                if nh > 1e-6:
                    hx, hy = nx / nh, ny / nh
                    vb = vx * hx + vy * hy
                    if vb < 0:
                        vx -= (1.0 + P[P_EP]) * vb * hx
                        vy -= (1.0 + P[P_EP]) * vb * hy
                # le pied qui appuie ne peut pas traverser la balle (coincée contre le terrain) :
                # le moteur cale, au lieu d'éjecter la balle sur le côté
                g = gx * nx + gz * nz
                if abs(g) > 1.0:
                    if om * g > 0:
                        Bb[i, B_OM] = 0.0              # moteur calé : le pied s'arrête
                        vfx = 0.0
                    # recul du pied seulement s'il a du bras de levier ; sinon (appui dans
                    # l'axe de la barre) c'est la balle qui est repoussée, plus bas
                    dth = -pen / g if (pen > 0 and abs(g) > 10.0) else 0.0
                    if dth > 0.05:
                        dth = 0.05
                    elif dth < -0.05:
                        dth = -0.05
                    Bb[i, B_TH] += dth
                # adhérence : la balle coincée suit le pied (glisse si trop brutal).
                # Pas d'adhérence quand le pied se relève : plus d'appui, plus de frottement.
                if om * g < 0:
                    ddx, ddy = 0.0, 0.0
                else:
                    ddx, ddy = vfx - vx, vfy - vy
                dd = math.sqrt(ddx * ddx + ddy * ddy)
                lim = P[P_ADH] * dt
                if dd > lim:
                    ddx *= lim / dd
                    ddy *= lim / dd
                vx += ddx
                vy += ddy
                lim_pen = 2.0 if abs(g) > 10.0 else 0.3
                if nh > 1e-6 and pen > lim_pen:         # ne sort la balle que si elle est enfoncée
                    corr = min(pen - lim_pen, 1.0) / nh
                    A[A_X] += nx * corr
                    A[A_Y] += ny * corr
                pin, pinj = i, j
            else:
                if vn < 0:
                    J = -(1.0 + P[P_EJ]) * vn / max(nh2, 0.25)
                    vx += J * nx
                    vy += J * ny
                if nh > 1e-6:
                    corr = min(pen / nh, 6.0)
                    A[A_X] += nx / nh * corr
                    A[A_Y] += ny / nh * corr
            A[A_VX], A[A_VY] = vx, vy
            if (vn < 0 and pen > 0) or bloc:
                _evenement(E, nE, i, Bb[i, B_TC] > 0.03, bloc, bloc and pin_avant != i,
                           vx0, vy0, vx, vy, Bb)
                Bb[i, B_TC] = 0.0
    A[A_PIN] = pin
    A[A_PINJ] = pinj


@njit(cache=True)
def _bandes(A, P):
    """Rebonds sur les bandes et les poteaux. Renvoie 1 = but du robot, 2 = but de l'humain."""
    e = P[P_EB]
    if A[A_Y] < R:
        A[A_Y] = R
        A[A_VY] = abs(A[A_VY]) * e
    elif A[A_Y] > W - R:
        A[A_Y] = W - R
        A[A_VY] = -abs(A[A_VY]) * e
    for cote in range(2):
        ligne = 0.0 if cote == 0 else L
        sg = 1.0 if cote == 0 else -1.0          # vers l'intérieur du terrain
        d = (A[A_X] - ligne) * sg                # distance à la ligne de but (positive = terrain)
        if d >= R:
            continue
        y = A[A_Y]
        if BUT_Y0 < y < BUT_Y1:                  # devant la bouche du but
            if d < -R:
                return 2 if cote == 0 else 1     # balle entièrement entrée
            for k in range(2):                   # poteaux
                py = BUT_Y0 if k == 0 else BUT_Y1
                ex, ey = A[A_X] - ligne, A[A_Y] - py
                dist = math.sqrt(ex * ex + ey * ey)
                if 1e-6 < dist < R:
                    nx, ny = ex / dist, ey / dist
                    A[A_X] = ligne + nx * R
                    A[A_Y] = py + ny * R
                    vn = A[A_VX] * nx + A[A_VY] * ny
                    if vn < 0:
                        A[A_VX] -= (1.0 + e) * vn * nx
                        A[A_VY] -= (1.0 + e) * vn * ny
        elif d >= 0.0:                            # bande pleine
            A[A_X] = ligne + sg * R
            A[A_VX] = sg * abs(A[A_VX]) * e
        else:
            # centre au-delà de la ligne mais hors de la bouche : la balle est dans
            # l'entrée du but, contre un poteau -> on la remet dans la bouche
            # (avant, elle pouvait passer derrière la bande et revenir dans le but)
            A[A_Y] = BUT_Y0 + 0.5 if y <= BUT_Y0 else BUT_Y1 - 0.5
            if (A[A_VY] < 0 and y <= BUT_Y0) or (A[A_VY] > 0 and y >= BUT_Y1):
                A[A_VY] = -A[A_VY] * e
    return 0


@njit(cache=True)
def avancer(n, A, Bb, base, nj, P, E, nE):
    """Simule n pas de physique (dt chacun). Renvoie (but, pas effectués) ;
    but : 0 = aucun, 1 = marqué par le robot, 2 = marqué par l'humain."""
    dt = P[P_DT]
    for i in range(Bb.shape[0]):
        Bb[i, B_EV] = -1.0
    nE[0] = 0
    for k in range(n):
        _barres(Bb, dt)
        vx, vy = A[A_VX], A[A_VY]
        v = math.sqrt(vx * vx + vy * vy)
        if v > P[P_VMAXB]:
            vx *= P[P_VMAXB] / v
            vy *= P[P_VMAXB] / v
            v = P[P_VMAXB]
        if v > 0:
            f = 1.0 - P[P_DEC] * dt / v
            if f < 0:
                f = 0.0
            vx *= f
            vy *= f
        vx += P[P_PX] * dt
        vy += P[P_PY] * dt
        A[A_VX], A[A_VY] = vx, vy
        A[A_X] += vx * dt
        A[A_Y] += vy * dt
        _contacts(A, Bb, base, nj, P, E, nE)
        but = _bandes(A, P)
        v = math.sqrt(A[A_VX] * A[A_VX] + A[A_VY] * A[A_VY])
        if v > P[P_VMAXB]:                       # vitesse plafonnée aussi après un choc
            A[A_VX] *= P[P_VMAXB] / v
            A[A_VY] *= P[P_VMAXB] / v
        if but != 0:
            return but, k + 1
    return 0, n


def compiler():
    """Force la compilation (la première fois : ~10-20 s, ensuite en cache)."""
    Bb = np.zeros((8, B_NCOL)); Bb[:, B_EV] = -1
    base = np.zeros((8, NJ_MAX)); nj = np.zeros(8, dtype=np.int64)
    A = np.array([L / 2, W / 2, 0, 0, -1, -1], dtype=float)
    P = np.zeros(P_NCOL); P[P_DT] = 0.001; P[P_VMAXB] = 9000; P[P_VBLOC] = 1500
    E = np.zeros((E_MAX, E_NCOL)); nE = np.zeros(1, dtype=np.int64)
    avancer(1, A, Bb, base, nj, P, E, nE)
