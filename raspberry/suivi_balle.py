# ============================================================
# SUIVI_BALLE : choisit, parmi les taches candidates, celle qui est VRAIMENT la balle.   [24/11]
#
# Avec la lumière par-dessus, la caméra ne voit que des ombres : balle et pieds se ressemblent.
# Au lieu de prendre « la tache la plus ronde » à chaque image, on SUIT la balle :
#   - on prédit où elle doit être (position + vitesse) et on prend la tache la plus proche ;
#     une tache loin de là (pied, reflet) est ignorée ;
#   - nos propres pieds (position connue par les moteurs) ne sont pas pris pour la balle,
#     sauf si la tache est grosse et ronde (balle sous / contre le pied) ;
#   - balle perdue : rien n'est inventé ; on la retrouve près de la prédiction ;
#   - après une vraie perte (> PISTE_MAX_S), une nouvelle tache n'est acceptée que si elle
#     reste au même endroit N_CONFIRMATION images (remise en jeu, pas un pied qui passe) ;
#   - si la piste est figée sur une tache immobile alors qu'une autre tache bouge de façon
#     régulière ailleurs, on bascule sur celle qui bouge (la vraie balle).
# ============================================================
import math

import cv2

PISTE_MAX_S = 0.6           # s sans balle : la piste est perdue, on recommence la recherche
PORTE_MM = 55.0             # rayon de recherche autour de la position prédite...
PORTE_PAR_MM_S = 0.06       # ... + 6 % de la vitesse (balle rapide : prédiction moins sûre)
N_CONFIRMATION = 3          # images au même endroit pour accepter une nouvelle balle
MEME_ENDROIT_MM = 25.0
N_RIVAL = 6                 # images d'affilée d'une autre tache qui bouge -> on bascule
CHEMIN_RIVAL_MM = 40.0
IMMOBILE_S = 2.0            # piste immobile depuis ça (tache figée ?) -> la bascule est permise
PERDUE_BASCULE_S = 0.25     # ... ou balle de la piste pas vue depuis ça
PIED_X_MM, PIED_Y_MM = 30.0, 26.0   # tache dans cette zone autour d'un de NOS pieds...
PIED_AIRE_MAX = 0.9         # ... plus petite que 90 % d'une balle...
PIED_RONDEUR = 0.75         # ... ou pas bien ronde -> c'est le pied


class SuiviBalle:
    def __init__(self, pixel_vers_mm, H, E, aire_balle, rondeur, pieds=None):
        self.vers_mm = lambda x, y: pixel_vers_mm(H, x / E, y / E)
        self.aire = aire_balle
        self.rondeur = rondeur
        self.pieds = pieds                  # fonction -> [(X, Y), ...] de nos pieds, ou None
        self.p = None                       # (t, X, Y, vx, vy) : dernière position sûre
        self.t_vue = -1e9                   # dernière image où la piste a trouvé sa balle
        self.t_bouge = -1e9                 # dernière fois que la piste a bougé
        self.essais = []                    # pistes tentatives des autres taches

    # ---------- outils ----------
    def _centre(self, c):
        (xs, ys), _ = cv2.minEnclosingCircle(c)
        return self.vers_mm(xs, ys)

    def _est_un_pied(self, c, X, Y):
        if self.pieds is None:
            return False
        try:
            ps = self.pieds()
        except Exception:
            return False
        if not any(abs(X - px) < PIED_X_MM and abs(Y - py) < PIED_Y_MM for px, py in ps):
            return False
        return cv2.contourArea(c) / self.aire < PIED_AIRE_MAX or self.rondeur(c) < PIED_RONDEUR

    def _tentatives(self, ks, t):
        """Petites pistes pour les taches hors de la piste principale (une par tache).
        Retourne la liste [(piste, k)] des taches de cette image avec leur piste."""
        nouvelles, res = [], []
        for k in ks:
            _, X, Y = k
            best = None
            for p in self.essais:
                dt = max(1e-3, t - p["t"])
                d = math.hypot(X - (p["X"] + p["vx"] * dt), Y - (p["Y"] + p["vy"] * dt))
                if d < MEME_ENDROIT_MM + 40 and (best is None or d < best[0]):
                    best = (d, p)
            if best is None:
                p = {"X": X, "Y": Y, "vx": 0.0, "vy": 0.0, "n": 1, "chemin": 0.0, "t": t}
            else:
                p = best[1]
                dt = max(1e-3, t - p["t"])
                p["chemin"] += math.hypot(X - p["X"], Y - p["Y"])
                p["vx"] = 0.5 * p["vx"] + 0.5 * (X - p["X"]) / dt
                p["vy"] = 0.5 * p["vy"] + 0.5 * (Y - p["Y"]) / dt
                p.update(X=X, Y=Y, n=p["n"] + 1, t=t)
            if p not in nouvelles:
                nouvelles.append(p)
                res.append((p, k))
        self.essais = nouvelles                     # les pistes sans tache cette image disparaissent
        return res

    def _demarrer(self, k, t):
        _, X, Y = k
        self.p = (t, X, Y, 0.0, 0.0)
        self.t_vue = self.t_bouge = t
        self.essais = []
        return [k[0]]

    # ---------- choix ----------
    def choisir(self, contours, t):
        """contours : taches candidates (déjà filtrées taille / rondeur). Retourne [la balle] ou []."""
        cands = []
        for c in contours:
            X, Y = self._centre(c)
            if not self._est_un_pied(c, X, Y):
                cands.append((c, X, Y))
        if self.p is not None and t - self.t_vue > PISTE_MAX_S:
            self.p = None                                   # piste perdue
        # --- pas de piste : nouvelle balle, confirmée sur quelques images (celle qui bouge d'abord)
        if self.p is None:
            sures = [(p, k) for p, k in self._tentatives(cands, t) if p["n"] >= N_CONFIRMATION]
            if not sures:
                return []
            p, k = max(sures, key=lambda pk: (pk[0]["chemin"] > 8.0, self.rondeur(pk[1][0])))   # qui bouge d abord
            return self._demarrer(k, t)
        # --- piste : la tache la plus proche de la position prédite
        t0, X0, Y0, vx, vy = self.p
        dt = max(1e-3, t - t0)
        Xp, Yp = X0 + vx * dt, Y0 + vy * dt
        porte = PORTE_MM + PORTE_PAR_MM_S * math.hypot(vx, vy)
        d = lambda k: math.hypot(k[1] - Xp, k[2] - Yp)
        proches = [k for k in cands if d(k) < porte]
        loin = [k for k in cands if d(k) >= porte]
        choisi = min(proches, key=d) if proches else None
        # une autre tache, ailleurs, qui bouge régulièrement : est-ce la vraie balle ?
        piste_douteuse = (t - self.t_bouge > IMMOBILE_S) or (t - self.t_vue > PERDUE_BASCULE_S)
        for p, k in self._tentatives(loin, t):
            if p["n"] >= N_RIVAL and p["chemin"] >= CHEMIN_RIVAL_MM and piste_douteuse:
                return self._demarrer(k, t)
        if choisi is None:
            return []
        c, X, Y = choisi
        nvx, nvy = (X - X0) / dt, (Y - Y0) / dt
        vx, vy = 0.5 * vx + 0.5 * nvx, 0.5 * vy + 0.5 * nvy
        if math.hypot(X - X0, Y - Y0) > 3.0:
            self.t_bouge = t
        self.p = (t, X, Y, vx, vy)
        self.t_vue = t
        return [c]
