# ============================================================
# VOIR v2 : regarder une partie simulée (vue de dessus) avec la nouvelle physique.
#   python voir.py                  règles (robot, rouge) contre règles (adversaire, bleu)
#   python voir.py --niveau 0.9     adversaire plus fort (0..1)
#   python voir.py --jouer          TU joues l'adversaire à la souris
#   python voir.py --ia modeles_v3\meilleure_ia.zip   l'IA entraînée joue le robot (avec --jouer : contre toi)
# Touches : Espace = pause   R = remise en jeu   + / - = vitesse   Échap = quitter
# À la souris (--jouer) : hauteur de la souris = tes 4 barres ;
#   clic gauche = tir (la barre qui a la balle), clic droit = arrêt / blocage,
#   molette = pieds levés (vers le haut) ou baissés (vers le bas).
# Dessin des joueurs : contour = ombre du joueur sur le terrain ; partie pleine = la partie
# assez basse pour toucher la balle. Anneau jaune = balle bloquée sous un pied.
# ============================================================
import argparse
import math

import pygame

import physique as ph
import gestes as G
from jeu import Jeu, L, W, R, HX, HY, PIED, TETE, H_AXE, BUT_Y0, BUT_Y1

ECH = 0.9
MARGE = 60


def px(x, y):
    return int(MARGE + x * ECH), int(MARGE + (W - y) * ECH)


def emprise(th, sens):
    """(x min, x max) de l'ombre du joueur, et de sa partie sous 2R (qui touche la balle)."""
    c, s = math.cos(th), math.sin(th)
    ux, uz, tx, tz = sens * s, -c, sens * c, s
    coins = [(au * ux + at * tx, H_AXE + au * uz + at * tz)
             for au, at in ((-TETE, -HX), (-TETE, HX), (PIED, HX), (PIED, -HX))]
    xs = [p[0] for p in coins]
    # découpe du rectangle par z <= 2R
    bas = []
    for k in range(4):
        a, b = coins[k], coins[(k + 1) % 4]
        if a[1] <= 2 * R:
            bas.append(a[0])
        if (a[1] - 2 * R) * (b[1] - 2 * R) < 0:
            f = (2 * R - a[1]) / (b[1] - a[1])
            bas.append(a[0] + f * (b[0] - a[0]))
    return (min(xs), max(xs)), ((min(bas), max(bas)) if bas else None)


def dessiner(ecran, j, police, textes, gestes):
    ecran.fill((25, 25, 30))
    pygame.draw.rect(ecran, (40, 130, 55), (*px(0, W), int(L * ECH), int(W * ECH)))
    pygame.draw.line(ecran, (220, 220, 220), px(L / 2, 0), px(L / 2, W), 1)
    for x0 in (-55, L):
        pygame.draw.rect(ecran, (200, 200, 200), (*px(x0, BUT_Y1), int(55 * ECH), int((BUT_Y1 - BUT_Y0) * ECH)), 2)
    for i in range(8):
        X = j.Bb[i, ph.B_X]
        pygame.draw.line(ecran, (170, 170, 170), px(X, -20), px(X, W + 20), 3)
        coul = (220, 50, 50) if i < 4 else (50, 110, 230)
        (a, b), bas = emprise(j.Bb[i, ph.B_TH], j.Bb[i, ph.B_SENS])
        for yj in j.joueurs_y(i):
            pygame.draw.rect(ecran, coul, (*px(X + a, yj + HY), max(1, int((b - a) * ECH)), int(2 * HY * ECH)), 2)
            if bas:
                pygame.draw.rect(ecran, coul, (*px(X + bas[0], yj + HY), max(2, int((bas[1] - bas[0]) * ECH)),
                                               int(2 * HY * ECH)))
    x, y = j.balle[:2]
    pygame.draw.circle(ecran, (80, 180, 255), px(x, y), int(R * ECH))
    if j.bloquee_par() is not None:
        pygame.draw.circle(ecran, (255, 220, 0), px(x, y), int(R * ECH) + 4, 3)
    v = math.hypot(*j.balle[2:]) / 1000
    haut = "ROBOT %d  -  %d ADVERSAIRE      balle %.1f m/s   t = %.1f s" % (j.score[0], j.score[1], v, j.t)
    ecran.blit(police.render(haut, True, (240, 240, 240)), (MARGE, 12))
    bas_y = ecran.get_height() - 30
    ecran.blit(police.render(textes, True, (200, 200, 200)), (MARGE, bas_y))
    for k, (nom, g) in enumerate(gestes):
        if g is not None:
            t = "%s : %s (%s)" % (nom, G.NOMS[g.type], j.noms[g.barre][1])
            ecran.blit(police.render(t, True, (255, 220, 120)), (MARGE + 420 * k, 36))


class RobotIA:
    """L'IA entraînée joue le robot, exactement comme dans l'environnement d'entraînement."""

    def __init__(self, jeu, modele):
        self.jeu, self.modele = jeu, modele
        self.g = G.Gestes(jeu, "robot")

    def jouer(self, contacts):
        from environnement import observation, appliquer_action, compenser
        m = self.jeu.mesure_balle("robot")
        balle = compenser(m)
        self.g.pas(balle, contacts)
        a, _ = self.modele.predict(observation(self.jeu, "robot", self.g, m), deterministic=True)
        appliquer_action(self.jeu, "robot", self.g, a, balle)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--niveau", type=float, default=0.6)
    ap.add_argument("--jouer", action="store_true")
    ap.add_argument("--ia", help="modèle entraîné (.zip) pour le robot")
    a = ap.parse_args()
    pygame.init()
    ecran = pygame.display.set_mode((int(L * ECH) + 2 * MARGE, int(W * ECH) + 2 * MARGE + 20))
    pygame.display.set_caption("Babyfoot v3 - simulation")
    police = pygame.font.SysFont("consolas", 17)
    horloge = pygame.time.Clock()
    ph.compiler()

    j = Jeu()
    if a.ia:
        from stable_baselines3 import PPO
        robot = RobotIA(j, PPO.load(a.ia, device="cpu"))
    else:
        robot = G.StrategieRegles(j, "robot", 1.0)
    adv = None if a.jouer else G.StrategieRegles(j, "humain", a.niveau)
    moi = G.Gestes(j, "humain") if a.jouer else None
    leve = 0.0
    vitesse, pause = 1.0, False
    contacts = []
    texte = ("IA" if a.ia else "règles") + " contre " + ("toi (souris)" if a.jouer else "règles niv. %.1f" % a.niveau)

    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_SPACE:
                    pause = not pause
                elif ev.key == pygame.K_r:
                    j.engager()
                elif ev.unicode in ("+", "="):
                    vitesse = min(8, vitesse * 2)
                elif ev.unicode == "-":
                    vitesse = max(0.125, vitesse / 2)
            if a.jouer and ev.type == pygame.MOUSEBUTTONDOWN:
                balle = j.vers_camp("humain", *j.balle)
                if ev.button == 1:
                    moi.lancer(G.TIR, balle, 0.0, 1.0)
                elif ev.button == 3:
                    moi.lancer(G.ARRET, balle, cote=0)
            if a.jouer and ev.type == pygame.MOUSEWHEEL:
                leve = max(0.0, min(math.radians(85), leve + ev.y * math.radians(15)))
        if not pause:
            for _ in range(max(1, int(vitesse))):
                robot.jouer(contacts)
                if adv:
                    adv.jouer(contacts)
                else:
                    balle = j.vers_camp("humain", *j.balle)
                    moi.pas(balle, contacts)
                    y = W - (pygame.mouse.get_pos()[1] - MARGE) / ECH
                    for i in range(4, 8):
                        if i == moi.barre_occupee():
                            continue
                        sv = G.choisir_joueur(j, i, "humain", W - y)[0]
                        j.viser_camp(i, "humain", sv)
                        j.viser_angle(i, leve)
                but, contacts = j.avancer()
                if but or j.fini():
                    j.engager()
        gestes = [("robot", robot.g.actif), ("adversaire", (adv.g if adv else moi).actif)]
        dessiner(ecran, j, police, texte + "   x%g%s" % (vitesse, "  PAUSE" if pause else ""), gestes)
        pygame.display.flip()
        horloge.tick(56 if vitesse >= 1 else 56 * vitesse)


if __name__ == "__main__":
    main()
