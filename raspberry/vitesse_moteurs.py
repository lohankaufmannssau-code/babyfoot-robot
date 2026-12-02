# ============================================================
# VITESSE_MOTEURS : vitesse MAXI de chaque moteur DC, en le faisant tourner EN CONTINU.   [25/11]
#
#   python3 vitesse_moteurs.py                 (les 4)
#   python3 vitesse_moteurs.py attaque         (un seul)
#
# !!! TOURS COMPLETS !!! Seulement si la barre PEUT faire des tours (moteur désaccouplé, ou rien
# qui vient taper : bague, courroie, câbles). Sinon : NE PAS LANCER.
# Chaque moteur : 2 s à pleine puissance (1 s de mise en vitesse + 1 s de mesure), puis frein.
# Vitesse lue à l'encodeur (déjà ramené à 1350 comptes/tour de barre par lien_esp32.py).
# ============================================================
import sys
import time

import lien_esp32 as L
import moteurs as M

noms = sys.argv[1:] or ["gardien", "defense", "milieu", "attaque"]
if input("Les barres peuvent-elles faire des TOURS COMPLETS sans rien taper ? (tape oui) ").strip().lower() != "oui":
    raise SystemExit("Annulé.")
lien = M.LienMoteurs(20000)
esp = lien.esp


def commander(voie, rot):
    cmd = [(lien.cible[i], lien.vmax[i], L.ROT_LIBRE, 0, 0) for i in range(4)]
    cmd[voie] = (lien.cible[voie], lien.vmax[voie]) + rot
    esp.consigne(cmd)


def tenir(voie, rot, duree):
    t0 = time.monotonic()
    while time.monotonic() - t0 < duree:
        commander(voie, rot)
        time.sleep(0.005)


res = {}
try:
    for n in noms:
        v = M.VOIE_ESP[n]
        input("\n%s : mains loin, Entrée pour lancer 2 s de rotation " % n.upper())
        tenir(v, (L.ROT_PWM, 1000, 1000), 1.0)                 # mise en vitesse
        p0, t0 = esp.etat["rot_pos"][v], time.monotonic()
        tenir(v, (L.ROT_PWM, 1000, 1000), 1.0)                 # mesure
        p1, t1 = esp.etat["rot_pos"][v], time.monotonic()
        tenir(v, (L.ROT_PWM, 0, 1000), 0.5)                    # frein
        commander(v, (L.ROT_LIBRE, 0, 0))
        deg_s = (p1 - p0) * 360.0 / M.COMPTES_PAR_TOUR / (t1 - t0)
        res[n] = deg_s
        print("  %s : %.0f°/s  =  %.0f tr/min" % (n, deg_s, deg_s / 6))
    print("\n=========== BILAN (vitesse à vide, pleine puissance) ===========")
    for n, d in res.items():
        print("%-8s : %5.0f°/s  = %4.0f tr/min" % (n, d, d / 6))
    print("(moteur 500 tr/min : ~3000°/s à vide sous 12 V ; 333 tr/min : ~2000°/s)")
finally:
    for n in noms:
        commander(M.VOIE_ESP[n], (L.ROT_LIBRE, 0, 0))
    lien.fermer()
    print("Fini (roue libre).")
