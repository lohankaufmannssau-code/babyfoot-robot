# ============================================================
# TEST_ZERO_ROTATION : teste la recherche du 0 de rotation (capteurs Hall) SANS lancer le jeu.
#   python3 test_zero_rotation.py                 (les 4 barres, l'une après l'autre)
#   python3 test_zero_rotation.py gardien defense (seulement celles-là)
# Ne touche PAS à la translation (les courroies restent où elles sont).
# AVANT : pieds à peu près verticaux (sinon il attend 20 s qu on les y mette), alimentation DC allumée.
# Pendant le maintien (5 s) : pousse doucement un pied à la main -> il doit revenir à 0.
# Réglages : en haut de moteurs.py (SEUIL_HALL, ROT_PWM_MIN, ROT_KP, ...).
# ============================================================
import sys
import time

import moteurs as M

noms = sys.argv[1:] or ["gardien", "defense", "milieu", "attaque"]
lien = M.LienMoteurs(20000)
print("Hall au repos :", {n: lien.hall(M.VOIE_ESP[n]) for n in noms})
try:
    for n in noms:
        v = M.VOIE_ESP[n]
        print("\n%s : recherche du 0..." % n)
        lien.rot_zero[v] = M.referencer_rotation(lien, n, v)
        if lien.rot_zero[v] is None:
            continue
        print("  maintien à 0 pendant 5 s (pousse le pied à la main)...")
        t0 = time.monotonic()
        while time.monotonic() - t0 < 5:
            lien.envoyer()
            time.sleep(0.005)
        print("  écart au 0 : %+d comptes (%+.1f°)" % (
            lien.rot_pos(v) - lien.rot_zero[v], (lien.rot_pos(v) - lien.rot_zero[v]) * 360 / M.COMPTES_PAR_TOUR))
    print("\nRetour de toutes les barres à 0, puis roue libre.")
    M.rotation_au_zero(lien, [M.VOIE_ESP[n] for n in noms])
except KeyboardInterrupt:
    print("\nInterrompu : retour à 0.")
    M.rotation_au_zero(lien, [M.VOIE_ESP[n] for n in noms])
finally:
    lien.fermer()
    print("Fini.")
