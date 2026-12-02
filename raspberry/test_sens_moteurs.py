# ============================================================
# TEST_SENS_MOTEURS : chaque moteur DC tourne-t-il dans le bon sens ?   [25/11]
# (à faire après un changement de moteurs ou de câblage)
#
#   python3 test_sens_moteurs.py                 (les 4 barres)
#   python3 test_sens_moteurs.py gardien         (une seule)
#
# AVANT : pieds VERTICAUX, alimentation 12 V allumée, mains loin des barres, rien devant les pieds.
# Pour chaque barre : petit coup de moteur dans le sens « + », arrêté par l'encodeur avant ~45°,
# puis retour. Le programme vérifie tout seul que l'ENCODEUR compte dans le même sens que le
# moteur (sinon la tenue à 0 s'emballerait), et toi tu dis vers quel but les pieds sont partis.
# Translation : rien ne bouge.
# ============================================================
import sys
import time

import lien_esp32 as L
import moteurs as M

ARRET_COMPTES = 120        # on coupe dès que la barre a tourné de ça (~30-45° selon le moteur)
PWM_ESSAIS = (250, 350, 450, 600)   # ‰ : on monte jusqu'à ce que ça bouge
DUREE_MAX = 0.25           # s par essai

noms = sys.argv[1:] or ["gardien", "defense", "milieu", "attaque"]
lien = M.LienMoteurs(20000)
esp = lien.esp


def commander(voie, rot):
    cmd = [(lien.cible[i], lien.vmax[i], L.ROT_LIBRE, 0, 0) for i in range(4)]
    cmd[voie] = (lien.cible[voie], lien.vmax[voie]) + rot
    esp.consigne(cmd)


def freiner(voie, duree=0.25):
    t0 = time.monotonic()
    while time.monotonic() - t0 < duree:
        commander(voie, (L.ROT_PWM, 0, 1000))      # 0 % = frein
        time.sleep(0.005)
    commander(voie, (L.ROT_LIBRE, 0, 0))


def impulsion(voie, signe):
    """Pousse dans le sens signe (+1/-1) jusqu'à ARRET_COMPTES ; -> (pwm utilisé, déplacement en comptes)."""
    for pwm in PWM_ESSAIS:
        p0 = esp.etat["rot_pos"][voie]
        t0 = time.monotonic()
        while time.monotonic() - t0 < DUREE_MAX:
            if abs(esp.etat["rot_pos"][voie] - p0) >= ARRET_COMPTES:
                break
            commander(voie, (L.ROT_PWM, signe * pwm, 1000))
            time.sleep(0.003)
        freiner(voie)
        d = esp.etat["rot_pos"][voie] - p0
        if abs(d) > 15:
            return pwm, d
    return None, 0


resultats = {}
try:
    for n in noms:
        v = M.VOIE_ESP[n]
        print("\n=== %s (voie %d) ===" % (n.upper(), v + 1))
        input("  Pieds VERTICAUX, mains loin -> Entrée ")
        pwm, d = impulsion(v, +1)
        if pwm is None:
            print("  -> le moteur n'a PAS bougé (même à %d ‰) : câble moteur, L298N, ou encodeur muet ?" % PWM_ESSAIS[-1])
            resultats[n] = "ne bouge pas"
            continue
        enc_ok = d > 0
        print("  moteur « + » à %d ‰ : l'encodeur a compté %+d  -> %s" % (
            pwm, d, "OK (même sens)" if enc_ok else "INVERSÉ (encodeur à l'envers du moteur)"))
        rep = input("  Les pieds sont partis vers quel but ? a = ADVERSE, n = NOTRE but : ").strip().lower()
        avant = rep.startswith("a")
        impulsion(v, -1)                                 # retour vers la verticale
        resultats[n] = (enc_ok, avant, pwm)
    print("\n================ BILAN ================")
    for n, r in resultats.items():
        if isinstance(r, str):
            print("%-8s : %s" % (n, r))
            continue
        enc_ok, avant, pwm = r
        if not enc_ok:
            conseil = "INVERSER les 2 fils du MOTEUR sur le L298N (ou A/B de l'encodeur), puis refaire le test"
        else:
            conseil = "OK -> SENS_AVANT[\"%s\"] = %d" % (n, 1 if avant else -1)
        print("%-8s : encodeur %s, « + » = vers %s but, démarre à %d ‰  ->  %s" % (
            n, "ok" if enc_ok else "INVERSÉ", "l'ADVERSE" if avant else "NOTRE", pwm, conseil))
    print("SENS_AVANT actuel dans moteurs.py :", M.SENS_AVANT)
finally:
    for n in noms:
        commander(M.VOIE_ESP[n], (L.ROT_LIBRE, 0, 0))
    lien.fermer()
    print("Fini (moteurs en roue libre).")
