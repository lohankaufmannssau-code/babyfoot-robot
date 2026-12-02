# ============================================================
# TEST_FRAPPE : teste la rotation d'UNE barre sans lancer le jeu.     [23/11]
#   python3 test_frappe.py gardien        (gardien, defense, milieu ou attaque)
# 1) cherche le 0 (pieds à peu près verticaux au départ)
# 2) tourne à +45° pendant 1 s : REGARDE si les pieds partent vers le but ADVERSE
# 3) frappe de démonstration : arme en arrière, balaie vers l'avant à pleine puissance
# Translation non touchée. Rien devant les pieds !
# ============================================================
import sys
import time

import moteurs as M

nom = sys.argv[1] if len(sys.argv) > 1 else "gardien"
v = M.VOIE_ESP[nom]
cpd = M.COMPTES_PAR_TOUR / 360.0
sens = M.SENS_AVANT.get(nom, 1)
lien = M.LienMoteurs(20000)


def aller(angle, force, duree, noter=False):
    lien.rot_cible[v] = lien.rot_zero[v] + sens * angle * cpd
    lien.rot_pwm_max[v] = force
    t0 = time.monotonic()
    traces = []
    while time.monotonic() - t0 < duree:
        lien.envoyer()
        traces.append((time.monotonic() - t0, (lien.rot_pos(v) - lien.rot_zero[v]) * sens / cpd))
        time.sleep(0.004)
    if noter:
        for t, a in traces[::5]:
            print("   t=%.2f s  angle %+5.0f°" % (t, a))
    return traces


try:
    lien.rot_zero[v] = M.referencer_rotation(lien, nom, v)
    if lien.rot_zero[v] is None:
        raise SystemExit("Pas de 0 : test arrêté.")
    print("\n+45° pendant 1 s : les pieds doivent partir vers le BUT ADVERSE...")
    aller(45, 400, 1.0)
    aller(0, 400, 0.8)
    input("Ils sont partis vers le but adverse ? (Entrée pour continuer) ")
    print("\nFrappe : arme à -75°, puis balayage à +60° pleine puissance (freinage avant la cible)")
    aller(-75, 600, 0.6)
    tr = aller(75, 1000, 0.4, noter=True)
    print("  angle maxi atteint : %+.0f° (doit rester sous 90°)" % max(a for _, a in tr))
    debut = next((t for t, a in tr if a > -60), None)
    fin = next((t for t, a in tr if a > 60), None)
    if debut is not None and fin is not None:
        print("  balayage -60° -> +60° en %.2f s (%.0f°/s)" % (fin - debut, 120 / max(1e-3, fin - debut)))
    a1 = next((t for t, a in tr if a > -15), None)          # vitesse AU CONTACT (pied vertical)
    a2 = next((t for t, a in tr if a > 15), None)
    if a1 is not None and a2 is not None:
        print("  VITESSE AU CONTACT (-15° -> +15°) : %.0f°/s   (anciens moteurs : ~1250°/s)" % (30 / max(1e-3, a2 - a1)))
    aller(0, 400, 0.8)
finally:
    M.rotation_au_zero(lien, [v])
    lien.fermer()
    print("Fini.")
