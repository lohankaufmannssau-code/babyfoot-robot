# ============================================================
# MESURER_ENCODEUR : combien de comptes d'encodeur pour 1 tour de barre ?   [25/11]
# (à refaire quand on change de moteurs DC : le réducteur change ce nombre)
#
#   python3 mesurer_encodeur.py                  (les 4 barres)
#   python3 mesurer_encodeur.py gardien          (une seule)
#
# Les moteurs NE TOURNENT PAS : c'est toi qui tournes la barre À LA MAIN, doucement,
# d'un demi-tour : pieds à l'HORIZONTALE vers NOTRE but -> pieds à l'HORIZONTALE vers le but ADVERSE
# (180°, sans dépasser : butée vers 90°). 1 tour = 2 x ce qu'on mesure.
# ============================================================
import sys
import time

import moteurs as M

noms = sys.argv[1:] or ["gardien", "defense", "milieu", "attaque"]
lien = M.LienMoteurs(20000)
time.sleep(0.5)
res = {}
try:
    for n in noms:
        v = M.VOIE_ESP[n]
        print("\n=== %s ===" % n.upper())
        input("  Pieds à l'HORIZONTALE vers NOTRE but (en arrière), puis Entrée ")
        p0 = lien.rot_pos(v)
        input("  Tourne DOUCEMENT jusqu'à l'HORIZONTALE vers le but ADVERSE (demi-tour), puis Entrée ")
        p1 = lien.rot_pos(v)
        d = p1 - p0
        tour = 2 * abs(d)
        res[n] = tour
        print("  demi-tour = %+d comptes  ->  1 tour = %d comptes" % (d, tour))
        if d == 0:
            print("  0 compte : encodeur non branché / pas lu sur cette barre ?")
    if res:
        val = sorted(res.values())[len(res) // 2]
        print("\nRésultats :", res)
        print("Ancienne valeur (moteurs 333 tr/min) : %d" % M.COMPTES_PAR_TOUR)
        print("Nouvelle valeur conseillée : COMPTES_PAR_TOUR = %d" % val)
        if max(res.values()) - min(res.values()) > 0.1 * val:
            print("ATTENTION : les barres ne donnent pas le même nombre -> refais la mesure, ou un moteur est différent.")
finally:
    lien.fermer()
