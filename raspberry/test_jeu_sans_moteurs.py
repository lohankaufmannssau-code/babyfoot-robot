# ============================================================
# TEST_JEU_SANS_MOTEURS : écrans + son + bande LED, SANS moteurs ni caméra.   [24/11]
#   python3 test_jeu_sans_moteurs.py
# Déroulé : animation de démarrage -> menu (clic = niveau, appui long = démarrer)
#   -> compte à rebours -> partie : touches au clavier pour simuler les buts :
#        r + Entrée = but pour le ROBOT     j + Entrée = but pour les JOUEURS
#        q + Entrée = fin de la partie (retour au menu)
#   Ctrl+C pour tout arrêter.
# ============================================================
import threading
import time

import interface

ui = interface.Interface()
try:
    ui.animation_demarrage(pret=lambda: True, erreur=lambda: False)
    while True:
        niveau = ui.menu()
        print("=== Partie de test (niveau %d) : r = but robot, j = but joueurs, q = fin ===" % niveau)
        fin = threading.Event()
        ui.demarrer_partie(fin)
        while not fin.is_set():
            c = input("> ").strip().lower()
            if c == "r":
                ui.buts.put("robot")
            elif c == "j":
                ui.buts.put("joueurs")
            elif c == "q":
                fin.set()
            time.sleep(0.1)
        ui.attendre_fin_partie()
        print("Score final : robot %d - %d joueurs" % (ui.score["robot"], ui.score["joueurs"]))
except KeyboardInterrupt:
    print("\nArrêt.")
finally:
    ui.fermer()
    print("Fini.")
