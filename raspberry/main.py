# ============================================================
# MAIN (4 barres) : 2 processus
#   - processus "moteurs" : référencement puis suivi des barres calibrées
#                           (les pas sont faits par l'ESP32, voir moteurs.py)
#   - processus principal : interface (écrans, bouton, buts, son) + vision + décision
#                           (stratégie à règles ou IA, selon le niveau)
# Barres utilisées : celles qui ont reglages_axes.json + calibration_<axe>.json.
#
# Déroulement :
#   1. animation de démarrage sur les écrans pendant le référencement des barres
#   2. menu : clic = niveau (1 facile, 2 normal, 3 IA), appui long = démarrer
#   3. partie : vision + décision ; buts vus par la caméra (buts_camera.py) ; appui long ou
#      victoire -> retour au menu
# Ctrl+C dans le terminal : tout s'arrête proprement.
# ============================================================
import os
import threading

import config_axes
import ia_reelle
import interface
import moteur
import moteurs
import strategie
import vision

BUTS_CAMERA = True           # [buts caméra] la caméra détecte aussi les buts (buts_camera.py)
FRAPPES = True               # [frappes] niveaux 1-2 : frappes simples (rotation ±90°, frappes.py)
FACTEUR_VITESSE = {1: 0.5, 2: 1.0, 3: 1.0}    # vitesse maxi des barres selon le niveau


def surveiller_moteurs(m, fin):
    """Arrête la partie si le processus moteurs s'arrête (erreur)."""
    while not fin.wait(0.2):
        if m.arret.is_set() or not m.is_alive():
            fin.set()


if __name__ == "__main__":
    noms = config_axes.axes_actifs()
    if not noms:
        raise SystemExit("Aucune barre calibrée (reglages_axes.json / calibration_<axe>.json).")
    print("Barres en jeu :", ", ".join(noms))

    import calibration_demarrage                 # [calib demarrage] écrans : retire la balle, bouge les barres,
    calibration_demarrage.calibrer()             # [calib demarrage] puis allume le transfo et appuie
    consignes = {n: moteur.Consigne() for n in noms}
    m = moteurs.ProcessusMoteurs(consignes)
    m.start()
    ui = interface.Interface()               # GPIO / écrans ouverts APRÈS le démarrage du processus moteurs

    # La vision utilise les autres cœurs, les moteurs gardent le leur
    try:
        os.sched_setaffinity(0, set(range(os.cpu_count())) - {moteur.CPU_MOTEUR})
    except (AttributeError, OSError):
        pass

    try:
        # Animation pendant le référencement (elle attend que les barres soient prêtes)
        ui.animation_demarrage(pret=m.pret.is_set, erreur=lambda: not m.is_alive())
        while not m.pret.wait(0.1):
            if not m.is_alive():
                break
        erreur = m.lire_erreur()
        if erreur is not None or not m.is_alive():
            raise SystemExit(f"Erreur moteur : {erreur}")

        barres = strategie.creer_barres(consignes, m.positions, noms)   # rotation : frappes.py / moteurs.py
        gardien = next((b for b in barres if b.nom == "gardien"), None)

        pilote = None
        if ia_reelle.disponible():
            pilote = ia_reelle.PiloteIA(consignes, m.positions, noms, m=m)   # [ia v3] rotation aussi
        else:
            print("Pas de ia_babyfoot.npz : le niveau 3 joue avec les règles.")
        ui.niveau = 2                            # IA pas encore adaptée à ±90° : règles + frappes par défaut

        frappeur = None                                  # [frappes]
        if FRAPPES:
            import frappes
            frappeur = frappes.Frappeur(m, noms)
        import buts_camera                               # [buts caméra]
        detecteur_buts = buts_camera.DetecteurButs(ui) if BUTS_CAMERA else None
        if detecteur_buts is not None:                   # [double verif]
            ui.verif_but = detecteur_buts.verifier
        import math as _m                                # [suivi2] où sont NOS pieds (vus de dessous)
        _cal = {n: config_axes.calibration(n) for n in noms}

        def pieds_robot():
            res = []
            for k, n in enumerate(m.noms):
                c = _cal.get(n)
                if not c or not c.get("x_ligne"):
                    continue
                y1 = config_axes.pas_vers_mm(c, m.positions[k])
                a = m.rot_angle[k]
                dx = 59.0 * _m.sin(_m.radians(a)) if a == a else 0.0
                res += [(float(c["x_ligne"]) + dx, y1 + d) for d in c["decalages"]]
            return res

        m.go.set()
        while True:
            niveau = ui.menu()                       # attend l'appui long
            if m.arret.is_set() or not m.is_alive():
                break
            m.facteur_vitesse.value = FACTEUR_VITESSE[niveau]
            ia = pilote if niveau == 3 else None
            print("=== Partie : niveau %d (%s) ===" % (niveau, "IA" if ia else "règles"))
            fin = threading.Event()
            threading.Thread(target=surveiller_moteurs, args=(m, fin), daemon=True).start()
            m.pause.set()                            # [decompte] pas de recalage pendant le 3-2-1
            ui.demarrer_partie(fin)

            def attendre_go():                       # [decompte] les barres ne bougent qu'après « GO »
                ui.compte_fini.wait(8)
                m.pause.clear()
            vision.run(None, fin,                    # jusqu'à la fin de la partie (ou Ctrl+C)
                       position_gardien=gardien.y1_actuel if gardien else None,
                       barres=None if ia else barres,
                       adversaires={},
                       pilote=buts_camera.ensemble(ia if ia else frappeur, detecteur_buts),
                       attendre=attendre_go,
                       pieds=pieds_robot)
            ui.attendre_fin_partie()
            if frappeur is not None:
                frappeur.repos()                     # [frappes] pieds à 0 au menu
            if ia is not None and hasattr(ia, "repos"):   # [ia v3]
                ia.repos()                                  # [ia v3] pieds à 0 au menu
            print("Score final : robot %d - %d joueurs" % (ui.score["robot"], ui.score["joueurs"]))
            if m.arret.is_set():
                break
    except KeyboardInterrupt:
        print("\nArrêt demandé.")
    except SystemExit as e:
        print(e)
    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        m.arret.set()
        m.join(timeout=30)                   # contrôle des pas perdus des 4 barres
        if m.is_alive():
            m.terminate()
        erreur = m.lire_erreur()
        if erreur is not None:
            print(f"Erreur moteur : {erreur}")
        try:
            ui.fermer()
        except Exception:
            pass
        print("Arrêt terminé.")
