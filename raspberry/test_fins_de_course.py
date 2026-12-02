# ============================================================
# TEST DES FINS DE COURSE (Pi) + référencement des courroies (pas faits par l'ESP32)
#   python3 test_fins_de_course.py
#
# 1. LECTURE : affiche les 4 fins de course en direct -> appuie dessus à la main.
# 2. SENS    : pour chaque barre, petit mouvement lent de 40 pas (~16 mm) VERS son fin de
#              course : tu confirmes que c'est le bon sens.
# 3. RÉFÉRENCEMENT : la barre va toucher son fin de course, se dégage, puis va au centre
#              (exactement ce que fait main.py au démarrage).
# Chariots AU MILIEU avant de commencer. Ctrl+C = arrêt immédiat.
# ============================================================
import time

import broches
import config_axes as ca
import moteur as m
import moteurs

NOMS = ["gardien", "defense", "milieu", "attaque"]
GPIO = m.GPIO


def lecture():
    if GPIO is None:
        print("Pas de GPIO (pas sur le Pi).")
        return
    GPIO.setmode(GPIO.BCM)
    GPIO.setwarnings(False)
    pins = {n: broches.AXES[n][2] for n in NOMS}
    for p in pins.values():
        GPIO.setup(p, GPIO.IN, pull_up_down=GPIO.PUD_UP)
    vus = {n: set() for n in NOMS}
    print("\n[1] Appuie sur chaque fin de course (15 s). APPUYÉ = ce que lit le programme.")
    t0 = time.monotonic()
    while time.monotonic() - t0 < 15:
        etats = []
        for n, p in pins.items():
            appuye = GPIO.input(p) == ca.reglages(n)["niveau_appuye"]
            vus[n].add(appuye)
            etats.append("%s %s" % (n, "APPUYÉ" if appuye else "  -   "))
        print("\r" + "   ".join(etats), end="   ", flush=True)
        time.sleep(0.05)
    print()
    for n in NOMS:
        if vus[n] == {True, False}:
            print("  %s (GPIO %d) : OK" % (n, pins[n]))
        elif vus[n] == {True}:
            print("  %s (GPIO %d) : toujours APPUYÉ -> câblage, ou niveau_appuye inversé" % (n, pins[n]))
        else:
            print("  %s (GPIO %d) : jamais appuyé -> pas testé, ou mal câblé" % (n, pins[n]))


def mouvements():
    noms = [n for n in NOMS if ca.calibration(n) and ca.reglages(n)["course_pas"]]
    print("\n[2] Connexion à l'ESP32... (barres calibrées : %s)" % ", ".join(noms))
    lien = moteurs.LienMoteurs(max(ca.reglages(n)["accel"] for n in noms))
    try:
        for n in noms:
            axe = moteurs.AxeMulti(n, lien)
            r = input("\n%s : [Entrée] tester, [s] passer : " % n).strip().lower()
            if r == "s":
                continue
            if axe.fin_course_appuye():
                print("  Fin de course déjà APPUYÉ : la barre s'en dégage d'abord.")
            else:
                print("  Petit mouvement lent VERS le fin de course (40 pas)...")
                axe._viser_brut(axe.pos - 40, m.V_RECHERCHE)
                axe._attendre(lambda: axe.v == 0.0 or axe.fin_course_appuye(), timeout=3)
                axe.stop()
                axe._attendre_arret()
                if input("  La barre est-elle allée VERS son fin de course ? (o/n) ").strip().lower() != "o":
                    print("  -> SENS INVERSÉ : dans reglages_axes.json (ou config_axes.py pour le gardien),")
                    print("     changer niveau_dir_eloigne de %d à %d pour %s." % (
                        ca.reglages(n)["niveau_dir_eloigne"], 1 - ca.reglages(n)["niveau_dir_eloigne"], n))
                    continue
            print("  Référencement (touche, se dégage, va au centre)...")
            axe.referencer()
            controle = axe.compter_jusquau_contact()
            axe.referencer()
            axe.aller_a(axe.centre(), v_max=400 * m.MICROPAS)
            print("  %s OK : contact %d pas après la marge, au centre (pos %d, J1 y = %.0f mm)." % (
                n, controle, axe.pos, axe.pas_vers_mm(axe.pos)))
    finally:
        lien.fermer()
        if GPIO is not None:
            GPIO.cleanup()


if __name__ == "__main__":
    try:
        lecture()
        if input("\nPasser aux mouvements ? (alimentation des moteurs ALLUMÉE, chariots au milieu) (o/n) "
                 ).strip().lower() == "o":
            mouvements()
    except KeyboardInterrupt:
        print("\nArrêt.")
