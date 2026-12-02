# ============================================================
# TEST_ESP32 : vérifie le câblage de l'ESP32 depuis le Pi, élément par élément.
# Lancer dans le dossier qui contient lien_esp32.py :
#   python3 test_esp32.py            (ou : python3 test_esp32.py /dev/ttyACM1)
#
# Commandes (puis Entrée) :
#   ping            temps d'aller-retour Pi -> ESP32 -> Pi
#   voir            affiche tout pendant 5 s (positions, encodeurs, PWM, Hall)
#   enc             encodeurs pendant 20 s : tourne les barres À LA MAIN
#   hall            capteurs Hall pendant 20 s : passe l'aimant devant
#   dc N P          moteur DC N (1-4) à P pour mille (-1000..1000) pendant 1 s
#                   -> l'encodeur N doit bouger, + si P > 0
#   pas N D         courroie N (1-4) : avance de D pas (négatif = autre sens), lentement
#   broche G [F]    TEST de câblage : signal sur la GPIO G pendant 2 s (F = force en ‰, 400 par défaut)
#                   (moteur DC -> tourne ; PUL d'un pas à pas -> avance ; DIR -> rien)
#   ident           teste une par une les broches 1, 2, 10..14, 21, 38..43, 45, 47, 48
#                   et note ce que tu vois -> tableau de câblage à la fin
#   zero            remet toutes les positions à 0
#   stop            arrêt de tout       q   quitter
# PRUDENCE translation : chariots au MILIEU et petits déplacements d'abord (200 pas),
# les fins de course ne sont PAS surveillées par ce test.
# ============================================================
import sys
import threading
import time

from lien_esp32 import LienESP32, ROT_LIBRE, ROT_PWM, D_ARRET_GARDE, D_ERREUR_CRC

V_PAS_TEST = 800          # pas/s pour le test de translation
import os
from lien_esp32 import trouver_port
for _ in range(50):                      # l'ESP32 met quelques secondes à apparaître après branchement
    port = sys.argv[1] if len(sys.argv) > 1 else trouver_port()
    if os.path.exists(port):
        break
    if _ == 0:
        print("En attente de", port, "... (vérifie que le câble est sur le port « USB » de l'ESP32)")
    time.sleep(0.2)
else:
    print("Toujours pas de", port, "-> lance  lsusb  et  ls /dev/ttyACM*  et envoie le résultat à Claude")
    sys.exit(1)
time.sleep(0.5)
esp = LienESP32(port)

# Consigne courante (envoyée 50 fois/s par un fil de fond = chien de garde nourri)
cible = [0, 0, 0, 0]
rot = [(ROT_LIBRE, 0, 0)] * 4
verrou = threading.Lock()
actif = True


def emetteur():
    while actif:
        with verrou:
            barres = [(cible[i], V_PAS_TEST, rot[i][0], rot[i][1], rot[i][2]) for i in range(4)]
        esp.consigne(barres)
        time.sleep(0.02)


def attendre_etat():
    t0 = time.monotonic()
    while esp.etat is None and time.monotonic() - t0 < 2:
        time.sleep(0.05)
    return esp.etat


def ligne(e):
    d = e["drapeaux"]
    return ("pas %s | enc %s | pwm %s | hall %s%s" % (
        " ".join("%6d" % v for v in e["lin_pos"]),
        " ".join("%7d" % v for v in e["rot_pos"]),
        " ".join("%5d" % v for v in e["rot_pwm"]),
        " ".join("%4d" % v for v in e["hall"]),
        ("  [ARRÊT chien de garde]" if d & D_ARRET_GARDE else "") +
        ("  [erreur CRC]" if d & D_ERREUR_CRC else "")))


def afficher(duree, cle=None):
    t0 = time.monotonic()
    n0 = esp.n_etats
    mini = maxi = debut = None
    while time.monotonic() - t0 < duree:
        e = esp.etat
        if e:
            if cle:
                v = e[cle]
                if mini is None:
                    debut, mini, maxi = list(v), list(v), list(v)
                mini = [min(x, y) for x, y in zip(mini, v)]
                maxi = [max(x, y) for x, y in zip(maxi, v)]
                print("\r" + cle + " : " + "   ".join("%d=%6d" % (i + 1, v) for i, v in enumerate(e[cle])),
                      end="   ", flush=True)
            else:
                print("\r" + ligne(e), end="  ", flush=True)
        time.sleep(0.05)
    print("\n(%.0f états/s reçus)" % ((esp.n_etats - n0) / duree))
    if cle and mini is not None:                       # bilan : ce qui a bougé pendant le test
        seuil = 200 if cle == "hall" else 20
        print("Bilan (%s) :" % cle)
        for i in range(4):
            ecart = maxi[i] - mini[i]
            print("  %d : départ %6d   mini %6d   maxi %6d   écart %6d   %s" % (
                i + 1, debut[i], mini[i], maxi[i], ecart, "OK, a bougé" if ecart >= seuil else "-- n'a pas bougé"))


if attendre_etat() is None:
    print("Aucune réponse de l'ESP32 sur", port)
    print("-> câble sur le port « USB » (pas « COM ») ? firmware flashé avec USB CDC On Boot = Enabled ?")
    print("-> ls /dev/ttyACM*  pour voir le bon port")
    esp.fermer()
    sys.exit(1)

esp.zero(translation=range(4), rotation=range(4))
fil = threading.Thread(target=emetteur, daemon=True)
fil.start()
print("ESP32 connectée sur", port, " - ping %.1f ms" % (esp.ping() or -1))
print("Commandes : ping, voir, enc, hall, dc N P, pas N D, broche G, ident, zero, stop, q")

try:
    while True:
        mots = input("> ").strip().split()
        if not mots:
            continue
        c = mots[0].lower()
        if c == "q":
            break
        elif c == "ping":
            r = [esp.ping() for _ in range(20)]
            r = [x for x in r if x is not None]
            print("aller-retour : moyen %.2f ms, maxi %.2f ms (%d/20 réponses)" % (
                sum(r) / max(1, len(r)), max(r or [0]), len(r)))
        elif c == "voir":
            afficher(5)
        elif c == "enc":
            afficher(20, "rot_pos")
        elif c == "hall":
            afficher(20, "hall")
        elif c == "dc" and len(mots) == 3:
            n, p = int(mots[1]) - 1, int(mots[2])
            e0 = esp.etat["rot_pos"][n]
            with verrou:
                rot[n] = (ROT_PWM, p, 1000)
            time.sleep(1.0)
            with verrou:
                rot[n] = (ROT_LIBRE, 0, 0)
            time.sleep(0.3)
            d = esp.etat["rot_pos"][n] - e0
            print("moteur DC %d à %+d ‰ : encodeur %d a bougé de %+d comptes%s" % (
                n + 1, p, n + 1, d,
                "" if d * p > 0 else "   <-- ATTENTION : 0 = encodeur muet, signe inverse = C1/C2 inversés"))
        elif c == "pas" and len(mots) == 3:
            n, d = int(mots[1]) - 1, int(mots[2])
            with verrou:
                cible[n] += d
            t0 = time.monotonic()
            while esp.etat["lin_pos"][n] != cible[n] and time.monotonic() - t0 < 10:
                time.sleep(0.05)
            print("courroie %d : position %d pas (cible %d)" % (n + 1, esp.etat["lin_pos"][n], cible[n]))
        elif c == "broche" and len(mots) in (2, 3):
            force = int(mots[2]) if len(mots) == 3 else 400        # pour mille, ex : broche 11 700
            esp.broche(int(mots[1]), 200, force, 2000)
            print("GPIO %s : signal à %d ‰ pendant 2 s -> regarde ce qui bouge" % (mots[1], force))
        elif c == "ident":
            broches = [1, 2, 10, 11, 12, 13, 14, 21, 38, 39, 40, 41, 42, 43, 45, 47, 48]
            print("Pour chaque broche : regarde la table, puis écris ce qui a bougé")
            print("  ex : « dc 1 sens A », « courroie 3 », « rien » (Entrée vide = rien)")
            print("  « r » = refaire la même broche, « fin » = arrêter")
            notes = {}
            k = 0
            while k < len(broches):
                g = broches[k]
                input("GPIO %d : Entrée pour lancer... " % g)
                esp.broche(g)
                rep = input("GPIO %d : qu'est-ce qui a bougé ? " % g).strip()
                if rep.lower() == "fin":
                    break
                if rep.lower() == "r":
                    continue
                notes[g] = rep or "rien"
                k += 1
            print("\n===== CÂBLAGE OBSERVÉ =====")
            for g, n in notes.items():
                print("  GPIO %2d : %s" % (g, n))
            print("===========================  (copie ce tableau à Claude)")
        elif c == "zero":
            with verrou:
                cible[:] = [0, 0, 0, 0]
            esp.zero(translation=range(4), rotation=range(4))
            print("positions remises à 0")
        elif c == "stop":
            with verrou:
                rot[:] = [(ROT_LIBRE, 0, 0)] * 4
                cible[:] = list(esp.etat["lin_pos"])
            esp.stop()
            print("arrêt")
        else:
            print("Commande inconnue. Commandes : ping, voir, enc, hall, dc N P, pas N D, broche G, ident, zero, stop, q")
except (KeyboardInterrupt, EOFError):
    pass
finally:
    actif = False
    time.sleep(0.05)
    esp.fermer()
    print("\nFini.")
