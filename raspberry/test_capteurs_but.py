# ============================================================
# TEST_CAPTEURS_BUT : teste les fins de course des buts (1 ou plusieurs par cage).   [26/11 v2]
#   python3 test_capteurs_but.py                 (broches de broches.py)
#   python3 test_capteurs_but.py 18 16 13 20     (ces GPIO, pour savoir lequel est où)
#
# Câblage : COM du fin de course -> GPIO ; NO (ou NC) -> GND ; 3e borne : rien.
# JAMAIS de 3,3 V / 5 V sur un fin de course. Type de contact (NO/NC) reconnu tout seul.
# ============================================================
import sys
import time

from gpiozero import DigitalInputDevice

import broches


def liste(p):
    return list(p) if isinstance(p, (tuple, list)) else [p]


if len(sys.argv) > 1:
    PINS = [(int(a), "?") for a in sys.argv[1:]]
else:
    PINS = [(p, "robot") for p in liste(broches.BUT_ROBOT)] + [(p, "joueurs") for p in liste(broches.BUT_JOUEURS)]

capteurs = []
for pin, cage in PINS:
    c = DigitalInputDevice(pin, pull_up=True, bounce_time=0.005)
    repos = c.value
    capteurs.append((pin, cage, c, repos))
    print("GPIO%-2d (cage %-7s) : au repos %s -> contact %s" % (
        pin, cage, "0 V" if repos else "3,3 V", "NORMALEMENT FERMÉ" if repos else "NORMALEMENT OUVERT"))

compte = {}


def appui(pin, cage):
    compte[pin] = compte.get(pin, 0) + 1
    print("\n  >>> GPIO%d appuyé (cage %s) : %d fois" % (pin, cage, compte[pin]))


for pin, cage, c, repos in capteurs:
    if repos:
        c.when_deactivated = (lambda p=pin, k=cage: appui(p, k))
    else:
        c.when_activated = (lambda p=pin, k=cage: appui(p, k))

print("\nAppuie sur chaque fin de course, un par un. Ctrl+C pour finir.")
try:
    while True:
        etat = "  ".join("GPIO%d=%s" % (p, "APPUYÉ" if c.value != r else "repos") for p, k, c, r in capteurs)
        print("\r" + etat + "      ", end="", flush=True)
        time.sleep(0.1)
except KeyboardInterrupt:
    print("\nBilan :", compte)
