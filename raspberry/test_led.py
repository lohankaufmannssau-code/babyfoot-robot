# Test de la bande LED (MOSFET IRLZ24N, grille sur GPIO 24)
import time
from gpiozero import PWMLED
led = PWMLED(24, frequency=200)
try:
    print("Allumée 2 s");            led.on();  time.sleep(2)
    print("Éteinte 1 s");            led.off(); time.sleep(1)
    print("Clignote 5 fois")
    for _ in range(5):
        led.on(); time.sleep(0.15); led.off(); time.sleep(0.15)
    print("Respiration (monte / descend) 2 fois")
    led.pulse(fade_in_time=1, fade_out_time=1, n=2, background=False)
    print("Moitié de puissance 2 s"); led.value = 0.5; time.sleep(2)
    print("Allumée fixe");           led.on();  time.sleep(1)
finally:
    led.close()
    print("Fini (la bande s'éteint : la 10 kΩ ramène la grille à 0).")
