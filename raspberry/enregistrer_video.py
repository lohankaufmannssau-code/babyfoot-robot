# ============================================================
# ENREGISTRER_VIDEO : filme le terrain pour que Claude règle la détection lui-même.   [25/11]
#
#   DISPLAY=:0 python3 enregistrer_video.py
#
# Rien à régler. Lumière comme en jeu (bande LED allumée), exposition 6000.
#   Touche  r  : démarrer / arrêter l'enregistrement.   q : quitter.
# Le film fait : 15 s SANS balle en bougeant les barres, puis ~45 s AVEC la balle :
#   la faire rouler partout (zones sombres, sur les néons, contre les pieds, lente et rapide).
# Résultat : video_terrain.avi (dans codev4) -> le copier sur le PC (clé USB) dans porjet_babyfoot.
# ============================================================
import time

import cv2

import vision

EXPO = 6000
E = vision.ECHELLE_TRAITEMENT
FICHIER = "video_terrain.avi"

picam2 = vision.ouvrir_camera(EXPO)
try:
    import lumiere
    led = lumiere.Lumiere()
    led.fixe()
except Exception:
    led = None
cv2.namedWindow("Film", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Film", 900, 600)
video = None
n = 0
t0 = 0.0
print("r = démarrer/arrêter l'enregistrement   q = quitter")
try:
    while True:
        img = picam2.capture_array()
        petit = cv2.resize(img, None, fx=E, fy=E, interpolation=cv2.INTER_AREA)
        if video is not None:
            video.write(petit)
            n += 1
        vue = petit.copy()
        if video is not None:
            d = time.monotonic() - t0
            msg = "ENREGISTREMENT %.0f s  -  %s" % (d, "SANS balle, bouge les barres" if d < 15 else "AVEC la balle, fais-la rouler partout")
            cv2.putText(vue, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            cv2.putText(vue, "r = enregistrer   q = quitter", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("Film", vue)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("r"):
            if video is None:
                h, w = petit.shape[:2]
                video = cv2.VideoWriter(FICHIER, cv2.VideoWriter_fourcc(*"MJPG"), 50, (w, h))
                video.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
                n, t0 = 0, time.monotonic()
                print("Enregistrement... 15 s SANS balle (bouge les barres), puis AVEC la balle.")
            else:
                video.release()
                video = None
                print("Fini : %d images dans %s (%.0f img/s)" % (n, FICHIER, n / max(0.1, time.monotonic() - t0)))
        elif k in (ord("q"), 27):
            break
finally:
    if video is not None:
        video.release()
        print("Fini : %d images dans %s" % (n, FICHIER))
    picam2.stop()
    if led:
        led.eteindre()
    cv2.destroyAllWindows()
