# ============================================================
# LIEN_ESP32 : communication Raspberry Pi <-> ESP32-S3 (firmware esp32_babyfoot.ino)
# par le câble USB (port « USB » natif de l'ESP32 -> /dev/ttyACM0 sur le Pi).
#
#   from lien_esp32 import LienESP32, ROT_PWM, ROT_POSITION
#   esp = LienESP32()                       # ouvre le port, lit l'état en continu
#   esp.consigne([(lin_cible, lin_vmax, rot_mode, rot_valeur, rot_pwm_max)] * 4)
#   print(esp.etat)                         # dernières positions reçues (200 fois/s)
#   esp.stop(); esp.fermer()
#
# Ordre des barres : 0..3 = moteurs / courroies / encodeurs / Hall « 1..4 » du câblage.
# Unités : translation en PAS, rotation en COMPTES d'encodeur, PWM en pour mille.
# IMPORTANT : l'ESP32 arrête tout s'il ne reçoit plus de consigne pendant 150 ms ->
# envoyer une consigne (ou ping) au moins toutes les ~50 ms.
# Besoin de pyserial (en général déjà installé sur Raspberry Pi OS : python3-serial).
# ============================================================
import struct
import threading
import time

import serial

T_CONSIGNE, T_STOP, T_ZERO, T_REGLAGES, T_PING = 0x01, 0x02, 0x03, 0x04, 0x05
T_BROCHE = 0x06
T_ETAT, T_PONG = 0x81, 0x85
ROT_LIBRE, ROT_PWM, ROT_POSITION = 0, 1, 2
COMPTES_MESURES = (1236, 824, 782, 838)   # [encodeur] comptes réels par tour (mesurer_encodeur.py), voies 1-4
ECHELLE_ENCODEUR = tuple(1350.0 / c for c in COMPTES_MESURES)   # tout le code raisonne en 1350 comptes/tour
INVERSER_MOTEUR = (False, False, False, False)   # voies 1-4 (gardien, défense, milieu, attaque) : moteur DC câblé à l envers

D_ARRET_GARDE, D_ERREUR_CRC, D_ARRET_PI = 0x01, 0x02, 0x04

FMT_CONSIGNE = "<H" + "iHBiH" * 4          # 54 octets
FMT_ETAT = "<IHB" + "iihH" * 4             # 55 octets
FMT_REGLAGES = "<Iff"


def crc8(data, crc=0):
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def trame(type_, donnees=b""):
    corps = bytes([type_, len(donnees)]) + donnees
    return b"\xA5\x5A" + corps + bytes([crc8(corps)])


def trouver_port():
    """Port de l'ESP32 : d'abord par son nom USB (Espressif), sinon le premier /dev/ttyACM*."""
    import glob
    for motif in ("/dev/serial/by-id/*Espressif*", "/dev/ttyACM*"):
        ports = sorted(glob.glob(motif))
        if ports:
            return ports[0]
    return "/dev/ttyACM0"


class LienESP32:
    def __init__(self, port=None):
        port = port or trouver_port()
        # DTR / RTS laissés à 0 : sur le port USB natif de l'ESP32-S3, ces lignes servent
        # au redémarrage automatique -> les activer peut bloquer l'ESP32 en reset.
        self.ser = serial.Serial()
        self.ser.port, self.ser.baudrate, self.ser.timeout = port, 2000000, 0.02
        self.ser.dtr = False
        self.ser.rts = False
        self.ser.open()
        self.etat = None            # dict : t_us, seq, drapeaux, lin_pos[4], rot_pos[4], rot_pwm[4], hall[4]
        self.t_etat = 0.0           # time.monotonic() de la dernière réception
        self.n_etats = 0
        self.erreurs_crc = 0
        self._seq = 0
        self._pong = {}
        self._verrou = threading.Lock()
        self._actif = True
        self._fil = threading.Thread(target=self._lire, daemon=True)
        self._fil.start()

    # ---------- envoi ----------
    def _envoyer(self, type_, donnees=b""):
        with self._verrou:
            self.ser.write(trame(type_, donnees))

    def consigne(self, barres):
        """barres : 4 tuples (lin_cible_pas, lin_vmax_pas_s, rot_mode, rot_valeur, rot_pwm_max)."""
        self._seq = (self._seq + 1) & 0xFFFF
        valeurs = [self._seq]
        for k, (lin_cible, lin_vmax, rot_mode, rot_valeur, rot_pwm_max) in enumerate(barres):
            if rot_mode == ROT_PWM and INVERSER_MOTEUR[k]:
                rot_valeur = -rot_valeur              # [sens] comme si on échangeait les 2 fils
            valeurs += [int(lin_cible), max(0, min(65535, int(lin_vmax))), int(rot_mode),
                        int(rot_valeur), max(0, min(1000, int(rot_pwm_max)))]
        self._envoyer(T_CONSIGNE, struct.pack(FMT_CONSIGNE, *valeurs))

    def stop(self):
        self._envoyer(T_STOP)

    def zero(self, translation=(), rotation=()):
        """Met à 0 les positions des barres listées (indices 0..3)."""
        m = 0
        for i in translation:
            m |= 1 << i
        for i in rotation:
            m |= 0x10 << i
        self._envoyer(T_ZERO, bytes([m]))

    def reglages(self, accel_pas_s2=60000, kp=2.0, kd=0.05, accels=None):
        self._envoyer(T_REGLAGES, struct.pack(FMT_REGLAGES, int(accel_pas_s2), kp, kd))
        if accels is not None:                     # firmware v11 : une accélération par barre
            time.sleep(0.01)
            self._envoyer(T_REGLAGES, struct.pack("<4Iff", *[int(a) for a in accels], kp, kd))

    def broche(self, pin, freq=200, rapport=400, duree_ms=1000):
        """TEST de câblage : signal carré sur une sortie (moteur DC = tourne, PUL = avance, DIR = rien)."""
        self._envoyer(T_BROCHE, struct.pack("<BHHH", int(pin), int(freq), int(rapport), int(duree_ms)))

    def ping(self, attente=0.2):
        """Aller-retour en ms (None si pas de réponse)."""
        n = int(time.monotonic() * 1e6) & 0xFFFFFFFF
        t0 = time.monotonic()
        self._envoyer(T_PING, struct.pack("<I", n))
        while time.monotonic() - t0 < attente:
            if n in self._pong:
                return (self._pong.pop(n) - t0) * 1000
            time.sleep(0.0005)
        return None

    # ---------- réception ----------
    def _lire(self):
        buf = bytearray()
        while self._actif:
            try:
                buf += self.ser.read(self.ser.in_waiting or 1)
            except serial.SerialException:
                time.sleep(0.1)
                continue
            while True:
                i = buf.find(b"\xA5\x5A")
                if i < 0:
                    del buf[:-1]
                    break
                if i:
                    del buf[:i]
                if len(buf) < 4 or len(buf) < 5 + buf[3]:
                    break
                n = buf[3]
                corps, crc = bytes(buf[2:4 + n]), buf[4 + n]
                del buf[:5 + n]
                if crc8(corps) != crc:
                    self.erreurs_crc += 1
                    continue
                self._traiter(corps[0], corps[2:])

    def _traiter(self, type_, d):
        if type_ == T_ETAT and len(d) == struct.calcsize(FMT_ETAT):
            v = struct.unpack(FMT_ETAT, d)
            b = v[3:]
            self.etat = {
                "t_us": v[0], "seq": v[1], "drapeaux": v[2],
                "lin_pos": list(b[0::4]), "rot_pos": [p * ECHELLE_ENCODEUR[k] for k, p in enumerate(b[1::4])],
                "rot_pwm": list(b[2::4]), "hall": list(b[3::4]),
            }
            self.t_etat = time.monotonic()
            self.n_etats += 1
        elif type_ == T_PONG and len(d) == 4:
            self._pong[struct.unpack("<I", d)[0]] = time.monotonic()

    def fermer(self):
        try:
            self.stop()
        except Exception:
            pass
        self._actif = False
        self._fil.join(timeout=0.5)
        self.ser.close()
