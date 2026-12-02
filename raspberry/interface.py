# ============================================================
# INTERFACE : écrans OLED, bouton, capteurs de but et haut-parleur.
# Reprend affichage_score.py (mêmes écrans 128x32 en portrait, même bouton,
# mêmes confettis) et l'adapte au vrai jeu.
#
# Bouton (un seul, broches.BOUTON) :
#   menu   : clic          -> choix de la difficulté (clics suivants : niveau suivant,
#                             2 s sans clic : validé)
#            appui long 2 s -> DÉMARRER la partie
#   partie : appui long 2 s -> ARRÊTER la partie (retour au menu)
# Capteurs de but (barrière IR, broches.BUT_*) : point marqué, son, confettis.
# Sons : musique de fond (dossier musique/, mpg123) et memes aux événements (dossier memes/) ;
#        les .wav de sons/ servent de secours.
# ============================================================
import fcntl
import glob
import os
import queue
import random
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageDraw, ImageFont

import broches

try:
    from gpiozero import Button, DigitalInputDevice
except ImportError:          # sur PC
    Button = DigitalInputDevice = None
try:
    from luma.core.interface.serial import i2c
    from luma.oled.device import ssd1306
    LUMA = True
except ImportError:          # luma pas installé (Pi sans internet) -> pilote intégré
    LUMA = False

DOSSIER = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------
# Réglages
# ---------------------------------------------------------------
BUTS_POUR_GAGNER = 9          # un seul chiffre sur l'écran
NB_NIVEAUX = 3
NOMS_NIVEAUX = {1: "facile (règles, vitesse réduite)", 2: "normal (règles)", 3: "IA"}
DUREE_APPUI_LONG = 2.0
DELAI_VALIDATION = 2.0
ANTI_REBOND_BUT = 2.5         # s : un seul point par but (la balle tape au fond de la cage)

# Capteur de but -> qui marque. « but ROBOT » = barrière dans la cage du robot :
# la balle y entre -> point pour les JOUEURS. Si c'est l'inverse chez toi, échanger ici.
POINT_POUR = {"robot": "joueurs", "joueurs": "robot"}
# Écran -> score affiché : l'écran côté robot montre le score du robot.
ECRANS = {"robot": broches.I2C_ECRAN_ROBOT, "joueurs": broches.I2C_ECRAN_JOUEURS}

ADRESSE_OLED = 0x3C
CONTRASTE = 255
DECALAGE_X = 2
LARGEUR, HAUTEUR = 32, 128    # dimensions virtuelles (portrait)
POLICE = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
POLICE_FINE = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
LIGNES_TITRE = ["BB", "FO", "OT"]

DOSSIER_SONS = os.path.join(DOSSIER, "sons")
SORTIE_SON = None             # None = haut-parleur USB trouvé tout seul, sinon ex. "plughw:2,0"
# Musique de fond (copiée de codev2) : jouée au hasard, en boucle, pendant le menu et la partie
DOSSIER_MUSIQUE = os.path.join(DOSSIER, "musique")
DOSSIER_MEMES = os.path.join(DOSSIER, "memes")
VOLUME_MUSIQUE_MENU = 0.9     # 1.0 = volume du fichier (le volume général se règle avec amixer)
VOLUME_MUSIQUE_PARTIE = 0.6   # plus bas pendant la partie
DECALAGE_DECOMPTE = 1.0   # s : retard de l affichage 3-2-1 sur le son du décompte
VOLUME_MEMES = 1.0
# Événement -> sons possibles (un au hasard). Dossier memes/ ; sinon le .wav de secours de sons/.
MEMES = {
    "depart": ["countdown_fort.mp3"],
    "but_joueurs": ["yeah-boiii-i-i-i.mp3", "emotional-damage-meme.mp3", "fahhhhhhhhhhhhhh.mp3"],
    "but_robot": ["clear-the-ball-gru-rocket-league.mp3", "dun-dun-dun-sound-effect-brass_8nFBccR.mp3",
                  "macron-for-sure.mp3"],
    "victoire_joueurs": ["spiderman-meme-song.mp3"],
    "victoire_robot": ["dexter-meme.mp3"],
}
SECOURS_WAV = {"depart": "depart", "but_joueurs": "but", "but_robot": "but",
               "victoire_joueurs": "victoire", "victoire_robot": "defaite"}


def _police(taille, fine=False):
    try:
        return ImageFont.truetype(POLICE_FINE if fine else POLICE, taille)
    except OSError:
        return ImageFont.load_default()


# ---------------------------------------------------------------
# Écrans
# ---------------------------------------------------------------
class EcranSSD1306:
    """Remplace luma.oled quand il n'est pas installé : display(image) et clear()."""

    def __init__(self, port, adresse):
        self.fd = os.open("/dev/i2c-%d" % port, os.O_RDWR)
        fcntl.ioctl(self.fd, 0x0703, adresse)
        self.verrou = threading.Lock()
        self._cmd(0xAE, 0xD5, 0x80, 0xA8, 0x1F, 0xD3, 0x00, 0x40, 0x8D, 0x14, 0x20, 0x00,
                  0xA1, 0xC8, 0xDA, 0x02, 0x81, CONTRASTE, 0xD9, 0xF1, 0xDB, 0x40, 0xA4, 0xA6, 0xAF)

    def _cmd(self, *octets):
        for o in octets:
            os.write(self.fd, bytes([0x00, o]))

    def display(self, image):
        px = image.convert("1").load()
        buf = bytearray(512)
        for page in range(4):
            for x in range(128):
                octet = 0
                for bit in range(8):
                    if px[x, page * 8 + bit]:
                        octet |= 1 << bit
                buf[page * 128 + x] = octet
        with self.verrou:
            self._cmd(0x21, 0, 127, 0x22, 0, 3)
            for i in range(0, 512, 32):
                os.write(self.fd, bytes([0x40]) + bytes(buf[i:i + 32]))

    def clear(self):
        self.display(Image.new("1", (128, 32), 0))


def creer_ecran(port):
    if LUMA:
        dev = ssd1306(i2c(port=port, address=ADRESSE_OLED), width=128, height=32)
        dev.contrast(CONTRASTE)
        return dev
    return EcranSSD1306(port, ADRESSE_OLED)


def image_vide():
    return Image.new("1", (LARGEUR, HAUTEUR), 0)


def texte_centre(draw, texte, police, y=None):
    b = draw.textbbox((0, 0), texte, font=police)
    w, h = b[2] - b[0], b[3] - b[1]
    x = (LARGEUR - w) // 2 - b[0]
    yy = (HAUTEUR - h) // 2 - b[1] if y is None else y - b[1]
    draw.text((x, yy), texte, font=police, fill=255)
    return h


def image_lignes(lignes, taille_max=60, fine=False, marge=2):
    """Plusieurs lignes centrées, avec la plus grande police qui rentre."""
    image = image_vide()
    draw = ImageDraw.Draw(image)
    for taille in range(taille_max, 5, -1):
        police = _police(taille, fine)
        boites = [draw.textbbox((0, 0), l, font=police) for l in lignes]
        hauteurs = [b[3] - b[1] for b in boites]
        espace = max(2, taille // 4)
        total = sum(hauteurs) + espace * (len(lignes) - 1)
        if max(b[2] - b[0] for b in boites) <= LARGEUR - 2 * marge and total <= HAUTEUR - 2 * marge:
            break
    y = (HAUTEUR - total) // 2
    for l, h in zip(lignes, hauteurs):
        texte_centre(draw, l, police, y)
        y += h + espace
    return image


IMAGE_TITRE = None


def image_titre():
    global IMAGE_TITRE
    if IMAGE_TITRE is None:
        IMAGE_TITRE = image_lignes(LIGNES_TITRE)
    return IMAGE_TITRE.copy()


def image_chiffre(chiffre, taille=50):
    image = image_vide()
    texte_centre(ImageDraw.Draw(image), str(chiffre), _police(taille))
    return image


def image_difficulte(selection):
    """Titre puis cases 1, 2, 3 ; la case choisie est pleine."""
    image = image_vide()
    draw = ImageDraw.Draw(image)
    lignes = ["NIV", "EAU"]
    police_t = _police(12, fine=True)
    y = 4
    for l in lignes:
        y += texte_centre(draw, l, police_t, y) + 2
    cote, ecart = 26, 4
    y += 6
    x0 = (LARGEUR - cote) // 2
    police_c = _police(18)
    for n in range(1, NB_NIVEAUX + 1):
        choisi = n == selection
        draw.rectangle((x0, y, x0 + cote - 1, y + cote - 1), outline=255, fill=255 if choisi else 0)
        b = draw.textbbox((0, 0), str(n), font=police_c)
        draw.text((x0 + (cote - (b[2] - b[0])) // 2 - b[0], y + (cote - (b[3] - b[1])) // 2 - b[1]),
                  str(n), font=police_c, fill=0 if choisi else 255)
        y += cote + ecart
    return image


# ---------------------------------------------------------------
# Son
# ---------------------------------------------------------------
def _trouver_sortie_son():
    """Carte son USB (le haut-parleur), sinon la sortie par défaut."""
    if SORTIE_SON:
        return SORTIE_SON
    try:
        sortie = subprocess.run(["aplay", "-l"], capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for ligne in sortie.splitlines():
        if ligne.startswith("card") and "USB" in ligne.upper():
            return "plughw:%s,0" % ligne.split(":")[0].split()[1]
    return None


class Son:
    """Musique de fond (mpg123, en boucle, au hasard) + sons d'événements (memes).
    Le haut-parleur ne sait jouer qu'un son à la fois : pendant un meme, la musique
    s'arrête, puis un autre morceau repart tout seul."""

    def __init__(self):
        subprocess.run(["pkill", "-x", "mpg123"])   # [son] musiques restées d'un lancement précédent
        self.sortie = _trouver_sortie_son()
        if self.sortie and self.sortie.startswith("plughw:"):        # [son] haut-parleur à 100 % à chaque lancement
            subprocess.run(["amixer", "-q", "-c", self.sortie[7:].split(",")[0], "sset", "PCM", "100%", "unmute"])
        self.musiques = sorted(glob.glob(os.path.join(DOSSIER_MUSIQUE, "*.mp3")))
        self.mpg123 = shutil.which("mpg123") is not None
        print("Son : %s, %d musiques%s" % (self.sortie or "sortie par défaut", len(self.musiques),
                                          "" if self.mpg123 else " (mpg123 absent : pas de mp3)"))
        self.verrou = threading.Lock()
        self.proc_musique = None
        self.proc_meme = None
        self.musique_active = False
        self.volume = VOLUME_MUSIQUE_MENU
        self.file = []
        self.actif = True
        threading.Thread(target=self._surveiller, daemon=True).start()

    def _lancer(self, chemin, volume=1.0):
        try:
            if chemin.lower().endswith(".mp3"):
                if not self.mpg123:
                    return None
                cmd = ["mpg123", "-q", "-f", str(int(32768 * volume))] + \
                      (["-a", self.sortie] if self.sortie else []) + [chemin]
            else:
                cmd = ["aplay", "-q"] + (["-D", self.sortie] if self.sortie else []) + [chemin]
            return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        except OSError:
            return None

    @staticmethod
    def _arreter(proc):
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()

    def _surveiller(self):
        """Relance un morceau quand le précédent est fini (et qu'aucun meme ne joue)."""
        while self.actif:
            time.sleep(0.2)
            with self.verrou:
                libre = self.proc_meme is None or self.proc_meme.poll() is not None
                fini = self.proc_musique is None or self.proc_musique.poll() is not None
                if self.actif and self.musique_active and libre and fini and self.musiques:
                    if not self.file:
                        self.file = random.sample(self.musiques, len(self.musiques))
                    m = self.file.pop()
                    print("Musique :", os.path.basename(m))
                    self.proc_musique = self._lancer(m, self.volume)

    def musique(self, active, volume=None):
        with self.verrou:
            self.musique_active = active
            if volume is not None and volume != self.volume:
                self.volume = volume
                self._arreter(self.proc_musique)       # repart au nouveau volume
                self.proc_musique = None
            if not active:
                self._arreter(self.proc_musique)
                self.proc_musique = None

    def jouer(self, evenement):
        """Son d'un événement : un meme au hasard, sinon le .wav de secours."""
        choix = [os.path.join(DOSSIER_MEMES, f) for f in MEMES.get(evenement, [])]
        choix = [c for c in choix if os.path.exists(c)] if self.mpg123 else []
        if not choix:
            wav = os.path.join(DOSSIER_SONS, SECOURS_WAV.get(evenement, evenement) + ".wav")
            choix = [wav] if os.path.exists(wav) else []
        if not choix:
            return
        with self.verrou:
            self._arreter(self.proc_meme)
            self._arreter(self.proc_musique)               # un seul son à la fois
            self.proc_musique = None
            self.proc_meme = self._lancer(random.choice(choix), VOLUME_MEMES)

    def fermer(self):
        self.actif = False
        with self.verrou:
            self._arreter(self.proc_meme)
            self._arreter(self.proc_musique)
        subprocess.run(["pkill", "-x", "mpg123"])       # [son] sécurité : plus aucune musique


# ---------------------------------------------------------------
# Interface complète
# ---------------------------------------------------------------
class Interface:
    def __init__(self):
        self.ecrans = {}
        for camp, port in ECRANS.items():
            try:
                self.ecrans[camp] = creer_ecran(port)
            except Exception as e:
                print("ATTENTION : écran %s introuvable sur le bus I2C %d (%s)." % (camp, port, e))
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.erreurs_ecran = {c: 0 for c in self.ecrans}
        self.son = Son()
        import lumiere                                   # [lumiere]
        self.lumiere = lumiere.Lumiere()
        self.niveau = NB_NIVEAUX
        self.score = {"robot": 0, "joueurs": 0}
        self.buts = queue.Queue()
        self.partie = None               # threading.Event de fin de la partie en cours
        self.compte_fini = threading.Event()   # [decompte] mis à « GO »
        self._fil = None
        self.t_dernier_but = 0.0
        # Bouton
        self.appui_court = threading.Event()
        self.appui_long = threading.Event()
        self._long = threading.Event()
        self.bouton = None
        self.capteurs = []
        if Button is not None:
            self.bouton = Button(broches.BOUTON, pull_up=True, bounce_time=0.05, hold_time=DUREE_APPUI_LONG)
            self.bouton.when_pressed = lambda: self._long.clear()
            self.bouton.when_held = self._maintenu
            self.bouton.when_released = self._relache
            # Capteurs de but : pull-up, faisceau reçu = 0, balle = 1 (-> « désactivé » pour gpiozero)
            for camp, pins in (("robot", broches.BUT_JOUEURS), ("joueurs", broches.BUT_ROBOT)):   # [fdc but v2] [capteurs inverses 01/12]
                for pin in (pins if isinstance(pins, (tuple, list)) else (pins,)):
                    c = DigitalInputDevice(pin, pull_up=True, bounce_time=0.005)
                    if c.value:      # contact fermé au repos (NF) : la balle l'ouvre
                        c.when_deactivated = (lambda cage=camp: self._capteur_but(cage))   # [double verif]
                    else:            # contact ouvert au repos (NO) : la balle le ferme
                        c.when_activated = (lambda cage=camp: self._balle_dans(cage))
                    self.capteurs.append(c)

    # ---------- entrées ----------
    def _maintenu(self):
        self._long.set()
        self.appui_long.set()

    def _relache(self):
        if not self._long.is_set():
            self.appui_court.set()

    def effacer_evenements(self):
        self.appui_court.clear()
        self.appui_long.clear()

    verif_but = None                     # [double verif] fonction de la caméra (buts_camera)

    def _capteur_but(self, cage):
        """[double verif] capteur déclenché : la caméra confirme, corrige la cage, ou refuse."""
        if self.partie is None or self.partie.is_set():
            return
        if self.verif_but is not None:
            try:
                cage = self.verif_but(cage)
            except Exception:
                pass                     # vérif impossible : on suit le capteur
        if cage is not None:
            self._balle_dans(cage)

    def _balle_dans(self, cage):
        t = time.monotonic()
        if self.partie is None or self.partie.is_set() or t - self.t_dernier_but < ANTI_REBOND_BUT:
            return
        self.t_dernier_but = t
        self.buts.put(POINT_POUR[cage])

    # ---------- affichage ----------
    def _afficher(self, dev, image):
        if DECALAGE_X:
            decalee = image_vide()
            decalee.paste(image, (DECALAGE_X, 0))
            image = decalee
        dev.display(image.rotate(90, expand=True))

    def envoyer(self, image_robot, image_joueurs=None):
        """Les deux écrans changent en même temps (un thread par bus I2C)."""
        images = {"robot": image_robot, "joueurs": image_robot if image_joueurs is None else image_joueurs}
        futurs = {c: self.pool.submit(self._afficher, dev, images[c]) for c, dev in list(self.ecrans.items())}
        for c, f in futurs.items():
            try:
                f.result()
                self.erreurs_ecran[c] = 0
            except Exception as e:
                self.erreurs_ecran[c] += 1
                if self.erreurs_ecran[c] >= 3:          # écran qui ne répond plus : on l'oublie
                    print("Écran %s : ne répond pas (%s) -> désactivé, le jeu continue sans lui." % (c, e))
                    self.ecrans.pop(c, None)

    # ---------- animation de démarrage ----------
    def animation_demarrage(self, pret=None, erreur=None):
        """Balle qui rebondit, puis le titre se dévoile ; ensuite barre de chargement
        tant que pret() est faux (référencement des moteurs)."""
        # 1) la balle tombe et rebondit 3 fois
        y, vy, g, r = 8.0, 0.0, 1.6, 5
        sol = HAUTEUR - r - 2
        rebonds = 0
        while rebonds < 4:
            vy += g
            y += vy
            if y >= sol:
                y = sol
                vy = -vy * 0.55
                rebonds += 1
            img = image_vide()
            d = ImageDraw.Draw(img)
            d.ellipse((LARGEUR // 2 - r, int(y) - r, LARGEUR // 2 + r, int(y) + r), fill=255)
            d.line((0, HAUTEUR - 1, LARGEUR - 1, HAUTEUR - 1), fill=255)
            self.envoyer(img)
            time.sleep(0.03)
        # 2) la balle grossit en anneau, puis le titre apparaît de haut en bas
        for k in range(1, 9):
            img = image_vide()
            d = ImageDraw.Draw(img)
            rr = r + 3 * k
            d.ellipse((LARGEUR // 2 - rr, sol - rr, LARGEUR // 2 + rr, sol + rr), outline=255)
            self.envoyer(img)
            time.sleep(0.03)
        titre = image_titre()
        for h in range(0, HAUTEUR + 1, 8):
            img = image_vide()
            img.paste(titre.crop((0, 0, LARGEUR, h)), (0, 0))
            ImageDraw.Draw(img).line((0, h, LARGEUR - 1, h), fill=255)
            self.envoyer(img)
            time.sleep(0.03)
        self.son.musique(True, VOLUME_MUSIQUE_MENU)
        # 3) barre de chargement tant que les moteurs ne sont pas prêts
        k = 0
        while pret is not None and not pret():
            if erreur is not None and erreur():
                return
            img = image_titre()
            d = ImageDraw.Draw(img)
            d.rectangle((2, HAUTEUR - 8, LARGEUR - 3, HAUTEUR - 3), outline=255)
            x = 3 + (k * 2) % (LARGEUR - 10)
            d.rectangle((x, HAUTEUR - 7, x + 4, HAUTEUR - 4), fill=255)
            self.envoyer(img)
            k += 1
            time.sleep(0.05)
        # 4) petit flash : prêt
        for inverse in (True, False, True, False):
            img = image_titre()
            if inverse:
                img = Image.eval(img, lambda p: 255 - p)
            self.envoyer(img)
            time.sleep(0.08)

    # ---------- menu ----------
    def _choisir_niveau(self):
        choix = self.niveau
        self.envoyer(image_difficulte(choix))
        self.appui_court.clear()
        dernier = time.monotonic()
        while time.monotonic() - dernier < DELAI_VALIDATION:
            if self.appui_court.is_set():
                self.appui_court.clear()
                choix = choix % NB_NIVEAUX + 1
                self.envoyer(image_difficulte(choix))
                dernier = time.monotonic()
            time.sleep(0.01)
        self.niveau = choix
        print("Niveau %d : %s" % (choix, NOMS_NIVEAUX[choix]))

    def menu(self):
        """Titre BB-FOOT. Clic : difficulté. Appui long : démarre. Retourne le niveau."""
        self.lumiere.menu()                              # [lumiere] respiration
        self.envoyer(image_titre())
        self.effacer_evenements()
        if self.bouton is None:                      # pas de bouton (essai sur PC)
            input("Pas de bouton : Entrée pour démarrer (niveau %d)..." % self.niveau)
            return self.niveau
        print("Menu : clic = niveau (actuel : %d), appui long = démarrer la partie." % self.niveau)
        while not self.appui_long.is_set():
            if self.appui_court.is_set():
                self.appui_court.clear()
                self._choisir_niveau()
                self.envoyer(image_titre())
                self.effacer_evenements()
            time.sleep(0.02)
        self.effacer_evenements()
        return self.niveau

    # ---------- partie ----------
    def _scores(self):
        return image_chiffre(self.score["robot"]), image_chiffre(self.score["joueurs"])

    def _compte_a_rebours(self):
        self.son.jouer("depart")
        time.sleep(DECALAGE_DECOMPTE)   # le mp3 a ~1 s d intro avant le « 3 »
        for t in ("3", "2", "1"):
            self.envoyer(image_chiffre(t))
            self.lumiere.flash()                         # [lumiere] un flash par chiffre
            time.sleep(1.0)
        self.envoyer(image_lignes(["GO"]))
        self.lumiere.fixe()                              # [lumiere] fixe pendant le jeu
        time.sleep(0.5)

    def _confettis(self, camp):
        """Confettis autour du nouveau score sur l'écran de celui qui marque."""
        parts = [{"x": LARGEUR / 2, "y": HAUTEUR / 2, "vx": random.uniform(-2, 2), "vy": random.uniform(-3, 3),
                  "vie": random.randint(8, 24)} for _ in range(45)]
        for _ in range(20):
            img = image_chiffre(self.score[camp])
            d = ImageDraw.Draw(img)
            for p in parts:
                if p["vie"] <= 0:
                    continue
                p["x"] += p["vx"]
                p["y"] += p["vy"]
                p["vx"] *= 0.96
                p["vy"] *= 0.96
                p["vie"] -= 1
                d.rectangle((int(p["x"]), int(p["y"]), int(p["x"]) + 1, int(p["y"]) + 1), fill=255)
            rob, jou = self._scores()
            self.envoyer(img if camp == "robot" else rob, img if camp == "joueurs" else jou)
            time.sleep(0.05)
        self.envoyer(*self._scores())

    def _victoire(self, gagnant):
        self.son.jouer("victoire_" + gagnant)
        self.lumiere.victoire()                          # [lumiere]
        gagne, perdu = image_lignes(list("WIN")), image_lignes(list("LOSE"))
        img_r, img_j = (gagne, perdu) if gagnant == "robot" else (perdu, gagne)
        for k in range(12):
            if k % 2:
                self.envoyer(img_r, img_j)
            else:
                self.envoyer(*self._scores())
            time.sleep(0.35)

    def _boucle_partie(self, fin):
        try:
            self.son.musique(True, VOLUME_MUSIQUE_PARTIE)
            self._compte_a_rebours()
            self.compte_fini.set()                                # [decompte] les barres peuvent bouger
            self.envoyer(*self._scores())
            while not fin.is_set():
                if self.appui_long.is_set():
                    print("Partie arrêtée (appui long).")
                    break
                try:
                    camp = self.buts.get(timeout=0.05)
                except queue.Empty:
                    continue
                self.score[camp] += 1
                print("BUT pour %s : robot %d - %d joueurs" % (camp, self.score["robot"], self.score["joueurs"]))
                self.son.jouer("but_" + camp)
                self.lumiere.but()                       # [lumiere] stroboscope
                self._confettis(camp)
                if self.score[camp] >= BUTS_POUR_GAGNER:
                    self._victoire(camp)
                    break
        finally:
            fin.set()
            self.effacer_evenements()
            self.son.musique(True, VOLUME_MUSIQUE_MENU)

    def demarrer_partie(self, fin):
        """Lance la partie dans un fil à part ; 'fin' est mis quand elle se termine
        (victoire ou appui long). La vision tourne pendant ce temps dans le fil principal."""
        self.score = {"robot": 0, "joueurs": 0}
        while not self.buts.empty():
            self.buts.get_nowait()
        self.effacer_evenements()
        self.partie = fin
        self.compte_fini.clear()                                  # [decompte]
        self._fil = threading.Thread(target=self._boucle_partie, args=(fin,), daemon=True)
        self._fil.start()

    def attendre_fin_partie(self):
        if self._fil is not None:
            self._fil.join(timeout=10)
        self._fil = None
        self.partie = None

    def fermer(self):
        self.son.fermer()
        self.lumiere.eteindre()                          # [lumiere] bande éteinte
        for dev in self.ecrans.values():
            try:
                dev.clear()
            except Exception:
                pass
        self.pool.shutdown(wait=False)
