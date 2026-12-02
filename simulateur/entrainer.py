# ============================================================
# ENTRAINER v3 : l'IA apprend par étapes (config_entrainement.json).
#   python entrainer.py                               étape 4 (v3) : reprend l'IA v2 (modeles_v3\depart_v2.zip),
#                                                     ou modeles_v3\meilleure_ia.zip si elle existe déjà
#   python entrainer.py --etape 4 --pas 3000000       essai court (~10 min)
#   python entrainer.py --etape 4 --reprendre modeles_v3\etape4\ia_20000000_steps.zip
#   (les étapes 1 à 3 de la v2 restent possibles : --etape 1 part de zéro)
# Suivi en direct (2e terminal) : tensorboard --logdir journal_tb_v3
#   courbes utiles : eval/diff_par_point, eval/mm_loin_par_point, partie/aller_retours_par_point
# Ce qui est enregistré :
#   modeles_v3\etapeN\ia_*_steps.zip     une sauvegarde par million de pas
#   modeles_v3\etapeN\meilleure.zip      la meilleure de l'étape (buts - pénalité de mouvement)
#   modeles_v3\meilleure_ia.zip          copie de la meilleure de la dernière étape lancée
# ============================================================
import argparse
import math
import os
import shutil

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

import gestes as G
from environnement import BabyfootEnv, charger_entrainement, INTERFACE

DOSSIER = os.path.dirname(os.path.abspath(__file__))
MODELES = os.path.join(DOSSIER, "modeles_v3")
DEPART_V2 = os.path.join(MODELES, "depart_v2.zip")      # l'IA v2 (celle du Pi le 23/11)


class Suivi(BaseCallback):
    """Courbes TensorBoard : buts, événements, gestes lancés et réussis."""

    def __init__(self):
        super().__init__()
        self.raz()

    def raz(self):
        self.c = {k: 0 for k in ("robot", "humain", "arret", "tir_cadre", "passe", "blocage", "renvoi")}
        self.finis, self.reussis, self.impossibles = {}, {}, {}
        self.mvt, self.points = {}, 0                # v3 : mouvements des barres, par point

    def _on_step(self):
        for info in self.locals["infos"]:
            if info.get("but") in ("robot", "humain"):
                self.c[info["but"]] += 1
            for k in ("arret", "tir_cadre", "passe", "blocage", "renvoi"):
                self.c[k] += info.get(k, 0)
            if "mouvement" in info:
                self.points += 1
                for k, v in info["mouvement"].items():
                    self.mvt[k] = self.mvt.get(k, 0.0) + v
            if "geste_fini" in info:
                nom, res = info["geste_fini"]
                if res == "impossible":              # demandé alors qu'il ne pouvait pas se faire
                    self.impossibles[nom] = self.impossibles.get(nom, 0) + 1
                else:
                    self.finis[nom] = self.finis.get(nom, 0) + 1
                    self.reussis[nom] = self.reussis.get(nom, 0) + (res == "réussi")
        if self.n_calls % 2000 == 0:
            n = 2000 * self.training_env.num_envs / 1000
            if self.c["robot"] + self.c["humain"]:
                self.logger.record("partie/part_buts_robot", self.c["robot"] / (self.c["robot"] + self.c["humain"]))
            self.logger.record("partie/buts_par_1000_pas", (self.c["robot"] + self.c["humain"]) / n)
            for k in ("arret", "tir_cadre", "passe", "blocage", "renvoi"):
                self.logger.record("partie/%s_par_1000_pas" % k, self.c[k] / n)
            if self.points:
                for k in ("mm", "mm_loin", "deg_loin", "aller_retours", "penalite", "gestes", "gestes_loin"):
                    self.logger.record("partie/%s_par_point" % k, self.mvt.get(k, 0.0) / self.points)
            for nom in set(self.finis) | set(self.impossibles):
                self.logger.record("gestes/%s_par_1000_pas" % nom, self.finis.get(nom, 0) / n)
                self.logger.record("gestes/%s_impossibles_par_1000_pas" % nom, self.impossibles.get(nom, 0) / n)
                if self.finis.get(nom):
                    self.logger.record("gestes/%s_reussite" % nom, self.reussis[nom] / self.finis[nom])
            self.raz()
        return True


class BorneStd(BaseCallback):
    """v3 : garde le bruit d'exploration de l'IA entre std_min et std_max.
    (En v2 il était monté à ~8000 : toutes les sorties tirées au hasard à ±1, plus rien n'apprenait.)"""

    def __init__(self, std_min, std_max):
        super().__init__()
        self.lmin, self.lmax = math.log(std_min), math.log(std_max)

    def _borner(self):
        ls = self.model.policy.log_std
        with torch.no_grad():
            ls.clamp_(self.lmin, self.lmax)
        self.logger.record("partie/std_exploration", float(ls.detach().exp().mean()))

    def _on_training_start(self):
        self._borner()

    def _on_rollout_end(self):
        self._borner()

    def _on_step(self):
        return True


class Progression(BaseCallback):
    """Difficulté et bonus qui évoluent linéairement pendant l'étape."""

    def __init__(self, etape, total):
        super().__init__()
        self.e, self.total = etape, total
        self.dernier = None

    def _valeurs(self):
        x = min(1.0, (self.num_timesteps - self.n0) / max(1, self.total))
        d0, d1 = self.e["difficulte"]
        b0, b1 = self.e["bonus"]
        return round(d0 + (d1 - d0) * x, 3), round(b0 + (b1 - b0) * x, 3)

    def _on_training_start(self):
        self.n0 = self.num_timesteps
        self._appliquer()

    def _appliquer(self):
        v = self._valeurs()
        if v != self.dernier:
            self.training_env.env_method("regler", difficulte=v[0], bonus=v[1])
            self.dernier = v
        self.logger.record("partie/difficulte", v[0])
        self.logger.record("partie/bonus", v[1])

    def _on_step(self):
        if self.n_calls % 500 == 0:
            self._appliquer()
        return True


class AutoJeu(BaseCallback):
    """Étape 3 : garde des copies régulières de l'IA comme adversaires."""

    def __init__(self, dossier, tous_les, gardes, depart):
        super().__init__()
        self.dossier, self.tous_les, self.gardes = dossier, tous_les, gardes
        self.liste = [depart] if depart else []
        self.prochain = None

    def _on_training_start(self):
        os.makedirs(self.dossier, exist_ok=True)
        self.prochain = self.num_timesteps + self.tous_les
        if not self.liste:
            self._ajouter()
        self.training_env.env_method("regler_adversaires", self.liste)

    def _ajouter(self):
        chemin = os.path.join(self.dossier, "adversaire_%d.zip" % self.num_timesteps)
        self.model.save(chemin)
        self.liste.append(chemin)
        self.liste = self.liste[-self.gardes:]

    def _on_step(self):
        if self.num_timesteps >= self.prochain:
            self._ajouter()
            self.training_env.env_method("regler_adversaires", self.liste)
            self.prochain += self.tous_les
        return True


class Evaluation(BaseCallback):
    """Test standard rapide (règles 0,6, physique normale) ; garde la meilleure version."""

    def __init__(self, tous_les, points, chemin_meilleure):
        super().__init__()
        self.tous_les, self.points, self.chemin = tous_les, points, chemin_meilleure
        self.meilleur = -1e9
        self.prochain = None
        self.env = BabyfootEnv("1", niveau=0.6, difficulte=0.0, auto_jeu=0.0)
        self.poids_pen = charger_entrainement().get("evaluation", {}).get("poids_penalite_score", 1.0)

    def _on_training_start(self):
        self.prochain = self.num_timesteps + self.tous_les
        self._mesurer("Départ")                     # v3 : la référence (IA reprise) avant d'apprendre

    def evaluer(self):
        r = [0, 0, 0]
        self.mvt = {}
        self.renvois = 0
        for g in range(self.points):
            obs, _ = self.env.reset(seed=10_000 + g)
            while True:
                a, _ = self.model.predict(obs, deterministic=True)
                obs, _, fin, tronque, info = self.env.step(a)
                self.renvois += info.get("renvoi", 0)
                if fin or tronque:
                    r[0 if info["but"] == "robot" else 1 if info["but"] == "humain" else 2] += 1
                    for k, v in info.get("mouvement", {}).items():
                        self.mvt[k] = self.mvt.get(k, 0.0) + v / self.points
                    break
        return (r[0] - r[1]) / self.points, r

    def _on_step(self):
        if self.num_timesteps >= self.prochain:
            self.prochain += self.tous_les
            self._mesurer("Évaluation à %.1f M de pas" % (self.num_timesteps / 1e6))
        return True

    def _mesurer(self, titre):
        d, r = self.evaluer()
        self.logger.record("eval/diff_par_point", d)
        self.logger.record("eval/part_buts", r[0] / max(1, r[0] + r[1]))
        pen = self.mvt.get("penalite", 0.0)
        for k in ("mm_loin", "deg_loin", "aller_retours", "penalite", "gestes", "gestes_loin"):
            self.logger.record("eval/%s_par_point" % k, self.mvt.get(k, 0.0))
        self.logger.record("eval/renvois_par_point", self.renvois / self.points)
        score = d - self.poids_pen * pen         # v3 : des buts, mais sans gigoter (v3.3 : poids réglable)
        self.logger.record("eval/score", score)
        garde = score > self.meilleur
        if garde:
            self.meilleur = score
            self.model.save(self.chemin)
        print("%s : %+.3f par point (%d / %d / %d), loin de la balle %.0f mm "
              "et %.0f° par point, %.0f allers-retours, %.1f gestes, %.2f renvois, score %+.3f%s" % (
                  titre, d, r[0], r[1], r[2], self.mvt.get("mm_loin", 0.0),
                  self.mvt.get("deg_loin", 0.0), self.mvt.get("aller_retours", 0.0),
                  self.mvt.get("gestes", 0.0), self.renvois / self.points, score,
                  "  -> meilleure, enregistrée" if garde else ""), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--etape", default="4", choices=["1", "2", "3", "4", "5", "6"])
    ap.add_argument("--pas", type=int, help="nombre de pas (défaut : celui de l'étape)")
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--reprendre", help="modèle à reprendre (défaut : modeles_v3\\meilleure_ia.zip, "
                                        "sinon modeles_v3\\depart_v2.zip)")
    ap.add_argument("--continuer", action="store_true",
                    help="reprise SANS remettre à zéro le bruit d'exploration ni l'optimiseur "
                         "(pour continuer une nuit v3 interrompue, avec modeles_v3\\etape4\\finale.zip)")
    ap.add_argument("--sans_adversaire", action="store_true", help="l'IA ne voit pas les semelles adverses")
    a = ap.parse_args()

    cfg = charger_entrainement()
    e = cfg["etapes"][a.etape]
    total = a.pas or e["pas"]
    dossier = os.path.join(MODELES, "etape" + a.etape)
    os.makedirs(dossier, exist_ok=True)
    reprendre = a.reprendre
    if reprendre is None and a.etape != "1":
        reprendre = os.path.join(MODELES, "meilleure_ia.zip")
        if not os.path.exists(reprendre) and a.etape == "4":
            reprendre = DEPART_V2                    # première nuit v3 : on part de l'IA v2
        if not os.path.exists(reprendre):
            raise SystemExit("Pas de %s : termine d'abord l'étape précédente." % reprendre)
    print("Étape %s (%s) : %d M de pas, interface v%s%s" % (
        a.etape, e["nom"], total // 1_000_000, INTERFACE, ", reprise de " + reprendre if reprendre else ""))

    torch.set_num_threads(4)
    env = make_vec_env(BabyfootEnv, n_envs=a.envs, vec_env_cls=SubprocVecEnv,
                       env_kwargs=dict(etape=a.etape, obs_adversaire=not a.sans_adversaire))
    pp = cfg["ppo"]

    lr0, f_fin = e.get("lr_depart", pp["lr_depart"]), e.get("lr_fin_fraction", pp["lr_fin_fraction"])

    def vitesse(progres_restant):
        return lr0 * (f_fin + (1 - f_fin) * progres_restant)

    journal = os.path.join(DOSSIER, "journal_tb_v3")
    if reprendre:
        modele = PPO.load(reprendre, env=env, device="cpu", tensorboard_log=journal,
                          custom_objects={"learning_rate": vitesse, "lr_schedule": vitesse,
                                          "target_kl": pp["target_kl"], "ent_coef": pp["ent_coef"]})
        ls = modele.policy.log_std
        if a.continuer:
            print("On continue : bruit d'exploration gardé (écart-type %.3g), optimiseur gardé."
                  % float(ls.detach().exp().mean()))
        else:
            std0 = e.get("std_depart", pp["std_depart"])  # v3.3 : réglable par étape
            print("Bruit d'exploration repris : écart-type %.3g -> %.2f" % (float(ls.detach().exp().mean()), std0))
            with torch.no_grad():
                ls.fill_(math.log(std0))
        if e.get("nouvel_optimiseur") and not a.continuer:
            # v3 : la mémoire de l'optimiseur (Adam) gardée dans le .zip date de l'époque où le bruit
            # valait ~8000 : avec elle, les premiers pas d'apprentissage sont énormes. On repart à neuf.
            pol = modele.policy
            pol.optimizer = pol.optimizer_class(pol.parameters(), lr=vitesse(1.0), **pol.optimizer_kwargs)
            print("Optimiseur remis à neuf.")
    else:
        modele = PPO("MlpPolicy", env, device="cpu", verbose=1, learning_rate=vitesse,
                     n_steps=pp["n_steps"], batch_size=pp["batch_size"], n_epochs=pp["n_epochs"],
                     gamma=pp["gamma"], gae_lambda=pp["gae_lambda"], ent_coef=pp["ent_coef"],
                     clip_range=pp["clip_range"], target_kl=pp["target_kl"],
                     policy_kwargs=dict(net_arch=dict(pi=list(cfg["reseau"]), vf=list(cfg["reseau"])),
                                        log_std_init=math.log(pp["std_depart"])),
                     tensorboard_log=journal)
    ev = cfg["evaluation"]
    meilleure = os.path.join(dossier, "meilleure.zip")
    rappels = [Suivi(), Progression(e, total), BorneStd(pp["std_min"], pp["std_max"]),
               CheckpointCallback(save_freq=max(1, 1_000_000 // a.envs), save_path=dossier, name_prefix="ia"),
               Evaluation(min(ev["tous_les_pas"], max(total // 4, 500_000)), ev["points_pendant_entrainement"], meilleure)]
    if e["auto_jeu"] > 0:
        rappels.append(AutoJeu(os.path.join(dossier, "adversaires"), e["nouvel_adversaire_tous_les"],
                               e["adversaires_gardes"], reprendre))
    try:
        modele.learn(total_timesteps=total, callback=rappels, tb_log_name="etape" + a.etape,
                     reset_num_timesteps=True)
    except KeyboardInterrupt:
        print("\nInterrompu : on enregistre quand même.")
    modele.save(os.path.join(dossier, "finale.zip"))
    if not os.path.exists(meilleure):
        modele.save(meilleure)
    shutil.copyfile(meilleure, os.path.join(MODELES, "meilleure_ia.zip"))
    print("Meilleure IA de l'étape copiée dans modeles_v3\\meilleure_ia.zip")
    print("Pour la mesurer :  python evaluer.py --ia modeles_v3\\meilleure_ia.zip --test tout")
    env.close()


if __name__ == "__main__":          # obligatoire sous Windows (simulations en parallèle)
    main()
