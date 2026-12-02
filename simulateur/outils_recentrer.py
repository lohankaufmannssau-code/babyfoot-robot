# ============================================================
# RECENTRER_IA (v3) : répare une IA v2 dont les sorties sont « saturées ».
#
# Ce qu'on a trouvé (29/11) : pendant l'entraînement v2, le bruit d'exploration est monté à un
# écart-type de ~8000 (au lieu de ~0,5). Les sorties du réseau sont alors devenues énormes
# (|sortie| ~ 10 à 200 alors qu'elles sont coupées à ±1) : l'IA commande ses barres en
# « tout ou rien » (un bout de la course ou l'autre), d'où les barres qui bougent sans raison,
# et l'apprentissage ne progressait plus.
# Réparation : chaque sortie est divisée par sa taille habituelle (mesurée en jouant) pour revenir
# vers ±2 ; le reste du réseau (ce qu'il a appris de la balle) est gardé ; le bruit est remis à 0,4.
#
#   python outils_recentrer.py modeles_v2\meilleure_ia.zip modeles_v3\depart_v2.zip
# ============================================================
import math
import sys

import numpy as np
import torch
from stable_baselines3 import PPO

from environnement import BabyfootEnv

CIBLE = 2.0          # taille moyenne visée des sorties après réparation (2 : mêmes résultats que la v2)
STD = 0.4


def sorties(modele, obs):
    pol = modele.policy
    with torch.no_grad():
        t = torch.as_tensor(np.asarray(obs, dtype=np.float32))
        lat = pol.mlp_extractor.forward_actor(pol.extract_features(t, pol.pi_features_extractor))
        return pol.action_net(lat).numpy()


def observations(modele, n=4000, graine=0):
    env = BabyfootEnv("1", niveau=0.6, difficulte=0.5, auto_jeu=0.0)
    obs, _ = env.reset(seed=graine)
    res = []
    while len(res) < n:
        a, _ = modele.predict(obs, deterministic=True)
        res.append(obs)
        obs, _, fin, tronque, _ = env.step(a)
        if fin or tronque:
            obs, _ = env.reset()
    return np.array(res)


def main():
    source, sortie = sys.argv[1], sys.argv[2]
    cible = float(sys.argv[3]) if len(sys.argv) > 3 else CIBLE
    m = PPO.load(source, device="cpu")
    O = observations(m)
    mu = sorties(m, O)
    taille = np.abs(mu).mean(0)
    k = np.maximum(1.0, taille / cible)
    print("taille des sorties avant :", taille.round(1))
    print("division par            :", k.round(1))
    with torch.no_grad():
        m.policy.action_net.weight.div_(torch.as_tensor(k, dtype=torch.float32)[:, None])
        m.policy.action_net.bias.div_(torch.as_tensor(k, dtype=torch.float32))
        m.policy.log_std.fill_(math.log(STD))
    print("taille des sorties après :", np.abs(sorties(m, O)).mean(0).round(2))
    m.save(sortie)
    print("IA réparée enregistrée :", sortie)


if __name__ == "__main__":
    main()
