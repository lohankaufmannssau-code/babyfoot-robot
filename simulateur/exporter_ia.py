# ============================================================
# EXPORTER_IA : transforme une IA entraînée (modele .zip de stable-baselines3) en
# fichier ia_babyfoot.npz que le Raspberry Pi sait calculer SANS PyTorch (numpy seul).
#
#   python exporter_ia.py modeles_v3\meilleure_ia.zip        -> ia_babyfoot.npz   (v3)
#
# Le fichier contient aussi 20 essais (entrées + sorties calculées ici) : sur le Pi,
# ia_reelle.py refait le calcul et affiche l'écart (il doit être ~1e-6).
# Copier ensuite ia_babyfoot.npz dans le dossier codev5 du Pi (avec ia_reelle.py v3 et simu/).
# v3 : le fichier porte la version « v3 » (ia_reelle.py prévient si on lui donne une IA v2).
# ============================================================
import sys

import numpy as np
import torch
from stable_baselines3 import PPO


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else "modeles_v3/meilleure_ia.zip"
    sortie = sys.argv[2] if len(sys.argv) > 2 else "ia_babyfoot.npz"
    modele = PPO.load(source, device="cpu")
    pol = modele.policy
    if pol.observation_space.shape != (64,) or pol.action_space.shape != (16,):
        raise SystemExit("Ce modèle n'a pas l'interface 64 entrées / 16 sorties.")
    reseau = list(pol.mlp_extractor.policy_net)
    lineaires = [c for c in reseau if isinstance(c, torch.nn.Linear)]
    activations = {type(c).__name__.lower() for c in reseau if not isinstance(c, torch.nn.Linear)}
    if len(activations) != 1 or activations - {"tanh", "relu"}:
        raise SystemExit("Activation non prévue : %s" % activations)
    d = {"n_couches": np.array(len(lineaires)), "activation": np.array(activations.pop()),
         "version": np.array("v3")}
    for k, c in enumerate(lineaires):
        d["W%d" % k] = c.weight.detach().numpy().astype(np.float32)
        d["b%d" % k] = c.bias.detach().numpy().astype(np.float32)
    d["Wa"] = pol.action_net.weight.detach().numpy().astype(np.float32)
    d["ba"] = pol.action_net.bias.detach().numpy().astype(np.float32)
    rng = np.random.default_rng(0)
    obs = rng.uniform(-1, 1, (20, 64)).astype(np.float32)
    act, _ = modele.predict(obs, deterministic=True)
    d["test_obs"], d["test_act"] = obs, np.asarray(act, dtype=np.float32)
    np.savez(sortie, **d)
    print("IA exportée : %s -> %s (%d couches %s, %s)" % (
        source, sortie, len(lineaires), str(d["activation"]),
        " x ".join(str(c.out_features) for c in lineaires)))


if __name__ == "__main__":
    main()
