"""
portefeuille.py  (fourni, ne pas modifier)

Valorisation du portefeuille pour un jeu de cours donné + sensibilités en euros.
Nécessite bs.py (écrit à l'étape 1).
"""
import numpy as np

import bs


def valeur(S, ptf, dt=0.0, avec_options=True):
    """
    Valeur du portefeuille.
    S : cours, tableau de forme (..., 3) dans l'ordre LVMH, TotalEnergies, Airbus.
    dt : temps écoulé en années (réduit la maturité des options ; 0 = on l'ignore).
    avec_options : False -> actions seules.
    """
    S = np.asarray(S, dtype=float)
    v = (S * ptf["n_actions"]).sum(axis=-1)
    if avec_options:
        for o in ptf["options"]:
            prix_opt = bs.bs_prix(S[..., o["sous_jacent"]], o["K"], o["T"] - dt,
                                  ptf["r"], o["sigma"], o["type"])
            v = v + o["qte"] * prix_opt
    return v


def sensibilites(ptf, avec_options=True):
    """
    Retourne deux vecteurs (un élément par sous-jacent), en euros :
    delta_eur = S * dV/dS      (variation de valeur pour un rendement de +100 %, en linéaire)
    gamma_eur = S^2 * d2V/dS2  (convexité)
    Pour un rendement simple R : dV ~ delta_eur * R + 0.5 * gamma_eur * R^2
    """
    S0 = ptf["S0"]
    delta = ptf["n_actions"] * S0
    gamma = np.zeros(len(S0))
    if avec_options:
        for o in ptf["options"]:
            i = o["sous_jacent"]
            delta[i] += o["qte"] * bs.bs_delta(S0[i], o["K"], o["T"], ptf["r"], o["sigma"], o["type"]) * S0[i]
            gamma[i] += o["qte"] * bs.bs_gamma(S0[i], o["K"], o["T"], ptf["r"], o["sigma"]) * S0[i] ** 2
    return delta, gamma
