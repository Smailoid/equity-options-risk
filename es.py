import numpy as np
import pandas as pd
from scipy.stats import norm

import var_hist


def es_hist(pnl, alpha=0.99, fenetre=None):
    """
    Expected Shortfall historique : moyenne des pertes dans la queue de probabilité (1 - alpha).
    Avec n observations la queue contient m = n (1 - alpha) observations, pas forcément un entier :
    pondère la dernière observation par la partie fractionnaire. Retourne un nombre positif.
    """
    # TODO : trier les pertes par ordre décroissant, prendre floor(m) pertes entières + la partie fractionnaire, diviser par m
    pnl = np.asarray(pnl, dtype=float)

    if fenetre is not None:
        pnl = pnl[-fenetre:]
    
    pertes = np.sort(-pnl)[::-1]

    m = (1 - alpha) * len(pertes)

    k = int(m)
    fraction = m - k

    ES = (pertes[:k].sum() + fraction * pertes[k]) / m
    return ES

def es_normale(sigma_p, alpha=0.99):
    """ES d'un P&L gaussien centré d'écart-type sigma_p (formule fermée avec la densité normale)."""
    # TODO """ES d'un P&L gaussien centré d'écart-type sigma_p."""
    z = norm.ppf(alpha)
    ES = sigma_p * norm.pdf(z) / (1 - alpha)
    return ES


def svar_hist(pnl, alpha=0.99, fenetre=250):
    """
    SVaR historique : plus grande VaR du portefeuille COURANT sur toutes les fenêtres glissantes de 250 jours.
    pnl : Series indexée par les dates. Retourne (SVaR, date de fin de la fenêtre de stress, série des VaR glissantes).
    """
    # TODO : utiliser var_hist.var_glissante, puis max et idxmax
    serie = var_hist.var_glissante(pnl, alpha, fenetre)

    svar = serie.max()
    date_stress = serie.idxmax()

    return svar, date_stress, serie
