import numpy as np
import pandas as pd

import portefeuille as pf


def pnl_scenarios(rendements, ptf, dt=0.0, avec_options=True):
    """
    P&L du portefeuille COURANT si les rendements log observés se reproduisent.
    rendements : tableau (nb_scenarios, 3).  Retourne un tableau (nb_scenarios,).
    Indice : S_scenario = S0 * exp(rendement), puis pf.valeur(...) moins la valeur actuelle.
    """
    S0 = ptf["S0"]
    S_scenarios = S0 * np.exp(rendements)

    V0 = pf.valeur(S0, ptf, dt=0.0, avec_options=avec_options)
    V_scenarios = pf.valeur(S_scenarios, ptf, dt=dt, avec_options=avec_options)

    return V_scenarios - V0


def var_hist(pnl, alpha=0.99, fenetre=None, methode="linear"):
    """VaR historique (nombre positif) sur les `fenetre` derniers jours (toute la série si None)."""
    # TODO : quantile de niveau (1 - alpha) du P&L, puis changement de signe
    pnl = np.asarray(pnl, dtype = float)
    if fenetre is not None :
        pnl = pnl[-fenetre:]

    return -np.quantile(pnl, 1-alpha, method = methode)
    


def var_glissante(pnl, alpha=0.99, fenetre=250):
    """VaR historique recalculée chaque jour sur la fenêtre glissante qui se termine ce jour-là."""
    # TODO : pandas Series.rolling(...).quantile(...)
    pnl = pd.Series(pnl, dtype = float)
    var_g = pnl.rolling(fenetre).quantile(1-alpha)
    return - var_g

        

    
