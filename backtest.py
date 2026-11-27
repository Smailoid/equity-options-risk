import numpy as np
import pandas as pd
from scipy.special import xlogy, xlog1py
from scipy.stats import chi2


def exceptions(pnl, var_prevue):
    """
    Exception = perte réelle du jour supérieure à la VaR prévue la veille pour ce jour :  pnl < -VaR.
    var_prevue doit déjà être décalée d'un jour. Accepte une Series ou un DataFrame (une colonne par méthode).
    """
    # TODO
    if isinstance(var_prevue, pd.DataFrame):
        # Comparaison pour plusieurs méthodes
        return var_prevue.lt(-pnl, axis="index")
    else:
        # Comparaison entre deux séries
        return pnl < -var_prevue


def zone_bale(n_exceptions):
    """Feux tricolores de Bâle pour 250 jours à 99 % : renvoie "verte", "jaune" ou "rouge"."""
    # TODO : vert 0-4, jaune 5-9, rouge 10 et plus
    if n_exceptions <= 4:
        return "verte"
    elif n_exceptions <= 9:
        return "jaune"
    else:
        return "rouge"


def kupiec(exc, p=0.01):
    """Test de Kupiec : retourne (statistique LR, p-value). Utiliser xlogy / xlog1py pour gérer 0 * log(0)."""
    # TODO : voir la formule dans le notebook
    exc = np.asarray(exc, dtype=bool)

    n = len(exc)
    x = exc.sum()
    p_obs = x / n

    log_vrais_0 = xlog1py(n - x, -p) + xlogy(x, p)
    log_vrais_1 = xlog1py(n - x, -p_obs) + xlogy(x, p_obs)
    LR = 2 * (log_vrais_1 - log_vrais_0)

    p_value = chi2.sf(LR, df=1)
    return LR, p_value  


def christoffersen(exc):
    """
    Test d'indépendance de Christoffersen.
    Retourne (LR_ind, p_ind, LR_cc, p_cc) : LR_cc = LR_kupiec + LR_ind, loi du chi2 à 2 d.d.l.
    """
    # TODO : compter les transitions n00, n01, n10, n11 entre jours consécutifs
    exc = np.asarray(exc, dtype=bool)

    if len(exc) < 2:
        raise ValueError("Il faut au moins deux observations.")

    # Associer chaque jour au jour suivant
    precedent = exc[:-1]
    suivant = exc[1:]

    # Compter les quatre types de transitions
    n00 = ((~precedent) & (~suivant)).sum()
    n01 = ((~precedent) & suivant).sum()
    n10 = (precedent & (~suivant)).sum()
    n11 = (precedent & suivant).sum()

    # Probabilités conditionnelles estimées
    pi01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0.0

    # Probabilité commune sous l'hypothèse d'indépendance
    pi = (n01 + n11) / (len(exc) - 1)

    # Log-vraisemblance sous l'hypothèse d'indépendance
    log_vrais_0 = (
        xlog1py(n00 + n10, -pi)
        + xlogy(n01 + n11, pi)
    )

    # Log-vraisemblance avec dépendance à l'état précédent
    log_vrais_1 = (
        xlog1py(n00, -pi01)
        + xlogy(n01, pi01)
        + xlog1py(n10, -pi11)
        + xlogy(n11, pi11)
    )

    # Test d'indépendance : khi-deux à 1 degré de liberté
    # max protège contre une minuscule valeur négative d'arrondi
    LR_ind = max(0.0, 2 * (log_vrais_1 - log_vrais_0))
    p_ind = chi2.sf(LR_ind, df=1)

    # Test conjoint : fréquence à 1 % et indépendance
    LR_kupiec, _ = kupiec(exc, p=0.01)
    LR_cc = LR_kupiec + LR_ind
    p_cc = chi2.sf(LR_cc, df=2)

    return LR_ind, p_ind, LR_cc, p_cc
