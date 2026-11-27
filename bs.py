import numpy as np
from scipy.stats import norm


def _d1_d2(S, K, T, r, sigma):
    """d1 et d2 de Black-Scholes (pas de dividende)."""

    S = np.asarray(S, dtype=float) # permet d’utiliser un cours unique ou un tableau de cours
    # TODO : d1 = [ln(S/K) + (r + sigma^2 / 2) T] / (sigma sqrt(T))  et  d2 = d1 - sigma sqrt(T)
    d1 = (np.log(S/K) + (r + sigma**2 /2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    return d1, d2



def bs_prix(S, K, T, r, sigma, type_opt):
    """Prix d'un call ou d'un put européen. S peut être un tableau numpy."""
    # TODO : call et put, type_opt vaut "call" ou "put"
    S = np.asarray(S, dtype=float)
    d1, d2 = _d1_d2(S, K, T, r, sigma)

    if type_opt == "call":
        return S * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)

    elif type_opt == "put":
        return K * np.exp(-r*T) * norm.cdf(-d2) - S * norm.cdf(-d1) 

    else:
        raise ValueError("type_opt doit être 'call' ou 'put'")



def bs_delta(S, K, T, r, sigma, type_opt):
    """dV/dS."""
    # TODO
    d1, _ = _d1_d2(S, K, T, r, sigma)

    if type_opt == "call":
        return norm.cdf(d1)

    elif type_opt == "put":
        return norm.cdf(d1) - 1

    else:
        raise ValueError("type_opt doit être 'call' ou 'put'")


def bs_gamma(S, K, T, r, sigma):
    """d2V/dS2 (identique pour un call et un put)."""
    # TODO
    S = np.asarray(S, dtype=float)
    d1, _ = _d1_d2(S, K, T, r, sigma)

    return norm.pdf(d1)/(S * sigma * np.sqrt(T))


def bs_vega(S, K, T, r, sigma):
    """dV/dsigma pour une variation de 1.00 de volatilité."""
    # TODO
    S = np.asarray(S, dtype=float)
    d1, _ = _d1_d2(S, K, T, r, sigma)

    return S * norm.pdf(d1) * np.sqrt(T)


def bs_theta(S, K, T, r, sigma, type_opt):
    """dV/dt en temps calendaire, par an (donc égal à - dV/dT)."""
    # TODO
    """Theta annualisé : effet du temps qui passe, soit -dV/dT."""
    S = np.asarray(S, dtype=float)
    d1, d2 = _d1_d2(S, K, T, r, sigma)

    commun = -S * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
    strike_actualise = K * np.exp(-r * T)

    if type_opt == "call":
        return commun - r * strike_actualise * norm.cdf(d2)

    elif type_opt == "put":
        return commun + r * strike_actualise * norm.cdf(-d2)

    else:
        raise ValueError("type_opt doit être 'call' ou 'put'")
