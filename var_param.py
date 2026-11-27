import numpy as np
from scipy.stats import norm


# Convention commune aux estimateurs : la ligne t du résultat n'utilise que les données jusqu'au jour t INCLUS
# (c'est donc la prévision de la covariance du jour t+1). Rendements supposés de moyenne nulle.

def cov_constante(R):
    """Covariance sur toute la série R (tableau T x n) : (n, n)."""
    # TODO : R'R / T
    return (R.T@R) / R.shape[0]


def cov_expanding(R, min_obs=250):
    """Covariance estimée sur tout le passé disponible à la date t. Retourne (T, n, n), NaN avant min_obs."""
    # TODO : cumul des produits r_t r_t' divisé par le nombre d'observations
    R = np.asarray(R, dtype=float)
    T, n = R.shape

    produits = np.einsum("ti,tj->tij", R, R)
    cum = np.cumsum(produits, axis=0)

    n_jours = np.arange(1, T + 1)[:, None, None]

    covs = cum / n_jours

    covs[:min_obs - 1] = np.nan
    return covs


def cov_mobile(R, fenetre):
    """Moyenne mobile, poids égaux sur les `fenetre` derniers jours. Retourne (T, n, n), NaN avant la fenêtre."""
    # TODO : astuce des sommes cumulées (somme sur la fenêtre = cum[t] - cum[t - fenetre]), pas de boucle
    R = np.asarray(R, dtype=float)
    T, n = R.shape

    produits = np.einsum("ti,tj->tij", R, R)

    cum = np.concatenate(
        [np.zeros((1, n, n)), np.cumsum(produits, axis=0)],
        axis=0
    )

    covs = np.full((T, n, n), np.nan)

    # Calculer toutes les sommes sur la fenêtre
    sommes = cum[fenetre:] - cum[:-fenetre]

    # Diviser par la longueur de fenêtre et remplir les dates disponibles
    covs[fenetre - 1:] = sommes / fenetre

    return covs


def cov_ewma(R, lam=0.94):
    """EWMA : S_t = lam * S_{t-1} + (1 - lam) * r_t r_t'. Retourne (T, n, n)."""
    # TODO : initialiser avec le premier jour, puis récurrence
    R = np.asarray(R, dtype=float)
    T, n = R.shape

    produits = np.einsum("ti,tj->tij", R, R)
    covs = np.empty_like(produits)

    # Convention d'initialisation retenue dans le notebook
    covs[0] = produits[0]

    for t in range(1, T):
        covs[t] = lam * covs[t - 1] + (1 - lam) * produits[t]

    return covs


def var_normale(delta, cov, alpha=0.99, h=1):
    """
    VaR gaussienne d'un P&L linéaire : z * sqrt(delta' Cov delta) * sqrt(h).
    cov peut être une matrice (n, n) ou une série (T, n, n) : le résultat suit (np.einsum aide).
    """

    return norm.ppf(alpha) * np.sqrt(delta.T @ cov @ delta) * np.sqrt(h)


def cumulants_dg(delta, gamma, cov):
    """
    Cumulants 1 à 4 de Q = delta'x + 0.5 * sum_i gamma_i x_i^2,  avec x ~ N(0, cov).
    Voir la démarche dans le notebook (Cholesky, diagonalisation, somme de termes indépendants).
    """
    G = np.diag(gamma)
    u = cov @ delta
    A = G @ cov
    A2 = A @ A
    A3 = A2 @ A
    A4 = A2 @ A2

    k1 = 1/2 * np.trace(A)

    k2 = delta.T @ cov @ delta + 1/2 * np.trace(A2)

    k3 = 3 * u.T @ G @ u + np.trace(A3)

    k4 = 12 * u.T @ G @ cov @ G @ u + 3 * np.trace(A4)

    return k1, k2, k3, k4

    


def var_delta_gamma_cf(delta, gamma, cov, alpha=0.99, h=1):
    """VaR delta-gamma par Cornish-Fisher à partir des cumulants de Q (cov * h pour l'horizon h)."""
    cov_h = cov * h
    k1, k2, k3, k4 = cumulants_dg(delta, gamma, cov_h)

    z = norm.ppf(1 - alpha)
    s = k3 / k2 ** (3/2)
    exces = k4 / k2 ** 2

    w = z + (z**2 - 1) / 6 * s + (z**3 - 3*z) / 24 * exces - (2*z**3 - 5*z) / 36 * s**2

    return -(k1 + np.sqrt(k2) * w)



def var_dg_serie(delta, gamma, covs, alpha=0.99):
    """
    VaR delta-gamma pour une série de covariances (T, n, n).
    NaN lorsque la covariance est indisponible ou le calcul échoue.
    """
    covs = np.asarray(covs, dtype=float)
    valeurs = np.full(len(covs), np.nan)

    for t, cov in enumerate(covs):
        if not np.isfinite(cov).all():
            continue

        try:
            valeurs[t] = var_delta_gamma_cf(
                delta, gamma, cov, alpha=alpha
            )
        except np.linalg.LinAlgError:
            continue

    return valeurs
