import numpy as np

import var_hist


def simuler_rendements(cov, N, graine=0, df=None, antithetique=False):
    """
    Tire N vecteurs de rendements log de covariance `cov`  (retourne un tableau N x n).
    df=None : loi normale multivariée ; df=nu : Student multivariée à nu degrés de liberté,
    normalisée pour que la covariance reste égale à `cov`.
    antithetique=True : chaque tirage z est accompagné de -z.
    """
    # TODO :
    #  1. L = factorisation de Cholesky de cov
    #  2. z ~ N(0, I) (N x n), éventuellement symétrisé
    #  3. si df : diviser par racine(chi2(df)/df) et multiplier par racine((df-2)/df)
    #  4. retourner les rendements corrélés. Attention au sens de la multiplication matricielle :
    #     chaque LIGNE retournée doit avoir pour covariance cov (le contrôle du notebook le vérifie)
    rng = np.random.default_rng(graine)
    L = np.linalg.cholesky(cov)
    n = cov.shape[0]
    nb_tirages = (N + 1) // 2 if antithetique else N
    z = rng.standard_normal(size =(nb_tirages, n))
    rendements = z @ L.T

    if df is not None:
        if df <= 2:
            raise ValueError("df doit être supérieur à 2 pour conserver la covariance.")

        u = rng.chisquare(df, size=(nb_tirages, 1))
        rendements *= np.sqrt((df - 2) / u)

    if antithetique:
        rendements = np.vstack((rendements, -rendements))[:N]

    return rendements


def var_mc(ptf, cov, N=100_000, alpha=0.99, graine=0, df=None, h=1, antithetique=False):
    """
    VaR Monte Carlo avec repricing complet des options (cov * h pour l'horizon h).
    Retourne (VaR, pnl simulés).
    """
    # TODO : simuler, calculer les P&L avec var_hist.pnl_scenarios, prendre le quantile
    
    rendements = simuler_rendements(
        cov * h, N=N, graine=graine,
        df=df, antithetique=antithetique
    )

    pnl = var_hist.pnl_scenarios(rendements, ptf)
    var = -np.quantile(pnl, 1 - alpha)

    return var, pnl
