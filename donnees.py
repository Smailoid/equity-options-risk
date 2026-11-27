"""
donnees.py  (fourni, ne pas modifier)

- charge les cours de clôture ajustés (Yahoo Finance via yfinance) et les met en cache ;
- définit le portefeuille : 3 actions + 2 options sur actions (maturité 1 an).

Si Yahoo Finance n'est pas joignable, le code s'arrête avec un message clair.
Pour tester hors-ligne uniquement : variable d'environnement VAR_SYNTH=1
(données simulées, à ne JAMAIS utiliser pour tirer des conclusions).
"""
import os
import warnings

import numpy as np
import pandas as pd

TICKERS = {"LVMH": "MC.PA", "TotalEnergies": "TTE.PA", "Airbus": "AIR.PA"}
DEBUT = "2007-01-01"
R_SANS_RISQUE = 0.02          # taux sans risque constant (simplification)
JOURS_AN = 252
FICHIER_CACHE = "prix_cache.csv"


def _synthetique(graine=42):
    """Cours simulés (GARCH + queues épaisses + régimes de crise). Tests hors-ligne seulement."""
    rng = np.random.default_rng(graine)
    dates = pd.bdate_range(DEBUT, "2026-10-05")
    T = len(dates)
    vol_cible = np.array([0.26, 0.27, 0.30]) / np.sqrt(JOURS_AN)
    corr = np.array([[1.0, 0.45, 0.55], [0.45, 1.0, 0.50], [0.55, 0.50, 1.0]])
    L = np.linalg.cholesky(corr)
    alpha, beta, nu = 0.08, 0.90, 5
    omega = (1 - alpha - beta) * vol_cible ** 2

    mult = np.ones(T)
    for a, b, m in [("2008-09-01", "2009-04-30", 2.2),
                    ("2020-02-20", "2020-04-30", 2.6),
                    ("2022-02-20", "2022-10-31", 1.5)]:
        mult[(dates >= a) & (dates <= b)] = m

    z = rng.standard_t(nu, size=(T, 3)) * np.sqrt((nu - 2) / nu) @ L.T
    r = np.zeros((T, 3))
    s2 = vol_cible ** 2
    for t in range(T):
        eps = np.sqrt(s2) * z[t]
        r[t] = eps * mult[t]
        s2 = omega + alpha * eps ** 2 + beta * s2

    logp = np.cumsum(r, axis=0)
    cibles = np.array([550.0, 55.0, 170.0])
    prix = np.exp(logp - logp[-1]) * cibles
    return pd.DataFrame(prix, index=dates, columns=list(TICKERS.keys()))


def charger_prix():
    """Retourne un DataFrame de cours (index = dates, colonnes = LVMH, TotalEnergies, Airbus)."""
    if os.path.exists(FICHIER_CACHE):
        return pd.read_csv(FICHIER_CACHE, index_col=0, parse_dates=True)
    try:
        import yfinance as yf
        brut = yf.download(
                list(TICKERS.values()),
                start=DEBUT,
                auto_adjust=True,
                progress=False,
                threads=False
            )["Close"]
        prix = brut[list(TICKERS.values())].dropna()
        prix.columns = list(TICKERS.keys())
        if len(prix) < 1000:
            raise ValueError("historique trop court")
    except Exception as e:
        if os.environ.get("VAR_SYNTH") == "1":
            warnings.warn("DONNÉES SYNTHÉTIQUES : pour tester le code uniquement.")
            return _synthetique()
        raise RuntimeError(
            "Téléchargement Yahoo Finance impossible (%s). Vérifie ta connexion, "
            "ou place toi-même un fichier prix_cache.csv (colonnes LVMH, TotalEnergies, "
            "Airbus ; index = dates) dans ce dossier." % e)
    prix.to_csv(FICHIER_CACHE)
    return prix


def definir_portefeuille(prix):
    """
    Portefeuille à la date de valorisation (dernier jour de l'historique) :
    - 3 actions, environ 500 000 EUR chacune ;
    - 1 call ATM 1 an sur LVMH (environ 300 000 EUR de nominal) ;
    - 1 put 90 % 1 an sur Airbus (environ 250 000 EUR de nominal, couverture partielle).
    Volatilité implicite = volatilité historique 250 jours, gardée CONSTANTE.
    """
    noms = list(prix.columns)
    S0 = prix.iloc[-1].values.astype(float)
    r = np.log(prix).diff().dropna()
    vol_hist = r.iloc[-JOURS_AN:].std().values * np.sqrt(JOURS_AN)

    def quantite(montant, S, pas=10):
        return float(max(pas, round(montant / S / pas) * pas))

    n_actions = np.array([quantite(500_000, s) for s in S0])
    options = [
        dict(nom="Call ATM 1 an LVMH", sous_jacent=0, type="call", K=float(S0[0]), T=1.0,
             qte=quantite(300_000, S0[0])),
        dict(nom="Put 90% 1 an Airbus", sous_jacent=2, type="put", K=float(0.9 * S0[2]), T=1.0,
             qte=quantite(250_000, S0[2])),
    ]
    for o in options:
        o["sigma"] = float(vol_hist[o["sous_jacent"]])
    return dict(noms=noms, S0=S0, n_actions=n_actions, options=options, r=R_SANS_RISQUE)


def afficher(ptf):
    print("Date de valorisation : cours spot")
    for n, s, q in zip(ptf["noms"], ptf["S0"], ptf["n_actions"]):
        print("  action  %-14s spot %8.2f   quantité %8.0f   valeur %12.0f EUR" % (n, s, q, s * q))
    for o in ptf["options"]:
        print("  option  %-22s K %8.2f   T %.1f an   vol %.1f %%   quantité %8.0f"
              % (o["nom"], o["K"], o["T"], 100 * o["sigma"], o["qte"]))
