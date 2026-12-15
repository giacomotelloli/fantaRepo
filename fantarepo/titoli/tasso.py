"""Modello del tasso (doc, sezioni 3.2 e 3.3).

Ogni giocatore ha un tasso θ_i: gol per presenza in una partita di attacco medio
per la lega. In una partita con esposizione w = μ_squadra / μ_lega i gol sono
Poisson(θ_i w). La priori è Gamma con media

    log θ̄_i = γ_ruolo + γ_q log(Qt.I/10) + γ_h h_i + γ_k rigorista_i + γ_n nuovo_i

e forma a_ruolo. h_i è il logaritmo dei gol per presenza della stagione prima,
ristretto verso la media del ruolo con K_STORIA presenze fittizie e misurato
rispetto a quella media. Gli iperparametri si stimano con Bayes empirico: si
massimizza la verosimiglianza marginale (binomiale negativa) dei gol stagionali
dati gli esposti, su una stagione già conclusa.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

from fantarepo.titoli import dati

K_STORIA = 10.0
COVARIATE = ("lq", "h", "rigorista", "nuovo")


def caratteri(stagione: str) -> pd.DataFrame:
    """Caratteri noti prima della stagione per tutti i giocatori dell'universo.

    Universo: il listone della stagione più chi è entrato in campo senza esserci.
    Indice: id. Colonne: role, name, team, qt, lq, h, rigorista, nuovo,
    apps_prev, goals_prev, quota_presenze_prev.
    """
    q = dati.quotazioni(stagione).set_index("id")
    pres = dati.presenze(stagione)
    pres = pres[pres["role"].isin(dati.RUOLI)]
    prev = dati.presenze(dati.stagione_precedente(stagione))
    prev = prev[prev["role"].isin(dati.RUOLI)]

    extra = (pres[~pres["id"].isin(q.index)].sort_values("matchday")
             .groupby("id").first()[["role", "name", "team"]])
    extra["qt"] = np.nan
    car = pd.concat([q[["role", "name", "team", "qt"]], extra])

    agg = prev.groupby("id").agg(apps_prev=("matchday", "size"), goals_prev=("goals", "sum"),
                                 pen_prev=("pen", "sum"))
    car = car.join(agg)
    car[["apps_prev", "goals_prev", "pen_prev"]] = car[["apps_prev", "goals_prev", "pen_prev"]].fillna(0)

    media_ruolo = prev.groupby("role")["goals"].mean()          # gol per presenza
    m = car["role"].map(media_ruolo).astype(float)
    car["h"] = np.log((car["goals_prev"] + K_STORIA * m) / (car["apps_prev"] + K_STORIA)) - np.log(m)
    car["nuovo"] = (car["apps_prev"] == 0).astype(float)
    car["rigorista"] = (car["pen_prev"] >= 1).astype(float)
    qt = car["qt"].where(car["qt"] > 0)
    qt = qt.fillna(qt.groupby(car["role"]).transform("median"))
    car["lq"] = np.log(qt / 10.0)
    car["quota_presenze_prev"] = car["apps_prev"] / dati.GIORNATE
    car.index.name = "id"
    return car


@dataclass
class Priori:
    """Iperparametri della priori: coefficienti della media e forma per ruolo."""
    ruolo: dict          # γ_ruolo
    coef: dict           # γ per covariata
    forma: dict          # a_ruolo

    def theta_medio(self, car: pd.DataFrame) -> np.ndarray:
        z = car["role"].map(self.ruolo).to_numpy(float)
        for c in COVARIATE:
            z = z + self.coef[c] * car[c].to_numpy(float)
        return np.exp(z)

    def parametri(self, car: pd.DataFrame) -> tuple:
        """(a0, b0) della Gamma per ogni giocatore di car."""
        a0 = car["role"].map(self.forma).to_numpy(float)
        return a0, a0 / self.theta_medio(car)

    def descrizione(self) -> str:
        r = ", ".join(f"{k} {np.exp(v):.3f}" for k, v in self.ruolo.items())
        c = ", ".join(f"{k} {v:+.2f}" for k, v in self.coef.items())
        f = ", ".join(f"{k} {v:.1f}" for k, v in self.forma.items())
        return f"tasso base per ruolo: {r}; coefficienti: {c}; forma: {f}"


def logverosimiglianza(S, E, a, theta) -> np.ndarray:
    """log P(S) della binomiale negativa: S | θ ~ Poisson(θE), θ ~ Gamma(a, a/θ̄)."""
    b = a / theta
    return (gammaln(a + S) - gammaln(a) - gammaln(S + 1)
            + a * np.log(b / (b + E)) + S * np.log(E / (b + E)))


def stima_priori(car: pd.DataFrame, S: pd.Series, E: pd.Series) -> Priori:
    """Bayes empirico: S ed E sono gol ed esposizione stagionali (indice id)."""
    d = car.join(pd.DataFrame({"S": S, "E": E}), how="inner")
    d = d[d["E"] > 0]
    ruoli = list(dati.RUOLI)
    R = np.stack([(d["role"] == r).to_numpy(float) for r in ruoli], axis=1)
    X = d[list(COVARIATE)].to_numpy(float)
    Sv, Ev = d["S"].to_numpy(float), d["E"].to_numpy(float)
    nr, nc = len(ruoli), len(COVARIATE)

    def nll(x):
        z = R @ x[:nr] + X @ x[nr:nr + nc]
        a = R @ np.exp(x[nr + nc:])
        return -logverosimiglianza(Sv, Ev, a, np.exp(z)).sum()

    base = np.log([max(Sv[R[:, k] > 0].sum() / Ev[R[:, k] > 0].sum(), 1e-3) for k in range(nr)])
    x0 = np.concatenate([base, np.zeros(nc), np.log(np.full(nr, 2.0))])
    res = minimize(nll, x0, method="L-BFGS-B")
    if not res.success:
        raise RuntimeError(f"Stima della priori non riuscita: {res.message}")
    x = res.x
    return Priori(ruolo=dict(zip(ruoli, x[:nr])),
                  coef=dict(zip(COVARIATE, x[nr:nr + nc])),
                  forma=dict(zip(ruoli, np.exp(x[nr + nc:]))))


def psi(a, b, w):
    """P(almeno un gol) con esposizione w e θ ~ Gamma(a, b): 1 − (b/(b+w))^a."""
    return 1.0 - (b / (b + w)) ** a
