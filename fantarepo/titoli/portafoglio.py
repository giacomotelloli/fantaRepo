"""Portafoglio (doc, sezione 5).

- scenari: esiti congiunti delle scommesse di una giornata. Il risultato di ogni
  partita viene dalla matrice del Dixon-Coles; i gol di una squadra si
  distribuiscono fra i giocatori quotati con probabilità ω scelte in modo che
  P(segna | gioca) sia quella combinata p_c (proposizione 1 del documento).
- kelly: massimo di E[log(1 + Σ f_i R_i)] con tetti per giocatore, squadra e
  giornata (eq. 12), risolto sugli scenari.
- crescita_attesa / rivedi_pool: contributo Γ e revisione del pool (sez. 5.3-5.5).
- Recupero: la regola "punto per recuperare le perdite" (sez. 5.7), per confronto.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize

from fantarepo.models.dixon_coles import DCParams, score_matrix

RHO = DCParams().rho


@dataclass
class ParametriKelly:
    c: float = 0.5                 # frazione di Kelly
    cap_giocatore: float = 0.02    # quota massima del budget su un giocatore
    cap_squadra: float = 0.04      # su una squadra
    cap_giornata: float = 0.15     # su una giornata
    e_min: float = 0.0             # soglia sul vantaggio prudente
    p_play_min: float = 0.5        # si punta solo su chi gioca con questa probabilità
    max_scommesse: int = 60        # le migliori per vantaggio prudente, se sono di più
    quota_min: float = 1.0         # si punta solo su quote in [quota_min, quota_max]
    quota_max: float = float("inf")


# --------------------------------------------------------------------------- scenari

def _omega(p: float, pg: np.ndarray) -> float:
    """ω tale che 1 − Σ_g P(G=g)(1−ω)^g = p (gol di squadra G, ciascuno al giocatore con prob. ω)."""
    g = np.arange(len(pg))
    tetto = 1.0 - pg[0]
    if p >= tetto - 1e-9:
        return 1.0
    return brentq(lambda w: 1.0 - np.sum(pg * (1.0 - w) ** g) - p, 0.0, 1.0)


def scenari(cand: pd.DataFrame, K: int, rng: np.random.Generator) -> np.ndarray:
    """Guadagno per euro di ogni scommessa in K scenari: matrice K × len(cand).

    cand: righe con team, opp, casa, mu, mu_opp, p_c, p_play, o.
    """
    R = np.zeros((K, len(cand)))
    cand = cand.reset_index(drop=True)
    casa_team = np.where(cand["casa"], cand["team"], cand["opp"])
    fuori_team = np.where(cand["casa"], cand["opp"], cand["team"])
    lam_h = np.where(cand["casa"], cand["mu"], cand["mu_opp"])
    lam_a = np.where(cand["casa"], cand["mu_opp"], cand["mu"])
    partite = pd.DataFrame({"h": casa_team, "a": fuori_team, "lh": lam_h, "la": lam_a})
    for (h, a), righe in partite.groupby(["h", "a"]):
        M = score_matrix(righe["lh"].iloc[0], righe["la"].iloc[0], RHO)
        M = M / M.sum()
        k = rng.choice(M.size, size=K, p=M.ravel())
        gol = {h: k // M.shape[1], a: k % M.shape[1]}
        marg = {h: M.sum(axis=1), a: M.sum(axis=0)}
        for squadra in (h, a):
            idx = [i for i in righe.index if cand.at[i, "team"] == squadra]
            if not idx:
                continue
            om = np.array([_omega(cand.at[i, "p_c"], marg[squadra]) for i in idx])
            if om.sum() > 0.95:
                om *= 0.95 / om.sum()
            resto, massa = gol[squadra].copy(), np.ones(K)
            for i, w in zip(idx, om):
                gioca = rng.uniform(size=K) < cand.at[i, "p_play"]
                wi = np.where(gioca, w, 0.0)
                x = rng.binomial(resto, np.clip(wi / np.maximum(massa, 1e-12), 0.0, 1.0))
                resto -= x
                massa -= wi
                R[:, i] = np.where(gioca, np.where(x >= 1, cand.at[i, "o"] - 1.0, -1.0), 0.0)
    return R


# --------------------------------------------------------------------------- Kelly

def kelly(R: np.ndarray, cap: np.ndarray, gruppi: np.ndarray, cap_gruppo: float,
          cap_totale: float) -> np.ndarray:
    """argmax_f mean log(1 + R f) con 0 ≤ f_i ≤ cap_i, Σ_gruppo f ≤ cap_gruppo, Σ f ≤ cap_totale."""
    K, n = R.shape
    if n == 0:
        return np.zeros(0)
    scala = 1e3                      # la crescita di una giornata è dell'ordine di 1e-4

    def obiettivo(f):
        return -scala * np.mean(np.log1p(R @ f))

    def gradiente(f):
        return -scala * (R.T @ (1.0 / (1.0 + R @ f))) / K

    etichette = np.unique(gruppi)
    A = np.vstack([(gruppi == g).astype(float) for g in etichette] + [np.ones(n)])
    b = np.concatenate([np.full(len(etichette), cap_gruppo), [cap_totale]])
    vincoli = [{"type": "ineq", "fun": lambda f: b - A @ f, "jac": lambda f: -A}]
    with warnings.catch_warnings():
        # SLSQP esce di poco dai limiti durante la ricerca: si taglia sotto
        warnings.simplefilter("ignore", RuntimeWarning)
        res = minimize(obiettivo, np.zeros(n), jac=gradiente, method="SLSQP",
                       bounds=[(0.0, c) for c in cap], constraints=vincoli,
                       options={"maxiter": 300, "ftol": 1e-10})
    f = np.minimum(res.x, cap)
    f = np.clip(f, 0.0, None)
    f[f < 1e-6] = 0.0
    return f


def kelly_singola(p: float, o: float) -> float:
    """Frazione ottima per una scommessa sola (proposizione 4)."""
    return max(0.0, (p * o - 1.0) / (o - 1.0))


# --------------------------------------------------------------------------- pool

def crescita_attesa(p, media_d, dev_d, combinatore, c: float, nodi: int = 15) -> np.ndarray:
    """Crescita attesa per scommessa prima di vedere la quota: media su d ~ N(media_d, dev_d²)
    della crescita c(2−c) e⁺² / (2 E[R²]) (proposizione 4)."""
    x, pesi = np.polynomial.hermite_e.hermegauss(nodi)
    pesi = pesi / pesi.sum()
    p = np.asarray(p, float)[:, None]
    z = np.log(p / (1 - p)) + np.asarray(media_d, float)[:, None] + dev_d * x[None, :]
    o = 1.0 + np.exp(-z)                               # quota = 1 / σ(z)
    pc = combinatore.combina(np.broadcast_to(p, o.shape), o)
    e = pc * o - 1.0
    er2 = pc * (o - 1.0) ** 2 + (1.0 - pc)
    g = np.where(e > 0, c * (2 - c) * e ** 2 / (2 * er2), 0.0)
    return g @ pesi


def rivedi_pool(pool: list, gamma: pd.Series, dimensione: int) -> list:
    """Tiene i membri ancora fra i migliori 1,5 × dimensione per Γ e completa con i migliori.

    gamma: Γ dei giocatori candidabili (chi non è candidabile, per esempio perché
    non gioca più, esce dal pool).
    """
    ordine = gamma.sort_values(ascending=False)
    ordine = ordine[ordine > 0]
    alti = set(ordine.index[: int(1.5 * dimensione)])
    nuovo = [i for i in pool if i in alti]
    for i in ordine.index:
        if len(nuovo) >= dimensione:
            break
        if i not in nuovo:
            nuovo.append(i)
    return nuovo


# --------------------------------------------------------------------------- regola a recupero

@dataclass
class Recupero:
    """Un sottoconto per giocatore; dopo ogni sconfitta si punta per recuperare
    tutte le perdite del ciclo più un guadagno g; ci si ferma quando il giocatore
    raggiunge i gol previsti a inizio stagione o il sottoconto è vuoto."""
    obiettivi: dict                       # id -> gol a cui fermarsi
    budget: float
    guadagno: float = 0.02                # g, frazione del sottoconto iniziale
    saldo: dict = field(default_factory=dict)
    perdite: dict = field(default_factory=dict)
    gol: dict = field(default_factory=dict)

    def __post_init__(self):
        quota = self.budget / len(self.obiettivi)
        self.g = self.guadagno * quota
        for i in self.obiettivi:
            self.saldo[i], self.perdite[i], self.gol[i] = quota, 0.0, 0

    def attivo(self, i) -> bool:
        return self.gol[i] < self.obiettivi[i] and self.saldo[i] > 0.01

    def puntata(self, i, o: float) -> float:
        if not self.attivo(i):
            return 0.0
        return min((self.perdite[i] + self.g) / (o - 1.0), self.saldo[i])

    def regola(self, i, puntata: float, o: float, giocato: bool, segnato: bool) -> float:
        """Aggiorna il sottoconto e ritorna il guadagno della scommessa."""
        if not giocato or puntata <= 0:
            return 0.0
        if segnato:
            utile = puntata * (o - 1.0)
            self.perdite[i] = 0.0
        else:
            utile = -puntata
            self.perdite[i] += puntata
        self.saldo[i] += utile
        return utile

    def conta_gol(self, i, gol: int) -> None:
        self.gol[i] += int(gol)

    @property
    def totale(self) -> float:
        return float(sum(self.saldo.values()))
