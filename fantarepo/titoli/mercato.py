"""Mercato (doc, sezione 4): quote sintetiche, calibrazione, combinazione e vantaggio.

Le quote non sono storiche: si generano qui da una probabilità "equa" del
bookmaker con rumore e aggio, così da provare la struttura su mercati con
informazione diversa da quella del modello.

    logit p_book = logit p_base + u_giocatore + ε_partita,
    u ~ N(0, σ_g²) per giocatore e stagione,  ε ~ N(0, σ_p²) per partita,
    quota = 1 / (p_book^γ (1 + aggio)), arrotondata per difetto al centesimo.

Con γ = 0,95 e aggio 3% il margine è più alto sulle quote lunghe, come nei
mercati marcatore: 9% a p = 0,30, 16% a p = 0,10, 26% a p = 0,02.

Scenari (p_base, σ_g, σ_p). Sul 2023-24 il modello dista 0,205 in logit
(deviazione standard) dalla posteriori con tutta la stagione ("oracolo"):
- informato: l'oracolo con poco rumore (distanza 0,09). Sa più del modello:
  non dovrebbe esserci vantaggio.
- pari: l'oracolo con rumore pari all'errore del modello (0,20), metà fisso per
  giocatore. Bravo quanto il modello, con errori diversi.
- lento: la posteriori con la priori pesata LENTO volte, cioè un mercato che
  segue la stagione ma reagisce alla forma più piano del modello (distanza 0,25
  dall'oracolo), più poco rumore.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit

from fantarepo.titoli import tasso

SCENARI = {
    "informato": ("p_or", 0.05, 0.08),
    "pari": ("p_or", 0.14, 0.14),
    "lento": ("p_lento", 0.05, 0.08),
}
LENTO = 3.0               # peso della priori nel mercato lento
AGGIO = 0.03
ESPONENTE = 0.95          # γ < 1: margine più alto sulle quote lunghe
P_PLAY_QUOTATO = 0.3      # il bookmaker quota chi ha almeno questa probabilità di giocare
Z_PRUDENTE = 0.52         # quantile 30% della normale, come ALPHA_PRUDENTE del previsore


def _logit(p):
    return logit(np.clip(p, 1e-6, 1 - 1e-6))


def p_lento(tab: pd.DataFrame) -> np.ndarray:
    """La probabilità del mercato lento: la posteriori con la priori pesata LENTO volte."""
    return tasso.psi(LENTO * tab["a0"] + tab["S_prima"], LENTO * tab["b0"] + tab["E_prima"],
                     tab["w"]).to_numpy()


def prezzo(p_base, rumore, p_play, aggio: float = AGGIO, esponente: float = ESPONENTE) -> np.ndarray:
    """Quota decimale da probabilità di base e rumore in logit (NaN se il giocatore non è quotato)."""
    p_book = expit(_logit(np.asarray(p_base, float)) + rumore)
    q = np.minimum(p_book ** esponente * (1 + aggio), 0.99)
    o = np.floor(100.0 / q) / 100.0
    o = np.maximum(o, 1.01)
    return np.where(np.asarray(p_play, float) >= P_PLAY_QUOTATO, o, np.nan)


def quote(tab: pd.DataFrame, scenario: str, seme: int, aggio: float = AGGIO,
          esponente: float = ESPONENTE) -> np.ndarray:
    """Quota decimale per ogni riga di tab (NaN se il giocatore non è quotato)."""
    base, sg, sp = SCENARI[scenario]
    rng = np.random.default_rng(seme)
    ids = tab["id"].to_numpy()
    uniq, inv = np.unique(ids, return_inverse=True)
    u = rng.normal(0.0, sg, len(uniq))[inv]
    eps = rng.normal(0.0, sp, len(tab))
    p_base = p_lento(tab) if base == "p_lento" else tab[base].to_numpy()
    return prezzo(p_base, u + eps, tab["p_play"].to_numpy(), aggio, esponente)


@dataclass
class Combinatore:
    """p_mkt = σ(k0 + k1 logit(1/o));  logit p_c = w logit p + (1 − w) logit p_mkt  (eq. 9)."""
    k0: float = 0.0
    k1: float = 1.0
    w: float = 0.5
    cov: np.ndarray = None             # covarianza di (k0, k1), dall'informazione di Fisher

    def fit(self, p, o, y) -> "Combinatore":
        p, o, y = (np.asarray(v, float) for v in (p, o, y))
        x = _logit(1.0 / o)

        def nll(k):
            z = k[0] + k[1] * x
            return np.sum(np.logaddexp(0.0, z) - y * z)

        def grad(k):
            r = expit(k[0] + k[1] * x) - y
            return np.array([r.sum(), (r * x).sum()])

        k = minimize(nll, [0.0, 1.0], jac=grad, method="BFGS").x
        self.k0, self.k1 = float(k[0]), float(k[1])
        v = expit(self.k0 + self.k1 * x)
        v = v * (1 - v)
        H = np.array([[v.sum(), (v * x).sum()], [(v * x).sum(), (v * x * x).sum()]])
        self.cov = np.linalg.inv(H)
        lp, lm = _logit(p), self.k0 + self.k1 * x

        def nll_w(w):
            z = w * lp + (1 - w) * lm
            return np.sum(np.logaddexp(0.0, z) - y * z)

        self.w = float(minimize_scalar(nll_w, bounds=(0.0, 1.0), method="bounded").x)
        return self

    def mercato(self, o):
        return expit(self.k0 + self.k1 * _logit(1.0 / np.asarray(o, float)))

    def combina(self, p, o):
        lm = self.k0 + self.k1 * _logit(1.0 / np.asarray(o, float))
        return expit(self.w * _logit(p) + (1 - self.w) * lm)

    def combina_prudente(self, p_lo, o, z: float = Z_PRUDENTE):
        """Come combina, con il modello al tasso prudente e la calibrazione del
        mercato abbassata di z deviazioni standard (incertezza su k0, k1)."""
        x = _logit(1.0 / np.asarray(o, float))
        sd = np.sqrt(self.cov[0, 0] + 2 * x * self.cov[0, 1] + x * x * self.cov[1, 1])
        lm = self.k0 + self.k1 * x - z * sd
        return expit(self.w * _logit(p_lo) + (1 - self.w) * lm)


@dataclass
class Disaccordo:
    """Quanto il mercato si scosta dal modello: d = logit(1/o) − logit p.

    Serve a stimare, prima di vedere le quote, il vantaggio atteso su un
    giocatore (contributo Γ del pool). La media per giocatore è ristretta verso
    quella globale con K pseudo-osservazioni.
    """
    media: float = 0.0
    dev: float = 0.3
    per_giocatore: pd.Series = None
    K: float = 8.0

    def fit(self, ids, p, o) -> "Disaccordo":
        d = pd.Series(_logit(1.0 / np.asarray(o, float)) - _logit(np.asarray(p, float)),
                      index=np.asarray(ids))
        self.media = float(d.mean())
        g = d.groupby(level=0).agg(["sum", "size"])
        self.per_giocatore = (g["sum"] + self.K * self.media) / (g["size"] + self.K)
        resid = d - d.index.map(self.per_giocatore).to_numpy()
        self.dev = float(resid.std())
        return self

    def media_di(self, ids) -> np.ndarray:
        return pd.Series(np.asarray(ids)).map(self.per_giocatore).fillna(self.media).to_numpy()
