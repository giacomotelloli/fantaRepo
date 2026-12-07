"""Catalogo dei segnali del Forecast Zoo e regole con cui si misurano.

Un *segnale* è una quantità incerta su un evento: l'esito 1/X/2 di una
partita, la probabilità che segnino entrambe, i gol attesi di una squadra.
Ogni previsore dello zoo (modello, mercato, baseline) emette una
distribuzione per ciascun segnale; quando l'evento si chiude, la previsione
riceve un punteggio con una regola *propria* (premia chi dichiara le
probabilità che crede vere, non chi esagera).

Gli id di segnali e esiti sono chiavi stabili: finiscono nel database e,
più avanti, nell'API del sito. Non rinominarli.
"""

from dataclasses import dataclass
from typing import Dict, Mapping, Tuple

import numpy as np
from scipy.stats import poisson

MAX_SCORE = 5            # risultato esatto: 0-0 .. 5-5, il resto va in "altro"
SCORE_LABELS = tuple(f"{h}-{a}" for h in range(MAX_SCORE + 1)
                     for a in range(MAX_SCORE + 1)) + ("altro",)


@dataclass(frozen=True)
class Signal:
    id: str
    entity: str          # match | player_match | season
    kind: str            # categorical | binary | count
    outcomes: Tuple[str, ...]
    metric: str          # regola di punteggio principale (più basso = meglio)
    description: str


SIGNALS: Dict[str, Signal] = {s.id: s for s in (
    Signal("match_1x2", "match", "categorical", ("1", "X", "2"), "rps",
           "Esito finale: vittoria casa, pareggio, vittoria ospite"),
    Signal("match_ou25", "match", "binary", ("over",), "brier",
           "Almeno 3 gol in totale (Over 2,5)"),
    Signal("match_btts", "match", "binary", ("yes",), "brier",
           "Segnano entrambe le squadre (Gol/NoGol)"),
    Signal("match_goals", "match", "count", ("home", "away"), "poisson",
           "Gol attesi di ciascuna squadra (media di una Poisson)"),
    Signal("match_score", "match", "categorical", SCORE_LABELS, "logloss",
           "Risultato esatto, da 0-0 a 5-5 più 'altro'"),
)}

ORDERED = {"match_1x2"}       # esiti ordinati: per questi vale l'RPS


# --------------------------------------------------------------------------- previsioni

def from_score_matrix(m: np.ndarray, lam_home: float, lam_away: float) -> Dict[str, Dict[str, float]]:
    """Tutti i segnali di partita da una matrice dei punteggi [gol casa, gol ospite]."""
    m = np.asarray(m, dtype=float)
    m = m / m.sum()
    h, a = np.indices(m.shape)
    score = {f"{i}-{j}": float(m[i, j]) for i in range(MAX_SCORE + 1) for j in range(MAX_SCORE + 1)}
    score["altro"] = max(0.0, 1.0 - sum(score.values()))
    return {
        "match_1x2": {"1": float(np.tril(m, -1).sum()), "X": float(np.trace(m)),
                      "2": float(np.triu(m, 1).sum())},
        "match_ou25": {"over": float(m[h + a >= 3].sum())},
        "match_btts": {"yes": float(m[(h >= 1) & (a >= 1)].sum())},
        "match_goals": {"home": float(lam_home), "away": float(lam_away)},
        "match_score": score,
    }


def realized(hg: int, ag: int) -> Dict[str, Dict[str, float]]:
    """Esito osservato, nello stesso formato delle previsioni.

    Per i segnali categorici c'è solo l'esito avvenuto (valore 1); per i
    binari la probabilità vera (0 o 1); per i conteggi il numero osservato.
    """
    hg, ag = int(hg), int(ag)
    label = f"{hg}-{ag}" if max(hg, ag) <= MAX_SCORE else "altro"
    return {
        "match_1x2": {"1" if hg > ag else "X" if hg == ag else "2": 1.0},
        "match_ou25": {"over": float(hg + ag >= 3)},
        "match_btts": {"yes": float(hg >= 1 and ag >= 1)},
        "match_goals": {"home": float(hg), "away": float(ag)},
        "match_score": {label: 1.0},
    }


# --------------------------------------------------------------------------- punteggi

def score(signal_id: str, forecast: Mapping[str, float], outcome: Mapping[str, float]) -> Dict[str, float]:
    """Punteggi di una previsione contro l'esito. Più basso = meglio, tranne `hit`."""
    s = SIGNALS[signal_id]
    eps = 1e-12
    if s.kind == "categorical":
        labels = s.outcomes
        p = np.array([float(forecast.get(k, 0.0)) for k in labels])
        p = p / p.sum() if p.sum() > 0 else np.full(len(labels), 1 / len(labels))
        y = np.array([float(outcome.get(k, 0.0)) for k in labels])
        out = {"logloss": float(-np.log(max(p[y.argmax()], eps))),
               "brier": float(((p - y) ** 2).sum()),
               "hit": float(p.argmax() == y.argmax())}
        if signal_id in ORDERED:
            cp, cy = np.cumsum(p)[:-1], np.cumsum(y)[:-1]
            out["rps"] = float(((cp - cy) ** 2).sum() / (len(labels) - 1))
        return out
    if s.kind == "binary":
        k = s.outcomes[0]
        p, y = float(np.clip(forecast[k], eps, 1 - eps)), float(outcome[k])
        return {"brier": (p - y) ** 2,
                "logloss": float(-(y * np.log(p) + (1 - y) * np.log(1 - p))),
                "hit": float((p >= 0.5) == (y >= 0.5))}
    if s.kind == "count":
        lam = np.array([max(float(forecast[k]), eps) for k in s.outcomes])
        k = np.array([float(outcome[x]) for x in s.outcomes])
        return {"poisson": float(-poisson.logpmf(k, lam).sum()),
                "sq_error": float(((lam - k) ** 2).sum())}
    raise ValueError(f"tipo di segnale sconosciuto: {s.kind}")


def skill(model: float, reference: float) -> float:
    """Skill score: 1 = perfetto, 0 = come il riferimento, <0 = peggio."""
    return float(1.0 - model / reference) if reference else float("nan")
