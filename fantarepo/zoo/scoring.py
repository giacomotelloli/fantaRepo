"""Punteggi e classifiche dello zoo, su DataFrame (con o senza database).

La previsione che conta per un evento è l'ultima disponibile prima del calcio
d'inizio (`issued_at <= starts_at`). È *dal vivo* se è stata anche scritta
prima del calcio d'inizio (`recorded_at < starts_at`): solo quelle provano che
il previsore non ha visto il risultato.
"""

from typing import Iterable, Optional

import numpy as np
import pandas as pd

from fantarepo.zoo import signals as S

SCORE_COLUMNS = ["starts_at", "event_id", "signal_id", "forecaster_id", "metric", "value",
                 "issued_at", "live"]


def valid_forecasts(forecasts: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Per ogni (evento, segnale, previsore) l'ultima previsione emessa entro l'inizio."""
    ev = events[["event_id", "starts_at"]].dropna()
    f = forecasts.merge(ev, on="event_id")
    f = f[f["issued_at"] <= f["starts_at"]]
    key = ["event_id", "signal_id", "forecaster_id"]
    last = f.groupby(key)["issued_at"].transform("max")
    return f[f["issued_at"] == last]


def score_frame(forecasts: pd.DataFrame, outcomes: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Un punteggio per (evento, segnale, previsore, metrica)."""
    f = valid_forecasts(forecasts, events)
    if f.empty or outcomes.empty:
        return pd.DataFrame(columns=SCORE_COLUMNS)
    obs = {k: dict(zip(g["outcome"], g["value"]))
           for k, g in outcomes.groupby(["event_id", "signal_id"])}
    has_rec = "recorded_at" in f.columns
    rows = []
    for (eid, sig, fid), g in f.groupby(["event_id", "signal_id", "forecaster_id"]):
        y = obs.get((eid, sig))
        if y is None:
            continue
        t0, t_issue = g["starts_at"].iloc[0], g["issued_at"].iloc[0]
        live = bool(has_rec and (g["recorded_at"] < t0).all())
        try:
            sc = S.score(sig, dict(zip(g["outcome"], g["value"])), y)
        except KeyError:          # previsione incompleta per quel segnale
            continue
        rows += [{"starts_at": t0, "event_id": eid, "signal_id": sig, "forecaster_id": fid,
                  "metric": m, "value": v, "issued_at": t_issue, "live": live}
                 for m, v in sc.items()]
    return pd.DataFrame(rows, columns=SCORE_COLUMNS)


def leaderboard(scores: pd.DataFrame, common: bool = True, reference: str = "climatology",
                by: Iterable[str] = ()) -> pd.DataFrame:
    """Media delle metriche per segnale e previsore.

    common=True: solo gli eventi su cui hanno una previsione TUTTI i previsori
    di quel segnale, altrimenti si confrontano partite diverse. `skill` è lo
    skill score della metrica principale rispetto a `reference`.
    """
    by = list(by)
    s = scores
    if common and len(s):
        n_f = s.groupby("signal_id")["forecaster_id"].transform("nunique")
        cov = s.groupby(["signal_id", "event_id"])["forecaster_id"].transform("nunique")
        s = s[cov == n_f]
    out = (s.groupby(["signal_id", "forecaster_id", "metric"] + by)["value"]
           .agg(["mean", "count"]).reset_index())
    wide = out.pivot_table(index=["signal_id", "forecaster_id"] + by, columns="metric",
                           values="mean").reset_index()
    n = (s.groupby(["signal_id", "forecaster_id"] + by)["event_id"].nunique()
         .rename("n").reset_index())
    wide = wide.merge(n, on=["signal_id", "forecaster_id"] + by)
    wide["metric"] = wide["signal_id"].map(lambda x: S.SIGNALS[x].metric)
    wide["score"] = [r[r["metric"]] for _, r in wide.iterrows()]
    ref = wide[wide["forecaster_id"] == reference].set_index(["signal_id"] + by)["score"]
    wide["skill"] = [S.skill(r["score"], ref.get(tuple([r["signal_id"]] + [r[b] for b in by])
                                                   if by else r["signal_id"], np.nan))
                     for _, r in wide.iterrows()]
    return wide.sort_values(["signal_id", "score"]).reset_index(drop=True)


def paired(scores: pd.DataFrame, signal_id: str, a: str, b: str,
           metric: Optional[str] = None) -> dict:
    """Differenza media a − b sulla metrica, partita per partita, con errore standard."""
    metric = metric or S.SIGNALS[signal_id].metric
    s = scores[(scores["signal_id"] == signal_id) & (scores["metric"] == metric)]
    w = s.pivot_table(index="event_id", columns="forecaster_id", values="value").dropna(subset=[a, b])
    d = w[a] - w[b]
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
    return {"n": len(d), "diff": float(d.mean()), "se": float(se),
            "t": float(d.mean() / se) if se and np.isfinite(se) else np.nan}
