"""Confronto onesto dei modelli 1/X/2 sulle stesse partite, contro il mercato.

Tre previsori sulle stesse partite, tutti senza vedere il risultato:
- **dc**: Dixon-Coles (models/dixon_coles.py), ristimato a ogni data;
- **attuale**: il modello a rating (backtest._RunningRatings), che riparte da
  zero a ogni stagione;
- **mercato**: probabilità implicite nella quota di chiusura, senza aggio.

Metriche:
- RPS (principale): tiene conto dell'ordine 1 < X < 2, quindi sbagliare "1"
  quando esce "X" costa meno che quando esce "2";
- log-loss, Brier, accuratezza.

Le differenze si danno appaiate, partita per partita, con il loro errore
standard: su 2.700 partite una differenza di RPS di 0,001 può essere rumore.

Uso:
    python -m fantarepo.models.confronto                 # test 2019-20 -> oggi
    python -m fantarepo.models.confronto --da 2012-07-01 --a 2019-07-01
"""

from typing import Callable, Optional

import numpy as np
import pandas as pd

from fantarepo.models import dixon_coles as dc
from fantarepo.models.backtest import BacktestParams, _RunningRatings

OUTCOMES = ("1", "X", "2")
LABELS = {"dc": "Dixon-Coles", "attuale": "Modello attuale (rating)", "mercato": "Mercato (chiusura)"}


def outcome_index(hg, ag) -> np.ndarray:
    hg, ag = np.asarray(hg), np.asarray(ag)
    return np.where(hg > ag, 0, np.where(hg == ag, 1, 2))


def scores(P: np.ndarray, res: np.ndarray) -> pd.DataFrame:
    """Punteggi partita per partita (più basso = meglio, tranne acc)."""
    P = np.asarray(P, dtype=float)
    Y = np.eye(3)[res]
    cP, cY = np.cumsum(P, 1)[:, :2], np.cumsum(Y, 1)[:, :2]
    return pd.DataFrame({
        "rps": ((cP - cY) ** 2).sum(1) / 2,
        "logloss": -np.log(np.clip(P[np.arange(len(res)), res], 1e-12, None)),
        "brier": ((P - Y) ** 2).sum(1),
        "acc": (P.argmax(1) == res).astype(float),
    })


def current_model(matches: pd.DataFrame, start, end=None,
                  params: Optional[BacktestParams] = None) -> pd.DataFrame:
    """Il modello a rating dell'app sulle stesse partite: rating da zero a ogni
    stagione, aggiornati dopo ogni data, solo gol (FBref non dà più l'xG)."""
    params = params or BacktestParams()
    mask = (matches["date"] >= pd.Timestamp(start)) & (
        (matches["date"] < pd.Timestamp(end)) if end is not None else True)
    out = {}
    for _, s in matches[matches["season"].isin(matches.loc[mask, "season"].unique())].groupby("season"):
        rr = _RunningRatings(params)
        for _, g in s.groupby("date"):
            for k, r in g.iterrows():
                if mask[k]:
                    p = rr.predict(r["home"], r["away"])
                    out[k] = (p["p1"], p["px"], p["p2"])
            for _, r in g.iterrows():
                rr.update({"Home": r["home"], "Away": r["away"], "HomeGoals": r["hg"],
                           "AwayGoals": r["ag"], "HomeXG": r["hg"], "AwayXG": r["ag"]})
    sel = matches[mask]
    return pd.DataFrame([out[k] for k in sel.index], index=sel.index, columns=list(OUTCOMES))


def compare(matches: pd.DataFrame, start, end=None,
            params: Optional[dc.DCParams] = None,
            log: Optional[Callable] = None) -> pd.DataFrame:
    """Previsioni dei tre modelli partita per partita.

    Colonne: season, date, giornata, home, away, hg, ag, esito,
    dc_1/X/2, attuale_1/X/2, mercato_1/X/2 (NaN dove non ci sono quote).
    """
    wf = dc.walk_forward(matches, start, end, params, log=log)
    cur = current_model(matches, start, end)
    d = wf[["season", "date", "home", "away", "hg", "ag"]].copy()
    # giornata approssimata: ordine della partita nella stagione, 10 per turno
    d["giornata"] = (matches.groupby("season").cumcount().loc[d.index] // 10 + 1).astype(int)
    d["esito"] = outcome_index(d["hg"], d["ag"])
    for o, c in zip(OUTCOMES, ("p1", "pX", "p2")):
        d[f"dc_{o}"] = wf[c]
        d[f"attuale_{o}"] = cur[o]
        d[f"mercato_{o}"] = matches.loc[d.index, f"mkt_{o}"].astype(float)
    d["mercato_fonte"] = matches.loc[d.index, "mkt_fonte"]
    d["dc_lambda_home"], d["dc_lambda_away"] = wf["lambda_home"], wf["lambda_away"]
    return d


def probs(detail: pd.DataFrame, model: str) -> np.ndarray:
    return detail[[f"{model}_{o}" for o in OUTCOMES]].to_numpy(dtype=float)


def summary(detail: pd.DataFrame, models=("dc", "attuale", "mercato"),
            by: Optional[str] = None) -> pd.DataFrame:
    """Metriche medie per modello, solo sulle partite in cui tutti hanno una
    previsione (stesse partite per tutti)."""
    ok = np.ones(len(detail), bool)
    for m in models:
        ok &= ~np.isnan(probs(detail, m)).any(1)
    d = detail[ok]
    rows = []
    groups = [(None, d)] if by is None else list(d.groupby(by))
    for key, g in groups:
        for m in models:
            s = scores(probs(g, m), g["esito"].to_numpy()).mean()
            row = {"modello": LABELS.get(m, m), "partite": len(g), **s.to_dict()}
            if by is not None:
                row = {by: key, **row}
            rows.append(row)
    return pd.DataFrame(rows)


def paired(detail: pd.DataFrame, a: str, b: str, metric: str = "rps") -> dict:
    """Differenza media a − b sulle stesse partite (negativa = a migliore)."""
    Pa, Pb = probs(detail, a), probs(detail, b)
    ok = ~(np.isnan(Pa).any(1) | np.isnan(Pb).any(1))
    res = detail["esito"].to_numpy()[ok]
    diff = scores(Pa[ok], res)[metric].to_numpy() - scores(Pb[ok], res)[metric].to_numpy()
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    return {"confronto": f"{LABELS.get(a, a)} − {LABELS.get(b, b)}", "metrica": metric,
            "partite": int(ok.sum()), "differenza": diff.mean(), "errore_std": se,
            "t": diff.mean() / se if se > 0 else np.nan}


def calibration(detail: pd.DataFrame, model: str = "dc",
                bins=(0, .15, .25, .35, .45, .55, .65, .75, 1)) -> pd.DataFrame:
    """Probabilità prevista contro frequenza reale, per esito."""
    rows = []
    for k, o in enumerate(OUTCOMES):
        p = detail[f"{model}_{o}"]
        hit = (detail["esito"] == k).astype(float)
        for iv, g in pd.DataFrame({"p": p, "hit": hit}).groupby(pd.cut(p, bins), observed=True):
            if len(g) >= 20:
                rows.append({"esito": o, "fascia": str(iv), "partite": len(g),
                             "prevista": g["p"].mean(), "reale": g["hit"].mean()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse
    import warnings
    warnings.filterwarnings("ignore")
    from fantarepo.datasets import football_data as fd

    ap = argparse.ArgumentParser()
    ap.add_argument("--da", default="2019-07-01")
    ap.add_argument("--a", default=None)
    a = ap.parse_args()
    det = compare(fd.load(), a.da, a.a, log=print)
    pd.set_option("display.width", 200)
    print(summary(det).round(4).to_string(index=False))
    for x, y in (("dc", "attuale"), ("dc", "mercato")):
        print(paired(det, x, y))
