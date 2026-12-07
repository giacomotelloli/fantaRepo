"""Quali segnali si possono prevedere, e quanto: la misura onesta, senza database.

Due famiglie di segnali, misurate con lo stesso criterio — lo *skill score*,
cioè di quanto un previsore riduce l'errore rispetto a una baseline che non
sa niente dell'evento specifico (1 = perfetto, 0 = come la baseline):

- **partite** (football-data, dal 2019-20): ogni previsione usa solo le partite
  giocate prima; si confronta con la climatologia e con le quote.
- **giocatori** (file voti di fantacalcio.it, dal 2022-23): voto, fantavoto e
  gol di chi è sceso in campo, previsti con la media del giocatore fino alla
  giornata prima, ristretta verso quella della stagione precedente e del ruolo.
  Niente aggregati di fine stagione: è il punto di riferimento da battere per
  qualunque modello sui giocatori (vedi la fuga di dati nei database_entries).

    python -m fantarepo.zoo segnali
"""

import numbers
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from fantarepo import config
from fantarepo.datasets.votes import MODIFIER_COLS, VOTE_COL, _parse_vote

CACHE = config.DATA_DIR / "forecast_zoo" / "cache"


# --------------------------------------------------------------------------- partite

def match_report(start: str = "2019-07-01", log: Callable = print) -> dict:
    """Classifica dei previsori di partita sullo storico ricostruito."""
    from fantarepo.datasets import football_data as fd
    from fantarepo.zoo import forecasters as F, scoring as SC
    ev, fc, out = F.backfill_frames(fd.load(), start, None, log=log)
    s = SC.score_frame(fc, out, ev)
    pairs = []
    for sig in ("match_1x2", "match_ou25", "match_btts", "match_goals", "match_score"):
        for a, b in (("dixon_coles", "climatology"), ("dixon_coles", "market_pre"),
                     ("dixon_coles", "market_close")):
            if {a, b} <= set(s.loc[s["signal_id"] == sig, "forecaster_id"]):
                pairs.append({"signal_id": sig, "a": a, "b": b, **SC.paired(s, sig, a, b)})
    return {"leaderboard": SC.leaderboard(s), "paired": pd.DataFrame(pairs), "scores": s}


# --------------------------------------------------------------------------- giocatori

def _season_dir(season: str) -> Path:
    tag = season.replace("-", "_")

    def n(d: Path) -> int:
        return len(list(d.glob(f"Voti_Fantacalcio_Stagione_{tag}_Giornata_*.xlsx"))) if d.exists() else 0
    archive, current = config.VOTI_ARCHIVE_DIR / season, config.FANTACALCIO_DIR / "voti"
    return current if n(current) > n(archive) else archive


def _parse(path: Path) -> list:
    """Righe [ruolo, nome, squadra, voto, fantavoto, gol, assist, cartellini]."""
    rx = np.array(pd.read_excel(path, header=None))
    w = config.FANTAVOTE_WEIGHTS
    out, read, team = [], False, ""
    for i in range(rx.shape[0]):
        if rx[i, 0] == "Cod.":
            read, team = True, rx[i - 1, 0]
            continue
        if not read:
            continue
        if not isinstance(rx[i, 0], (int, np.integer)):
            read = False
            continue
        role = rx[i, 1]
        vote = _parse_vote(rx[i, VOTE_COL])
        if role not in ("P", "D", "C", "A") or vote is None:
            continue
        mods = {k: (float(rx[i, c]) if c < rx.shape[1] and isinstance(rx[i, c], numbers.Number)
                    and not pd.isna(rx[i, c]) else 0.0) for k, c in MODIFIER_COLS.items()}
        fv = vote + sum(w[k] * v for k, v in mods.items())
        out.append([role, rx[i, 2], team, vote, fv, mods["Gf"],
                    mods["Ass"] + mods["Asf"], mods["Amm"] + mods["Esp"]])
    return out


def player_matches(seasons=("2021-22", "2022-23", "2023-24", "2024-25", "2025-26", "2026-27"),
                   refresh: bool = False, log: Callable = print) -> pd.DataFrame:
    """Tutti i voti per (stagione, giornata, giocatore), salvati in cache."""
    path = CACHE / "player_matches.parquet"
    if path.exists() and not refresh:
        d = pd.read_parquet(path)
        if set(seasons) <= set(d["season"]):
            return d[d["season"].isin(seasons)]
    rows = []
    for s in seasons:
        sd, tag = _season_dir(s), s.replace("-", "_")
        n = 0
        for md in range(1, 39):
            f = sd / f"Voti_Fantacalcio_Stagione_{tag}_Giornata_{md}.xlsx"
            if f.exists():
                rows += [[s, md] + r for r in _parse(f)]
                n += 1
        log(f"voti {s}: {n} giornate")
    d = pd.DataFrame(rows, columns=["season", "matchday", "role", "name", "team", "vote",
                                    "fantavote", "goals", "assists", "cards"])
    path.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(path, index=False)
    return d


def player_baselines(d: pd.DataFrame, k: float = 20.0) -> pd.DataFrame:
    """Previsioni point-in-time per ogni riga: per ogni quantità q
    - q_role: media del ruolo nella stagione precedente;
    - q_form: media del giocatore nella stagione fino alla giornata prima,
      con k presenze fittizie pari alla sua media della stagione precedente
      (a sua volta ristretta verso il ruolo con k presenze).
    """
    d = d.sort_values(["season", "matchday"]).copy()
    d["scored"] = (d["goals"] > 0).astype(float)
    seasons = sorted(d["season"].unique())
    qs = ["vote", "fantavote", "scored"]
    parts = []
    for prev, cur in zip(seasons, seasons[1:]):
        p, c = d[d["season"] == prev], d[d["season"] == cur].copy()
        role_mean = p.groupby("role")[qs].mean()
        agg = p.groupby(["name", "role"])[qs].agg(["sum", "count"])
        for q in qs:
            rm = c["role"].map(role_mean[q])
            key = pd.MultiIndex.from_arrays([c["name"], c["role"]])
            s_prev = agg[(q, "sum")].reindex(key).fillna(0).to_numpy()
            n_prev = agg[(q, "count")].reindex(key).fillna(0).to_numpy()
            prior = (s_prev + k * rm.to_numpy()) / (n_prev + k)
            g = c.groupby(["name", "role"])[q]
            s_cur = g.cumsum() - c[q]                 # solo giornate precedenti
            n_cur = g.cumcount()
            c[f"{q}_role"] = rm.to_numpy()
            c[f"{q}_form"] = (s_cur.to_numpy() + k * prior) / (n_cur.to_numpy() + k)
        parts.append(c)
    return pd.concat(parts, ignore_index=True)


def player_report(log: Callable = print) -> pd.DataFrame:
    """Skill dei previsori semplici su voto, fantavoto e 'segna' (chi ha giocato)."""
    from sklearn.metrics import roc_auc_score
    b = player_baselines(player_matches(log=log))
    rows = []
    for q, sub in (("vote", b), ("fantavote", b), ("scored", b[b["role"] != "P"])):
        y = sub[q].to_numpy()
        mse = {m: float(((sub[f"{q}_{m}"] - y) ** 2).mean()) for m in ("role", "form")}
        r = {"signal": {"vote": "player_vote", "fantavote": "player_fantavote",
                        "scored": "player_scores"}[q],
             "n": len(sub), "seasons": f"{sub['season'].min()}..{sub['season'].max()}",
             "metric": "brier" if q == "scored" else "mse",
             "baseline (ruolo)": mse["role"], "forma giocatore": mse["form"],
             "skill vs ruolo": 1 - mse["form"] / mse["role"],
             "R2 (vs media del campione)": 1 - mse["form"] / float(y.var())}
        if q == "scored":
            r["AUC forma"] = float(roc_auc_score(y, sub["scored_form"]))
        rows.append(r)
    return pd.DataFrame(rows)
