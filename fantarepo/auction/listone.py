"""Listone d'asta: dal listino ufficiale ai prezzi consigliati.

Unisce in un'unica tabella:
- il listino ufficiale (Quotazioni_Fantacalcio.xlsx): ruolo, squadra, quotazione, FVM
- il rendimento atteso stimato da `projection` (presenze, fantavoto, fantapunti)
- il prezzo di equilibrio calcolato da `valuation` per le regole della tua lega
- media e deviazione del fantavoto sulle stagioni storiche, come riscontro

Le colonne storiche restano perché servono a capire *perché* una stima è quella
che è, ma non guidano più il valore: sui dati la media storica, una volta noto
l'FVM, non aggiunge segnale (vedi calibration.py).
"""

from typing import Callable, Optional

import numpy as np
import pandas as pd

from fantarepo import config
from fantarepo.auction import calibration, projection, valuation
from fantarepo.datasets.votes import historical_fantavote_stats

HIST_CACHE = "historical_stats.xlsx"


def build_historical_cache(log: Callable = print) -> pd.DataFrame:
    """Ricalcola le statistiche storiche (lento: legge tutti i file voti)."""
    df = historical_fantavote_stats(log=log)
    config.ensure_dirs()
    df.to_excel(config.MID_DIR / HIST_CACHE)
    return df


def load_historical_stats(log: Callable = print) -> Optional[pd.DataFrame]:
    path = config.MID_DIR / HIST_CACHE
    if path.exists():
        return pd.read_excel(path, index_col=[0, 1])
    return None


def build_listone(league: Optional[valuation.LeagueSettings] = None,
                  log: Callable = print) -> pd.DataFrame:
    """Listone completo, una riga per giocatore quotato.

    league: regole della lega (budget, squadre, slot, modulo). I prezzi
    consigliati dipendono da queste: lo stesso giocatore vale diversamente in
    una lega da 8 squadre e 500 crediti e in una da 12 e 300.
    """
    if league is None:
        league = valuation.LeagueSettings(budget=config.DEFAULT_BUDGET,
                                          n_teams=config.DEFAULT_N_TEAMS)

    listone = calibration.load_quotazioni(config.QUOTAZIONI_FILE)

    calib = calibration.load_calibration()
    if calib is None:
        log("Calibrazione assente: la ricostruisco dai listini storici...")
        try:
            calib = calibration.rebuild(log=log)
        except RuntimeError as e:
            log(f"Impossibile calibrare ({e}). Uso i soli dati storici.")
            return _legacy_listone(listone, log)

    proj = projection.project(listone, calib=calib, log=log)
    out = valuation.value_players(proj, league)

    # fasce di valore equivalente, ruolo per ruolo
    out["fascia"] = np.nan
    for role in ("P", "D", "C", "A"):
        t = valuation.tiers(out, role)
        out.loc[t.index, "fascia"] = t["fascia"]

    # alias retrocompatibili con la versione precedente del listone
    out["fv_atteso"] = out["fv_medio_att"]
    out["fv_mean"] = out.get("fv_storico")
    out["presenze"] = out.get("presenze_storiche")
    quota = out["quotazione"].replace(0, np.nan)
    out["fv_per_credito"] = (out["fantapunti_att"] / quota).round(2)

    return out


def _legacy_listone(listone: pd.DataFrame, log: Callable = print) -> pd.DataFrame:
    """Ripiego senza calibrazione: solo listino e storico, come prima."""
    hist = load_historical_stats(log)
    if hist is not None:
        hist = hist.reset_index().rename(columns={"name": "nome", "role": "ruolo"})
        cols = [c for c in ("nome", "ruolo", "presenze", "vote_mean", "fv_mean",
                            "fv_std", "fv_mean_last") if c in hist.columns]
        listone = listone.merge(hist[cols], on=["nome", "ruolo"], how="left")
    else:
        for c in ("presenze", "vote_mean", "fv_mean", "fv_std", "fv_mean_last"):
            listone[c] = np.nan

    listone["fv_atteso"] = listone.get("fv_mean")
    quota = listone["quotazione"].replace(0, np.nan)
    listone["fv_per_credito"] = (listone["fv_atteso"] / quota).round(3)
    listone["prezzo"] = np.nan
    listone["fascia"] = np.nan
    listone["confidenza"] = "bassa"
    listone["fonte"] = "storico"
    return listone
