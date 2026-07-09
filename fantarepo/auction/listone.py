"""Listone d'asta: quotazioni + statistiche storiche + predizioni delle reti.

Unisce:
- Quotazioni_Fantacalcio.xlsx (quotazioni ufficiali della stagione)
- media/std del fantavoto sulle stagioni storiche (cartelle voti del repo)
- predizioni medie della rete neurale (outputs/pred_avg_seriea.xlsx), se presenti
"""

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from fantarepo import config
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


def build_listone(log: Callable = print) -> pd.DataFrame:
    """Ritorna il listone completo, una riga per giocatore quotato."""
    q = pd.read_excel(config.QUOTAZIONI_FILE, "Tutti", header=1)
    listone = q[["Id", "R", "Nome", "Squadra", "Qt.A", "Qt.I", "FVM"]].copy()
    listone = listone.rename(columns={
        "Id": "id", "R": "ruolo", "Nome": "nome", "Squadra": "squadra",
        "Qt.A": "quotazione", "Qt.I": "quot_iniziale", "FVM": "fvm"})

    # statistiche storiche (media fantavoto sulle stagioni passate)
    hist = load_historical_stats(log)
    if hist is not None:
        hist = hist.reset_index()
        hist = hist.rename(columns={"name": "nome", "role": "ruolo"})
        listone = listone.merge(
            hist[["nome", "ruolo", "presenze", "vote_mean", "fv_mean", "fv_std", "fv_mean_last"]],
            on=["nome", "ruolo"], how="left")
    else:
        log("Cache statistiche storiche assente: eseguire l'aggiornamento dal "
            "tab Asta o dalla sezione Dati")
        for c in ["presenze", "vote_mean", "fv_mean", "fv_std", "fv_mean_last"]:
            listone[c] = np.nan

    # predizioni della rete neurale (media stagionale)
    if config.PRED_AVG_FILE.exists():
        pred = pd.read_excel(config.PRED_AVG_FILE, sheet_name="data", index_col=0)
        pred = pred.reset_index().rename(columns={
            "player": "nome", "MV": "mv_pred", "FV": "fv_pred",
            "starter": "titolare_pred", "Clean Sheet %": "cs_pred"})
        listone = listone.merge(
            pred[["nome", "mv_pred", "fv_pred", "titolare_pred", "cs_pred"]],
            on="nome", how="left")
    else:
        log("pred_avg_seriea.xlsx assente: colonne predizione vuote")
        for c in ["mv_pred", "fv_pred", "titolare_pred", "cs_pred"]:
            listone[c] = np.nan

    # indici di convenienza
    quota = listone["quotazione"].replace(0, np.nan)
    listone["fv_per_credito"] = (listone["fv_pred"] / quota).round(3)
    listone["fv_storico_per_credito"] = (listone["fv_mean"] / quota).round(3)

    # punteggio d'asta combinato: predizione NN se disponibile, altrimenti storico
    listone["fv_atteso"] = listone["fv_pred"].fillna(listone["fv_mean"])

    return listone
