"""Parsing del calendario Serie A (file di fantacalcio.it).

Il file ha righe alternate: intestazione giornata ('1a giornata...') e
righe partita 'Squadra1-Squadra2'.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from fantarepo import config


def load_calendar(path: Optional[Path] = None) -> pd.DataFrame:
    """Ritorna un DataFrame [matchday, team1, team2] (team1 in casa)."""
    if path is None:
        path = config.CALENDAR_FILE

    cal = np.array(pd.read_excel(path, header=None))

    rows = []
    matchday = 0
    for i in range(cal.shape[0]):
        cell = str(cal[i, 0])
        if cell[0].isnumeric():
            matchday += 1
            continue
        teams = cell.split("-")
        rows.append([matchday, teams[0], teams[1]])

    return pd.DataFrame(rows, columns=["matchday", "team1", "team2"])


def match_for_team(cal_df: pd.DataFrame, team: str, matchday: int):
    """Ritorna (oppteam, home) per la squadra alla giornata data, o (None, None)."""
    sel = cal_df[cal_df["matchday"] == matchday]
    for _, row in sel.iterrows():
        if row["team1"] == team:
            return row["team2"], 1
        if row["team2"] == team:
            return row["team1"], 0
    return None, None
