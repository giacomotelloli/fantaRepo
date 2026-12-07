"""Parsing del calendario Serie A (file di fantacalcio.it).

Due formati supportati:
- vecchio: una colonna, intestazioni '1a giornata...' e righe 'Squadra1-Squadra2';
- nuovo (scaricato da fantacalcio.it): due colonne di giornate affiancate
  (col 0 e col 3), intestazioni 'Giornata N', partite 'Casa - Trasferta' con
  la colonna del risultato accanto ('0-0'). Le due colonne portano giornate
  interlacciate (dispari a sinistra, pari a destra), quindi il numero di
  giornata va letto dall'intestazione, non contato.
"""

import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from fantarepo import config


def _matchday_number(cell: str) -> Optional[int]:
    """Numero di giornata da un'intestazione, o None se non è un'intestazione.

    Riconosce tre forme di intestazione:
      - 'Giornata 35'   (nuovo formato fantacalcio.it)
      - '12a giornata'  (vecchie esportazioni)
      - '1 (23/08/25)'  (numero + data: vecchio calendario a colonna singola)
    Le righe partita iniziano con una lettera (nome squadra) e tornano None.
    I risultati '0-0' non passano da qui: si leggono solo le colonne partita.
    """
    low = cell.lower().strip()
    if "giornata" in low:
        m = re.search(r"giornata\s*(\d+)", low) or re.match(r"\s*(\d+)", low)
        return int(m.group(1)) if m else None
    m = re.match(r"\s*(\d+)\b", cell)   # "1 (23/08/25)"
    return int(m.group(1)) if m else None


def load_calendar(path: Optional[Path] = None) -> pd.DataFrame:
    """Ritorna un DataFrame [matchday, team1, team2] (team1 in casa)."""
    if path is None:
        path = config.CALENDAR_FILE

    cal = np.array(pd.read_excel(path, header=None))
    n_cols = cal.shape[1]

    # Le colonne che contengono le partite: la 0 sempre, la 3 nel formato nuovo
    # a due colonne (le colonne 1 e 4 sono i risultati '0-0' e vanno ignorate,
    # altrimenti verrebbero lette come partite per via del trattino).
    match_cols = [c for c in (0, 3) if c < n_cols]
    matchday = {c: 0 for c in match_cols}   # giornata corrente per colonna

    rows = []
    for i in range(cal.shape[0]):
        for c in match_cols:
            cell = str(cal[i, c]).strip()
            if not cell or cell.lower() == "nan":
                continue

            n = _matchday_number(cell)
            if n is not None:
                matchday[c] = n
                continue

            # riga partita: "Casa-Trasferta" o "Casa - Trasferta". I titoli
            # (es. "Calendario 2026/27 Serie A - ...") stanno prima della prima
            # giornata (matchday == 0) e vengono ignorati.
            if "-" not in cell or matchday[c] == 0:
                continue
            teams = [t.strip() for t in cell.split("-")]
            if len(teams) == 2 and teams[0] and teams[1]:
                rows.append([matchday[c], teams[0], teams[1]])

    df = pd.DataFrame(rows, columns=["matchday", "team1", "team2"])
    df = df.drop_duplicates().sort_values("matchday", kind="stable")
    return df.reset_index(drop=True)


def load_calendar_results(path: Optional[Path] = None,
                          min_played_ratio: float = 0.5) -> pd.DataFrame:
    """Risultati delle partite gia' giocate, letti dal file calendario.

    Il calendario di fantacalcio.it porta il punteggio nella colonna accanto a
    ogni partita, quindi e' una fonte di risultati sempre aggiornata anche
    quando FBref non ha ancora pubblicato la stagione.

    Attenzione: il file usa '0-0' anche per le partite NON ancora giocate, e
    non e' distinguibile da un vero 0-0. Si considera quindi "giocata" una
    giornata in cui almeno `min_played_ratio` delle partite ha un punteggio
    diverso da 0-0; dentro quella giornata gli 0-0 vengono presi per pareggi
    veri. Le giornate non ancora iniziate vengono escluse.

    Ritorna [Wk, Home, Away, HomeGoals, AwayGoals], lo stesso formato dei file
    risultati FBref, utilizzabile da FormModel e dal backtest.
    """
    if path is None:
        path = config.CALENDAR_FILE

    cal = np.array(pd.read_excel(path, header=None))
    n_cols = cal.shape[1]
    match_cols = [c for c in (0, 3) if c < n_cols]
    matchday = {c: 0 for c in match_cols}

    rows = []
    for i in range(cal.shape[0]):
        for c in match_cols:
            cell = str(cal[i, c]).strip()
            if not cell or cell.lower() == "nan":
                continue
            n = _matchday_number(cell)
            if n is not None:
                matchday[c] = n
                continue
            if "-" not in cell or matchday[c] == 0:
                continue
            teams = [t.strip() for t in cell.split("-")]
            if len(teams) != 2 or not teams[0] or not teams[1]:
                continue
            score = str(cal[i, c + 1]).strip() if c + 1 < n_cols else ""
            m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", score)
            if not m:
                continue
            rows.append({"Wk": matchday[c], "Home": teams[0], "Away": teams[1],
                         "HomeGoals": int(m.group(1)), "AwayGoals": int(m.group(2))})

    df = pd.DataFrame(rows, columns=["Wk", "Home", "Away", "HomeGoals", "AwayGoals"])
    if df.empty:
        return df

    # tiene solo le giornate che risultano davvero giocate
    played = []
    for wk, g in df.groupby("Wk"):
        non_zero = ((g["HomeGoals"] > 0) | (g["AwayGoals"] > 0)).mean()
        if non_zero >= min_played_ratio:
            played.append(wk)
    df = df[df["Wk"].isin(played)]
    return df.sort_values("Wk").reset_index(drop=True)


def match_for_team(cal_df: pd.DataFrame, team: str, matchday: int):
    """Ritorna (oppteam, home) per la squadra alla giornata data, o (None, None)."""
    sel = cal_df[cal_df["matchday"] == matchday]
    for _, row in sel.iterrows():
        if row["team1"] == team:
            return row["team2"], 1
        if row["team2"] == team:
            return row["team1"], 0
    return None, None
