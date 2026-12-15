"""Dati: presenze dei giocatori, contesto squadra e listone.

- presenze(stagione): una riga per giocatore e giornata in cui è entrato in campo,
  letta dai file voti di fantacalcio.it. Gol = Gf + Rf: Gf non comprende i rigori,
  e con questa somma i gol di squadra coincidono con football-data in tutte le 380
  partite del 2023-24.
- contesto(stagione): per squadra e giornata, avversaria, casa o trasferta, data e
  gol attesi dal Dixon-Coles stimato solo sulle partite dei giorni precedenti.
- quotazioni(stagione): ruolo, squadra e quotazione iniziale (Qt.I) del listone.

I risultati sono salvati in data/mid_outputs/titoli/ e riletti da lì.
"""

from __future__ import annotations

import numbers
from pathlib import Path

import numpy as np
import pandas as pd

from fantarepo import config
from fantarepo.datasets import football_data
from fantarepo.datasets.calendar import load_calendar
from fantarepo.models.dixon_coles import DCParams, walk_forward

RUOLI = ("D", "C", "A")          # i portieri non si considerano
CACHE_DIR = config.MID_DIR / "titoli"
HISTORY_DIR = config.FANTACALCIO_DIR / "history"
GIORNATE = 38


def _tag(stagione: str) -> str:
    return stagione.replace("-", "_")


def stagione_precedente(stagione: str) -> str:
    a = int(stagione[:4]) - 1
    return f"{a}-{str(a + 1)[2:]}"


def _cache(nome: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / nome


# --------------------------------------------------------------------------- presenze

def _cartella_voti(stagione: str) -> Path:
    """La cartella con più file voti della stagione (stessa scelta di datasets.votes)."""
    tag = _tag(stagione)

    def n(d: Path) -> int:
        return len(list(d.glob(f"Voti_Fantacalcio_Stagione_{tag}_Giornata_*.xlsx"))) if d.exists() else 0

    cartelle = [config.VOTI_ARCHIVE_DIR / stagione, config.FANTACALCIO_DIR / "voti"]
    migliore = max(cartelle, key=n)
    if n(migliore) == 0:
        raise FileNotFoundError(f"Nessun file voti per la stagione {stagione}")
    return migliore


def _numero(x) -> float:
    return float(x) if isinstance(x, numbers.Number) and not pd.isna(x) else 0.0


def _leggi_voti(path: Path, giornata: int) -> list:
    rx = np.array(pd.read_excel(path, header=None))
    righe, leggi, squadra = [], False, ""
    for i in range(rx.shape[0]):
        c0 = rx[i, 0]
        if c0 == "Cod.":
            leggi, squadra = True, str(rx[i - 1, 0]).strip()
            continue
        if not leggi:
            continue
        if not isinstance(c0, numbers.Number) or pd.isna(c0):
            leggi = False
            continue
        ruolo = rx[i, 1]
        if ruolo not in ("P", "D", "C", "A"):
            continue                     # allenatori
        voto = rx[i, 3]
        gf, rs, rf = (_numero(rx[i, k]) for k in (4, 7, 8))
        righe.append((giornata, int(c0), str(rx[i, 2]).strip(), ruolo, squadra,
                      int(gf + rf), int(rs + rf), isinstance(voto, str) and "*" in voto))
    return righe


def presenze(stagione: str, rigenera: bool = False) -> pd.DataFrame:
    """Colonne: matchday, id, name, role, team, goals, pen (rigori calciati), sv."""
    path = _cache(f"presenze_{_tag(stagione)}.parquet")
    if path.exists() and not rigenera:
        return pd.read_parquet(path)
    cartella, tag = _cartella_voti(stagione), _tag(stagione)
    righe = []
    for g in range(1, GIORNATE + 1):
        f = cartella / f"Voti_Fantacalcio_Stagione_{tag}_Giornata_{g}.xlsx"
        if f.exists():
            righe += _leggi_voti(f, g)
    df = pd.DataFrame(righe, columns=["matchday", "id", "name", "role", "team", "goals", "pen", "sv"])
    df = df.drop_duplicates(["matchday", "id"])
    df.to_parquet(path, index=False)
    return df


# --------------------------------------------------------------------------- contesto

def gol_medi_lega(stagione: str) -> float:
    """Gol per squadra e partita nella stagione: la scala dell'esposizione."""
    m = football_data.load([stagione])
    return float((m["hg"] + m["ag"]).mean() / 2)


def contesto(stagione: str, rigenera: bool = False) -> pd.DataFrame:
    """Una riga per squadra e giornata.

    Colonne: matchday, team, opp, casa, date, mu (gol attesi della squadra),
    mu_opp, gf, ga. I gol attesi vengono dal Dixon-Coles ristimato a ogni data
    sulle sole partite precedenti (walk forward).
    """
    path = _cache(f"contesto_{_tag(stagione)}.parquet")
    if path.exists() and not rigenera:
        return pd.read_parquet(path)
    cal = load_calendar(HISTORY_DIR / f"seriea_calendar_{_tag(stagione)}.xlsx")
    if cal.empty:
        raise ValueError(f"Calendario {stagione} vuoto o in un formato non letto")
    tutte = football_data.load()
    st = tutte[tutte["season"] == stagione]
    wf = walk_forward(tutte, start=st["date"].min(), end=st["date"].max() + pd.Timedelta(days=1),
                      params=DCParams())
    wf = wf[wf["season"] == stagione]
    j = cal.merge(wf[["date", "home", "away", "hg", "ag", "lambda_home", "lambda_away"]],
                  left_on=["team1", "team2"], right_on=["home", "away"], how="left",
                  validate="one_to_one")
    if j["date"].isna().any():
        if len(st) < len(cal):           # stagione in corso: si tengono le partite giocate
            j = j[j["date"].notna()]
        else:
            mancano = j[j["date"].isna()][["matchday", "team1", "team2"]].head()
            raise ValueError(f"Partite del calendario senza risultato:\n{mancano}")
    casa = pd.DataFrame({"matchday": j["matchday"], "team": j["team1"], "opp": j["team2"],
                         "casa": True, "date": j["date"], "mu": j["lambda_home"],
                         "mu_opp": j["lambda_away"], "gf": j["hg"], "ga": j["ag"]})
    fuori = pd.DataFrame({"matchday": j["matchday"], "team": j["team2"], "opp": j["team1"],
                          "casa": False, "date": j["date"], "mu": j["lambda_away"],
                          "mu_opp": j["lambda_home"], "gf": j["ag"], "ga": j["hg"]})
    df = pd.concat([casa, fuori], ignore_index=True).sort_values(["matchday", "team"])
    df = df.reset_index(drop=True)
    df.to_parquet(path, index=False)
    return df


# --------------------------------------------------------------------------- listone

def quotazioni(stagione: str) -> pd.DataFrame:
    """Colonne: id, role, name, team, qt (quotazione iniziale). Portieri esclusi."""
    q = pd.read_excel(HISTORY_DIR / f"Quotazioni_{_tag(stagione)}.xlsx", header=1)
    q = q.rename(columns={"Id": "id", "R": "role", "Nome": "name", "Squadra": "team", "Qt.I": "qt"})
    q = q[q["role"].isin(RUOLI)][["id", "role", "name", "team", "qt"]].copy()
    q["id"] = q["id"].astype(int)
    return q.drop_duplicates("id").reset_index(drop=True)
