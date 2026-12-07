"""Risultati, tiri e quote della Serie A da football-data.co.uk.

È la fonte del modello 1/X/2. Per ogni partita dal 2005-06 contiene:
- data, squadre e gol;
- tiri e tiri in porta: sostituiscono l'xG, che FBref non pubblica più;
- quote di molti bookmaker, comprese quelle di chiusura.

Le quote servono come termine di paragone. La quota di chiusura è il miglior
previsore pubblico: un modello si giudica da quanto le si avvicina, non da
quanto batte "sempre 1".

I file si scaricano direttamente in CSV, senza login né scraping:
    https://www.football-data.co.uk/mmz4281/{AAAA}/I1.csv   (es. 2526 = 2025-26)
    https://www.football-data.co.uk/fixtures.csv            (prossime partite, con quote)

Uso:
    python -m fantarepo.datasets.football_data            # stagione in corso + mancanti
    python -m fantarepo.datasets.football_data --force    # riscarica tutto
"""

import io
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np
import pandas as pd
import requests

from fantarepo import config

BASE_URL = "https://www.football-data.co.uk/mmz4281/{code}/I1.csv"
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
FIRST_SEASON = 2005          # 2005-06: prima stagione con tiri in porta completi
FIXTURES_FILE = "fixtures_I1.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (fantarepo)"}

# Quote usate come riferimento di mercato, in ordine di preferenza:
# media di chiusura (dal 2019-20), Pinnacle di chiusura (dal 2012-13),
# media BetBrain (fino al 2018-19), Bet365 (sempre).
MARKET_SOURCES = [
    ("media chiusura", ("AvgCH", "AvgCD", "AvgCA")),
    ("Pinnacle chiusura", ("PSCH", "PSCD", "PSCA")),
    ("media BetBrain", ("BbAvH", "BbAvD", "BbAvA")),
    ("Bet365", ("B365H", "B365D", "B365A")),
]
# per le partite da giocare le quote di chiusura non esistono ancora
FIXTURE_SOURCES = [
    ("media", ("AvgH", "AvgD", "AvgA")),
    ("Pinnacle", ("PSH", "PSD", "PSA")),
    ("Bet365", ("B365H", "B365D", "B365A")),
]
# Quote pre-partita delle partite giocate: raccolte il venerdi' pomeriggio per le
# giornate del fine settimana e il martedi' per i turni infrasettimanali. Sono
# il paragone giusto per un modello che prevede il giorno prima.
PRE_SOURCES = FIXTURE_SOURCES[:2] + [
    ("media BetBrain", ("BbAvH", "BbAvD", "BbAvA")),
    FIXTURE_SOURCES[2],
]
# Over/Under 2,5: chiusura dal 2019-20, prima solo quote pre-partita.
OU_CLOSE_SOURCES = [
    ("media chiusura", ("AvgC>2.5", "AvgC<2.5")),
    ("Pinnacle chiusura", ("PC>2.5", "PC<2.5")),
    ("Bet365 chiusura", ("B365C>2.5", "B365C<2.5")),
]
OU_PRE_SOURCES = [
    ("media", ("Avg>2.5", "Avg<2.5")),
    ("Pinnacle", ("P>2.5", "P<2.5")),
    ("media BetBrain", ("BbAv>2.5", "BbAv<2.5")),
    ("Bet365", ("B365>2.5", "B365<2.5")),
]
FIXTURE_COLUMNS = ["date", "kickoff", "home", "away", "mkt_1", "mkt_X", "mkt_2", "mkt_fonte",
                   "mkt_over25"]


def season_code(season: str) -> str:
    """'2025-26' -> '2526'."""
    start = int(season[:4])
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


def season_label(code: str) -> str:
    """'2526' -> '2025-26'."""
    return f"20{code[:2]}-{code[2:]}"


def all_seasons(until: Optional[str] = None) -> list:
    last = int((until or config.CURRENT_SEASON)[:4])
    return [f"{y}-{str(y + 1)[2:]}" for y in range(FIRST_SEASON, last + 1)]


def season_file(season: str) -> Path:
    return config.FOOTBALL_DATA_DIR / f"I1_{season_code(season)}.csv"


def _get_csv(url: str) -> bytes:
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    head = r.content[:400].decode("latin-1", errors="replace")
    if "HomeTeam" not in head or "<html" in head.lower():
        raise RuntimeError(f"{url}: la risposta non è un CSV di football-data")
    return r.content


def _write_atomic(path: Path, content: bytes) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(content)
    tmp.replace(path)


def download(seasons: Optional[Iterable[str]] = None, force: bool = False,
             fixtures: bool = True, log: Callable = print) -> list:
    """Scarica i CSV delle stagioni.

    Le stagioni concluse si scaricano una volta sola (a meno di `force`); quella
    in corso ogni volta, perché si allunga a ogni giornata. Ritorna i file scritti.
    """
    config.FOOTBALL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    seasons = list(seasons) if seasons else all_seasons()
    written = []
    for s in seasons:
        path = season_file(s)
        if path.exists() and not force and s != config.CURRENT_SEASON:
            continue
        try:
            content = _get_csv(BASE_URL.format(code=season_code(s)))
        except Exception as e:      # una stagione mancante non ferma le altre
            log(f"{s}: non scaricata ({e})")
            continue
        _write_atomic(path, content)
        n = max(content.count(b"\n") - 1, 0)
        log(f"{s}: {n} partite -> {path.name}")
        written.append(path)
    if fixtures:
        try:
            raw = _read_csv(io.BytesIO(_get_csv(FIXTURES_URL)))
            fx = raw[raw["Div"] == "I1"]
            fx.to_csv(config.FOOTBALL_DATA_DIR / FIXTURES_FILE, index=False)
            log(f"prossime partite di Serie A con quote: {len(fx)}")
        except Exception as e:
            log(f"prossime partite non scaricate ({e})")
    return written


def _implied(d: pd.DataFrame, sources, columns=("mkt_1", "mkt_X", "mkt_2"),
             fonte_col: Optional[str] = "mkt_fonte") -> pd.DataFrame:
    """Probabilità implicite senza aggio (normalizzazione proporzionale), dalla
    prima fonte di quote disponibile riga per riga. Vale per 1/X/2 e, con due
    colonne, per Over/Under."""
    columns = list(columns)
    out = pd.DataFrame(np.nan, index=d.index, columns=columns)
    fonte = pd.Series(None, index=d.index, dtype=object)
    for name, cols in sources:
        if not all(c in d.columns for c in cols):
            continue
        q = d[list(cols)].apply(pd.to_numeric, errors="coerce")
        inv = 1.0 / q.where(q > 1.0)
        p = inv.div(inv.sum(axis=1), axis=0)
        ok = p.notna().all(axis=1) & out[columns[0]].isna()
        out.loc[ok, :] = p.loc[ok].to_numpy()
        fonte[ok] = name
    if fonte_col:
        out[fonte_col] = fonte
    return out


def _over25(d: pd.DataFrame, sources, col: str) -> pd.Series:
    """P(over 2,5) implicita nelle quote (senza aggio)."""
    return _implied(d, sources, columns=(col, "_under"), fonte_col=None)[col]


def _kickoff(d: pd.DataFrame, dates: pd.Series) -> pd.Series:
    """Calcio d'inizio in UTC. football-data scrive l'ora del Regno Unito
    (le 20:45 italiane sono '19:45')."""
    if "Time" not in d.columns:
        return pd.Series(pd.NaT, index=d.index, dtype="datetime64[ns, UTC]")
    t = pd.to_timedelta(d["Time"].astype(str).str.strip().str.slice(0, 5) + ":00", errors="coerce")
    local = (dates + t).dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="NaT")
    return local.dt.tz_convert("UTC")


def _read_csv(src) -> pd.DataFrame:
    """I CSV di football-data a volte iniziano con un BOM UTF-8: lo si toglie
    dal nome della prima colonna, altrimenti 'Div' non si trova."""
    d = pd.read_csv(src, encoding="latin-1", on_bad_lines="skip")
    d.columns = [str(c).replace("ï»¿", "").replace("﻿", "").strip() for c in d.columns]
    return d


def _dates(s: pd.Series) -> pd.Series:
    """Date gg/mm/aa (stagioni vecchie) o gg/mm/aaaa (recenti)."""
    s = s.astype(str).str.strip()
    long = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    short = pd.to_datetime(s, format="%d/%m/%y", errors="coerce")
    return long.fillna(short)


def _tidy(d: pd.DataFrame, season: Optional[str], sources, ou_sources=OU_CLOSE_SOURCES,
          pre: bool = True) -> pd.DataFrame:
    d = d.dropna(subset=["HomeTeam", "AwayTeam"])
    dates = _dates(d["Date"])
    out = pd.DataFrame({
        "season": season,
        "date": dates,
        "kickoff": _kickoff(d, dates),
        "home": d["HomeTeam"].astype(str).str.strip(),
        "away": d["AwayTeam"].astype(str).str.strip(),
    }, index=d.index)
    for col, src in (("hg", "FTHG"), ("ag", "FTAG"), ("hs", "HS"), ("as_", "AS"),
                     ("hst", "HST"), ("ast", "AST")):
        out[col] = pd.to_numeric(d[src], errors="coerce") if src in d.columns else np.nan
    parts = [out, _implied(d, sources)]
    parts.append(_over25(d, ou_sources, "mkt_over25").to_frame())
    if pre:
        parts.append(_implied(d, PRE_SOURCES, columns=("pre_1", "pre_X", "pre_2"), fonte_col=None))
        parts.append(_over25(d, OU_PRE_SOURCES, "pre_over25").to_frame())
    return pd.concat(parts, axis=1)


def load(seasons: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Tutte le partite giocate delle stagioni su disco, in ordine di data.

    Colonne: season, date, kickoff (UTC, NaT se manca l'ora), home, away, hg, ag,
    hs, as_, hst, ast; probabilità implicite senza aggio: mkt_1, mkt_X, mkt_2,
    mkt_fonte (chiusura se c'è, altrimenti pre-partita), mkt_over25 (chiusura),
    pre_1, pre_X, pre_2, pre_over25 (pre-partita).
    """
    files = ([season_file(s) for s in seasons] if seasons
             else sorted(config.FOOTBALL_DATA_DIR.glob("I1_*.csv")))
    parts = []
    for f in files:
        if not f.exists():
            continue
        parts.append(_tidy(_read_csv(f), season_label(f.stem[3:7]), MARKET_SOURCES))
    if not parts:
        raise FileNotFoundError(
            f"Nessun file football-data in {config.FOOTBALL_DATA_DIR}: "
            "esegui `python -m fantarepo.datasets.football_data`")
    df = pd.concat(parts, ignore_index=True)
    df = df.dropna(subset=["date", "hg", "ag"])
    df["hg"] = df["hg"].astype(int)
    df["ag"] = df["ag"].astype(int)
    return df.sort_values(["date", "home"]).reset_index(drop=True)


def load_fixtures() -> pd.DataFrame:
    """Prossime partite di Serie A con le quote correnti (può essere vuoto)."""
    path = config.FOOTBALL_DATA_DIR / FIXTURES_FILE
    if not path.exists():
        return pd.DataFrame(columns=FIXTURE_COLUMNS)
    d = _read_csv(path)
    if len(d) == 0:
        return pd.DataFrame(columns=FIXTURE_COLUMNS)
    return _tidy(d, None, FIXTURE_SOURCES, ou_sources=OU_PRE_SOURCES, pre=False)[FIXTURE_COLUMNS]


def last_update() -> Optional[pd.Timestamp]:
    f = season_file(config.CURRENT_SEASON)
    return pd.Timestamp(f.stat().st_mtime, unit="s") if f.exists() else None


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--force", action="store_true", help="riscarica anche le stagioni concluse")
    ap.add_argument("--seasons", nargs="*", help="es. 2024-25 2025-26 (default: dal 2005-06)")
    a = ap.parse_args()
    download(a.seasons, force=a.force)
    df = load()
    print(f"{len(df)} partite, {df.season.nunique()} stagioni, ultima {df.date.max().date()}")
