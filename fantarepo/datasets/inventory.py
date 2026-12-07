"""Che dati ci sono in archivio, stagione per stagione.

Il progetto accumula file in cinque posti diversi — voti, listini, calendari,
statistiche FBref, risultati — e ognuno segue una convenzione di nomi propria.
Sapere a colpo d'occhio quali stagioni sono complete e quali no serve prima di
ricalibrare il modello d'asta o di ricostruire i dataset: una stagione a metà
non dà errore, dà solo risultati peggiori senza dirlo.
"""

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from fantarepo import config

MATCHDAYS = 38
FBREF_FILES = ("outfield_players.csv", "keepers_players.csv",
               "teams.csv", "teams_vs.csv")


def _short(season: str) -> str:
    y = int(str(season).replace("/", "-").split("-")[0])
    return f"{y}-{str(y + 1)[2:]}"


def _tag(season: str) -> str:
    return _short(season).replace("-", "_")


def _fbref_tag(season: str) -> str:
    y = int(_short(season).split("-")[0])
    return f"{str(y)[2:]}{str(y + 1)[2:]}"


def _count_in(d: Path, season: str) -> int:
    if not d.exists():
        return 0
    return len(list(d.glob(f"Voti_Fantacalcio_Stagione_{_tag(season)}_Giornata_*.xlsx")))


def votes_dir(season: str) -> Path:
    """Dove stanno davvero i voti di una stagione.

    Le stagioni concluse vivono in una cartella in radice, quella in corso in
    `data/fantacalcio/voti` — ma le due si sovrappongono: la cartella in radice
    della stagione corrente può esistere con dentro poche giornate vecchie,
    mentre l'archivio aggiornato sta sotto `data/`. Vince quella che ne ha di
    più, altrimenti basterebbe una cartella dimenticata con due file per
    nascondere una stagione intera.
    """
    archive = config.VOTI_ARCHIVE_DIR / _short(season)
    current = config.FANTACALCIO_DIR / "voti"
    if _count_in(current, season) > _count_in(archive, season):
        return current
    if archive.exists():
        return archive
    return current


def duplicate_locations(season: str) -> Optional[tuple]:
    """Se la stessa stagione sta in due posti, ritorna (cartella, n) per entrambe."""
    archive = config.VOTI_ARCHIVE_DIR / _short(season)
    current = config.FANTACALCIO_DIR / "voti"
    a, c = _count_in(archive, season), _count_in(current, season)
    if a and c:
        return ((archive, a), (current, c))
    return None


def count_votes(season: str) -> int:
    return _count_in(votes_dir(season), season)


def missing_matchdays(season: str) -> List[int]:
    """Giornate mancanti: un buco in mezzo conta più di una coda incompleta."""
    d = votes_dir(season)
    if not d.exists():
        return list(range(1, MATCHDAYS + 1))
    present = set()
    for f in d.glob(f"Voti_Fantacalcio_Stagione_{_tag(season)}_Giornata_*.xlsx"):
        try:
            present.add(int(f.stem.rsplit("_", 1)[-1]))
        except ValueError:
            continue
    if not present:
        return list(range(1, MATCHDAYS + 1))
    return [m for m in range(1, max(present) + 1) if m not in present]


def has_quotazioni(season: str) -> bool:
    if _short(season) == _short(config.CURRENT_SEASON):
        return config.QUOTAZIONI_FILE.exists()
    return (config.FANTACALCIO_DIR / "history" /
            f"Quotazioni_{_tag(season)}.xlsx").exists()


def has_calendar(season: str) -> bool:
    if _short(season) == _short(config.CURRENT_SEASON):
        return config.CALENDAR_FILE.exists()
    return (config.FANTACALCIO_DIR / "history" /
            f"seriea_calendar_{_tag(season)}.xlsx").exists()


def fbref_dir(season: str) -> Path:
    if _short(season) == _short(config.CURRENT_SEASON):
        return config.FBREF_DIR
    return config.FBREF_DIR / f"season{_fbref_tag(season)}"


def count_fbref(season: str) -> int:
    d = fbref_dir(season)
    if not d.exists():
        return 0
    return sum(1 for f in FBREF_FILES if (d / f).exists())


def fbref_matchdays(season: str) -> Optional[int]:
    """Quante giornate coprono le statistiche FBref salvate.

    Serve a smascherare un file archiviato sotto l'anno sbagliato: statistiche
    di una stagione conclusa devono dire 38, se ne dicono 1 sono quelle del
    campionato appena partito finite lì per errore.
    """
    f = fbref_dir(season) / "teams.csv"
    if not f.exists():
        return None
    try:
        df = pd.read_csv(f)
    except Exception:
        return None
    if "games" not in df.columns or df.empty:
        return None
    try:
        return int(df["games"].max())
    except (ValueError, TypeError):
        return None


def has_results(season: str) -> bool:
    if _short(season) == _short(config.CURRENT_SEASON):
        return config.RESULTS_FILE.exists()
    return (config.FBREF_DIR / f"results_{_short(season)}.xlsx").exists()


def known_seasons() -> List[str]:
    """Stagioni di cui esiste almeno una traccia su disco, più la corrente."""
    found = set()

    for d in config.VOTI_ARCHIVE_DIR.glob("[12][0-9][0-9][0-9]-[0-9][0-9]"):
        if d.is_dir():
            found.add(d.name)

    hist = config.FANTACALCIO_DIR / "history"
    if hist.exists():
        for f in hist.glob("Quotazioni_*.xlsx"):
            found.add(_short(f.stem.replace("Quotazioni_", "").replace("_", "-")))
        for f in hist.glob("seriea_calendar_[12]*.xlsx"):
            found.add(_short(f.stem.replace("seriea_calendar_", "").replace("_", "-")))

    for d in config.FBREF_DIR.glob("season????"):
        tag = d.name.replace("season", "")
        if len(tag) == 4 and tag.isdigit():
            year = 2000 + int(tag[:2])
            found.add(f"{year}-{tag[2:]}")

    found.add(_short(config.CURRENT_SEASON))
    return sorted(found, reverse=True)


def scan(seasons: Optional[List[str]] = None) -> pd.DataFrame:
    """Tabella di stato dell'archivio, una riga per stagione.

    Colonne: voti (n/38), giornate mancanti, listino, calendario, statistiche
    FBref (n/4), risultati, e un giudizio sintetico di completezza.
    """
    if seasons is None:
        seasons = known_seasons()

    rows = []
    for season in seasons:
        season = _short(season)
        n_votes = count_votes(season)
        missing = missing_matchdays(season)
        n_fbref = count_fbref(season)
        quot = has_quotazioni(season)
        cal = has_calendar(season)
        res = has_results(season)
        corrente = season == _short(config.CURRENT_SEASON)

        if n_votes >= MATCHDAYS and n_fbref == 4 and quot:
            stato = "completa"
        elif corrente:
            stato = "in corso"
        elif n_votes == 0 and n_fbref == 0 and not quot:
            stato = "assente"
        else:
            stato = "parziale"

        rows.append({
            "stagione": season,
            "stato": stato,
            "voti": f"{n_votes}/{MATCHDAYS}",
            "giornate mancanti": (", ".join(str(m) for m in missing[:8])
                                  + ("…" if len(missing) > 8 else "")) if missing else "—",
            "listino": "sì" if quot else "no",
            "calendario": "sì" if cal else "no",
            "stat. FBref": f"{n_fbref}/4",
            "giornate FBref": (str(fbref_matchdays(season))
                               if fbref_matchdays(season) is not None else "—"),
            "risultati": "sì" if res else "no",
            "calibrabile": "sì" if (quot and n_votes >= MATCHDAYS) else "no",
            "cartella voti": str(votes_dir(season)),
            "doppione": duplicate_locations(season) is not None,
        })

    return pd.DataFrame(rows)


def summary(df: Optional[pd.DataFrame] = None) -> Dict[str, int]:
    """Due numeri riassuntivi: stagioni complete e stagioni utilizzabili
    per calibrare il modello d'asta (che richiede listino + voti completi)."""
    if df is None:
        df = scan()
    return {
        "stagioni": len(df),
        "complete": int((df["stato"] == "completa").sum()),
        "parziali": int((df["stato"] == "parziale").sum()),
        "calibrabili": int((df["calibrabile"] == "sì").sum()),
    }


if __name__ == "__main__":
    df = scan()
    print(df.to_string(index=False))
    print()
    print(summary(df))
