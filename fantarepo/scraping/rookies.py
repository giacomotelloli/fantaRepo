"""Statistiche dei giocatori che arrivano in Serie A da altri campionati.

Chi debutta in Serie A non ha voti né statistiche italiane, ma quasi sempre ha
giocato altrove. Senza quei numeri il resto della pipeline lo tratta come un
giocatore qualunque con poche presenze e lo media con un profilo generico —
finendo per confondere un attaccante appena arrivato dalla Premier con un
difensore medio di Serie A.

Questo modulo scarica da FBref le statistiche dei campionati di provenienza e
costruisce `data/rookies_stats/out_data/rookies_stats.xlsx`, nel formato che
`datasets.players.rework_players_stats` sa già leggere.

È il porting dei due notebook `rookies_stats/` del progetto fantabeto, che
coprivano fino al 2022-23 e richiedevano di compilare a mano l'elenco dei
giocatori: qui la stagione si sceglie e l'elenco si può dedurre dal listino.
"""

from pathlib import Path
from typing import Callable, Dict, List, Optional

import pandas as pd

from fantarepo import config
from fantarepo.scraping import fbref

# Campionati da cui arrivano di norma i nuovi acquisti della Serie A.
# chiave = etichetta usata nei file, valore = (id competizione FBref, slug URL)
LEAGUES: Dict[str, tuple] = {
    "Premier-League": (9, "Premier-League"),
    "La-Liga": (12, "La-Liga"),
    "Bundesliga": (20, "Bundesliga"),
    "Ligue-1": (13, "Ligue-1"),
    "Eredivisie": (23, "Eredivisie"),
    "Primeira-Liga": (32, "Primeira-Liga"),
    "Serie-B": (18, "Serie-B"),
    "Championship": (10, "Championship"),
}

# Valori di partenza per un giocatore di cui non si conosce il rendimento in
# Serie A: la media voto italiana non è la sua, ma è il punto neutro da cui il
# rework parte prima di pesarla con le statistiche vere.
DEFAULT_VOTE_AVG = 6.0
DEFAULT_VOTE_STD = 0.30

OUT_DIR_NAME = "rookies_stats"


def league_urls(league: str, season: Optional[str] = None) -> tuple:
    """(prefisso, suffisso) per comporre gli URL di categoria di un campionato."""
    if league not in LEAGUES:
        raise ValueError(f"Campionato sconosciuto: {league}. "
                         f"Disponibili: {', '.join(LEAGUES)}")
    comp_id, slug = LEAGUES[league]
    base = f"https://fbref.com/en/comps/{comp_id}/"
    fb = fbref.season_fbref(season or config.CURRENT_SEASON)
    return f"{base}{fb}/", f"/{fb}-{slug}-Stats"


def data_dir() -> Path:
    return config.DATA_DIR / OUT_DIR_NAME / "fbref_data"


def out_dir() -> Path:
    return config.DATA_DIR / OUT_DIR_NAME / "out_data"


# --- scaricamento -----------------------------------------------------------

def scrape_league(league: str, season: str, log: Callable = print,
                  keep_open: bool = True) -> Path:
    """Scarica giocatori e squadre di un campionato per una stagione."""
    top, end = league_urls(league, season)
    dest = data_dir()
    dest.mkdir(parents=True, exist_ok=True)

    tag = f"{league}_{fbref.season_fbref(season)}"
    log(f"  {league} {fbref.season_short(season)}")

    try:
        fbref.get_outfield_data(top, end, log, fbref.season_short(season)).to_csv(
            dest / f"{tag}_outfield.csv", index=False)
        fbref.get_team_data(top, end, "for", log, fbref.season_short(season)).to_csv(
            dest / f"{tag}_team.csv", index=False)
        fbref.get_team_data(top, end, "vs", log, fbref.season_short(season)).to_csv(
            dest / f"{tag}_teamvs.csv", index=False)
    finally:
        if not keep_open:
            fbref.close_fetcher()
    return dest


def scrape_leagues(leagues: List[str], seasons: List[str],
                   log: Callable = print) -> None:
    """Scarica più campionati e più stagioni riusando una sola sessione."""
    try:
        for season in seasons:
            for league in leagues:
                try:
                    scrape_league(league, season, log=log, keep_open=True)
                except Exception as e:
                    log(f"  {league} {season}: saltato ({e})")
    finally:
        fbref.close_fetcher()


# --- costruzione del dataset ------------------------------------------------

def _load_league(league: str, season: str) -> Optional[pd.DataFrame]:
    """Statistiche giocatore + squadra + avversari di un campionato-stagione."""
    d = data_dir()
    tag = f"{league}_{fbref.season_fbref(season)}"
    f_out, f_team, f_vs = (d / f"{tag}_outfield.csv", d / f"{tag}_team.csv",
                           d / f"{tag}_teamvs.csv")
    if not (f_out.exists() and f_team.exists() and f_vs.exists()):
        return None

    players = pd.read_csv(f_out)
    team = pd.read_csv(f_team)
    vs_team = pd.read_csv(f_vs)

    for k in range(1, team.shape[1]):
        team = team.rename(columns={team.columns[k]: "team_" + team.columns[k]})
    for k in range(1, vs_team.shape[1]):
        vs_team = vs_team.rename(columns={vs_team.columns[k]: "vs_team_" + vs_team.columns[k]})
    if "team" in vs_team.columns:
        vs_team = vs_team.drop(columns=["team"])

    squads = pd.concat([team, vs_team], axis=1)
    squads["team_key"] = squads["team"].astype(str).str.strip()

    players["team_key"] = players["team"].astype(str).str.strip()
    merged = players.merge(squads.drop(columns=["team"]), on="team_key", how="left")
    merged = merged.drop(columns=["team_key"])
    merged["league"] = league
    merged["season"] = fbref.season_short(season)
    return merged


def detect_newcomers(log: Callable = print) -> pd.DataFrame:
    """Chi è a listino ma non ha mai preso un voto in Serie A.

    Sono i giocatori per cui la pipeline non ha nulla su cui basarsi: se non si
    recuperano le loro statistiche altrove, restano un buco.
    """
    from fantarepo.auction import calibration

    listone = calibration.load_quotazioni(config.QUOTAZIONI_FILE)

    hist_path = config.MID_DIR / "historical_stats.xlsx"
    known = set()
    if hist_path.exists():
        h = pd.read_excel(hist_path, index_col=[0, 1]).reset_index()
        name_col = "name" if "name" in h.columns else h.columns[0]
        known = set(h[name_col].astype(str))

    new = listone[~listone["nome"].astype(str).isin(known)].copy()
    log(f"{len(new)} giocatori a listino senza voti in Serie A")
    return new[["nome", "ruolo", "squadra", "quotazione", "fvm"]]


def _normalize(name: str) -> str:
    import unicodedata
    s = unicodedata.normalize("NFKD", str(name)).encode("ASCII", "ignore").decode()
    return s.replace("'", "").strip().lower()


def build_rookies_stats(seasons: Optional[List[str]] = None,
                        leagues: Optional[List[str]] = None,
                        rookies_list: Optional[pd.DataFrame] = None,
                        log: Callable = print) -> pd.DataFrame:
    """Costruisce rookies_stats.xlsx dai campionati scaricati.

    rookies_list: tabella con almeno le colonne `nome` e `ruolo` (di norma
    l'esito di `detect_newcomers`). Per ogni giocatore si cerca il cognome nei
    campionati disponibili, preferendo la stagione più recente.
    """
    if seasons is None:
        seasons = [fbref.season_short(config.CURRENT_SEASON)]
    if leagues is None:
        leagues = list(LEAGUES)
    if rookies_list is None:
        rookies_list = detect_newcomers(log)

    frames = []
    for season in seasons:
        for league in leagues:
            df = _load_league(league, season)
            if df is not None:
                frames.append(df)
                log(f"  {league} {season}: {len(df)} giocatori")

    if not frames:
        raise RuntimeError(
            "Nessun campionato scaricato: esegui prima lo scaricamento "
            "(scrape_leagues) per le stagioni che ti interessano.")

    pool = pd.concat(frames, ignore_index=True)
    pool["surname_key"] = pool["player"].astype(str).apply(
        lambda p: _normalize(p.split(" ")[-1]))
    # la stagione più recente per prima, così basta prendere la prima occorrenza
    pool = pool.sort_values("season", ascending=False)

    rows = []
    non_trovati = []
    for _, r in rookies_list.iterrows():
        nome = str(r["nome"])
        key = _normalize(nome.split(" ")[-1].replace(".", ""))
        hit = pool[pool["surname_key"] == key]
        if hit.empty:
            non_trovati.append(nome)
            continue
        row = hit.iloc[0].copy()
        row["player"] = nome
        row["name"] = nome
        row["r"] = r.get("ruolo", "N")
        row["vote_avg"] = DEFAULT_VOTE_AVG
        row["vote_std"] = DEFAULT_VOTE_STD
        rows.append(row)

    if non_trovati:
        log(f"Non trovati in nessun campionato ({len(non_trovati)}): "
            + ", ".join(non_trovati[:15])
            + ("…" if len(non_trovati) > 15 else ""))

    if not rows:
        raise RuntimeError("Nessun giocatore abbinato: controlla stagioni e campionati")

    out = pd.DataFrame(rows).drop(columns=["surname_key"], errors="ignore")
    out = out.reset_index(drop=True)

    out_dir().mkdir(parents=True, exist_ok=True)
    dest = out_dir() / "rookies_stats.xlsx"
    out.to_excel(dest)
    log(f"Salvato {dest} ({len(out)} giocatori su {len(rookies_list)} cercati)")
    return out


def current_status() -> dict:
    """Che cosa contiene oggi il file dei nuovi arrivi."""
    dest = out_dir() / "rookies_stats.xlsx"
    if not dest.exists():
        return {"esiste": False}
    try:
        df = pd.read_excel(dest, index_col=0)
    except Exception:
        return {"esiste": True, "leggibile": False}
    return {
        "esiste": True,
        "leggibile": True,
        "giocatori": len(df),
        "stagioni": sorted(df["season"].astype(str).unique().tolist())
        if "season" in df.columns else [],
        "campionati": sorted(df["league"].astype(str).unique().tolist())
        if "league" in df.columns else [],
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="Statistiche dei nuovi arrivi in Serie A da altri campionati")
    ap.add_argument("command", choices=["scrape", "build", "detect", "status"])
    ap.add_argument("--seasons", nargs="+", default=None)
    ap.add_argument("--leagues", nargs="+", default=None)
    args = ap.parse_args()

    seasons = args.seasons or [fbref.season_short(config.CURRENT_SEASON)]
    leagues = args.leagues or list(LEAGUES)

    if args.command == "scrape":
        scrape_leagues(leagues, seasons)
    elif args.command == "build":
        build_rookies_stats(seasons, leagues)
    elif args.command == "detect":
        print(detect_newcomers().to_string(index=False))
    else:
        print(current_status())
