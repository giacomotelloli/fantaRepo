"""Dataset giocatore-partita per il training delle reti neurali.

Porting del notebook 4_player_match_dataset_creation.

Per ogni voto assegnato (giocatore, giornata) genera una riga
[dati voto, statistiche giocatore, squadra, squadra avversaria].

Output:
- mid_outputs/team_data.xlsx
- mid_outputs/database_entries.xlsx (giocatori di movimento)
- mid_outputs/database_entries_gk.xlsx (portieri)
"""

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from fantarepo import config
from fantarepo.models.features import (features_abs, features_rel, features_rel_gamecorr,
                                       features_abs_gk, features_rel_gk_predict,
                                       _TEAM_FEATURES)

# Nota: il notebook 4 usava per i portieri una lista di feature relative diversa
# da quella del notebook 6 (training/predizione), producendo un database
# incompatibile con i pesi salvati. Qui si usa la stessa lista del training
# (features_rel_gk_predict), coerente con i database storici a 102 colonne.

# --- Media voto "al momento della partita" -----------------------------------
# vote_avg e vote_std sono fra le feature delle reti. Prese dalle statistiche di
# fine stagione contengono il voto che il modello deve prevedere: allenandolo
# così impara a leggere la risposta invece che a dedurla, e in campo rende molto
# meno di quanto promettano le metriche. Qui vengono ricalcolate riga per riga
# con i soli voti **precedenti** a quella giornata.
#
# Le prime giornate non hanno storia: al posto di un valore inventato si parte
# da un prior per ruolo, con peso equivalente a PRIOR_GAMES presenze, che si
# dissolve man mano che i voti veri si accumulano.

PRIOR_GAMES = 5
ROLE_PRIOR = {"P": (6.10, 0.55), "D": (5.95, 0.60),
              "C": (6.05, 0.65), "A": (6.05, 0.85)}


def expanding_vote_stats(votes: pd.DataFrame,
                         role_of: Optional[dict] = None) -> pd.DataFrame:
    """Media e deviazione del voto viste *prima* di ogni giornata.

    votes: righe (matchday, player, vote). Ritorna le stesse righe con
    `vote_avg` e `vote_std` calcolate sui voti precedenti dello stesso
    giocatore, regolarizzate verso il prior del ruolo.
    """
    df = votes.copy()
    if "matchday" not in df.columns or "vote" not in df.columns:
        raise ValueError("Servono le colonne matchday, player, vote")

    df = df.sort_values(["player", "matchday"], kind="stable")
    g = df.groupby("player")["vote"]

    n_prev = g.cumcount()
    sum_prev = g.cumsum() - df["vote"]
    sumsq_prev = g.transform(lambda x: (x ** 2).cumsum()) - df["vote"] ** 2

    roles = (df["player"].map(role_of) if role_of else pd.Series(index=df.index, dtype=object))
    prior_mean = roles.map(lambda r: ROLE_PRIOR.get(r, ROLE_PRIOR["C"])[0]).astype(float)
    prior_std = roles.map(lambda r: ROLE_PRIOR.get(r, ROLE_PRIOR["C"])[1]).astype(float)
    prior_mean = prior_mean.fillna(ROLE_PRIOR["C"][0])
    prior_std = prior_std.fillna(ROLE_PRIOR["C"][1])

    k = PRIOR_GAMES
    df["vote_avg"] = (sum_prev + k * prior_mean) / (n_prev + k)

    # varianza campionaria dei voti precedenti, anch'essa tirata verso il prior
    with np.errstate(invalid="ignore", divide="ignore"):
        var_prev = (sumsq_prev / n_prev.replace(0, np.nan)
                    - (sum_prev / n_prev.replace(0, np.nan)) ** 2)
    var_prev = var_prev.clip(lower=0).fillna(0.0)
    w = n_prev / (n_prev + k)
    df["vote_std"] = np.sqrt(w * var_prev + (1 - w) * prior_std ** 2)

    return df.sort_index()


def check_feature_columns(players: pd.DataFrame, team_data: pd.DataFrame) -> None:
    """Verifica che i dati FBref contengano tutte le colonne feature richieste.

    Lo scraper salta silenziosamente le colonne assenti nelle tabelle FBref
    (vedi _get_frame), quindi uno scrape parziale produce CSV a cui mancano
    interi blocchi di statistiche (tipicamente xG e aerials, dalle tabelle
    'shooting' e 'misc'). Senza questo controllo il difetto emerge molto più
    tardi come un KeyError incomprensibile durante la selezione delle feature.
    """
    player_cols = [c for c in (list(features_abs) + list(features_rel)
                               + list(features_abs_gk) + list(features_rel_gk_predict))
                   if not c.startswith(("team_", "vs_team_", "opp_"))]
    miss_players = sorted({c for c in player_cols if c not in players.columns})

    team_cols = [c for c in _TEAM_FEATURES if c.startswith(("team_", "vs_team_"))]
    miss_team = sorted({c for c in team_cols if c not in team_data.columns})

    if not miss_players and not miss_team:
        return

    def _hint(cols):
        cats = set()
        for c in cols:
            base = c.replace("team_", "").replace("vs_", "")
            if "xg" in base or "npxg" in base:
                cats.add("shooting (xG)")
            elif "aerials" in base:
                cats.add("misc (aerials)")
            elif base.startswith("gk_"):
                cats.add("keepers/keepersadv")
        return ", ".join(sorted(cats))

    parts = []
    if miss_players:
        parts.append(f"giocatori (players_stats.csv/xlsx): mancano "
                     f"{', '.join(miss_players)}")
    if miss_team:
        parts.append(f"squadre (teams.csv/teams_vs.csv): mancano "
                     f"{', '.join(miss_team)}")

    cats = _hint(miss_players + miss_team)
    raise RuntimeError(
        "I dati FBref sono incompleti: mancano colonne feature richieste dalle "
        "reti neurali.\n  " + "\n  ".join(parts) + "\n"
        + (f"Tabelle FBref probabilmente non catturate: {cats}.\n" if cats else "")
        + "Rilancia lo step 2 'Scarica statistiche (giocatori e squadre)' della "
        "sezione Dati e Training per riscaricare i dati completi, poi ripeti "
        "questo step. Se l'errore resta, lo scrape sta venendo bloccato da "
        "Cloudflare su quelle pagine: attendi qualche minuto e riprova.")


def build_team_data(out_path: Optional[Path] = None, log: Callable = print) -> pd.DataFrame:
    """Unisce teams.csv e teams_vs.csv in un'unica tabella indicizzata per squadra."""
    if out_path is None:
        out_path = config.MID_DIR / "team_data.xlsx"

    team = pd.read_csv(config.FBREF_DIR / "teams.csv")
    vs_team = pd.read_csv(config.FBREF_DIR / "teams_vs.csv")

    for i in range(1, team.shape[1]):
        team = team.rename(columns={team.columns[i]: "team_" + team.columns[i]})
    for i in range(1, vs_team.shape[1]):
        vs_team = vs_team.rename(columns={vs_team.columns[i]: "vs_team_" + vs_team.columns[i]})

    vs_team.pop("team")
    team_data = pd.concat([team, vs_team], axis=1)

    # indice = ultima parola del nome squadra (es. 'Hellas Verona' -> 'Verona')
    team_data["team_idx"] = team_data["team"].apply(lambda x: x.split(" ")[-1])
    team_data = team_data.set_index("team_idx")

    config.ensure_dirs()
    team_data.to_excel(out_path)
    log(f"Salvato {out_path} ({len(team_data)} squadre)")
    return team_data


class PlayerMatchMerger:
    """Unisce statistiche giocatore + squadra + avversaria per una partita."""

    def __init__(self, players: pd.DataFrame, team_data: pd.DataFrame):
        self.players = players
        self.team_data = team_data

    def player_match_data(self, player, pteam, oppteam):
        if player not in self.players.index:
            return None

        pdata = self.players.loc[[player]]
        pteam_stats = self.team_data.loc[[pteam]].rename(index={pteam: player})
        oppteam_stats = self.team_data.loc[[oppteam]].rename(index={oppteam: player})
        oppteam_stats = oppteam_stats.rename(lambda x: "opp_" + x, axis="columns")

        return pd.concat([pdata, pteam_stats, oppteam_stats], axis=1)

    def player_match_data_ext(self, player, pteam, oppteam):
        pdata = self.player_match_data(player, pteam, oppteam)
        if not isinstance(pdata, pd.DataFrame):
            return None

        out = pd.concat([pdata[features_abs], pdata[features_rel]], axis=1)
        out[features_rel] = out[features_rel] / max(pdata["minutes"].iloc[0], 1)
        out[features_rel_gamecorr] = out[features_rel_gamecorr] * (
            pdata["minutes"].iloc[0] / max(pdata["games"].iloc[0], 1) / 90)
        return out

    def player_match_data_ext_gk(self, player, pteam, oppteam):
        pdata = self.player_match_data(player, pteam, oppteam)
        if not isinstance(pdata, pd.DataFrame):
            return None
        if pdata["gk_games"].iloc[0] <= 0:
            return None

        out = pd.concat([pdata[features_abs_gk], pdata[features_rel_gk_predict]], axis=1)
        # NB: per i portieri 'minutes' (colonna outfield) vale 0 -> divisione per 1.
        # Comportamento identico ai notebook, va mantenuto per compatibilità
        # con i database storici e i pesi salvati.
        out[features_rel_gk_predict] = (out[features_rel_gk_predict].to_numpy()
                                        / max(pdata["minutes"].iloc[0], 1))
        return out


def _assemble_databases(players: pd.DataFrame, team_data: pd.DataFrame,
                        votes: pd.DataFrame, out_dir: Path,
                        point_in_time_votes: bool = True,
                        log: Callable = print) -> None:
    """Costruisce e salva i due database (movimento + portieri) in `out_dir`
    a partire dai frame già pronti. Usato sia dalla stagione corrente sia dalla
    rigenerazione delle stagioni storiche, così tutti i database condividono le
    stesse liste feature."""
    check_feature_columns(players, team_data)

    pit = None
    if point_in_time_votes:
        role_of = players["r"].to_dict() if "r" in players.columns else None
        pit = expanding_vote_stats(votes, role_of)
        log("vote_avg/vote_std ricalcolate con i soli voti precedenti a ogni "
            "giornata (niente informazione dal futuro)")

    merger = PlayerMatchMerger(players, team_data)

    # --- giocatori di movimento ---
    log("Costruzione database giocatori di movimento...")
    db = votes.copy()

    sample = merger.player_match_data_ext(players.index[0], players["team"][0],
                                          team_data.index[0])
    add_columns = sample.columns

    delta_frames = []
    for i in range(db.shape[0]):
        ext_data = merger.player_match_data_ext(db["player"][i], db["team"][i], db["oppteam"][i])
        if not isinstance(ext_data, pd.DataFrame):
            continue
        ext_data = ext_data.rename(index={db["player"][i]: i})
        delta_frames.append(ext_data)
        if i % 200 == 0:
            log(f"  riga {i}/{db.shape[0]}")

    delta = pd.concat(delta_frames, axis=0) if delta_frames else pd.DataFrame(columns=add_columns)
    db = pd.concat([db, delta], axis=1)

    if pit is not None:
        for col in ("vote_avg", "vote_std"):
            if col in db.columns:
                db[col] = pit[col].reindex(db.index)

    db = db.drop(db[db.r == "P"].index)     # rimuovi portieri
    db = db.drop(db[db.r != db.r].index)    # rimuovi giocatori non associati (NaN)
    # Scarta le righe senza statistiche FBref: quando il merge fallisce la riga
    # ha NaN in tutte le feature. La sentinella deve essere una colonna che
    # sopravvive alle potature delle liste feature (in passato si usavano 'xg' e
    # 'passes_pct', entrambi poi spariti dai dati FBref): 'minutes' e' sempre
    # presente in features_abs ed e' numerica.
    sentinella = "minutes" if "minutes" in db.columns else None
    if sentinella is not None:
        db = db.drop(db[db[sentinella].isna()].index)

    db.to_excel(out_dir / "database_entries.xlsx")
    log(f"Salvato database_entries.xlsx ({len(db)} righe)")

    # --- portieri ---
    log("Costruzione database portieri...")
    db_gk = votes.copy()

    delta_frames = []
    for i in range(db_gk.shape[0]):
        ext_data = merger.player_match_data_ext_gk(db_gk["player"][i], db_gk["team"][i],
                                                   db_gk["oppteam"][i])
        if not isinstance(ext_data, pd.DataFrame):
            continue
        ext_data = ext_data.rename(index={db_gk["player"][i]: i})
        delta_frames.append(ext_data)
        if i % 200 == 0:
            log(f"  riga {i}/{db_gk.shape[0]}")

    delta = pd.concat(delta_frames, axis=0)
    db_gk = pd.concat([db_gk, delta], axis=1)

    if pit is not None:
        for col in ("vote_avg", "vote_std"):
            if col in db_gk.columns:
                db_gk[col] = pit[col].reindex(db_gk.index)

    db_gk = db_gk.drop(db_gk[db_gk.gk_games != db_gk.gk_games].index)
    db_gk = db_gk.loc[:, ~db_gk.columns.duplicated()].copy()
    db_gk["gk_games"] = pd.to_numeric(db_gk["gk_games"], errors="coerce")
    db_gk = db_gk.loc[db_gk["gk_games"].notna()].copy()

    db_gk.to_excel(out_dir / "database_entries_gk.xlsx")
    log(f"Salvato database_entries_gk.xlsx ({len(db_gk)} righe)")


def build_databases(mid_dir: Optional[Path] = None, log: Callable = print,
                    point_in_time_votes: bool = True) -> None:
    """Genera database_entries.xlsx e database_entries_gk.xlsx per la stagione
    corrente (team_data ricostruito dai CSV FBref appena scaricati).

    point_in_time_votes: ricalcola vote_avg/vote_std con i soli voti
    precedenti a ciascuna giornata (vedi `expanding_vote_stats`). Metterlo a
    False allena il modello su una feature che contiene la risposta.
    """
    if mid_dir is None:
        mid_dir = config.MID_DIR

    team_data = build_team_data(mid_dir / "team_data.xlsx", log)
    players = pd.read_excel(mid_dir / "players_stats.xlsx", index_col=3)
    votes = pd.read_excel(mid_dir / "players_votes.xlsx", index_col=0)

    _assemble_databases(players, team_data, votes, mid_dir, point_in_time_votes, log)


def rebuild_season_databases(season_dir: Path, log: Callable = print,
                             point_in_time_votes: bool = True) -> None:
    """Rigenera i database di una stagione storica dai suoi intermedi già su
    disco (players_stats.xlsx, team_data.xlsx, players_votes.xlsx). Non
    ri-scarica nulla: serve solo a riallinearli alle liste feature correnti."""
    season_dir = Path(season_dir)
    team_data = pd.read_excel(season_dir / "team_data.xlsx", index_col=0)
    players = pd.read_excel(season_dir / "players_stats.xlsx", index_col=3)
    votes = pd.read_excel(season_dir / "players_votes.xlsx", index_col=0)
    log(f"--- Stagione {season_dir.name} ---")
    _assemble_databases(players, team_data, votes, season_dir, point_in_time_votes, log)


def build_season_intermediates(season: str, min_votes: int = 3,
                               last_matchday: int = 38,
                               log: Callable = print) -> Path:
    """Costruisce gli intermedi di una stagione CONCLUSA e li archivia in
    mid_outputs/season<tag>/, così entra tra le stagioni di training.

    Usa i dati grezzi nelle posizioni 'correnti' (listone, voti, FBref): è
    pensato per la stagione appena conclusa, i cui dati sono ancora lì — i
    listini passati non sono più scaricabili, quindi va fatto prima di
    scaricare il listone della stagione nuova. Verifica che il listone su disco
    sia davvero di quella stagione prima di procedere.
    """
    import shutil
    from fantarepo.scraping import fbref
    from fantarepo.datasets.votes import build_votes_dataset
    from fantarepo.datasets.players import build_players_stats

    head = str(pd.read_excel(config.QUOTAZIONI_FILE, "Tutti", header=0).columns[0])
    if season.split("-")[0] not in head:
        raise RuntimeError(
            f"Il listone su disco ('{head}') non sembra della stagione {season}: "
            "costruisci gli intermedi di una stagione mentre il suo listone è "
            "ancora quello attivo, prima di scaricare quello nuovo.")

    log(f"Intermedi {season}: costruisco dai dati correnti (voti, listone, FBref)...")
    build_votes_dataset(last_matchday, season=season, log=log)
    build_players_stats(min_votes=min_votes, min_gk_games=min_votes, log=log)
    build_databases(log=log)

    tag = fbref.season_tag(season)
    dest = config.MID_DIR / f"season{tag}"
    dest.mkdir(parents=True, exist_ok=True)
    for f in ("players_votes.xlsx", "players_stats.xlsx", "team_data.xlsx",
              "database_entries.xlsx", "database_entries_gk.xlsx"):
        src = config.MID_DIR / f
        if src.exists():
            shutil.copyfile(src, dest / f)
    log(f"Stagione {season} archiviata in {dest.name}: pronta per il training.")
    return dest


def rebuild_all_databases(log: Callable = print,
                          point_in_time_votes: bool = True) -> None:
    """Rigenera TUTTI i database (corrente + storici) sul set di feature
    corrente. Da lanciare quando le liste feature cambiano, così training e
    predizione restano coerenti. Usa gli intermedi già su disco."""
    log("Stagione corrente...")
    build_databases(log=log, point_in_time_votes=point_in_time_votes)
    for season_dir in sorted(config.MID_DIR.glob("season*")):
        if ((season_dir / "players_stats.xlsx").exists()
                and (season_dir / "team_data.xlsx").exists()
                and (season_dir / "players_votes.xlsx").exists()):
            rebuild_season_databases(season_dir, log=log,
                                     point_in_time_votes=point_in_time_votes)
    log("Rigenerazione completata.")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "rebuild-all":
        rebuild_all_databases()
    else:
        build_databases()
