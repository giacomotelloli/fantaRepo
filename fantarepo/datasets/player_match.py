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

import pandas as pd

from fantarepo import config
from fantarepo.models.features import (features_abs, features_rel, features_rel_gamecorr,
                                       features_abs_gk, features_rel_gk_predict)

# Nota: il notebook 4 usava per i portieri una lista di feature relative diversa
# da quella del notebook 6 (training/predizione), producendo un database
# incompatibile con i pesi salvati. Qui si usa la stessa lista del training
# (features_rel_gk_predict), coerente con i database storici a 102 colonne.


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


def build_databases(mid_dir: Optional[Path] = None, log: Callable = print) -> None:
    """Genera database_entries.xlsx e database_entries_gk.xlsx."""
    if mid_dir is None:
        mid_dir = config.MID_DIR

    team_data = build_team_data(mid_dir / "team_data.xlsx", log)
    players = pd.read_excel(mid_dir / "players_stats.xlsx", index_col=3)
    votes = pd.read_excel(mid_dir / "players_votes.xlsx", index_col=0)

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

    db = db.drop(db[db.r == "P"].index)     # rimuovi portieri
    db = db.drop(db[db.r != db.r].index)    # rimuovi giocatori non associati (NaN)
    db = db.drop(db[db.xg != db.xg].index)

    db.to_excel(mid_dir / "database_entries.xlsx")
    log(f"Salvato database_entries.xlsx ({len(db)} righe)")

    # --- portieri ---
    log("Costruzione database portieri...")
    db_gk = votes.copy()

    delta_frames = []
    add_columns_gk = None
    for i in range(db_gk.shape[0]):
        ext_data = merger.player_match_data_ext_gk(db_gk["player"][i], db_gk["team"][i],
                                                   db_gk["oppteam"][i])
        if not isinstance(ext_data, pd.DataFrame):
            continue
        if add_columns_gk is None:
            add_columns_gk = ext_data.columns
        ext_data = ext_data.rename(index={db_gk["player"][i]: i})
        delta_frames.append(ext_data)
        if i % 200 == 0:
            log(f"  riga {i}/{db_gk.shape[0]}")

    delta = pd.concat(delta_frames, axis=0)
    db_gk = pd.concat([db_gk, delta], axis=1)

    db_gk = db_gk.drop(db_gk[db_gk.gk_games != db_gk.gk_games].index)
    db_gk = db_gk.loc[:, ~db_gk.columns.duplicated()].copy()
    db_gk["gk_games"] = pd.to_numeric(db_gk["gk_games"], errors="coerce")
    db_gk = db_gk.loc[db_gk["gk_games"].notna()].copy()

    db_gk.to_excel(mid_dir / "database_entries_gk.xlsx")
    log(f"Salvato database_entries_gk.xlsx ({len(db_gk)} righe)")


if __name__ == "__main__":
    build_databases()
