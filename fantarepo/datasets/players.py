"""Dataset giocatori: merge tra listone Fantacalcio e statistiche FBref.

Porting del notebook 3_players_dataset_creation e della parte di rework
statistiche del notebook 6 (media pesata con le stagioni passate).

Output:
- mid_outputs/players_stats.xlsx
- mid_outputs/players_stats_rwk.xlsx (statistiche riviste con stagioni passate)
"""

import unicodedata
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from fantarepo import config

# Giocatori con omonimi: non associare per solo cognome
SURNAME_EXCEPTIONS = ["pellegrini", "bastoni", "kristensen"]

# Valori di default per chi ha poche presenze (aggiornati dai dati quando possibile)
DEFAULT_MEAN, DEFAULT_STD = 6.0, 0.58        # giocatori di movimento
DEFAULT_MEAN_P, DEFAULT_STD_P = 6.22, 0.43   # portieri


def normalize_name(input_str: str) -> str:
    nfkd_form = unicodedata.normalize("NFKD", input_str)
    return nfkd_form.encode("ASCII", "ignore").decode("utf-8")


def _load_fbref_players() -> tuple:
    outfield = pd.read_csv(config.FBREF_DIR / "outfield_players.csv")
    keepers = pd.read_csv(config.FBREF_DIR / "keepers_players.csv")

    players = pd.concat([outfield[["player", "team"]], keepers[["player", "team"]]],
                        axis=0, ignore_index=True)
    keepers_id = len(outfield)

    players["team"] = players["team"].apply(lambda x: "Verona" if x == "Hellas Verona" else x)

    players["surname"] = ""
    players["initial"] = ""
    for i in range(players.shape[0]):
        surname = players["player"][i].split(" ")[-1]
        players.loc[i, "surname"] = normalize_name(surname).replace("'", "")
        players.loc[i, "initial"] = players["player"][i][0]

    # fix manuali dei cognomi (config/name_fix.txt)
    name_fix_path = config.CONFIG_DIR / "name_fix.txt"
    if name_fix_path.exists():
        name_fix = pd.read_csv(name_fix_path)
        for i in range(name_fix.shape[0]):
            for j in range(players.shape[0]):
                if (players["surname"][j].lower() == name_fix["FROM"][i].lower()
                        and players["team"][j].lower() == name_fix["TEAM"][i].lower()):
                    players.loc[j, "surname"] = name_fix["TO"][i]

    return players, outfield, keepers, keepers_id


def _load_fc_players() -> pd.DataFrame:
    fc_data = pd.read_excel(config.QUOTAZIONI_FILE, "Tutti", header=1)
    fc_players = fc_data[["Id", "R", "Nome", "Squadra"]]
    fc_players = fc_players.rename(columns={"Id": "id", "R": "r", "Nome": "name", "Squadra": "team"})

    fc_players["surname"] = fc_players["name"]
    fc_players["initial"] = fc_players["name"]

    for i in range(fc_players.shape[0]):
        spl = normalize_name(fc_players["name"][i].replace("'", "")).split(" ")
        if "." in spl[-1]:
            fc_players.loc[i, "surname"] = spl[-2]
            fc_players.loc[i, "initial"] = spl[-1][0]
        else:
            fc_players.loc[i, "surname"] = spl[-1]
            fc_players.loc[i, "initial"] = ""

    return fc_players


def build_players_stats(min_votes: int = 3, min_gk_games: int = 3,
                        out_path: Optional[Path] = None,
                        log: Callable = print) -> pd.DataFrame:
    """Genera mid_outputs/players_stats.xlsx (porting del notebook 3).

    min_votes / min_gk_games: soglie minime di presenze; da tenere basse a
    inizio stagione e alzare col procedere delle giornate.
    """
    if out_path is None:
        out_path = config.MID_DIR / "players_stats.xlsx"

    players, outfield, keepers, keepers_id = _load_fbref_players()
    fc_players = _load_fc_players()

    # associazione giocatore fantacalcio -> riga fbref
    fc_players["fb_ID"] = -1
    for i in range(fc_players.shape[0]):
        for j in range(players.shape[0]):
            if fc_players["team"][i].lower() in players["team"][j].lower():
                if fc_players["surname"][i].lower() == players["surname"][j].lower():
                    if (fc_players["r"][i] == "P") == (j >= keepers_id):
                        fc_players.loc[i, "fb_ID"] = j

    # secondo passaggio: cerca nelle altre squadre (giocatori trasferiti)
    for i in range(fc_players.shape[0]):
        if fc_players["fb_ID"][i] == -1:
            found = False
            for j in range(players.shape[0]):
                if fc_players["surname"][i].lower() == players["surname"][j].lower():
                    if players["surname"][j].lower() not in SURNAME_EXCEPTIONS:
                        if (fc_players["r"][i] == "P") == (j >= keepers_id):
                            fc_players.loc[i, "fb_ID"] = j
                            found = True
            if found:
                log(f"{fc_players['name'][i]}: statistiche dalla squadra precedente")
            else:
                log(f"{fc_players['name'][i]}: non trovato su FBref")

    # copia statistiche fbref: giocatori di movimento
    columns_to_copy = outfield.columns[4:]
    fc_players[columns_to_copy] = 0
    for i in range(fc_players.shape[0]):
        if fc_players["fb_ID"][i] != -1 and fc_players["r"][i] != "P":
            for col in columns_to_copy:
                fc_players.loc[i, col] = outfield.loc[fc_players["fb_ID"][i], col]

    # copia statistiche fbref: portieri
    columns_to_copy_gk = keepers.columns[4:]
    fc_players[columns_to_copy_gk[2:]] = 0  # non sovrascrivere age e birth_year
    delta_k = outfield.shape[0]
    for i in range(fc_players.shape[0]):
        if fc_players["fb_ID"][i] != -1 and fc_players["r"][i] == "P":
            for col in columns_to_copy_gk:
                fc_players.loc[i, col] = keepers.loc[fc_players["fb_ID"][i] - delta_k, col]

    # media voto e deviazione standard dai voti della stagione
    votes = pd.read_excel(config.MID_DIR / "players_votes.xlsx", index_col=0)

    # media dei portieri di serie A (per riempire chi ha poche presenze)
    gk_means, gk_stds = [], []
    for i in range(fc_players.shape[0]):
        if fc_players.loc[i]["r"] == "P":
            v = votes[votes["player"] == fc_players["name"][i]]["vote"].to_numpy()
            if v.shape[0] >= min_votes - 1:
                gk_means.append(np.mean(v))
                gk_stds.append(np.std(v))
    mean_def_p = float(np.mean(gk_means)) if gk_means else DEFAULT_MEAN_P
    std_def_p = float(np.mean(gk_stds)) if gk_stds else DEFAULT_STD_P
    log(f"Media portieri Serie A: {mean_def_p:.2f} +- {std_def_p:.2f}")

    perf_rows = []
    for i in range(fc_players.shape[0]):
        v = votes[votes["player"] == fc_players["name"][i]]["vote"].to_numpy()

        mean_def_i = mean_def_p if fc_players["r"][i] == "P" else DEFAULT_MEAN
        std_def_i = std_def_p if fc_players["r"][i] == "P" else DEFAULT_STD

        if v.shape[0] < min_votes:
            v = np.append(v, np.random.normal(mean_def_i, std_def_i, min_votes - v.shape[0]))

        perf_rows.append([np.mean(v), np.std(v)])

    perf_df = pd.DataFrame(perf_rows, columns=["vote_avg", "vote_std"])
    fc_players = pd.concat([fc_players, perf_df], axis=1)

    # portieri con poche presenze: media pesata col portiere titolare della squadra
    gk_col_idx = list(fc_players.columns).index("gk_games")
    columns_to_avg = fc_players.columns[gk_col_idx:].to_list()

    fc_players_newgk = fc_players.copy()
    for i in range(fc_players.shape[0]):
        if fc_players["r"][i] == "P" and fc_players["gk_games"][i] < min_gk_games:
            j = None
            for k in range(fc_players.shape[0]):
                if (fc_players["team"][i] == fc_players["team"][k]
                        and fc_players["gk_games"][k] >= min_gk_games):
                    j = k
                    break
            if j is None:
                continue
            weight = 1 - (min_gk_games - fc_players["gk_games"][i]) / min_gk_games
            for column in columns_to_avg:
                fc_players_newgk.at[i, column] = (
                    fc_players.loc[i][column] * weight + (1 - weight) * fc_players.loc[j][column])
            log(f"{fc_players['name'][i]}: media col titolare, peso {weight:.2f}")

    fc_players = fc_players_newgk

    config.ensure_dirs()
    fc_players.to_excel(out_path)
    log(f"Salvato {out_path} ({len(fc_players)} giocatori)")
    return fc_players


def rework_players_stats(prev_season_dirs: Optional[list] = None,
                         min_games: int = 6,
                         out_path: Optional[Path] = None,
                         log: Callable = print) -> pd.DataFrame:
    """Rework delle statistiche: media pesata con le stagioni passate.

    Porting della cella di rework del notebook 6. prev_season_dirs: lista di
    cartelle mid_outputs/seasonXXXX in ordine dal più recente (default: le due
    stagioni precedenti trovate su disco).

    Output: mid_outputs/players_stats_rwk.xlsx
    """
    if out_path is None:
        out_path = config.MID_DIR / "players_stats_rwk.xlsx"

    if prev_season_dirs is None:
        prev_season_dirs = sorted(
            [d for d in config.MID_DIR.glob("season*") if (d / "players_stats.xlsx").exists()],
            reverse=True)
    if not prev_season_dirs:
        raise RuntimeError("Nessuna stagione precedente trovata in mid_outputs/season*")

    players_orig = pd.read_excel(config.MID_DIR / "players_stats.xlsx", index_col=3)
    players_old = pd.read_excel(Path(prev_season_dirs[0]) / "players_stats.xlsx", index_col=3)
    players_old_2 = None
    if len(prev_season_dirs) > 1:
        players_old_2 = pd.read_excel(Path(prev_season_dirs[1]) / "players_stats.xlsx", index_col=3)

    rookies_path = config.DATA_DIR / "rookies_stats" / "out_data" / "rookies_stats.xlsx"
    rookies_data = None
    if rookies_path.exists():
        rookies_data = pd.read_excel(rookies_path, index_col=1)

    players = players_orig.copy()

    cols_toadapt = players.columns[9:]

    current_season_games = max(10, max(players_orig["games"]))

    weight_0_same_team = 1 - (1 - 0.7) * (30 - current_season_games) / (38 - 12)
    weight_0_different_team = 1 - (1 - 0.75) * (30 - current_season_games) / (38 - 12)
    weight_mul_gk = 2

    affine_path = config.CONFIG_DIR / "affine_players.txt"
    affine_players = pd.DataFrame(columns=["alike"])
    if affine_path.exists():
        affine_players = pd.read_csv(affine_path).set_index("player")

    def calc_weight(games_curr, games_old, same_team=1, maxgames=current_season_games):
        weight_0 = weight_0_same_team if same_team else weight_0_different_team
        weight = weight_0 * (games_curr / maxgames) / (max(games_old, 1) / 38)
        return abs(min(weight, 1))

    log("Media delle statistiche con le stagioni passate:")
    for i in range(players.shape[0]):
        p = players.index[i]

        if p in players_old.index or p in affine_players.index:
            p_ = p
            affine = 0
            if p in affine_players.index:
                affine = 1
                p_ = affine_players.loc[p]["alike"]
                log(f"{p} affine a {p_}")

            if players.loc[p]["r"] == "P":
                weight = calc_weight(players.loc[p]["gk_games"], players_old.loc[p_]["gk_games"],
                                     affine == 1 or players.loc[p]["team"] == players_old.loc[p]["team"])
                weight = min(weight * weight_mul_gk, 1)
            else:
                weight = calc_weight(players.loc[p]["games"], players_old.loc[p_]["games"],
                                     affine == 1 or players.loc[p]["team"] == players_old.loc[p]["team"])

            players.at[p, cols_toadapt] = (players.loc[p][cols_toadapt] * weight
                                           + (1 - weight) * players_old.loc[p_][cols_toadapt])
            log(f"{p} {weight:.3f}")
        elif rookies_data is not None and p in rookies_data.index:
            cols_rookies = rookies_data.columns.intersection(cols_toadapt)
            weight = calc_weight(players.loc[p]["games"], rookies_data.loc[p]["games"], False)
            players.at[p, cols_rookies] = (players.loc[p][cols_rookies] * weight
                                           + (1 - weight) * rookies_data.loc[p][cols_rookies])
            log(f"{p} {weight:.3f} (rookie)")

        # giocatori assenti la scorsa stagione ma presenti due stagioni fa
        if (players_old_2 is not None and players.loc[p]["r"] != "P"
                and players.loc[p]["games"] < min_games and p in players_old_2.index):
            weight = calc_weight(players.loc[p]["games"], players_old_2.loc[p]["games"],
                                 players.loc[p]["team"] == players_old_2.loc[p]["team"])
            players.at[p, cols_toadapt] = (players.loc[p][cols_toadapt] * weight
                                           + (1 - weight) * players_old_2.loc[p][cols_toadapt])
            log(f"{p} {weight:.3f} (due stagioni fa)")

    # giocatori con poche presenze: media con un "difensore medio" (penalizzante)
    log("Giocatori con poche presenze:")

    def calc_weight_low(current_games):
        return abs(min(1 - (min_games - current_games) / min_games, 1))

    mean_players_stats = players_orig.loc[players_orig.index[0]][cols_toadapt] * 0
    count = 0
    for i in range(players_old.shape[0]):
        if players_old["games"][i] >= min_games and players_old["r"][i] == "D":
            mean_players_stats += players_old.loc[players_old.index[i]][cols_toadapt]
            count += 1
    mean_players_stats /= max(count, 1)

    for i in range(players.shape[0]):
        p = players.index[i]
        if players.loc[p]["games"] < min_games and players.loc[p]["r"] != "P":
            weight = calc_weight_low(players.loc[p]["games"])
            players.at[p, cols_toadapt] = (players.loc[p][cols_toadapt] * weight
                                           + (1 - weight) * mean_players_stats)
            log(f"{p} {weight:.3f}")

    # `players` è indicizzato per nome reale (players_stats letto con index_col=3).
    # Il file va salvato con lo STESSO layout di players_stats.xlsx
    # (col: Unnamed, id, r, name, team, ...), così VotePredictor lo rilegge con
    # index_col=3 ottenendo i nomi reali. Il vecchio codice reimpostava l'indice
    # sulla colonna intera spuria 'Unnamed: 0' e la chiamava 'name', producendo
    # nomi interi 0,1,2... che poi non combaciavano col listone.
    players_out = players.copy()
    players_out = players_out.loc[:, ~players_out.columns.astype(str).str.startswith("Unnamed")]
    players_out.insert(2, "name", players_out.index)  # 'name' = nomi reali
    players_out = players_out.reset_index(drop=True)
    players_out.to_excel(out_path)
    log(f"Salvato {out_path}")
    return players


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "rework":
        rework_players_stats()
    else:
        build_players_stats()
