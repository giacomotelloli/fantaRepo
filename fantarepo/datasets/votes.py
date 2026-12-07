"""Dataset dei voti Fantacalcio.

Due funzioni principali:
- build_votes_dataset: porting del notebook 2 (voti stagione corrente + calendario
  -> mid_outputs/players_votes.xlsx), usato dalla pipeline di training.
- historical_fantavote_stats: porting di series_comp/prob_comp di fantaRepo
  (media e deviazione standard del fantavoto sulle stagioni storiche),
  usato dal listone d'asta.
"""

import numbers
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from fantarepo import config
from fantarepo.datasets.calendar import load_calendar

# Layout colonne dei file voti di fantacalcio.it:
# 0=Cod., 1=Ruolo, 2=Nome, 3=Voto, 4=Gf, 5=Gs, 6=Rp, 7=Rs, 8=Rf, 9=Au,
# 10=Amm, 11=Esp, 12=Ass, 13=Asf
VOTE_COL = 3
MODIFIER_COLS = {"Gf": 4, "Gs": 5, "Rp": 6, "Rs": 7, "Rf": 8, "Au": 9,
                 "Amm": 10, "Esp": 11, "Ass": 12, "Asf": 13}


def _parse_vote(value) -> Optional[float]:
    """Voto grezzo: numero, oppure stringa tipo '6*' (voto d'ufficio)."""
    if isinstance(value, numbers.Number):
        return float(value)
    if isinstance(value, str) and "*" in value:
        try:
            return float(value.split("*")[0])
        except ValueError:
            return None
    return None


def build_votes_dataset(last_matchday: int, votes_dir: Optional[Path] = None,
                        season: Optional[str] = None,
                        calendar_path: Optional[Path] = None,
                        out_path: Optional[Path] = None,
                        log: Callable = print) -> pd.DataFrame:
    """Genera il database voti per giornata (porting del notebook 2).

    Colonne: matchday, player, team, oppteam, home, vote, goals, assists,
    cards_malus, fantavote.
    """
    if season is None:
        season = config.CURRENT_SEASON
    if votes_dir is None:
        votes_dir = config.FANTACALCIO_DIR / "voti"
    if out_path is None:
        out_path = config.MID_DIR / "players_votes.xlsx"

    cal_df = load_calendar(calendar_path)

    season_tag = season.replace("-", "_").replace("/", "_")
    if len(season_tag.split("_")[0]) == 4:
        season_file = season_tag  # es. 2025_26
    else:
        season_file = season_tag

    rows = []
    for matchday in range(1, last_matchday + 1):
        votes_file = votes_dir / f"Voti_Fantacalcio_Stagione_{season_file}_Giornata_{matchday}.xlsx"
        try:
            rx = np.array(pd.read_excel(votes_file, header=None))
        except FileNotFoundError:
            log(f"File non trovato, mi fermo: {votes_file.name}")
            break

        read = 0
        team = ""
        for i in range(rx.shape[0]):
            if rx[i, 0] == "Cod.":
                read = 1
                team = rx[i - 1, 0]
                continue

            if read:
                if isinstance(rx[i, 0], int):
                    vote = _parse_vote(rx[i, VOTE_COL])
                    if vote is not None and rx[i, 1] != "ALL":
                        player = rx[i, 2]
                        goals = rx[i, 4] + rx[i, 8] - rx[i, 5]  # Gf + Rf - Gs
                        assists = rx[i, 12]
                        cards_malus = rx[i, 10] * 0.5 + rx[i, 11]

                        oppteam = ""
                        home = 0
                        sel = cal_df[cal_df["matchday"] == matchday]
                        for _, crow in sel.iterrows():
                            if crow["team1"] == team:
                                oppteam, home = crow["team2"], 1
                            elif crow["team2"] == team:
                                oppteam, home = crow["team1"], 0

                        goals_gen = goals * 3 if goals >= 0 else goals
                        fantavote = vote + goals_gen + assists - cards_malus

                        rows.append([matchday, player, team, oppteam, home, vote,
                                     goals, assists, cards_malus, fantavote])
                else:
                    read = 0

        log(f"Caricati voti giornata {matchday}")

    df = pd.DataFrame(rows, columns=["matchday", "player", "team", "oppteam", "home",
                                     "vote", "goals", "assists", "cards_malus", "fantavote"])
    config.ensure_dirs()
    df.to_excel(out_path)
    log(f"Salvato {out_path} ({len(df)} righe)")
    return df


def _parse_votes_file_full(path: Path) -> list:
    """Parsa un file voti: ritorna righe [ruolo, nome, squadra, voto, fantavoto].

    Il fantavoto usa tutti i bonus/malus di config.FANTAVOTE_WEIGHTS.
    """
    rx = np.array(pd.read_excel(path, header=None))
    weights = config.FANTAVOTE_WEIGHTS

    out = []
    read = 0
    team = ""
    for i in range(rx.shape[0]):
        if rx[i, 0] == "Cod.":
            read = 1
            team = rx[i - 1, 0]
            continue
        if read:
            if isinstance(rx[i, 0], int):
                role = rx[i, 1]
                if role not in ("P", "D", "C", "A"):
                    continue
                vote = _parse_vote(rx[i, VOTE_COL])
                if vote is None:
                    continue
                fantavote = vote
                for key, col in MODIFIER_COLS.items():
                    if col >= rx.shape[1]:
                        continue  # stagioni vecchie senza colonna Asf
                    val = rx[i, col]
                    if isinstance(val, numbers.Number):
                        fantavote += weights[key] * val
                out.append([role, rx[i, 2], team, vote, fantavote])
            else:
                read = 0
    return out


def historical_fantavote_stats(seasons: Optional[dict] = None,
                               log: Callable = print) -> pd.DataFrame:
    """Media/std di voto e fantavoto sulle stagioni storiche del repo.

    seasons: dict {"2022-23": 38, ...} (default config.HISTORY_SEASONS).
    Le cartelle stagione (es. 2022-23/) contengono i file voti per giornata;
    la stagione corrente viene letta da data/fantacalcio/voti.

    Ritorna un DataFrame indicizzato per (name, role) con:
    presenze, vote_mean, fv_mean, fv_std, fv_mean_last (media ultima stagione).
    """
    if seasons is None:
        seasons = config.HISTORY_SEASONS

    records = {}  # (nome, ruolo) -> dict con liste voti
    last_season = max(seasons.keys())

    for season, giornate in seasons.items():
        season_file = season.replace("-", "_")

        # I voti di una stagione possono stare in due posti: la cartella storica
        # in radice o data/fantacalcio/voti. Prendere la prima che esiste è
        # sbagliato — la cartella in radice della stagione in corso spesso
        # contiene solo le prime giornate di un vecchio scaricamento, e leggere
        # quella significa perdere silenziosamente il resto della stagione.
        # Si sceglie quindi la più popolata.
        def _n(d):
            if not d.exists():
                return 0
            return len(list(d.glob(
                f"Voti_Fantacalcio_Stagione_{season_file}_Giornata_*.xlsx")))

        archive_dir = config.VOTI_ARCHIVE_DIR / season
        current_dir = config.FANTACALCIO_DIR / "voti"
        season_dir = current_dir if _n(current_dir) > _n(archive_dir) else archive_dir
        if not season_dir.exists():
            season_dir = current_dir
        found = 0
        for matchday in range(1, giornate + 1):
            path = season_dir / f"Voti_Fantacalcio_Stagione_{season_file}_Giornata_{matchday}.xlsx"
            if not path.exists():
                continue
            found += 1
            for role, name, team, vote, fantavote in _parse_votes_file_full(path):
                key = (name, role)
                rec = records.setdefault(key, {"team": team, "votes": [], "fvs": [], "fvs_last": []})
                rec["team"] = team  # ultima squadra vista
                rec["votes"].append(vote)
                rec["fvs"].append(fantavote)
                if season == last_season:
                    rec["fvs_last"].append(fantavote)
        log(f"Stagione {season}: lette {found} giornate da {season_dir}")

    rows = []
    for (name, role), rec in records.items():
        fvs = np.array(rec["fvs"])
        votes = np.array(rec["votes"])
        rows.append({
            "name": name,
            "role": role,
            "last_team": rec["team"],
            "presenze": len(fvs),
            "vote_mean": round(votes.mean(), 2),
            "fv_mean": round(fvs.mean(), 2),
            "fv_std": round(fvs.std(), 2),
            "fv_mean_last": round(np.mean(rec["fvs_last"]), 2) if rec["fvs_last"] else np.nan,
        })

    df = pd.DataFrame(rows).set_index(["name", "role"])
    log(f"Statistiche storiche calcolate per {len(df)} giocatori")
    return df


if __name__ == "__main__":
    import sys
    last = int(sys.argv[1]) if len(sys.argv) > 1 else 38
    build_votes_dataset(last)
