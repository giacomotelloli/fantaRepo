"""Modello di previsione esiti delle partite di Serie A (1/X/2).

Modello a doppio Poisson basato sulle statistiche di squadra FBref:
- forza offensiva = mix di gol fatti/90' e xG/90'
- debolezza difensiva = mix di gol subiti/90' e xG concessi/90'
- vantaggio casa calibrato sui risultati reali (data/fbref_data/seriea_results.xlsx),
  con fallback su valori tipici della Serie A.

lambda_casa  = media_gol_casa     * attacco_casa  * difesa_trasferta
lambda_fuori = media_gol_trasferta * attacco_fuori * difesa_casa
"""

from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy.stats import poisson

from fantarepo import config

# Valori medi Serie A usati se non ci sono risultati per la calibrazione
DEFAULT_AVG_HOME_GOALS = 1.45
DEFAULT_AVG_AWAY_GOALS = 1.15

# Peso dell'xG rispetto ai gol reali nel rating delle squadre
XG_WEIGHT = 0.6

# Regolarizzazione: con poche partite giocate i rating vengono riportati verso
# la media (peso dati = games / (games + SHRINK_GAMES))
SHRINK_GAMES = 8

MAX_GOALS = 12  # troncamento della griglia Poisson


def outcome_probs(lam_home: float, lam_away: float):
    """Probabilità (1, X, 2) e matrice dei punteggi da un doppio Poisson."""
    goals = np.arange(0, MAX_GOALS + 1)
    p_home = poisson.pmf(goals, lam_home)
    p_away = poisson.pmf(goals, lam_away)

    matrix = np.outer(p_home, p_away)  # matrix[i, j] = P(casa i gol, fuori j gol)
    matrix /= matrix.sum()

    p1 = float(np.tril(matrix, -1).sum())   # casa > fuori
    px = float(np.trace(matrix))
    p2 = float(np.triu(matrix, 1).sum())
    return p1, px, p2, matrix


class MatchOutcomeModel:

    def __init__(self, team_data: Optional[pd.DataFrame] = None,
                 results: Optional[pd.DataFrame] = None):
        if team_data is None:
            team_data = pd.read_excel(config.MID_DIR / "team_data.xlsx", index_col=0)
        self.team_data = team_data

        if results is None and config.RESULTS_FILE.exists():
            results = pd.read_excel(config.RESULTS_FILE)
        self.results = results

        self._build_ratings()
        self._calibrate_home_advantage()

    # --- costruzione dei rating ---------------------------------------------

    def _build_ratings(self):
        td = self.team_data

        games = td["team_games"].replace(0, np.nan)

        goals_for_90 = td["team_goals"] / games
        goals_against_90 = td["vs_team_goals"] / games

        # Dalla stagione 2025-26 FBref non fornisce piu' l'xG: se le colonne non
        # ci sono si usano i soli gol (equivale a XG_WEIGHT = 0). Il modello
        # resta valido, solo un po' piu' rumoroso, perche' l'xG serviva a
        # smorzare la casualita' dei gol su poche partite.
        self.uses_xg = ("team_xg_per90" in td.columns
                        and "vs_team_xg_per90" in td.columns)

        if self.uses_xg:
            attack_score = (XG_WEIGHT * td["team_xg_per90"]
                            + (1 - XG_WEIGHT) * goals_for_90)
            defense_score = (XG_WEIGHT * td["vs_team_xg_per90"]
                             + (1 - XG_WEIGHT) * goals_against_90)
        else:
            attack_score = goals_for_90
            defense_score = goals_against_90

        league_avg = float(attack_score.mean())

        attack = attack_score / league_avg               # >1 = attacco sopra media
        defense = defense_score / league_avg             # >1 = difesa sotto media

        # shrinkage verso 1 con poche partite giocate
        weight = games / (games + SHRINK_GAMES)
        self.attack = attack * weight + 1.0 * (1 - weight)
        self.defense = defense * weight + 1.0 * (1 - weight)
        self.league_avg_goals = league_avg

    def _calibrate_home_advantage(self):
        self.avg_home_goals = DEFAULT_AVG_HOME_GOALS
        self.avg_away_goals = DEFAULT_AVG_AWAY_GOALS

        if self.results is not None:
            played = self.results.dropna(subset=["HomeGoals", "AwayGoals"])
            if len(played) >= 30:
                self.avg_home_goals = float(played["HomeGoals"].mean())
                self.avg_away_goals = float(played["AwayGoals"].mean())

    # --- normalizzazione nomi squadra ----------------------------------------

    def resolve_team(self, name: str) -> Optional[str]:
        """Mappa un nome squadra (fantacalcio o FBref) sull'indice di team_data."""
        if name in self.team_data.index:
            return name
        short = str(name).split(" ")[-1]
        if short in self.team_data.index:
            return short
        for idx in self.team_data.index:
            if idx.lower() in str(name).lower() or str(name).lower() in idx.lower():
                return idx
        return None

    @property
    def teams(self) -> list:
        return sorted(self.team_data.index.to_list())

    # --- predizione -----------------------------------------------------------

    def expected_goals(self, home: str, away: str) -> tuple:
        h = self.resolve_team(home)
        a = self.resolve_team(away)
        if h is None or a is None:
            raise KeyError(f"Squadra non trovata: {home if h is None else away}")

        lam_home = self.avg_home_goals * float(self.attack[h]) * float(self.defense[a])
        lam_away = self.avg_away_goals * float(self.attack[a]) * float(self.defense[h])
        return lam_home, lam_away

    def predict_match(self, home: str, away: str) -> dict:
        """Probabilità 1/X/2, gol attesi e matrice dei punteggi."""
        lam_home, lam_away = self.expected_goals(home, away)

        p1, px, p2, matrix = outcome_probs(lam_home, lam_away)

        best = np.unravel_index(np.argmax(matrix), matrix.shape)

        return {
            "home": home, "away": away,
            "lambda_home": lam_home, "lambda_away": lam_away,
            "p1": p1, "px": px, "p2": p2,
            "score_matrix": matrix,
            "most_likely_score": (int(best[0]), int(best[1])),
            "most_likely_prob": float(matrix[best]),
        }

    def predict_matchday(self, cal_df: pd.DataFrame, matchday: int) -> pd.DataFrame:
        """Predizioni per tutte le partite di una giornata del calendario."""
        rows = []
        sel = cal_df[cal_df["matchday"] == matchday]
        for _, m in sel.iterrows():
            try:
                p = self.predict_match(m["team1"], m["team2"])
            except KeyError:
                continue
            rows.append({
                "Casa": m["team1"], "Trasferta": m["team2"],
                "1": p["p1"], "X": p["px"], "2": p["p2"],
                "Gol attesi casa": round(p["lambda_home"], 2),
                "Gol attesi trasferta": round(p["lambda_away"], 2),
                "Risultato più probabile":
                    f"{p['most_likely_score'][0]}-{p['most_likely_score'][1]}",
                "Esito previsto": max([("1", p["p1"]), ("X", p["px"]), ("2", p["p2"])],
                                      key=lambda t: t[1])[0],
            })
        return pd.DataFrame(rows)

    # --- backtest ---------------------------------------------------------------

    def backtest(self, log: Callable = print) -> dict:
        """Valuta il modello sulle partite già giocate del file risultati.

        Nota: i rating sono calcolati sulle statistiche di fine periodo, quindi
        il backtest è in-sample e leggermente ottimistico.
        """
        if self.results is None:
            raise RuntimeError("Nessun file risultati: esegui prima lo scraping del calendario")

        played = self.results.dropna(subset=["HomeGoals", "AwayGoals"])
        rows = []
        correct = 0
        logloss = 0.0
        n = 0

        for _, m in played.iterrows():
            try:
                p = self.predict_match(m["Home"], m["Away"])
            except KeyError:
                continue

            if m["HomeGoals"] > m["AwayGoals"]:
                true = "1"
            elif m["HomeGoals"] < m["AwayGoals"]:
                true = "2"
            else:
                true = "X"

            pred = max([("1", p["p1"]), ("X", p["px"]), ("2", p["p2"])], key=lambda t: t[1])[0]
            p_true = {"1": p["p1"], "X": p["px"], "2": p["p2"]}[true]

            correct += int(pred == true)
            logloss += -np.log(max(p_true, 1e-9))
            n += 1

            rows.append({"Wk": m["Wk"], "Casa": m["Home"], "Trasferta": m["Away"],
                         "Risultato": f"{int(m['HomeGoals'])}-{int(m['AwayGoals'])}",
                         "Esito": true, "Previsto": pred, "Corretto": pred == true,
                         "1": p["p1"], "X": p["px"], "2": p["p2"]})

        if n == 0:
            raise RuntimeError("Nessuna partita giocata valutabile")

        detail = pd.DataFrame(rows)
        log(f"Backtest su {n} partite: accuratezza {correct / n:.1%}, log-loss {logloss / n:.3f}")
        return {"n": n, "accuracy": correct / n, "logloss": logloss / n, "detail": detail}


if __name__ == "__main__":
    from fantarepo.datasets.calendar import load_calendar
    model = MatchOutcomeModel()
    cal = load_calendar()
    md = int(input("Giornata da prevedere: "))
    print(model.predict_matchday(cal, md).to_string())
