"""Backtest walk-forward del modello di previsione esiti Serie A (1/X/2).

A differenza del backtest in-sample di MatchOutcomeModel (che usa le
statistiche aggregate di fine periodo), qui i rating delle squadre vengono
ricostruiti giornata per giornata usando SOLO le partite precedenti:
per prevedere la giornata k si usano gol e xG delle giornate 1..k-1.

I dati arrivano dai file risultati scaricati da FBref
(data/fbref_data/seriea_results.xlsx e results_YYYY-YYYY.xlsx), che
contengono gol e xG di ogni partita.

Metriche: accuratezza, log-loss, Brier score multiclasse, confronto con
baseline ("sempre 1" e frequenze storiche degli esiti), calibrazione.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from fantarepo import config
from fantarepo.models.match_outcome import outcome_probs

# Frequenze storiche degli esiti in Serie A, usate come baseline probabilistica
# e come prior del vantaggio casa nelle prime giornate
BASELINE_PROBS = {"1": 0.42, "X": 0.28, "2": 0.30}
DEFAULT_AVG_HOME_GOALS = 1.45
DEFAULT_AVG_AWAY_GOALS = 1.15


@dataclass
class BacktestParams:
    warmup: int = 5          # prime giornate saltate (rating troppo instabili)
    xg_weight: float = 0.6   # peso dell'xG rispetto ai gol reali
    shrink_games: int = 6    # regolarizzazione dei rating verso la media
    prior_matches: int = 10  # peso del prior sul vantaggio casa (n. partite equivalenti)


def available_results_files() -> dict:
    """Ritorna {etichetta: path} dei file risultati presenti su disco."""
    out = {}
    for f in sorted(config.FBREF_DIR.glob("results_*.xlsx")):
        label = f.stem.replace("results_", "")
        out[label] = f
    if config.RESULTS_FILE.exists():
        out["corrente"] = config.RESULTS_FILE
    return out


def load_results(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)
    df = df.dropna(subset=["HomeGoals", "AwayGoals"]).copy()
    df["Wk"] = df["Wk"].astype(int)
    # se mancano gli xG (file vecchi), usa i gol come proxy
    for col, goals in (("HomeXG", "HomeGoals"), ("AwayXG", "AwayGoals")):
        if col not in df.columns:
            df[col] = df[goals]
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(df[goals])
    return df.sort_values("Wk").reset_index(drop=True)


def true_outcome(row) -> str:
    if row["HomeGoals"] > row["AwayGoals"]:
        return "1"
    if row["HomeGoals"] < row["AwayGoals"]:
        return "2"
    return "X"


class _RunningRatings:
    """Rating attacco/difesa incrementali da gol e xG delle partite viste."""

    def __init__(self, params: BacktestParams):
        self.p = params
        self.stats = {}  # team -> {"n":, "for":, "against":}
        self.home_goals = []
        self.away_goals = []

    def _blend(self, goals, xg):
        return self.p.xg_weight * xg + (1 - self.p.xg_weight) * goals

    def update(self, row) -> None:
        for team, gf, xf, ga, xa in [
                (row["Home"], row["HomeGoals"], row["HomeXG"], row["AwayGoals"], row["AwayXG"]),
                (row["Away"], row["AwayGoals"], row["AwayXG"], row["HomeGoals"], row["HomeXG"])]:
            s = self.stats.setdefault(team, {"n": 0, "for": 0.0, "against": 0.0})
            s["n"] += 1
            s["for"] += self._blend(gf, xf)
            s["against"] += self._blend(ga, xa)

        self.home_goals.append(row["HomeGoals"])
        self.away_goals.append(row["AwayGoals"])

    def league_avg(self) -> float:
        tot = sum(s["for"] for s in self.stats.values())
        n = sum(s["n"] for s in self.stats.values())
        return tot / max(n, 1)

    def _rating(self, team: str, key: str, league_avg: float) -> float:
        s = self.stats.get(team)
        if s is None or s["n"] == 0 or league_avg <= 0:
            return 1.0
        raw = (s[key] / s["n"]) / league_avg
        weight = s["n"] / (s["n"] + self.p.shrink_games)
        return raw * weight + 1.0 * (1 - weight)

    def home_away_avgs(self) -> tuple:
        """Media gol casa/trasferta, con prior sulle medie storiche di Serie A."""
        n = len(self.home_goals)
        k = self.p.prior_matches
        h = (sum(self.home_goals) + DEFAULT_AVG_HOME_GOALS * k) / (n + k)
        a = (sum(self.away_goals) + DEFAULT_AVG_AWAY_GOALS * k) / (n + k)
        return h, a

    def predict(self, home: str, away: str) -> dict:
        league_avg = self.league_avg()
        avg_h, avg_a = self.home_away_avgs()

        lam_home = avg_h * self._rating(home, "for", league_avg) \
                         * self._rating(away, "against", league_avg)
        lam_away = avg_a * self._rating(away, "for", league_avg) \
                         * self._rating(home, "against", league_avg)

        p1, px, p2, _ = outcome_probs(lam_home, lam_away)
        return {"p1": p1, "px": px, "p2": p2,
                "lambda_home": lam_home, "lambda_away": lam_away}


class FormModel:
    """Previsioni 1/X/2 con rating costruiti dalle partite GIA' GIOCATE.

    A differenza di MatchOutcomeModel, che usa l'aggregato di fine periodo
    (team_data.xlsx), qui i rating si aggiornano giornata dopo giornata dai
    risultati reali. Due vantaggi concreti:

    - non dipende dall'xG delle statistiche di squadra (FBref non lo fornisce
      piu'): legge gol e, se c'e', xG dal file risultati;
    - una neopromossa ottiene un rating appena gioca, invece di restare senza.

    Modalita':
      'before' -> per prevedere la giornata k usa solo le giornate 1..k-1
                  (previsione onesta di una giornata gia' giocata);
      'all'    -> usa tutte le partite disponibili (giornata futura);
      'auto'   -> 'before' se il calendario e i risultati sono della stessa
                  stagione, altrimenti 'all'.
    """

    def __init__(self, results: pd.DataFrame, params: Optional[BacktestParams] = None):
        self.params = params or BacktestParams()
        self.results = results.dropna(subset=["HomeGoals", "AwayGoals"]).copy()
        # i risultati letti dal calendario non hanno l'xG: si usano i gol
        for col, goals in (("HomeXG", "HomeGoals"), ("AwayXG", "AwayGoals")):
            if col not in self.results.columns:
                self.results[col] = self.results[goals]
            self.results[col] = pd.to_numeric(
                self.results[col], errors="coerce").fillna(self.results[goals])
        self.teams = sorted(set(self.results["Home"]) | set(self.results["Away"]))

    # -- risoluzione nomi (calendario fantacalcio vs nomi FBref) --

    def resolve_team(self, name) -> Optional[str]:
        if name in self.teams:
            return name
        low = str(name).strip().lower()
        for t in self.teams:
            if t.lower() == low:
                return t
        for t in self.teams:
            tl = t.lower()
            if low == tl.split(" ")[-1] or tl == low.split(" ")[-1]:
                return t
        for t in self.teams:
            if low in t.lower() or t.lower() in low:
                return t
        return None

    def same_season_as(self, cal_df: pd.DataFrame, min_overlap: int = 19) -> bool:
        """Il calendario e i risultati riguardano la stessa stagione?

        Si confrontano le squadre: se coincidono quasi tutte e' la stessa
        annata; se ne cambiano tre (promosse/retrocesse) e' un'altra.
        """
        cal_teams = set(cal_df["team1"]) | set(cal_df["team2"])
        matched = sum(1 for t in cal_teams if self.resolve_team(t) is not None)
        return matched >= min_overlap

    # -- rating e predizione --

    def ratings_upto(self, matchday: Optional[int] = None):
        """Rating dalle partite con Wk < matchday (o tutte se None)."""
        ratings = _RunningRatings(self.params)
        played = self.results
        if matchday is not None:
            played = played[played["Wk"] < matchday]
        n = 0
        for _, m in played.sort_values("Wk").iterrows():
            ratings.update(m)
            n += 1
        return ratings, n

    def predict_matchday(self, cal_df: pd.DataFrame, matchday: int,
                         mode: str = "auto") -> tuple:
        """(DataFrame previsioni, n_partite_usate, modalita_effettiva)."""
        if mode == "auto":
            mode = "before" if self.same_season_as(cal_df) else "all"
        ratings, n_used = self.ratings_upto(matchday if mode == "before" else None)

        rows = []
        for _, m in cal_df[cal_df["matchday"] == matchday].iterrows():
            home = self.resolve_team(m["team1"])
            away = self.resolve_team(m["team2"])
            if home is None or away is None:
                continue
            p = ratings.predict(home, away)
            _, _, _, matrix = outcome_probs(p["lambda_home"], p["lambda_away"])
            best = np.unravel_index(np.argmax(matrix), matrix.shape)
            probs = {"1": p["p1"], "X": p["px"], "2": p["p2"]}
            rows.append({
                "Casa": m["team1"], "Trasferta": m["team2"],
                "1": p["p1"], "X": p["px"], "2": p["p2"],
                "Gol attesi casa": round(p["lambda_home"], 2),
                "Gol attesi trasferta": round(p["lambda_away"], 2),
                "Risultato più probabile": f"{int(best[0])}-{int(best[1])}",
                "Esito previsto": max(probs, key=probs.get),
            })
        return pd.DataFrame(rows), n_used, mode


def run_backtest(results: dict, params: Optional[BacktestParams] = None,
                 log: Callable = print) -> dict:
    """Esegue il backtest walk-forward.

    results: {etichetta_stagione: DataFrame} (da load_results); ogni stagione
    viene ripercorsa dall'inizio con rating azzerati.

    Ritorna: {"detail": df partita per partita, "metrics": dict,
              "by_matchday": df, "calibration": df}
    """
    if params is None:
        params = BacktestParams()

    rows = []
    for season, df in results.items():
        ratings = _RunningRatings(params)
        for wk in sorted(df["Wk"].unique()):
            matches = df[df["Wk"] == wk]

            if wk > params.warmup:
                for _, m in matches.iterrows():
                    pred = ratings.predict(m["Home"], m["Away"])
                    true = true_outcome(m)
                    probs = {"1": pred["p1"], "X": pred["px"], "2": pred["p2"]}
                    choice = max(probs, key=probs.get)
                    rows.append({
                        "Stagione": season, "Wk": wk,
                        "Casa": m["Home"], "Trasferta": m["Away"],
                        "Risultato": f"{int(m['HomeGoals'])}-{int(m['AwayGoals'])}",
                        "Esito": true, "Previsto": choice,
                        "Corretto": choice == true,
                        "1": probs["1"], "X": probs["X"], "2": probs["2"],
                        "p_esito": probs[true], "p_scelta": probs[choice],
                        "Gol attesi casa": round(pred["lambda_home"], 2),
                        "Gol attesi trasferta": round(pred["lambda_away"], 2),
                    })

            for _, m in matches.iterrows():
                ratings.update(m)

        log(f"Stagione {season}: {len(df)} partite processate")

    detail = pd.DataFrame(rows)
    if len(detail) == 0:
        raise RuntimeError("Nessuna partita valutabile: servono più giornate del warmup")

    # --- metriche ---
    n = len(detail)
    eps = 1e-9
    accuracy = detail["Corretto"].mean()
    logloss = -np.log(detail["p_esito"].clip(lower=eps)).mean()

    # Brier multiclasse
    onehot = pd.get_dummies(detail["Esito"])[["1", "X", "2"]].to_numpy(dtype=float) \
        if set(detail["Esito"]) == {"1", "X", "2"} else None
    if onehot is None:
        onehot = np.zeros((n, 3))
        for i, e in enumerate(detail["Esito"]):
            onehot[i, ["1", "X", "2"].index(e)] = 1
    probs_matrix = detail[["1", "X", "2"]].to_numpy()
    brier = float(np.mean(np.sum((probs_matrix - onehot) ** 2, axis=1)))

    # RPS: come il Brier ma sulle cumulate, quindi rispetta l'ordine 1 < X < 2
    def _rps(P):
        return float(np.mean(np.sum((np.cumsum(P, 1)[:, :2] - np.cumsum(onehot, 1)[:, :2]) ** 2, 1) / 2))
    rps = _rps(probs_matrix)

    # baseline
    freq = detail["Esito"].value_counts(normalize=True)
    baseline_acc = float(freq.max())          # sempre l'esito più frequente
    p_base = detail["Esito"].map(BASELINE_PROBS).to_numpy()
    baseline_logloss = float(-np.log(np.clip(p_base, eps, None)).mean())
    base_probs = np.array([BASELINE_PROBS["1"], BASELINE_PROBS["X"], BASELINE_PROBS["2"]])
    baseline_brier = float(np.mean(np.sum((base_probs - onehot) ** 2, axis=1)))

    metrics = {
        "n": n,
        "accuracy": float(accuracy),
        "logloss": float(logloss),
        "brier": brier,
        "rps": rps,
        "baseline_rps": _rps(np.tile(base_probs, (n, 1))),
        "baseline_accuracy": baseline_acc,
        "baseline_outcome": str(freq.idxmax()),
        "baseline_logloss": baseline_logloss,
        "baseline_brier": baseline_brier,
    }

    # --- andamento per giornata ---
    by_md = (detail.groupby("Wk")
             .agg(partite=("Corretto", "size"), accuratezza=("Corretto", "mean"),
                  logloss=("p_esito", lambda s: float(-np.log(s.clip(lower=eps)).mean())))
             .reset_index())

    # --- calibrazione: la confidenza della scelta corrisponde alla frequenza reale? ---
    bins = np.arange(0.3, 0.85, 0.05)
    detail["bin"] = pd.cut(detail["p_scelta"], bins)
    calib = (detail.groupby("bin", observed=True)
             .agg(n=("Corretto", "size"),
                  confidenza_media=("p_scelta", "mean"),
                  frequenza_corretti=("Corretto", "mean"))
             .reset_index())
    calib = calib[calib["n"] >= 5]

    detail = detail.drop(columns=["bin"])
    return {"detail": detail, "metrics": metrics, "by_matchday": by_md,
            "calibration": calib}


def grid_search(results: dict, log: Callable = print) -> pd.DataFrame:
    """Prova combinazioni di parametri e ritorna le metriche ordinate per log-loss.

    Tutte le combinazioni si valutano sulle STESSE partite, quelle dopo il
    warm-up più lungo. Altrimenti vincerebbe sempre il warm-up più lungo, solo
    perché scarta le prime giornate, che sono le più difficili da prevedere.

    Attenzione: parametri scelti e misurati sugli stessi dati danno numeri
    ottimistici. Il confronto onesto è in models/confronto.py.
    """
    warmups = (3, 5, 8)
    common = max(warmups)
    # se i file non hanno xG il peso non cambia nulla: si prova un solo valore
    has_xg = any((df["HomeXG"] != df["HomeGoals"]).any() for df in results.values())
    xg_weights = (0.0, 0.3, 0.6, 0.9) if has_xg else (0.0,)
    rows = []
    for xg_w in xg_weights:
        for shrink in (3, 6, 10):
            for warmup in warmups:
                params = BacktestParams(warmup=warmup, xg_weight=xg_w, shrink_games=shrink)
                try:
                    r = run_backtest(results, params, log=lambda *a: None)
                except RuntimeError:
                    continue
                d = r["detail"]
                d = d[d["Wk"] > common]
                y = np.zeros((len(d), 3))
                y[np.arange(len(d)), d["Esito"].map({"1": 0, "X": 1, "2": 2}).to_numpy()] = 1
                P = d[["1", "X", "2"]].to_numpy()
                rows.append({"xg_weight": xg_w, "shrink_games": shrink, "warmup": warmup,
                             "n": len(d), "accuratezza": float(d["Corretto"].mean()),
                             "logloss": float(-np.log(d["p_esito"].clip(lower=1e-9)).mean()),
                             "brier": float(np.mean(np.sum((P - y) ** 2, 1))),
                             "rps": float(np.mean(np.sum((np.cumsum(P, 1)[:, :2]
                                                          - np.cumsum(y, 1)[:, :2]) ** 2, 1) / 2))})
                m = rows[-1]
                log(f"xg={xg_w} shrink={shrink} warmup={warmup}: "
                    f"acc {m['accuratezza']:.3f}, logloss {m['logloss']:.3f}")
    return pd.DataFrame(rows).sort_values("logloss").reset_index(drop=True)


if __name__ == "__main__":
    files = available_results_files()
    if not files:
        raise SystemExit("Nessun file risultati: scarica prima il calendario da FBref")
    data = {label: load_results(path) for label, path in files.items()}
    out = run_backtest(data)
    print(out["metrics"])
