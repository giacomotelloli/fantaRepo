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
    """Prova combinazioni di parametri e ritorna le metriche ordinate per log-loss."""
    rows = []
    for xg_w in (0.0, 0.3, 0.6, 0.9):
        for shrink in (3, 6, 10):
            for warmup in (3, 5, 8):
                params = BacktestParams(warmup=warmup, xg_weight=xg_w, shrink_games=shrink)
                try:
                    r = run_backtest(results, params, log=lambda *a: None)
                except RuntimeError:
                    continue
                m = r["metrics"]
                rows.append({"xg_weight": xg_w, "shrink_games": shrink, "warmup": warmup,
                             "n": m["n"], "accuratezza": m["accuracy"],
                             "logloss": m["logloss"], "brier": m["brier"]})
                log(f"xg={xg_w} shrink={shrink} warmup={warmup}: "
                    f"acc {m['accuracy']:.3f}, logloss {m['logloss']:.3f}")
    return pd.DataFrame(rows).sort_values("logloss").reset_index(drop=True)


if __name__ == "__main__":
    files = available_results_files()
    if not files:
        raise SystemExit("Nessun file risultati: scarica prima il calendario da FBref")
    data = {label: load_results(path) for label, path in files.items()}
    out = run_backtest(data)
    print(out["metrics"])
