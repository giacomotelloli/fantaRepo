"""Calibrazione del modello d'asta: dal listino ai fantapunti di fine stagione.

L'idea, verificata sui dati storici: il **Fanta Valore di Mercato (FVM)** del
listino ufficiale è di gran lunga il miglior predittore pubblico del rendimento
stagionale di un giocatore — meglio della quotazione in crediti (che ne è una
versione compressa) e meglio della media fantavoto delle stagioni precedenti.

Misurato su Serie A 2024-25 (correlazione di Spearman con i fantapunti totali):

    FVM                      0.71 (veterani)   0.85 (nuovi in Serie A)
    Quotazione iniziale      0.44              0.57
    Fantapunti stagione prec 0.37              --

e, condizionatamente a FVM, la media storica non aggiunge segnale
(rho dei residui = -0.08, p = 0.20). Per questo il motore di stima parte da FVM
e usa lo storico solo per la *dispersione*, non per il livello.

Questo modulo impara, da una o più stagioni concluse, due curve monotone per
ruolo:

    percentile FVM nel ruolo  ->  presenze attese
    percentile FVM nel ruolo  ->  fantavoto medio atteso per presenza

Si usa il percentile e non il valore assoluto perché la scala dell'FVM cambia
di anno in anno (max 485 nel 2023-24, 500 nel 2024-25, 373 nel 2025-26).
"""

import json
import numbers
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from fantarepo import config

ROLES = ("P", "D", "C", "A")

# Colonne dei file voti di fantacalcio.it
VOTE_COL = 3
MODIFIER_COLS = {"Gf": 4, "Gs": 5, "Rp": 6, "Rs": 7, "Rf": 8, "Au": 9,
                 "Amm": 10, "Esp": 11, "Ass": 12, "Asf": 13}

CALIB_FILE = "auction_calibration.json"


# --- verità di campo: cosa ha realmente fatto ogni giocatore ----------------

def _parse_vote(value):
    if isinstance(value, numbers.Number):
        return float(value)
    if isinstance(value, str) and "*" in value:
        try:
            return float(value.split("*")[0])
        except ValueError:
            return None
    return None


def _parse_votes_file(path: Path) -> List[list]:
    rx = np.array(pd.read_excel(path, header=None))
    weights = config.FANTAVOTE_WEIGHTS
    out, read, team = [], 0, ""
    for i in range(rx.shape[0]):
        if rx[i, 0] == "Cod.":
            read, team = 1, rx[i - 1, 0]
            continue
        if not read:
            continue
        if isinstance(rx[i, 0], (int, np.integer)):
            role = rx[i, 1]
            if role not in ROLES:
                continue
            vote = _parse_vote(rx[i, VOTE_COL])
            if vote is None:
                continue
            fv = vote
            for key, col in MODIFIER_COLS.items():
                if col >= rx.shape[1]:
                    continue
                val = rx[i, col]
                if isinstance(val, numbers.Number):
                    fv += weights[key] * val
            out.append([role, rx[i, 2], team, vote, fv])
        else:
            read = 0
    return out


def season_outcomes(season: str, votes_dir: Optional[Path] = None,
                    matchdays: int = 38) -> pd.DataFrame:
    """Rendimento effettivo di una stagione conclusa.

    season: '2024-25'. votes_dir: cartella dei file voti (default: quella
    storica nella radice del repo).

    Ritorna [name, role, team, presenze, fv_mean, fv_std, fantapunti].
    """
    if votes_dir is None:
        votes_dir = config.VOTI_ARCHIVE_DIR / season
    tag = season.replace("-", "_")

    rows = []
    for md in range(1, matchdays + 1):
        path = Path(votes_dir) / f"Voti_Fantacalcio_Stagione_{tag}_Giornata_{md}.xlsx"
        if not path.exists():
            continue
        for role, name, team, vote, fv in _parse_votes_file(path):
            rows.append({"name": name, "role": role, "team": team,
                         "vote": vote, "fv": fv})

    if not rows:
        raise FileNotFoundError(f"Nessun file voti trovato in {votes_dir}")

    df = pd.DataFrame(rows)
    out = (df.groupby(["name", "role"])
             .agg(team=("team", "last"), presenze=("fv", "size"),
                  vote_mean=("vote", "mean"), fv_mean=("fv", "mean"),
                  fv_std=("fv", "std"), fantapunti=("fv", "sum"))
             .reset_index())
    out["fv_std"] = out["fv_std"].fillna(0.0)
    return out


# --- dataset di calibrazione ------------------------------------------------

def fvm_percentile(df: pd.DataFrame, fvm_col: str = "fvm",
                   role_col: str = "ruolo") -> pd.Series:
    """Percentile dell'FVM dentro il proprio ruolo (0-1, scale-free)."""
    return df.groupby(role_col)[fvm_col].rank(pct=True, method="average")


def load_quotazioni(path: Path) -> pd.DataFrame:
    q = pd.read_excel(path, "Tutti", header=1)
    return q[["R", "Nome", "Squadra", "Qt.A", "Qt.I", "FVM"]].rename(columns={
        "R": "ruolo", "Nome": "nome", "Squadra": "squadra",
        "Qt.A": "quotazione", "Qt.I": "quot_iniziale", "FVM": "fvm"})


def build_calibration_dataset(seasons: Dict[str, Path],
                              log: Callable = print) -> pd.DataFrame:
    """Unisce listino di inizio stagione e rendimento di fine stagione.

    seasons: {'2024-25': path_del_listino_di_quella_stagione}. I voti vengono
    letti dalla cartella storica corrispondente.

    Chi è a listino ma non ha mai preso un voto conta come 0 presenze e 0
    fantapunti: è un esito possibile e il modello deve conoscerlo.
    """
    frames = []
    for season, quot_path in seasons.items():
        try:
            truth = season_outcomes(season)
        except FileNotFoundError:
            log(f"{season}: voti non trovati, salto")
            continue
        listino = load_quotazioni(Path(quot_path))
        listino["fvm_pct"] = fvm_percentile(listino)

        m = listino.merge(truth[["name", "role", "presenze", "fv_mean",
                                 "fv_std", "fantapunti"]],
                          left_on=["nome", "ruolo"], right_on=["name", "role"],
                          how="left")
        for c in ("presenze", "fantapunti"):
            m[c] = m[c].fillna(0.0)
        m["stagione"] = season
        frames.append(m[["stagione", "nome", "ruolo", "quot_iniziale", "fvm",
                         "fvm_pct", "presenze", "fv_mean", "fv_std", "fantapunti"]])
        log(f"{season}: {len(m)} quotati, {int((m.presenze > 0).sum())} con almeno un voto")

    if not frames:
        raise RuntimeError("Nessuna stagione calibrabile: servono listino + voti")
    return pd.concat(frames, ignore_index=True)


# --- fit delle curve --------------------------------------------------------

def _isotonic_points(x: np.ndarray, y: np.ndarray, n_grid: int = 21) -> dict:
    """Regressione isotonica campionata su una griglia (serializzabile)."""
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(out_of_bounds="clip").fit(x, y)
    grid = np.linspace(0.0, 1.0, n_grid)
    return {"x": grid.tolist(), "y": iso.predict(grid).tolist()}


def fit_calibration(dataset: pd.DataFrame, log: Callable = print) -> dict:
    """Cura monotona FVM-percentile -> (presenze, fantavoto medio), per ruolo.

    Il fantavoto medio è condizionato all'aver giocato: si stima solo su chi ha
    almeno 5 presenze, altrimenti la media è dominata da chi ha giocato una
    partita sola. Le presenze invece si stimano su tutti, perché "non gioca" è
    esattamente il rischio che vogliamo prezzare.
    """
    curves = {}
    for role in ROLES:
        sub = dataset[dataset["ruolo"] == role].dropna(subset=["fvm_pct"])
        if len(sub) < 30:
            log(f"Ruolo {role}: solo {len(sub)} righe, salto")
            continue

        pres = _isotonic_points(sub["fvm_pct"].to_numpy(),
                                sub["presenze"].to_numpy())

        played = sub[sub["presenze"] >= 5].dropna(subset=["fv_mean"])
        mean = _isotonic_points(played["fvm_pct"].to_numpy(),
                                played["fv_mean"].to_numpy())

        # dispersione dei fantapunti attorno alla curva, per fasce di FVM
        from sklearn.isotonic import IsotonicRegression
        iso_pts = IsotonicRegression(out_of_bounds="clip").fit(
            sub["fvm_pct"].to_numpy(), sub["fantapunti"].to_numpy())
        resid = sub["fantapunti"].to_numpy() - iso_pts.predict(sub["fvm_pct"].to_numpy())
        bins = np.linspace(0, 1, 6)
        idx = np.clip(np.digitize(sub["fvm_pct"].to_numpy(), bins) - 1, 0, 4)
        sigma = [float(np.std(resid[idx == b])) if (idx == b).sum() > 3
                 else float(np.std(resid)) for b in range(5)]

        # deviazione standard tipica del fantavoto per presenza (rischio partita)
        fv_std = played.groupby(pd.cut(played["fvm_pct"], bins,
                                       include_lowest=True),
                                observed=True)["fv_std"].median()

        curves[role] = {
            "presenze": pres,
            "fv_mean": mean,
            "sigma_fantapunti": sigma,
            "fv_std_per_bin": [float(v) for v in fv_std.reindex(
                fv_std.index).fillna(played["fv_std"].median()).tolist()],
            "n": int(len(sub)),
        }
        log(f"Ruolo {role}: calibrato su {len(sub)} righe "
            f"({len(played)} con >=5 presenze)")

    return {"curves": curves,
            "stagioni": sorted(dataset["stagione"].unique().tolist())}


def apply_curve(curve: dict, x) -> np.ndarray:
    """Interpola una curva salvata sui percentili richiesti."""
    return np.interp(np.asarray(x, dtype=float), curve["x"], curve["y"])


def save_calibration(calib: dict, path: Optional[Path] = None) -> Path:
    if path is None:
        path = config.MID_DIR / CALIB_FILE
    config.ensure_dirs()
    Path(path).write_text(json.dumps(calib, indent=1), encoding="utf-8")
    return Path(path)


def load_calibration(path: Optional[Path] = None) -> Optional[dict]:
    if path is None:
        path = config.MID_DIR / CALIB_FILE
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def historical_quotazioni() -> Dict[str, Path]:
    """Listini storici disponibili in data/fantacalcio/history."""
    out = {}
    hist_dir = config.FANTACALCIO_DIR / "history"
    if hist_dir.exists():
        for f in sorted(hist_dir.glob("Quotazioni_*.xlsx")):
            season = f.stem.replace("Quotazioni_", "").replace("_", "-")
            out[season] = f
    return out


def archive_current_quotazioni(season: Optional[str] = None,
                               log: Callable = print) -> Optional[Path]:
    """Mette da parte il listino della stagione appena conclusa.

    Il listino corrente vive in `data/fantacalcio/Quotazioni_Fantacalcio.xlsx` e
    viene sovrascritto quando si scarica quello nuovo. Archiviarlo prima è
    l'unico modo per poter calibrare su quella stagione l'anno dopo: senza il
    listino di inizio stagione, i voti da soli non bastano.
    """
    if season is None:
        season = config.CURRENT_SEASON
    src = config.QUOTAZIONI_FILE
    if not src.exists():
        log("Nessun listino corrente da archiviare.")
        return None

    hist_dir = config.FANTACALCIO_DIR / "history"
    hist_dir.mkdir(parents=True, exist_ok=True)
    dest = hist_dir / f"Quotazioni_{str(season).replace('-', '_')}.xlsx"
    if dest.exists():
        log(f"{dest.name} esiste già, non lo tocco.")
        return dest

    import shutil
    shutil.copy2(src, dest)
    log(f"Listino {season} archiviato in {dest}")
    return dest


def rebuild(log: Callable = print) -> dict:
    """Ricostruisce e salva la calibrazione dai listini storici disponibili."""
    seasons = historical_quotazioni()
    if not seasons:
        raise RuntimeError(
            "Nessun listino storico in data/fantacalcio/history. "
            "Servono i file Quotazioni_YYYY_YY.xlsx delle stagioni concluse.")
    ds = build_calibration_dataset(seasons, log=log)
    calib = fit_calibration(ds, log=log)
    path = save_calibration(calib)
    log(f"Calibrazione salvata in {path}")
    return calib


if __name__ == "__main__":
    calib = rebuild()
    print(f"Calibrato su {', '.join(calib['stagioni'])}")
    for role, cur in calib["curves"].items():
        pct = [0.1, 0.5, 0.9]
        pres = apply_curve(cur["presenze"], pct)
        mean = apply_curve(cur["fv_mean"], pct)
        print(f"  {role}: presenze @10/50/90% = "
              f"{pres[0]:.0f}/{pres[1]:.0f}/{pres[2]:.0f}  "
              f"fantavoto = {mean[0]:.2f}/{mean[1]:.2f}/{mean[2]:.2f}")
