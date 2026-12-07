"""Stima del rendimento atteso di ogni giocatore quotato, con incertezza.

Per ogni giocatore a listino produce:

    presenze_att     presenze attese nella stagione
    fv_medio_att     fantavoto medio atteso per presenza
    fantapunti_att   presenze_att * fv_medio_att  <- il numero che conta all'asta
    fantapunti_sd    incertezza sulla stima (non la varianza partita per partita)
    rischio          deviazione standard del fantavoto per singola presenza
    fonte            da dove viene la stima
    confidenza       alta / media / bassa

Il valore d'asta di un giocatore non è la sua media voto: è quanti fantapunti
porta in tutta la stagione. Un centrocampista da 6.3 che gioca 36 partite vale
più di uno da 7.0 che ne gioca 12, e il listone deve dirlo.

Gerarchia delle fonti, in ordine di precedenza:

1. rete neurale (pred_avg_seriea.xlsx), se il file è coerente con il listino
   della stagione in corso;
2. curva calibrata FVM -> rendimento (vedi calibration.py), sempre disponibile;
3. media di ruolo, se manca perfino l'FVM.

Lo storico multi-stagione non entra nel livello della stima — sui dati non
aggiunge nulla sopra l'FVM — ma serve a stimare il rischio del singolo
giocatore e a segnalare i casi in cui listino e campo si contraddicono.
"""

from typing import Callable, Optional

import numpy as np
import pandas as pd

from fantarepo import config
from fantarepo.auction import calibration

# Valori di ripiego per ruolo quando manca tutto
FALLBACK = {"P": (25.0, 5.6), "D": (22.0, 5.9), "C": (22.0, 6.1), "A": (20.0, 6.3)}

MATCHDAYS = 38


def _pred_is_current(pred: pd.DataFrame, listone: pd.DataFrame,
                     min_agreement: float = 0.70) -> bool:
    """Il file di predizioni riguarda davvero la stagione a listino?

    Confrontare i soli nomi delle squadre non basta: fra due stagioni vicine
    sedici squadre su venti coincidono comunque. Il segnale affidabile è la
    coppia giocatore-squadra: dopo un mercato la maggioranza dei giocatori è
    ancora dov'era, ma dopo due stagioni no. Sotto il 70% di accordo il file
    viene considerato stantio e ignorato, perché usarlo significherebbe
    valutare i giocatori nella squadra sbagliata.
    """
    if "team" not in pred.columns or "nome" not in pred.columns:
        return False
    p = pred[["nome", "team"]].dropna().drop_duplicates("nome")
    m = listone[["nome", "squadra"]].dropna().merge(p, on="nome", how="inner")
    if len(m) < 30:
        return False
    agree = (m["squadra"].astype(str).str.strip().str.lower()
             == m["team"].astype(str).str.strip().str.lower()).mean()
    return bool(agree >= min_agreement)


def _from_calibration(listone: pd.DataFrame, calib: dict) -> pd.DataFrame:
    curves = calib["curves"]
    pres = np.full(len(listone), np.nan)
    mean = np.full(len(listone), np.nan)
    sd = np.full(len(listone), np.nan)
    risk = np.full(len(listone), np.nan)

    for role, cur in curves.items():
        m = (listone["ruolo"] == role).to_numpy()
        if not m.any():
            continue
        pct = listone.loc[m, "fvm_pct"].to_numpy(dtype=float)
        pres[m] = calibration.apply_curve(cur["presenze"], pct)
        mean[m] = calibration.apply_curve(cur["fv_mean"], pct)

        idx = np.clip((pct * 5).astype(int), 0, 4)
        sd[m] = np.asarray(cur["sigma_fantapunti"], dtype=float)[idx]
        fv_std = np.asarray(cur.get("fv_std_per_bin") or [1.0] * 5, dtype=float)
        risk[m] = fv_std[np.clip(idx, 0, len(fv_std) - 1)]

    return pd.DataFrame({"presenze_att": pres, "fv_medio_att": mean,
                         "fantapunti_sd": sd, "rischio": risk},
                        index=listone.index)


def project(listone: pd.DataFrame, calib: Optional[dict] = None,
            pred_avg: Optional[pd.DataFrame] = None,
            historical: Optional[pd.DataFrame] = None,
            log: Callable = print) -> pd.DataFrame:
    """Aggiunge al listone le colonne di stima. Non modifica l'input."""
    out = listone.copy()

    if calib is None:
        calib = calibration.load_calibration()
    if calib is None:
        raise RuntimeError(
            "Calibrazione assente: esegui calibration.rebuild() "
            "(serve almeno un listino storico in data/fantacalcio/history).")

    if "fvm_pct" not in out.columns:
        out["fvm_pct"] = calibration.fvm_percentile(out)

    base = _from_calibration(out, calib)
    out["presenze_att"] = base["presenze_att"]
    out["fv_medio_att"] = base["fv_medio_att"]
    out["fantapunti_sd"] = base["fantapunti_sd"]
    out["rischio"] = base["rischio"]
    out["fonte"] = "listino"

    # ripiego per ruolo dove la curva non ha prodotto nulla
    for role, (p, m) in FALLBACK.items():
        miss = (out["ruolo"] == role) & out["presenze_att"].isna()
        if miss.any():
            out.loc[miss, ["presenze_att", "fv_medio_att"]] = [p, m]
            out.loc[miss, "fonte"] = "media ruolo"

    # --- rete neurale, se il file è della stagione giusta -------------------
    if pred_avg is None and config.PRED_AVG_FILE.exists():
        try:
            pred_avg = pd.read_excel(config.PRED_AVG_FILE, sheet_name="data",
                                     index_col=0).reset_index()
            pred_avg = pred_avg.rename(columns={"player": "nome"})
            if "nome" not in pred_avg.columns and "index" in pred_avg.columns:
                pred_avg = pred_avg.rename(columns={"index": "nome"})
        except Exception as e:  # file illeggibile: si prosegue senza
            log(f"pred_avg non leggibile ({e}), uso solo il listino")
            pred_avg = None

    if pred_avg is not None and len(pred_avg):
        if _pred_is_current(pred_avg, out):
            cols = [c for c in ("nome", "FV", "starter") if c in pred_avg.columns]
            p = pred_avg[cols].drop_duplicates("nome")
            out = out.merge(p, on="nome", how="left")
            hit = out["FV"].notna() if "FV" in out.columns else pd.Series(False, index=out.index)
            if hit.any():
                # la rete stima il fantavoto per presenza; le presenze restano
                # quelle della curva, corrette dalla probabilità di titolarità
                out.loc[hit, "fv_medio_att"] = out.loc[hit, "FV"]
                out.loc[hit, "fonte"] = "rete neurale"
                log(f"Rete neurale applicata a {int(hit.sum())} giocatori")
            out = out.drop(columns=[c for c in ("FV", "starter") if c in out.columns])
        else:
            log("pred_avg_seriea.xlsx sembra di un'altra stagione (i giocatori "
                "risultano in squadre diverse da quelle a listino): ignorato. "
                "Rigeneralo con `python -m fantarepo.models.nn_votes predict-avg` "
                "per usarlo.")

    # --- storico: rischio individuale e segnalazione discordanze -----------
    if historical is None:
        hist_path = config.MID_DIR / "historical_stats.xlsx"
        if hist_path.exists():
            try:
                historical = pd.read_excel(hist_path, index_col=[0, 1]).reset_index()
            except Exception:
                historical = None

    out["presenze_storiche"] = np.nan
    out["fv_storico"] = np.nan
    if historical is not None and len(historical):
        h = historical.rename(columns={"name": "nome", "role": "ruolo"})
        keep = [c for c in ("nome", "ruolo", "presenze", "fv_mean", "fv_std") if c in h.columns]
        h = h[keep].rename(columns={"presenze": "presenze_storiche",
                                    "fv_mean": "fv_storico",
                                    "fv_std": "fv_std_storico"})
        out = out.drop(columns=["presenze_storiche", "fv_storico"])
        out = out.merge(h, on=["nome", "ruolo"], how="left")
        if "fv_std_storico" in out.columns:
            solid = out["presenze_storiche"].fillna(0) >= 20
            out.loc[solid, "rischio"] = out.loc[solid, "fv_std_storico"]

    out["fantapunti_att"] = out["presenze_att"] * out["fv_medio_att"]

    # scarto tra quello che dice il listino e quello che ha fatto sul campo
    out["scarto_storico"] = np.where(
        out["presenze_storiche"].fillna(0) >= 20,
        out["fv_storico"] - out["fv_medio_att"], np.nan)

    out["confidenza"] = np.select(
        [out["fonte"].eq("rete neurale"),
         out["presenze_storiche"].fillna(0) >= 20,
         out["presenze_storiche"].fillna(0) >= 5],
        ["alta", "alta", "media"], default="bassa")

    return out


def summary(proj: pd.DataFrame) -> pd.DataFrame:
    """Riepilogo della copertura delle stime, per fonte e confidenza."""
    return (proj.groupby(["fonte", "confidenza"], observed=True)
                .size().rename("giocatori").reset_index()
                .sort_values("giocatori", ascending=False))
