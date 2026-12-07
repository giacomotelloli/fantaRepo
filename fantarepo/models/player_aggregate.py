"""Esito partita stimato sommando le previsioni dei singoli giocatori.

L'idea: la rete neurale prevede per ogni giocatore la distribuzione del voto
(MV) e del fantavoto (FV). Il fantavoto contiene i gol, perche' per costruzione

    FV - MV = 3*gol + assist - malus

Sommando `E[FV] - E[MV]` sui giocatori di una squadra si ottiene quindi una
misura del suo contributo offensivo atteso, che una regressione lineare
converte in gol attesi. Da li' il solito doppio Poisson da' 1/X/2.

Perche' puo' valere piu' del modello di squadra: vede **chi scende in campo**.
Un'assenza pesante o un turnover massiccio cambiano la previsione, mentre i
rating di squadra non se ne accorgono.

Il prezzo da pagare: serve sapere la formazione (o stimarla), e la conversione
somma->gol va **calibrata**, perche' la rete comprime le previsioni verso la
media e quindi sottostima gli eventi estremi come i gol. I coefficienti si
ricavano da `calibrate()` su stagioni non usate per allenare.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from fantarepo.models.match_outcome import outcome_probs

# Calibrazione di riferimento: gol = INTERCETTA + PENDENZA * somma(FV-MV).
# Tarata sulla FORMAZIONE IPOTIZZATA (11 titolari): media di due stagioni
# FUORI CAMPIONE (2022-23: 0.495/0.3045, 2020-21: 0.631/0.2764). Cambiando
# `lineup_size` cambia la scala della somma e i coefficienti vanno rifatti
# con `calibrate()` su stagioni non usate per allenare.
DEFAULT_INTERCEPT = 0.563
DEFAULT_SLOPE = 0.2904

MIN_LAMBDA = 0.05   # i gol attesi non possono essere negativi


@dataclass
class Calibration:
    intercept: float = DEFAULT_INTERCEPT
    slope: float = DEFAULT_SLOPE

    def goals(self, bonus_sum):
        """Da somma(FV-MV) a gol attesi."""
        return float(np.clip(self.intercept + self.slope * bonus_sum,
                             MIN_LAMBDA, None))


# Formazione ipotizzata: 11 giocatori, con i vincoli minimi di ruolo che
# qualunque modulo reale rispetta (un portiere, almeno tre difensori, due
# centrocampisti, un attaccante). Gli slot restanti vanno ai piu' probabili
# titolari, quindi la formazione si adatta al modulo della squadra invece di
# imporgliene uno.
LINEUP_SIZE = 11
MIN_ROLES = {"P": 1, "D": 3, "C": 2, "A": 1}


def starter_score(d: pd.DataFrame) -> pd.Series:
    """Quanto e' probabile che il giocatore scenda in campo.

    In ordine di preferenza: la percentuale delle probabili formazioni
    (`vote%`), il flag `starter`, i minuti giocati. Serve solo a ordinare, non
    a stimare una probabilita'.
    """
    for col in ("vote%", "starter", "minutes"):
        if col in d.columns:
            v = pd.to_numeric(d[col], errors="coerce").fillna(0)
            if (v > 0).any():
                return v
    return pd.Series(0.0, index=d.index)


def estimate_lineup(players: pd.DataFrame, team_col: str = "team",
                    role_col: str = "role", size: int = LINEUP_SIZE,
                    min_roles: Optional[dict] = None) -> pd.DataFrame:
    """Formazione ipotizzata per ogni squadra: le righe dei presunti titolari.

    Non conoscendo la formazione ufficiale si prendono i giocatori piu'
    impiegati, rispettando i ruoli: prima le quote minime (1-3-2-1), poi gli
    slot liberi ai migliori rimasti. Una squadra con meno giocatori del
    necessario in un ruolo semplicemente ne schiera di meno.
    """
    min_roles = min_roles or MIN_ROLES
    d = players.copy()
    d["_score"] = starter_score(d)

    scelti = []
    for _, squadra in d.groupby(team_col, sort=False):
        squadra = squadra.sort_values("_score", ascending=False)
        presi = []
        for ruolo, quanti in min_roles.items():
            presi.append(squadra[squadra[role_col] == ruolo].head(quanti))
        base = pd.concat(presi) if presi else squadra.head(0)

        liberi = size - len(base)
        if liberi > 0:
            # gli slot restanti ai migliori rimasti, mai un secondo portiere
            resto = squadra[~squadra.index.isin(base.index)]
            resto = resto[resto[role_col] != "P"]
            base = pd.concat([base, resto.head(liberi)])
        scelti.append(base.head(size))

    out = pd.concat(scelti) if scelti else d.head(0)
    return out.drop(columns=["_score"])


def team_bonus(pred: pd.DataFrame, team_col: str = "team",
               mv_col: str = "MV", fv_col: str = "FV") -> pd.Series:
    """Somma di (FV - MV) per squadra, da una tabella di previsioni giocatore."""
    d = pred.copy()
    d["_bonus"] = d[fv_col] - d[mv_col]
    return d.groupby(team_col)["_bonus"].sum()


def calibrate(bonus: np.ndarray, goals: np.ndarray) -> Calibration:
    """Adatta gol = a + b*bonus sulle osservazioni squadra-partita fornite.

    Va fatto su stagioni NON usate per allenare la rete: sulle altre le
    previsioni sono troppo buone e la calibrazione risulterebbe ottimistica.
    """
    b, a = np.polyfit(np.asarray(bonus, dtype=float),
                      np.asarray(goals, dtype=float), 1)
    return Calibration(intercept=float(a), slope=float(b))


def predict_match(bonus_home: float, bonus_away: float,
                  calib: Optional[Calibration] = None) -> dict:
    """Probabilita' 1/X/2 da due somme di bonus (casa e trasferta)."""
    calib = calib or Calibration()
    lam_h = calib.goals(bonus_home)
    lam_a = calib.goals(bonus_away)
    p1, px, p2, matrix = outcome_probs(lam_h, lam_a)
    best = np.unravel_index(np.argmax(matrix), matrix.shape)
    probs = {"1": p1, "X": px, "2": p2}
    return {"p1": p1, "px": px, "p2": p2,
            "lambda_home": lam_h, "lambda_away": lam_a,
            "risultato": f"{int(best[0])}-{int(best[1])}",
            "esito": max(probs, key=probs.get)}


def predict_matchday(pred: pd.DataFrame, cal_df: pd.DataFrame, matchday: int,
                     calib: Optional[Calibration] = None,
                     lineup_size: int = LINEUP_SIZE,
                     role_col: str = "role",
                     use_lineup: bool = True) -> pd.DataFrame:
    """Previsioni 1/X/2 di una giornata, aggregando i giocatori.

    pred: tabella con almeno [player, team, role, MV, FV] per quella giornata
          (l'uscita di VotePredictor.generate_matchday).
    use_lineup: somma solo la **formazione ipotizzata** (vedi estimate_lineup)
          invece di tutta la rosa. Sommare tutti i convocati gonfierebbe il
          totale, perche' conterebbe anche chi non scende in campo.

    La calibrazione deve essere coerente con la selezione: cambiando
    `lineup_size` cambia la scala della somma, e i coefficienti vanno rifatti.
    """
    calib = calib or Calibration()

    d = pred.copy()
    if use_lineup and role_col in d.columns:
        d = estimate_lineup(d, role_col=role_col, size=lineup_size)
    bonus = team_bonus(d)

    rows = []
    for _, m in cal_df[cal_df["matchday"] == matchday].iterrows():
        home, away = m["team1"], m["team2"]
        if home not in bonus.index or away not in bonus.index:
            continue
        p = predict_match(bonus[home], bonus[away], calib)
        rows.append({
            "Casa": home, "Trasferta": away,
            "1": p["p1"], "X": p["px"], "2": p["p2"],
            "Gol attesi casa": round(p["lambda_home"], 2),
            "Gol attesi trasferta": round(p["lambda_away"], 2),
            "Risultato più probabile": p["risultato"],
            "Esito previsto": p["esito"],
        })
    return pd.DataFrame(rows)
