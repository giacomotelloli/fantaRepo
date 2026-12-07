"""Mercati giocatore: probabilita' di eventi individuali in una partita.

Perche' qui e non sull'1/X/2: sull'esito partita il mercato e' gia' al tetto
teorico (un modello perfetto azzeccherebbe il 52.5%, il mercato e' li'), quindi
non c'e' margine. Sui singoli giocatori il bookmaker e' meno affilato e noi
abbiamo informazione granulare.

I bersagli sono binari, quindi si usa un gradient boosting: su questo tipo di
problema e' piu' efficace e meglio calibrato di una rete. Le feature sono le
stesse della rete dei voti, cosi' il vettore costruito in predizione
(`VotePredictor._ext`) coincide con quello visto in addestramento.

ATTENZIONE ALLE FEATURE CHE CONTENGONO IL BERSAGLIO (vedi LEAKY sotto): nei
database di stagione ogni riga porta gli aggregati di FINE stagione, quindi il
gol della partita da prevedere e' dentro la feature "gol del giocatore". Un
modello allenato con quelle colonne impara a leggere la risposta invece di
prevederla, e in esercizio — dove l'aggregato copre solo le giornate gia'
giocate — crolla. Misurato sul campo, sulle prime 5 giornate del 2026-27 mai
viste (958 giocatore-partita realmente giocate):

    mercato        AUC con le colonne   AUC senza (in uso)
    marcatore            0.606                0.719
    assist               0.555                0.601
    gol_o_assist         0.571                0.695
    ammonito             0.590                0.644

I numeri "senza" sono quelli veri e sono quelli che il modulo produce adesso.
Il backtest precedente dava 0.80 sul marcatore: era quasi tutto leakage — la
sola colonna `goals.1` (gol stagionali del giocatore) bastava a fare 0.776.

Resta un residuo: anche le altre feature sono aggregati di fine stagione. La
verifica seria e' il registro in avanti (vedi `registro.py`).
"""


import pickle
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from fantarepo import config
from fantarepo.models.nn_votes import F_START

BUNDLE = "mercati_giocatore.pkl"

# chiave -> (etichetta leggibile, come si ricava il bersaglio dal database)
MERCATI: Dict[str, dict] = {
    "marcatore": {
        "etichetta": "Segna almeno un gol",
        "target": lambda db: (pd.to_numeric(db["goals"], errors="coerce") > 0),
    },
    "assist": {
        "etichetta": "Serve almeno un assist",
        "target": lambda db: (pd.to_numeric(db["assists"], errors="coerce") > 0),
    },
    "gol_o_assist": {
        "etichetta": "Segna o serve un assist",
        "target": lambda db: ((pd.to_numeric(db["goals"], errors="coerce") > 0)
                              | (pd.to_numeric(db["assists"], errors="coerce") > 0)),
    },
    "ammonito": {
        "etichetta": "Prende un cartellino",
        "target": lambda db: (pd.to_numeric(db["cards_malus"], errors="coerce") > 0),
    },
}


# Colonne del vettore di input che contengono l'evento da prevedere: sono
# aggregati stagionali del giocatore, quindi nel database di training includono
# anche la partita che si vuole prevedere. Vanno tolte da training E predizione.
LEAKY = ("goals.1", "assists.1", "cards_yellow", "cards_red",
         "goals_per_shot", "goals_per_shot_on_target")


def _feature_mask(db_columns) -> np.ndarray:
    """Quali colonne del vettore tenere. Copre anche le 4 aggiunte in coda
    (casa, D, C, A), che non derivano dal database e restano sempre."""
    nomi = list(db_columns)[F_START:]
    return np.array([c not in LEAKY for c in nomi] + [True] * 4)


def _features(db: pd.DataFrame) -> np.ndarray:
    """Stesso layout di nn_votes.build_xy: feature + casa + ruolo."""
    npdb = np.array(db)
    X = npdb[:, F_START:]
    add = np.zeros((X.shape[0], 4))
    add[:, 0] = npdb[:, 4]                  # casa
    add[:, 1] = npdb[:, 10] == "D"
    add[:, 2] = npdb[:, 10] == "C"
    add[:, 3] = npdb[:, 10] == "A"
    return np.concatenate((X, add), axis=1).astype(float)


def train(n_seasons: int = 4, exclude: Optional[List[str]] = None,
          mercati: Optional[List[str]] = None, save_dir=None,
          log: Callable = print):
    """Allena un modello per ogni mercato e li salva in un unico file.

    exclude: cartelle stagione da escludere (validazione walk-forward).
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    save_dir = Path(save_dir) if save_dir else config.SAVES_DIR
    save_dir.mkdir(parents=True, exist_ok=True)
    mercati = mercati or list(MERCATI)

    dirs = sorted(config.MID_DIR.glob("season*"))
    if exclude:
        dirs = [d for d in dirs if d.name not in set(exclude)]
    dirs = dirs[-n_seasons:]
    log(f"Allenamento su: {', '.join(d.name for d in dirs)}")

    dbs = [pd.read_excel(d / "database_entries.xlsx", index_col=0) for d in dirs]
    larghezze = {df.shape[1] for df in dbs}
    if len(larghezze) > 1:
        raise RuntimeError(f"Database con formati diversi ({larghezze}): "
                           "rigenerali con rebuild_all_databases.")
    db = pd.concat(dbs, ignore_index=True)

    mask = _feature_mask(db.columns)
    X = _features(db)[:, mask]
    log(f"{X.shape[1]} feature ({int((~mask).sum())} scartate perche' "
        f"contengono il bersaglio: {', '.join(LEAKY)})")

    modelli = {}
    for key in mercati:
        y = MERCATI[key]["target"](db).astype(int).values
        mod = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=0)
        mod.fit(X, y)
        modelli[key] = mod
        log(f"  {key:14s} frequenza {100*y.mean():5.2f}%  ({len(y)} righe)")

    dest = save_dir / BUNDLE
    with open(dest, "wb") as f:
        pickle.dump({"modelli": modelli, "n_features": X.shape[1],
                     "mask": mask, "leaky": list(LEAKY),
                     "stagioni": [d.name for d in dirs]}, f)
    log(f"Salvato {dest}")
    return modelli


def load(save_dir=None) -> dict:
    save_dir = Path(save_dir) if save_dir else config.SAVES_DIR
    path = save_dir / BUNDLE
    if not path.exists():
        raise FileNotFoundError(
            f"Modelli mercati mancanti ({path}). Allenali dalla sezione Dati e "
            "Training oppure con player_markets.train().")
    with open(path, "rb") as f:
        return pickle.load(f)


def disponibile(save_dir=None) -> bool:
    save_dir = Path(save_dir) if save_dir else config.SAVES_DIR
    return (save_dir / BUNDLE).exists()


def predict_matchday(matchday: int, vote_predictor=None, save_dir=None,
                     log: Callable = print) -> pd.DataFrame:
    """Probabilita' di ogni mercato, per ogni giocatore della giornata.

    Le feature si costruiscono una volta sola e poi si applicano tutti i
    modelli in blocco: molto piu' rapido che ripetere il giro per mercato.
    I portieri restano fuori (hanno feature e modello propri).
    """
    from fantarepo.models.nn_votes import VotePredictor
    from fantarepo.datasets.calendar import match_for_team

    bundle = load(save_dir)
    modelli = bundle["modelli"]
    # la maschera deve essere la stessa dell'addestramento, altrimenti il
    # modello legge le colonne sbagliate
    mask = bundle.get("mask")
    vp = vote_predictor or VotePredictor(log=lambda *a: None)

    righe, vettori = [], []
    for player in vp.players.index:
        try:
            ruolo = vp.players["r"][player]
            if ruolo == "P":
                continue
            team = vp.players.loc[player]["team"]
            opp, home = match_for_team(vp.cal_df, team, matchday)
            if opp is None:
                continue
            ptest = vp._ext(player, team, opp)
            if ptest is None:
                continue
            x = np.array(ptest)[:, 4:]
            xadd = [[home, ruolo == "D", ruolo == "C", ruolo == "A"]]
            vettori.append(np.concatenate(
                (x, np.array(xadd, dtype=float)), axis=1).astype(float)[0])
            righe.append({"giornata": matchday, "giocatore": player, "ruolo": ruolo,
                          "squadra": team, "avversario": opp,
                          "casa": "casa" if home else "trasferta"})
        except Exception:
            continue

    out = pd.DataFrame(righe)
    if out.empty:
        log(f"Giornata {matchday}: nessun giocatore valutabile")
        return out

    X = np.vstack(vettori)
    if mask is not None:
        if len(mask) != X.shape[1]:
            raise RuntimeError(
                f"Il vettore ha {X.shape[1]} colonne ma i modelli ne attendono "
                f"{len(mask)}: riallena i mercati dopo aver cambiato le feature.")
        X = X[:, mask]
    for key, mod in modelli.items():
        p = mod.predict_proba(X)[:, 1]
        out[f"prob_{key}"] = p
        out[f"equa_{key}"] = np.round(1.0 / np.clip(p, 1e-6, None), 2)

    log(f"Giornata {matchday}: {len(out)} giocatori, {len(modelli)} mercati")
    return out


def valore(prob: float, quota: float) -> float:
    """Vantaggio atteso per euro puntato: sopra zero la quota paga piu' del rischio.

    Esempio: prob 30%, quota 4.00 -> 0.30*4.00 - 1 = +20%.
    """
    return prob * quota - 1.0


if __name__ == "__main__":
    train()
