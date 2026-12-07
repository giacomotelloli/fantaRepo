"""Registro delle giocate: previsioni salvate PRIMA, esiti verificati DOPO.

Serve perche' sui mercati giocatore non esistono archivi gratuiti di quote
storiche: non si puo' fare un backtest economico. L'unico modo onesto di
sapere se il modello ha un vantaggio e' registrare in avanti — probabilita' e
quota al momento della giocata — e verificare a giornata conclusa.

Cosa si misura:
  - CALIBRAZIONE: quando dici 25%, succede il 25% delle volte?
  - RESA: quanto avresti guadagnato alle quote annotate.

Le giocate si registrano anche senza puntare un euro: e' il modo migliore di
scoprire se il vantaggio esiste prima di rischiare denaro.
"""

import datetime
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from fantarepo import config

FILE = "registro_giocate.csv"
COLONNE = ["data", "stagione", "giornata", "giocatore", "squadra", "avversario",
           "mercato", "prob_modello", "quota", "valore", "puntata",
           "esito", "ritorno"]


def path() -> Path:
    return config.DATA_DIR / FILE


def carica() -> pd.DataFrame:
    p = path()
    if not p.exists():
        return pd.DataFrame(columns=COLONNE)
    d = pd.read_csv(p)
    for c in COLONNE:
        if c not in d.columns:
            d[c] = None
    return d[COLONNE]


def aggiungi(righe: pd.DataFrame, puntata: float = 10.0) -> pd.DataFrame:
    """Registra nuove giocate. `righe` deve avere giornata, giocatore, squadra,
    avversario, prob_modello, quota."""
    d = carica()
    nuove = righe.copy()
    nuove["data"] = datetime.date.today().isoformat()
    nuove["stagione"] = config.CURRENT_SEASON
    nuove["mercato"] = nuove.get("mercato", "marcatore")
    # La quota e' FACOLTATIVA: senza si registra la sola previsione, utile per
    # verificare la calibrazione senza scommettere. Il valore e il rendimento
    # restano vuoti finche' non c'e' una quota.
    if "quota" not in nuove.columns:
        nuove["quota"] = float("nan")
    nuove["quota"] = pd.to_numeric(nuove["quota"], errors="coerce")
    nuove["valore"] = (nuove["prob_modello"] * nuove["quota"] - 1).round(4)
    nuove["puntata"] = puntata
    nuove["esito"] = pd.Series([None] * len(nuove), dtype=object)
    nuove["ritorno"] = pd.Series([None] * len(nuove), dtype=object)

    for c in COLONNE:
        if c not in nuove.columns:
            nuove[c] = pd.Series([None] * len(nuove), dtype=object)
    # concatenare su un registro vuoto confonde i tipi: alla prima
    # giocata si parte direttamente dalle righe nuove
    d = nuove[COLONNE].copy() if d.empty else pd.concat(
        [d, nuove[COLONNE]], ignore_index=True)
    # 'esito' e 'ritorno' restano liberi finche' non si verifica: tipo object,
    # altrimenti pandas li fissa a float e rifiuta di scriverci "vinta"
    d["esito"] = d["esito"].astype(object)
    d["ritorno"] = d["ritorno"].astype(object)
    # una giocata sola per giocatore-giornata-mercato
    d = d.drop_duplicates(subset=["stagione", "giornata", "giocatore", "mercato"],
                          keep="last")
    config.ensure_dirs()
    d.to_csv(path(), index=False)
    return d


def verifica(log: Callable = print) -> pd.DataFrame:
    """Controlla le giocate ancora aperte contro i voti realmente usciti.

    Ogni mercato si verifica sulla propria colonna: giocare "ammonito" e
    controllarlo sui gol darebbe un registro senza senso, quindi la regola di
    risoluzione vive accanto alla definizione del mercato (`player_markets`).
    """
    from fantarepo.models.player_markets import MERCATI

    d = carica()
    if d.empty:
        return d

    voti_file = config.MID_DIR / "players_votes.xlsx"
    if not voti_file.exists():
        log("players_votes.xlsx mancante: scarica i voti e ricostruisci il dataset.")
        return d

    voti = pd.read_excel(voti_file, index_col=0)
    servono = ["cards_malus", "assists", "goals"]
    mancanti = [c for c in servono if c not in voti.columns]
    if mancanti:
        log(f"Il file voti non contiene {mancanti}.")
        return d

    # una riga per giocatore-giornata: se compare piu' volte vale il massimo
    reali = (voti.groupby(["matchday", "player"])[servono].max().reset_index()
             .rename(columns={"matchday": "giornata", "player": "giocatore"})
             .set_index(["giornata", "giocatore"]))

    d["esito"] = d["esito"].astype(object)
    d["ritorno"] = d["ritorno"].astype(object)
    aperte = d["esito"].isna()
    n, ignote = 0, set()
    for i in d[aperte].index:
        chiave = (d.at[i, "giornata"], d.at[i, "giocatore"])
        if chiave not in reali.index:
            continue                      # giornata non ancora disponibile
        mercato = d.at[i, "mercato"]
        if mercato not in MERCATI:
            ignote.add(mercato)
            continue
        # il target e' scritto per un DataFrame: gli si passa la riga sola
        avvenuto = bool(MERCATI[mercato]["target"](reali.loc[[chiave]]).iloc[0])
        d.at[i, "esito"] = "vinta" if avvenuto else "persa"
        q = pd.to_numeric(pd.Series([d.at[i, "quota"]]), errors="coerce").iloc[0]
        if pd.notna(q):
            d.at[i, "ritorno"] = (d.at[i, "puntata"] * q) if avvenuto else 0.0
        n += 1
    if n:
        d.to_csv(path(), index=False)
    if ignote:
        log(f"Mercati sconosciuti, non verificati: {sorted(ignote)}")
    log(f"{n} giocate verificate")
    return d


def riepilogo(d: Optional[pd.DataFrame] = None) -> dict:
    """Come sta andando: calibrazione e resa sulle giocate concluse."""
    d = carica() if d is None else d
    chiuse = d[d["esito"].notna()].copy()
    if chiuse.empty:
        return {"giocate": 0, "verificate": 0, "aperte": int(d["esito"].isna().sum())}

    chiuse["vinta"] = chiuse["esito"] == "vinta"
    # la resa economica ha senso solo dove era stata annotata una quota
    con_q = chiuse[pd.to_numeric(chiuse["quota"], errors="coerce").notna()]
    puntato = con_q["puntata"].sum()
    ritorno = pd.to_numeric(con_q["ritorno"], errors="coerce").fillna(0).sum()
    return {
        "giocate": len(d),
        "verificate": len(chiuse),
        "aperte": int(d["esito"].isna().sum()),
        "azzeccate": int(chiuse["vinta"].sum()),
        "% azzeccate": round(100 * chiuse["vinta"].mean(), 1),
        "prob_media_prevista": round(100 * chiuse["prob_modello"].mean(), 1),
        "con_quota": len(con_q),
        "puntato": round(puntato, 2),
        "ritorno": round(ritorno, 2),
        "saldo": round(ritorno - puntato, 2),
        "ROI %": round(100 * (ritorno - puntato) / puntato, 2) if puntato else 0.0,
    }


def calibrazione(d: Optional[pd.DataFrame] = None,
                 soglie=(0, .10, .20, .30, .50, 1.01)) -> pd.DataFrame:
    """Confronta probabilita' annunciate e frequenze reali, fascia per fascia."""
    d = carica() if d is None else d
    chiuse = d[d["esito"].notna()].copy()
    if chiuse.empty:
        return pd.DataFrame()
    chiuse["vinta"] = (chiuse["esito"] == "vinta").astype(float)
    righe = []
    for lo, hi in zip(soglie[:-1], soglie[1:]):
        m = (chiuse["prob_modello"] >= lo) & (chiuse["prob_modello"] < hi)
        if m.sum() > 0:
            righe.append({"fascia": f"{lo:.0%}-{hi:.0%}", "giocate": int(m.sum()),
                          "previsto %": round(100 * chiuse.loc[m, "prob_modello"].mean(), 1),
                          "reale %": round(100 * chiuse.loc[m, "vinta"].mean(), 1)})
    return pd.DataFrame(righe)
