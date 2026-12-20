"""Modalità dal vivo, fase 1: previsioni della prossima giornata, senza puntate.

    python -m fantarepo.titoli.vivo aggiorna [--voti]   risultati da football-data; con --voti anche i voti
    python -m fantarepo.titoli.vivo prevedi [--forza]   previsioni della giornata dopo l'ultima con i voti
    python -m fantarepo.titoli.vivo chiudi              esiti e qualità delle giornate previste con i voti
    python -m fantarepo.titoli.vivo stato               giornate previste e chiuse, qualità complessiva
    python -m fantarepo.titoli.vivo ciclo [--voti]      aggiorna, chiudi, prevedi: il giro pianificato
    --log scrive anche in data/titoli_vivo/log/AAAA-MM.log (per l'attività pianificata,
    scripts/pianifica_titoli.ps1, che gira con pythonw e quindi senza console)

I voti di una giornata si cercano solo ORE_VOTI ore dopo il calcio d'inizio della sua
ultima partita, e una giornata per volta: il download salta i file che ci sono già, quindi
un file preso a giornata in corso resterebbe incompleto per sempre. Così il login su
fantacalcio.it avviene circa una volta per giornata e non a ogni giro.

Per ogni giocatore della giornata: la probabilità di entrare in campo (p_gioca), di
segnare se entra (p) e la versione prudente di p, più due soglie di quota:
- quota_equa = 1/p: sopra questa quota il modello, da solo, vede un guadagno atteso;
- quota_prudente = 1/p_prudente: la soglia con il vantaggio prudente.
Sono soglie del modello da solo. Con le quote vere (fase 2) la decisione passa dal
combinatore, che mescola modello e mercato, e da Kelly.

File in data/titoli_vivo/<stagione>/:
- previsioni_gNN.csv  scritto una volta, prima della giornata, e mai riscritto (--forza
                      lo rifà). 'tardiva' segna i giocatori la cui partita era già
                      iniziata quando il file è stato scritto: non contano nella qualità.
- esiti_gNN.csv       chi è entrato e chi ha segnato, quando escono i voti.
- qualita.csv         una riga per giornata chiusa più il totale.

La qualità si misura solo sui giocatori entrati in campo (le scommesse su chi non entra
sono annullate). Il confronto è con la frequenza di gol per presenza del ruolo nelle
giornate prima di quella prevista, o nella stagione prima per la prima giornata.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from fantarepo import config
from fantarepo.datasets import football_data
from fantarepo.datasets.calendar import load_calendar
from fantarepo.models.dixon_coles import DCParams, DixonColes
from fantarepo.titoli import dati, previsore, tasso

TZ = "Europe/Rome"
RADICE = config.DATA_DIR / "titoli_vivo"
P_GIOCA_MIN = 0.5            # nel riepilogo a schermo, come ParametriKelly.p_play_min
ORE_VOTI = 14                # ore dopo l'inizio dell'ultima partita prima di cercare i voti
GIORNI_RECUPERO = 4          # una partita oltre 4 giorni dopo la prima della giornata è un recupero

log_ = logging.getLogger("fantarepo.titoli.vivo")


def cartella(stagione: str) -> Path:
    d = RADICE / stagione
    d.mkdir(parents=True, exist_ok=True)
    return d


def _file(stagione: str, tipo: str, giornata: int) -> Path:
    return cartella(stagione) / f"{tipo}_g{giornata:02d}.csv"


def _giornate(stagione: str, tipo: str) -> list:
    return sorted(int(f.stem.split("_g")[-1]) for f in cartella(stagione).glob(f"{tipo}_g*.csv"))


# --------------------------------------------------------------------------- aggiorna

def _fine(partite: pd.DataFrame, orari: pd.DataFrame) -> tuple:
    """Inizio (UTC) dell'ultima partita della giornata e quante partite non hanno l'orario.

    partite: team1, team2 dal calendario; orari: home, away, kickoff. I recuperi (oltre
    GIORNI_RECUPERO giorni dopo la prima partita) non contano: i loro voti arriveranno
    tardi e la giornata si chiude senza. (None, n) se non si conosce nessun orario.
    """
    j = partite.merge(orari[["home", "away", "kickoff"]], left_on=["team1", "team2"],
                      right_on=["home", "away"], how="left")
    k = pd.to_datetime(j["kickoff"], utc=True)
    noti = k.dropna()
    if noti.empty:
        return None, int(len(k))
    noti = noti[noti <= noti.min() + pd.Timedelta(days=GIORNI_RECUPERO)]
    return noti.max(), int(k.isna().sum())


def orari(stagione: str, ris: pd.DataFrame | None = None) -> pd.DataFrame:
    """home, away, kickoff (UTC) delle partite giocate della stagione e delle prossime.

    Una partita giocata esce dalle prossime: il suo orario resta nei risultati.
    """
    ris = football_data.load() if ris is None else ris
    parti = [x[["home", "away", "kickoff"]].dropna(subset=["kickoff"])
             for x in (ris[ris["season"] == stagione], football_data.load_fixtures())]
    parti = [x.assign(kickoff=pd.to_datetime(x["kickoff"], utc=True)) for x in parti if len(x)]
    if not parti:
        return pd.DataFrame({"home": [], "away": [], "kickoff": pd.to_datetime([], utc=True)})
    o = pd.concat(parti, ignore_index=True)
    return o.dropna(subset=["kickoff"]).drop_duplicates(["home", "away"], keep="last")


def fine_giornata(stagione: str, giornata: int) -> tuple:
    """_fine con gli orari dei risultati della stagione e delle prossime partite."""
    cal = load_calendar(dati.HISTORY_DIR / f"seriea_calendar_{dati._tag(stagione)}.xlsx")
    return _fine(cal[cal["matchday"] == giornata], orari(stagione))


def voti_attesi(stagione: str, giornata: int, ora: pd.Timestamp | None = None) -> tuple:
    """(True, messaggio) se è ora di cercare i voti della giornata.

    Senza nessun orario la giornata non ha risultati né partite in programma su
    football-data: non è ancora giocata (o football-data è indietro), quindi si aspetta.
    """
    fine, senza = fine_giornata(stagione, giornata)
    if fine is None:
        return False, f"giornata {giornata}: nessun orario su football-data, non cerco i voti"
    pronti = fine + pd.Timedelta(hours=ORE_VOTI)
    quando = pronti.tz_convert(TZ).strftime("%d/%m %H:%M")
    nota = f" ({senza} partite senza orario)" if senza else ""
    if (ora if ora is not None else pd.Timestamp.now(tz="UTC")) < pronti:
        return False, f"giornata {giornata}: voti attesi dopo il {quando}, non li cerco ancora{nota}"
    return True, f"giornata {giornata}: voti attesi dal {quando}{nota}"


def aggiorna(stagione: str, voti: bool = False, log: Callable = print) -> None:
    """Scarica i risultati (e, se richiesto e se è ora, i voti nuovi) e rigenera le cache."""
    try:
        football_data.download([stagione], log=log)
    except Exception as ex:                           # rete giù: si lavora con i file su disco
        log(f"[vivo] football-data non aggiornato ({type(ex).__name__}: {ex}): uso i file su disco")
    prima = int(dati.presenze(stagione)["matchday"].max()) + 1
    if voti and prima <= dati.GIORNATE:
        pronto, msg = voti_attesi(stagione, prima)
        log(f"[vivo] {msg}")
        if pronto:
            try:
                from fantarepo.scraping import fantavoti
                fantavoti.download_votes(season=stagione, first_matchday=prima, last_matchday=prima,
                                         headless=True, log=log)
            except Exception as ex:                   # niente voti nuovi: si va avanti con quelli che ci sono
                log(f"[vivo] voti non scaricati: {type(ex).__name__}: {ex}")
    pres = dati.presenze(stagione, rigenera=True)
    ctx = dati.contesto(stagione, rigenera=True)
    log(f"[vivo] voti fino alla giornata {int(pres['matchday'].max())}, "
        f"risultati fino alla giornata {int(ctx['matchday'].max())}")


# --------------------------------------------------------------------------- prevedi

def priori(stagione: str) -> tasso.Priori:
    """La priori della stagione, stimata sulla stagione prima (come nel backtest)."""
    prec = dati.stagione_precedente(stagione)
    S, E = previsore.totali(prec)
    return tasso.stima_priori(tasso.caratteri(prec), S, E)


def contesto_giornata(stagione: str, giornata: int) -> pd.DataFrame:
    """Contesto di una giornata da giocare, nelle colonne di dati.contesto più kickoff (UTC).

    I gol attesi vengono dal Dixon-Coles stimato con le partite giocate prima della
    giornata; il calcio d'inizio dai risultati o dalle prossime partite di football-data
    (NaT se non c'è ancora). Le partite della giornata già giocate restano fuori dalla
    stima: sono quelle 'tardive'.
    """
    cal = load_calendar(dati.HISTORY_DIR / f"seriea_calendar_{dati._tag(stagione)}.xlsx")
    partite = cal[cal["matchday"] == giornata]
    if partite.empty:
        raise ValueError(f"Giornata {giornata} non trovata nel calendario {stagione}")
    tutte = football_data.load()
    inizio = {(r.home, r.away): r.kickoff for r in orari(stagione, tutte).itertuples()}
    della = {(r.team1, r.team2) for r in partite.itertuples()}
    coppia = np.array([(h, a) in della for h, a in zip(tutte["home"], tutte["away"])], dtype=bool)
    gia = tutte[(tutte["season"] == stagione).to_numpy() & coppia]
    dc = DixonColes(DCParams()).fit(tutte.drop(gia.index))

    righe = []
    for r in partite.itertuples():
        casa, fuori = dc.resolve_team(r.team1), dc.resolve_team(r.team2)
        if casa is None or fuori is None:
            raise KeyError(f"Squadra del calendario senza partite in football-data: {r.team1} - {r.team2}")
        lh, la = dc.lambdas(casa, fuori)
        ko = inizio.get((casa, fuori), pd.NaT)
        comune = {"matchday": giornata, "date": pd.NaT, "gf": np.nan, "ga": np.nan, "kickoff": ko}
        righe.append({**comune, "team": r.team1, "opp": r.team2, "casa": True, "mu": lh, "mu_opp": la})
        righe.append({**comune, "team": r.team2, "opp": r.team1, "casa": False, "mu": la, "mu_opp": lh})
    df = pd.DataFrame(righe)
    df["kickoff"] = pd.to_datetime(df["kickoff"], utc=True)
    return df


def prevedi(stagione: str, forza: bool = False, log: Callable = print) -> Path | None:
    """Scrive previsioni_gNN.csv per la giornata dopo l'ultima con i voti."""
    t = int(dati.presenze(stagione)["matchday"].max()) + 1
    if t > dati.GIORNATE:
        log(f"[vivo] stagione {stagione} finita: niente da prevedere")
        return None
    f = _file(stagione, "previsioni", t)
    if f.exists() and not forza:
        log(f"[vivo] giornata {t}: previsioni già scritte ({f.name}), non le riscrivo")
        return f
    ora = pd.Timestamp.now(tz="UTC")
    pros = contesto_giornata(stagione, t)
    tab = previsore.tabella(stagione, priori(stagione), prossima=pros)
    g = tab[tab["matchday"] == t]
    ko = g["team"].map(pros.set_index("team")["kickoff"])

    out = pd.DataFrame({
        "stagione": stagione, "giornata": t, "creata": ora.tz_convert(TZ).isoformat(timespec="seconds"),
        "id": g["id"].to_numpy(), "nome": g["name"].to_numpy(), "ruolo": g["role"].to_numpy(),
        "squadra": g["team"].to_numpy(), "avversaria": g["opp"].to_numpy(), "casa": g["casa"].to_numpy(),
        "calcio_inizio": ko.dt.tz_convert(TZ).to_numpy(),
        "tardiva": (ko.notna() & (ko <= ora)).to_numpy(),
        "gol_attesi_squadra": g["mu"].round(3).to_numpy(), "gol_finora": g["S_prima"].astype(int).to_numpy(),
        "p_gioca": g["p_play"].round(4).to_numpy(), "p": g["p"].round(4).to_numpy(),
        "p_prudente": g["p_lo"].round(4).to_numpy(),
    })
    out["quota_equa"] = (1.0 / out["p"]).round(2)
    out["quota_prudente"] = (1.0 / out["p_prudente"]).round(2)
    out = out.sort_values("p", ascending=False).reset_index(drop=True)
    out.to_csv(f, index=False)

    tard = int(out["tardiva"].sum())
    log(f"[vivo] giornata {t}: {len(out)} giocatori in {f}"
        + (f"; {tard} con la partita già iniziata (tardive, fuori dalla qualità)" if tard else ""))
    vis = out[(out["p_gioca"] >= P_GIOCA_MIN) & ~out["tardiva"]].head(15)
    if len(vis):
        log(vis[["nome", "ruolo", "squadra", "avversaria", "p_gioca", "p", "quota_equa", "quota_prudente"]]
            .to_string(index=False))
    return f


# --------------------------------------------------------------------------- chiudi

def metriche(p: np.ndarray, y: np.ndarray, base: np.ndarray) -> dict:
    """Brier del modello e del confronto per ruolo, skill = 1 − Brier/Brier confronto."""
    p, y, base = (np.asarray(x, float) for x in (p, y, base))
    bm, bb = float(np.mean((p - y) ** 2)), float(np.mean((base - y) ** 2))
    return {"n": int(len(y)), "p_media": float(p.mean()), "frequenza": float(y.mean()),
            "brier_modello": bm, "brier_ruolo": bb, "skill": 1.0 - bm / bb if bb > 0 else np.nan}


def _frequenza_ruolo(stagione: str, giornata: int, pres: pd.DataFrame) -> pd.Series:
    """Gol per presenza (almeno un gol) per ruolo, prima della giornata."""
    prima = pres[(pres["matchday"] < giornata) & pres["role"].isin(dati.RUOLI)]
    if prima.empty:
        prima = dati.presenze(dati.stagione_precedente(stagione))
        prima = prima[prima["role"].isin(dati.RUOLI)]
    return (prima["goals"] >= 1).groupby(prima["role"]).mean()


def qualita(stagione: str) -> pd.DataFrame:
    """Una riga per giornata chiusa, più il totale."""
    pres = dati.presenze(stagione)
    righe, tutte = [], []
    for g in _giornate(stagione, "esiti"):
        d = pd.read_csv(_file(stagione, "previsioni", g)).merge(
            pd.read_csv(_file(stagione, "esiti", g)), on="id", how="inner")
        d["base"] = d["ruolo"].map(_frequenza_ruolo(stagione, g, pres))
        ok = ~d["tardiva"].astype(bool)
        v = d[ok & d["entrato"].astype(bool)]
        if v.empty:
            continue
        m = metriche(v["p"], v["segna"], v["base"])
        gi = d[ok]
        m["brier_p_gioca"] = float(np.mean((gi["p_gioca"] - gi["entrato"].astype(float)) ** 2))
        righe.append({"giornata": g, **m})
        tutte.append(v)
    if not righe:
        return pd.DataFrame()
    q = pd.DataFrame(righe)
    v = pd.concat(tutte)
    q.loc[len(q)] = {"giornata": "totale", **metriche(v["p"], v["segna"], v["base"]),
                     "brier_p_gioca": float(np.average(q["brier_p_gioca"], weights=q["n"]))}
    return q


def chiudi(stagione: str, log: Callable = print) -> pd.DataFrame:
    """Scrive gli esiti delle giornate previste di cui ci sono i voti e ricalcola la qualità."""
    pres = dati.presenze(stagione)
    voti_fino = int(pres["matchday"].max())
    for g in _giornate(stagione, "previsioni"):
        e = _file(stagione, "esiti", g)
        if g > voti_fino or e.exists():
            continue
        prev = pd.read_csv(_file(stagione, "previsioni", g))
        oggi = pres[pres["matchday"] == g].set_index("id")
        es = pd.DataFrame({"id": prev["id"], "entrato": prev["id"].isin(oggi.index),
                           "gol": prev["id"].map(oggi["goals"]).fillna(0).astype(int)})
        es["segna"] = es["entrato"] & (es["gol"] >= 1)
        es.to_csv(e, index=False)
        log(f"[vivo] giornata {g} chiusa: {int(es['entrato'].sum())} entrati, {int(es['segna'].sum())} in gol")
    q = qualita(stagione)
    if len(q):
        q.to_csv(cartella(stagione) / "qualita.csv", index=False)
    return q


# --------------------------------------------------------------------------- stato

def stato(stagione: str, log: Callable = print) -> None:
    prev, es = _giornate(stagione, "previsioni"), _giornate(stagione, "esiti")
    log(f"[vivo] {stagione}: previste {prev or 'nessuna'}; chiuse {es or 'nessuna'}")
    aperte = [g for g in prev if g not in es]
    if aperte:
        log(f"[vivo] in attesa dei voti: {aperte}")
    q = qualita(stagione)
    if len(q):
        log(q.round(4).to_string(index=False))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("comando", choices=["aggiorna", "prevedi", "chiudi", "stato", "ciclo"])
    ap.add_argument("--stagione", default=config.CURRENT_SEASON)
    ap.add_argument("--voti", action="store_true", help="scarica anche i voti (serve Chrome e il login)")
    ap.add_argument("--forza", action="store_true", help="riscrive le previsioni anche se ci sono già")
    ap.add_argument("--log", action="store_true", help="scrive anche in data/titoli_vivo/log/")
    a = ap.parse_args(argv)
    pd.set_option("display.width", 160)

    log_.setLevel(logging.INFO)
    log_.propagate = False
    log_.handlers.clear()
    if sys.stderr is not None:                       # pythonw non ha console
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(message)s"))
        log_.addHandler(h)
    if a.log:
        (RADICE / "log").mkdir(parents=True, exist_ok=True)
        h = logging.FileHandler(RADICE / "log" / f"{pd.Timestamp.now():%Y-%m}.log", encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log_.addHandler(h)
    log = log_.info

    try:
        if a.comando in ("aggiorna", "ciclo"):
            aggiorna(a.stagione, a.voti, log=log)
        if a.comando in ("chiudi", "ciclo"):
            q = chiudi(a.stagione, log=log)
            if a.comando == "chiudi" and len(q):
                log(q.round(4).to_string(index=False))
        if a.comando in ("prevedi", "ciclo"):
            prevedi(a.stagione, a.forza, log=log)
        if a.comando == "stato":
            stato(a.stagione, log=log)
    except Exception:
        log_.exception(f"[vivo] {a.comando} fallito")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
