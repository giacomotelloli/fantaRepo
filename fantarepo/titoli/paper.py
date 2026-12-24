"""Simulazione in paper delle puntate, dalla prima giornata della stagione, contro quote simulate.

    python -m fantarepo.titoli.paper esegui [--log]   ricostruisce se serve, regola, decide, rifà la pagina
    python -m fantarepo.titoli.paper ricostruisci     rifà il portafoglio dalla 1ª giornata
    python -m fantarepo.titoli.paper stato            saldo e giornate
    python -m fantarepo.titoli.paper pagina           rifà solo i dati della pagina

Ogni giornata si decide una volta, al primo giro dopo i voti della giornata prima: da lì
alla sua prima partita non arrivano dati nuovi, quindi aspettare non cambierebbe niente.
Si decide con Kelly vincolato su tutto il listone come la politica kelly_listone del
backtest:
- probabilità del modello dalla tabella del previsore, con i soli voti e risultati
  di prima della giornata (le stesse delle previsioni di vivo.py);
- quote simulate dal mercato "lento" di mercato.py, l'unico dei tre che si può
  calcolare prima della partita: un bookmaker che segue la stagione ma reagisce alla
  forma più piano del modello, con aggio e rumore. Il rumore è fisso per giocatore e
  per partita, così ogni giro vede le stesse quote;
- combinatore modello-mercato calibrato sulla stagione prima e sulle giornate già
  giocate, con le stesse quote simulate.
Le partite già iniziate quando si decide restano fuori. Gli orari vengono da football-data
o, finché non li ha, dal bookmaker (quote_vere giro); senza nessun orario si aspetta.

Il portafoglio parte dalla 1ª giornata con BUDGET euro. Le giornate giocate prima che la
simulazione girasse sul server sono "ricostruite": decise come la mattina della loro
prima partita, con i soli dati di allora, e regolate con gli esiti veri. Quelle decise in
tempo reale sono "dal vivo". Il saldo passa da una giornata alla successiva.

Quando escono i voti (gli esiti di vivo.py) la giornata si regola: chi non è entrato ha
la puntata annullata, chi è entrato vince (quota − 1) × puntata se segna, altrimenti la
perde. Accanto al realizzato si tiene l'atteso: per ogni puntata l'utile atteso
puntata × P(in campo) × (P(gol) × quota − 1), per la giornata le vinte attese
Σ P(in campo) × P(gol) e la P(gol) media delle puntate con il giocatore in campo.

Le quote sono simulate: il conto misura quanto rende il modello, sugli esiti veri,
contro un mercato più lento di lui. Non dice che un bookmaker vero pagherebbe.

File in data/titoli_vivo/<stagione>/paper/:
- giornate.csv          una riga per giornata decisa, atteso e (dopo i voti) realizzato.
- puntate.csv           una riga per puntata, atteso e (dopo i voti) realizzato.
- candidati.csv         i giocatori arrivati a Kelly in ogni giornata, anche senza puntata.
- prec_<stagione>.csv   la tabella della stagione prima con le quote, per calibrare.
- qualita.csv           la qualità delle previsioni delle giornate ricostruite; nella pagina
                        vale quella dal vivo (vivo.py) dove c'è.
- listino_gNN.json      i titolari della giornata decisa dal vivo, con il combinatore: con le
                        quote di un bookmaker vero ottimo.py rifà la decisione (live.html).
La pagina è in data/titoli_vivo/pagina/: index.html (da fantarepo/titoli/sito/), dati.json,
giocatori.json e listino.json (il listino della giornata da giocare con la quota minima alle
quote vere), riscritti a ogni giro.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from fantarepo import config
from fantarepo.datasets.calendar import load_calendar
from fantarepo.models.dixon_coles import DCParams
from fantarepo.titoli import dati, mercato, ottimo, previsore, servizio, tasso, vivo
from fantarepo.titoli.portafoglio import ParametriKelly

BUDGET = 100.0
PUNTATA_MINIMA = 1.0          # sotto un euro il bookmaker non accetta la puntata
ORA_DECISIONE = 8             # le giornate ricostruite: decise dalle 8 del giorno della prima partita
N_SCENARI = 2000
SCENARIO = "lento"
KP = ParametriKelly()
SITO = Path(__file__).with_name("sito")
DAL_VIVO, RICOSTRUITA = "dal vivo", "ricostruita"

# n_quote → (meno le partite iniziate) → n_titolari → n_vantaggio → candidati → puntate:
# l'imbuto della giornata, per spiegare nella pagina come si arriva alle puntate.
COL_GIORNATE = ["giornata", "modo", "decisa", "primo_calcio", "saldo_prima", "n_quote", "escluse_iniziate",
                "n_titolari", "n_vantaggio", "candidati", "puntate", "puntato", "w_modello",
                "utile_atteso", "vinte_attese",
                "regolata", "giocate", "vinte", "annullate", "p_attesa_giocate", "utile", "saldo_dopo",
                "regolata_il"]          # quando è stata regolata dal vivo (vuoto se ricostruita)
# kelly_solo: mezza Kelly della puntata da sola; kelly: la frazione scelta sul portafoglio
# della giornata, con i tetti (tutte e due frazioni del saldo prima della giornata).
COL_PUNTATE = ["giornata", "id", "nome", "ruolo", "squadra", "avversaria", "casa", "calcio_inizio",
               "quota", "p_gioca", "p", "p_mercato", "p_comb", "vantaggio", "vantaggio_prudente",
               "kelly_solo", "kelly", "puntata", "utile_atteso", "entrato", "segna", "utile"]
# tutti i candidati, anche quelli rimasti senza puntata (Kelly a zero o sotto la minima)
COL_CANDIDATI = [c for c in COL_PUNTATE if c not in ("entrato", "segna", "utile")]

log_ = logging.getLogger("fantarepo.titoli.paper")


def cartella(stagione: str) -> Path:
    d = vivo.cartella(stagione) / "paper"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cartella_pagina() -> Path:
    d = vivo.RADICE / "pagina"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _leggi(stagione: str, nome: str, colonne: list) -> pd.DataFrame:
    f = cartella(stagione) / f"{nome}.csv"
    if not f.exists():
        return pd.DataFrame(columns=colonne)
    d = pd.read_csv(f).reindex(columns=colonne)
    if "modo" in colonne:
        d["modo"] = d["modo"].fillna(DAL_VIVO)        # i file di prima della ricostruzione
    return d


def _scrivi_file(f: Path, testo: str) -> None:
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(testo, encoding="utf-8")
    os.replace(tmp, f)


def _scrivi(stagione: str, nome: str, df: pd.DataFrame) -> None:
    _scrivi_file(cartella(stagione) / f"{nome}.csv", df.to_csv(index=False))


def file_listino(stagione: str, giornata: int) -> Path:
    return cartella(stagione) / f"listino_g{int(giornata):02d}.json"


def _scrivi_listino(stagione: str, lis: dict) -> None:
    _scrivi_file(file_listino(stagione, lis["giornata"]), json.dumps(lis, ensure_ascii=False))


def _accoda(*tabelle: pd.DataFrame, colonne: list) -> pd.DataFrame:
    """Le tabelle una dopo l'altra. Le colonne ancora vuote (una giornata non regolata)
    restano oggetti: i tipi si rileggono comunque dal csv."""
    parti = [d.reindex(columns=colonne).astype(object) for d in tabelle if len(d)]
    return pd.concat(parti, ignore_index=True) if parti else pd.DataFrame(columns=colonne)


def _regolate(giornate: pd.DataFrame) -> pd.DataFrame:
    return giornate[giornate["regolata"].fillna(0).astype(int) == 1]


def saldo(giornate: pd.DataFrame) -> float:
    return round(BUDGET + float(_regolate(giornate)["utile"].sum()), 2)


# --------------------------------------------------------------------------- quote e orari

def _normale(*chiave) -> float:
    """Una normale standard per chiave: la stessa chiave dà sempre lo stesso numero."""
    return float(np.random.default_rng([int(k) for k in chiave]).standard_normal())


def quote_fisse(tab: pd.DataFrame, stagione: str) -> np.ndarray:
    """Le quote del mercato lento, con il rumore fissato da (stagione, giocatore) e
    (stagione, giornata, giocatore): non dipendono da quali altre righe ci sono."""
    _, sg, sp = mercato.SCENARI[SCENARIO]
    s = int(stagione[:4])
    ids, gg = tab["id"].to_numpy(int), tab["matchday"].to_numpy(int)
    u = {i: _normale(s, 1, i) for i in np.unique(ids)}
    rumore = np.array([sg * u[i] + sp * _normale(s, 2, g, i) for g, i in zip(gg, ids)])
    return mercato.prezzo(mercato.p_lento(tab), rumore, tab["p_play"].to_numpy())


def _tabella_prec(stagione: str, log: Callable = print) -> pd.DataFrame:
    """Tabella della stagione prima con le quote simulate (salvata: non cambia più)."""
    prec = dati.stagione_precedente(stagione)
    f = cartella(stagione) / f"prec_{prec}.csv"
    if f.exists():
        return pd.read_csv(f)
    log(f"[paper] calcolo la tabella del {prec} per la calibrazione")
    t = previsore.tabella(prec, vivo.priori(stagione))
    t["o"] = quote_fisse(t, prec)
    t = t[["matchday", "id", "p", "o", "played", "segna"]]
    t.to_csv(f, index=False)
    return t


def inizi(stagione: str, giornata: int, bookmaker: bool = False) -> pd.Series:
    """Calcio d'inizio (UTC) per squadra nella giornata; NaT se football-data non lo ha ancora.
    Con bookmaker, dove football-data non c'è vale l'orario delle quote (fischi.json)."""
    cal = load_calendar(dati.HISTORY_DIR / f"seriea_calendar_{dati._tag(stagione)}.xlsx")
    p = cal[cal["matchday"] == giornata].merge(vivo.orari(stagione), left_on=["team1", "team2"],
                                               right_on=["home", "away"], how="left")
    ko = pd.to_datetime(p["kickoff"], utc=True)
    if bookmaker:
        bk = _orari_bookmaker()
        da_bk = pd.Series([bk.get((a, b)) for a, b in zip(p["team1"], p["team2"])], index=p.index, dtype=object)
        ko = ko.fillna(pd.to_datetime(da_bk, utc=True))
    return pd.concat([pd.Series(ko.to_numpy(), index=p["team1"]),
                      pd.Series(ko.to_numpy(), index=p["team2"])])


def attesa_voti(stagione: str, giornata: int) -> tuple:
    """(inizio dell'ultima partita, ora da cui si cercano i voti), in UTC; (None, None)
    se football-data non ha gli orari o non si riesce a leggerlo."""
    try:
        fine, _ = vivo.fine_giornata(stagione, giornata)
    except Exception:                       # la pagina si scrive lo stesso
        return None, None
    return (None, None) if fine is None else (fine, fine + pd.Timedelta(hours=vivo.ORE_VOTI))


def apertura(primo: pd.Timestamp) -> pd.Timestamp:
    """L'ora (UTC) da cui si decide: ORA_DECISIONE del giorno della prima partita."""
    return (primo.tz_convert(vivo.TZ).normalize() + pd.Timedelta(hours=ORA_DECISIONE)).tz_convert("UTC")


def _iso(t: pd.Timestamp, spec: str = "seconds") -> str:
    return t.tz_convert(vivo.TZ).isoformat(timespec=spec)


# --------------------------------------------------------------------------- decisione e regolamento

def decidi_giornata(tab: pd.DataFrame, prec: pd.DataFrame, t: int, W: float, ora: pd.Timestamp,
                    kickoff: pd.Series, seme: int) -> tuple:
    """Le puntate della giornata t con il saldo W. tab ha già la colonna o delle quote.

    Ritorna (puntate, info, candidati, listino). Come kelly_listone nel backtest, più la
    puntata minima e l'esclusione delle partite iniziate prima di ora. Il listino (i titolari
    delle partite non iniziate, con il combinatore) serve a rifare la decisione con le quote
    di un bookmaker vero (ottimo.py).
    """
    def giocate(d):
        d = d[d["o"].notna() & d["played"].astype(bool)]
        return d[["p", "o", "segna"]]

    allena = pd.concat([giocate(prec), giocate(tab[tab["matchday"] < t])], ignore_index=True)
    comb = mercato.Combinatore().fit(allena["p"], allena["o"], allena["segna"].astype(float))
    oggi = tab[(tab["matchday"] == t) & tab["o"].notna()].copy()
    n_quote = len(oggi)
    oggi["kickoff"] = pd.to_datetime(oggi["team"].map(kickoff), utc=True)
    iniziate = oggi["kickoff"].notna() & (oggi["kickoff"] <= ora)
    oggi = oggi[~iniziate]
    oggi["p_c"] = comb.combina(oggi["p"], oggi["o"])
    oggi["p_mkt"] = comb.mercato(oggi["o"])
    oggi["e"] = oggi["p_c"] * oggi["o"] - 1.0
    oggi["e_lo"] = comb.combina_prudente(oggi["p_lo"], oggi["o"]) * oggi["o"] - 1.0

    titolari = oggi["p_play"] >= KP.p_play_min
    cand = oggi[titolari & (oggi["e_lo"] > KP.e_min) & oggi["o"].between(KP.quota_min, KP.quota_max)]
    cand = cand.nlargest(KP.max_scommesse, "e_lo").reset_index(drop=True)
    cand["kelly_solo"] = KP.c * np.clip(cand["e"] / (cand["o"] - 1.0), 0.0, None)
    cand["kelly"], cand["puntata"] = ottimo.kelly_giornata(cand, W, np.random.default_rng([seme, 3, t]), KP,
                                                           N_SCENARI, PUNTATA_MINIMA)
    cand["atteso"] = cand["puntata"] * cand["p_play"] * cand["e"]
    candidati = pd.DataFrame({
        "giornata": t, "id": cand["id"].to_numpy(), "nome": cand["name"].to_numpy(),
        "ruolo": cand["role"].to_numpy(), "squadra": cand["team"].to_numpy(),
        "avversaria": cand["opp"].to_numpy(), "casa": cand["casa"].to_numpy(),
        "calcio_inizio": cand["kickoff"].to_numpy(), "quota": cand["o"].to_numpy(),
        "p_gioca": cand["p_play"].round(4).to_numpy(), "p": cand["p"].round(4).to_numpy(),
        "p_mercato": cand["p_mkt"].round(4).to_numpy(), "p_comb": cand["p_c"].round(4).to_numpy(),
        "vantaggio": cand["e"].round(4).to_numpy(), "vantaggio_prudente": cand["e_lo"].round(4).to_numpy(),
        "kelly_solo": cand["kelly_solo"].round(5).to_numpy(), "kelly": cand["kelly"].round(5).to_numpy(),
        "puntata": cand["puntata"].to_numpy(), "utile_atteso": cand["atteso"].round(4).to_numpy(),
    }, columns=COL_CANDIDATI)
    puntate = candidati[candidati["puntata"] > 0].reindex(columns=COL_PUNTATE).reset_index(drop=True)
    sc = cand[cand["puntata"] > 0]
    info = {"n_quote": int(n_quote), "escluse_iniziate": int(iniziate.sum()),
            "n_titolari": int(titolari.sum()), "n_vantaggio": int((titolari & (oggi["e"] > 0)).sum()),
            "candidati": int(len(cand)), "puntate": int(len(puntate)),
            "puntato": round(float(puntate["puntata"].sum()), 2), "w_modello": round(comb.w, 3),
            "utile_atteso": round(float(sc["atteso"].sum()), 4),
            "vinte_attese": round(float((sc["p_play"] * sc["p_c"]).sum()), 4)}
    return puntate, info, candidati, ottimo.listino(oggi, comb, t, KP)


def regola_puntate(punt: pd.DataFrame, entrato, segna) -> tuple:
    """Esiti di una giornata: (puntate con entrato, segna, utile; riassunto per giornate.csv)."""
    entrato = np.asarray(entrato, bool)
    segna = entrato & np.asarray(segna, bool)
    s, o = punt["puntata"].to_numpy(float), punt["quota"].to_numpy(float)
    utile = np.round(np.where(entrato, np.where(segna, s * (o - 1.0), -s), 0.0), 2)
    # float come le righe ancora da regolare (NaN), così le tabelle si uniscono senza cambiare tipo
    punt = punt.assign(entrato=entrato.astype(float), segna=segna.astype(float), utile=utile)
    giocate = int(entrato.sum())
    r = {"regolata": 1, "giocate": giocate, "vinte": int(segna.sum()), "annullate": int((~entrato).sum()),
         "p_attesa_giocate": round(float(punt.loc[entrato, "p_comb"].mean()), 4) if giocate else np.nan,
         "utile": round(float(utile.sum()), 2)}
    return punt, r


def _riga(t: int, modo: str, ora: pd.Timestamp, primo, W: float, info: dict, esito: dict | None) -> dict:
    riga = {"giornata": t, "modo": modo, "decisa": _iso(ora),
            "primo_calcio": _iso(primo, "minutes") if pd.notna(primo) else None,
            "saldo_prima": round(W, 2), **info, "regolata": 0}
    if esito:
        riga.update(esito)
        riga["saldo_dopo"] = round(W + esito["utile"], 2)
    return riga


def _tabella_con_quote(stagione: str, priori, prossima: pd.DataFrame | None = None) -> pd.DataFrame:
    tab = previsore.tabella(stagione, priori, prossima=prossima)
    tab["o"] = quote_fisse(tab, stagione)
    return tab


def decidi(stagione: str, ora: pd.Timestamp | None = None, log: Callable = print) -> str:
    """Decide dal vivo la prossima giornata se è ora. Ritorna una riga di stato per la pagina."""
    ora = ora if ora is not None else pd.Timestamp.now(tz="UTC")
    t = int(dati.presenze(stagione)["matchday"].max()) + 1
    if t > dati.GIORNATE:
        return "stagione finita"
    gior = _leggi(stagione, "giornate", COL_GIORNATE)
    if t in set(gior["giornata"].astype(int)):
        _, dal = attesa_voti(stagione, t)
        if dal is None:
            return f"giornata {t} decisa, in attesa dei voti"
        return f"giornata {t} decisa, voti attesi dal {dal.tz_convert(vivo.TZ):%d/%m alle %H:%M}"
    # si decide subito dopo i voti della giornata prima; gli orari servono solo a lasciare
    # fuori le partite già iniziate, e senza nessun orario non si saprebbe quali sono
    ko = inizi(stagione, t, bookmaker=True)
    if ko.isna().all():
        msg = f"giornata {t}: orari non ancora noti né su football-data né dal bookmaker, si decide più avanti"
        log(f"[paper] {msg}")
        return msg
    primo = ko.min()

    tab = _tabella_con_quote(stagione, vivo.priori(stagione), vivo.contesto_giornata(stagione, t))
    W = saldo(gior)
    puntate, info, cand, lis = decidi_giornata(tab, _tabella_prec(stagione, log), t, W, ora, ko, int(stagione[:4]))
    riga = _riga(t, DAL_VIVO, ora, primo, W, info, None)
    _scrivi_listino(stagione, lis)
    _scrivi(stagione, "candidati", _accoda(_leggi(stagione, "candidati", COL_CANDIDATI), cand,
                                           colonne=COL_CANDIDATI))
    _scrivi(stagione, "puntate", _accoda(_leggi(stagione, "puntate", COL_PUNTATE), puntate, colonne=COL_PUNTATE))
    _scrivi(stagione, "giornate", _accoda(gior, pd.DataFrame([riga]), colonne=COL_GIORNATE))
    log(f"[paper] giornata {t}: {info['puntate']} puntate per {info['puntato']:.2f} € su un saldo di "
        f"{W:.2f} € ({info['candidati']} candidati, utile atteso {info['utile_atteso']:+.2f} €"
        + (f", {info['escluse_iniziate']} giocatori di partite già iniziate esclusi" if info["escluse_iniziate"] else "")
        + ")")
    return f"giornata {t} decisa: {info['puntate']} puntate per {info['puntato']:.2f} €".replace(".", ",")


def regola(stagione: str, log: Callable = print) -> int:
    """Regola le giornate dal vivo di cui vivo.py ha scritto gli esiti. Ritorna quante."""
    gior = _leggi(stagione, "giornate", COL_GIORNATE)
    if gior.empty:
        return 0
    punt = _leggi(stagione, "puntate", COL_PUNTATE)
    n = 0
    gior["regolata_il"] = gior["regolata_il"].astype(object)
    for i in gior.index[gior["regolata"].fillna(0).astype(int) == 0]:
        g = int(gior.at[i, "giornata"])
        f = vivo._file(stagione, "esiti", g)
        if not f.exists():
            continue
        es = pd.read_csv(f).drop_duplicates("id").set_index("id")
        m = punt["giornata"].astype(int) == g
        ids = punt.loc[m, "id"]
        mancano = int((~ids.isin(es.index)).sum())
        p, r = regola_puntate(punt.loc[m], ids.map(es["entrato"]).fillna(False).astype(bool),
                              ids.map(es["segna"]).fillna(False).astype(bool))
        punt.loc[m, ["entrato", "segna", "utile"]] = p[["entrato", "segna", "utile"]].to_numpy()
        for k, v in r.items():
            gior.at[i, k] = v
        gior.at[i, "saldo_dopo"] = round(float(gior.at[i, "saldo_prima"]) + r["utile"], 2)
        gior.at[i, "regolata_il"] = _iso(pd.Timestamp.now(tz="UTC"))
        n += 1
        log(f"[paper] giornata {g} regolata: {r['vinte']} vinte su {r['giocate']} in campo, "
            f"{r['annullate']} annullate, utile {r['utile']:+.2f} € (atteso "
            f"{float(gior.at[i, 'utile_atteso'] or 0):+.2f} €), saldo {gior.at[i, 'saldo_dopo']:.2f} €"
            + (f" ({mancano} giocatori senza esito, contati come annullati)" if mancano else ""))
    if n:
        _scrivi(stagione, "puntate", punt)
        _scrivi(stagione, "giornate", gior)
    return n


COL_QUALITA = ["giornata", "modo", "n", "p_media", "frequenza", "brier_modello", "brier_ruolo", "skill"]


def qualita_ricostruita(stagione: str, tab: pd.DataFrame) -> pd.DataFrame:
    """Le metriche di vivo.qualita per le giornate giocate, con le probabilità della tabella
    (quelle che il modello dava prima di ogni giornata) su tutti i giocatori entrati."""
    pres = dati.presenze(stagione)
    v = tab[tab["played"].astype(bool)].drop_duplicates(["matchday", "id"])
    righe = [{"giornata": int(t), "modo": RICOSTRUITA,
              **vivo.metriche(d["p"], d["segna"].astype(float),
                              d["role"].map(vivo._frequenza_ruolo(stagione, int(t), pres)))}
             for t, d in v.groupby("matchday")]
    return pd.DataFrame(righe).reindex(columns=COL_QUALITA)


def qualita(stagione: str) -> pd.DataFrame:
    """Una riga per giornata, quella dal vivo (previsioni salvate prima delle partite) dove
    c'è e quella ricostruita altrove, più il totale pesato sul numero di giocatori."""
    fv = vivo.cartella(stagione) / "qualita.csv"
    dv = pd.read_csv(fv) if fv.exists() else pd.DataFrame(columns=COL_QUALITA)
    dv = dv[dv["giornata"].astype(str) != "totale"].assign(modo=DAL_VIVO)
    dv["giornata"] = dv["giornata"].astype(int)
    dr = _leggi(stagione, "qualita", COL_QUALITA)
    dr = dr[~dr["giornata"].isin(dv["giornata"])]
    parti = [d.reindex(columns=COL_QUALITA) for d in (dr, dv) if len(d)]
    if not parti:
        return pd.DataFrame(columns=COL_QUALITA)
    q = pd.concat(parti, ignore_index=True).sort_values("giornata", ignore_index=True)
    media = {k: float(np.average(q[k], weights=q["n"]))
             for k in ("p_media", "frequenza", "brier_modello", "brier_ruolo")}
    tot = {"giornata": "totale", "modo": "", "n": int(q["n"].sum()), **media,
           "skill": 1.0 - media["brier_modello"] / media["brier_ruolo"]}
    return pd.concat([q.astype(object), pd.DataFrame([tot]).astype(object)], ignore_index=True)


def ricostruisci(stagione: str, log: Callable = print) -> int:
    """Rifà il portafoglio dalla 1ª giornata con un saldo che passa da una giornata all'altra.

    Le giornate con i voti si decidono come la mattina della loro prima partita (o all'ora
    della decisione dal vivo, se c'è stata) e si regolano con gli esiti veri; la giornata
    dopo, se era già stata decisa dal vivo, si ridecide alla stessa ora con il nuovo saldo
    e resta da regolare. Ritorna il numero di giornate scritte.
    """
    ultima = int(dati.presenze(stagione)["matchday"].max())
    vecchie = _leggi(stagione, "giornate", COL_GIORNATE)
    ore_vivo = {int(r.giornata): pd.Timestamp(r.decisa).tz_convert("UTC")
                for r in vecchie.itertuples() if r.modo == DAL_VIVO}
    seme = int(stagione[:4])
    pr = vivo.priori(stagione)
    tab = _tabella_con_quote(stagione, pr)
    prec = _tabella_prec(stagione, log)
    date = pd.to_datetime(dati.contesto(stagione).groupby("matchday")["date"].min())

    W, righe, tutte, cands = BUDGET, [], [], []
    for t in range(1, ultima + 1):
        ko = inizi(stagione, t)
        primo = ko.min() if ko.notna().any() else (
            pd.Timestamp(date[t]).tz_localize(vivo.TZ).tz_convert("UTC") if t in date.index else pd.NaT)
        if pd.isna(primo):
            log(f"[paper] giornata {t}: nessuna data, la salto")
            continue
        modo = DAL_VIVO if t in ore_vivo else RICOSTRUITA
        ora = ore_vivo.get(t, apertura(primo))
        p, info, c, _ = decidi_giornata(tab, prec, t, W, ora, ko, seme)
        g = tab[tab["matchday"] == t].drop_duplicates("id").set_index("id")
        p, esito = regola_puntate(p, p["id"].map(g["played"]).fillna(False).astype(bool),
                                  p["id"].map(g["segna"]).fillna(False).astype(bool))
        righe.append(_riga(t, modo, ora, primo, W, info, esito))
        tutte.append(p)
        cands.append(c)
        W = round(W + esito["utile"], 2)

    t = ultima + 1
    if t in ore_vivo and t <= dati.GIORNATE:
        tp = _tabella_con_quote(stagione, pr, vivo.contesto_giornata(stagione, t))
        ko = inizi(stagione, t)
        p, info, c, lis = decidi_giornata(tp, prec, t, W, ore_vivo[t], ko, seme)
        _scrivi_listino(stagione, lis)
        righe.append(_riga(t, DAL_VIVO, ore_vivo[t], ko.min(), W, info, None))
        tutte.append(p)
        cands.append(c)

    gior = pd.DataFrame(righe).reindex(columns=COL_GIORNATE)
    punt = _accoda(*tutte, colonne=COL_PUNTATE)
    _scrivi(stagione, "giornate", gior)
    _scrivi(stagione, "puntate", punt)
    _scrivi(stagione, "candidati", _accoda(*cands, colonne=COL_CANDIDATI))
    _scrivi(stagione, "qualita", qualita_ricostruita(stagione, tab))
    reg = _regolate(gior)
    log(f"[paper] portafoglio ricostruito dalla 1ª giornata: {len(gior)} giornate, "
        f"{len(punt)} puntate, saldo {saldo(gior):.2f} € dopo la {int(reg['giornata'].max()) if len(reg) else 0}ª "
        f"(utile {reg['utile'].sum():+.2f} €, atteso {reg['utile_atteso'].sum():+.2f} €)")
    return len(gior)


# --------------------------------------------------------------------------- pagina

def _record(df: pd.DataFrame) -> list:
    return json.loads(df.to_json(orient="records", force_ascii=False)) if len(df) else []


def _orari_bookmaker() -> dict:
    """{(casa, trasferta): inizio UTC} delle prossime partite viste da quote_vere giro
    (titoli_vivo/fischi.json); vuoto se il file non c'è."""
    try:
        js = json.loads((vivo.RADICE / "fischi.json").read_text(encoding="utf-8"))
        return {(p["casa"], p["trasferta"]): pd.Timestamp(p["inizio"]).tz_convert("UTC")
                for p in js.get("partite") or [] if p.get("casa") and p.get("trasferta") and p.get("inizio")}
    except Exception:
        return {}


def _calendario_pagina(stagione: str, fino: int) -> tuple:
    """(partite per giornata con l'orario, {giornata: (ultima partita, voti dal)}) fino alla giornata fino.
    Vuoti se calendario o football-data non si leggono: la pagina si scrive lo stesso."""
    try:
        cal = load_calendar(dati.HISTORY_DIR / f"seriea_calendar_{dati._tag(stagione)}.xlsx")
        o = vivo.orari(stagione)
    except Exception as e:
        log_.warning(f"[paper] calendario per la pagina non disponibile: {e}")
        return {}, {}
    cal = cal[cal["matchday"] <= fino]
    j = cal.merge(o, left_on=["team1", "team2"], right_on=["home", "away"], how="left")
    # gli orari che football-data non ha ancora, dal bookmaker: solo per la pagina
    bk = _orari_bookmaker()
    if bk:
        da_bk = pd.Series([bk.get((a, b)) for a, b in zip(j["team1"], j["team2"])], index=j.index, dtype=object)
        j["kickoff"] = pd.to_datetime(j["kickoff"], utc=True).fillna(pd.to_datetime(da_bk, utc=True))
    partite, voti = {}, {}
    for g, d in j.groupby("matchday"):
        partite[int(g)] = [{"casa": r.team1, "trasferta": r.team2,
                            "inizio": _iso(pd.Timestamp(r.kickoff), "minutes") if pd.notna(r.kickoff) else None}
                           for r in d.sort_values("kickoff").itertuples()]
        fine, _ = vivo._fine(cal[cal["matchday"] == g], o)
        if fine is not None:
            voti[int(g)] = (fine, fine + pd.Timedelta(hours=vivo.ORE_VOTI))
    return partite, voti


def _giornate_pagina(stagione: str) -> tuple:
    """(giornate con l'ultima partita e l'ora da cui si cercano i voti, partite per giornata)."""
    righe = _record(_leggi(stagione, "giornate", COL_GIORNATE).sort_values("giornata"))
    fino = max((int(r["giornata"]) for r in righe), default=0) + 1
    partite, voti = _calendario_pagina(stagione, fino)
    for r in righe:
        fine, dal = voti.get(int(r["giornata"]), (None, None))
        r["ultima_partita"] = _iso(fine, "minutes") if fine is not None else None
        r["voti_dal"] = _iso(dal, "minutes") if dal is not None else None
    return righe, partite


def quote_vere_giornate(stagione: str) -> pd.DataFrame:
    """Le quote vere raccolte (The Odds API), una riga per foto, bookmaker e giocatore abbinato:
    giornata, id, presa, quota. Le foto di prima della colonna giornata la prendono dalla partita."""
    from fantarepo.titoli import quote_vere      # qui: serve solo al listino della pagina
    col = ["giornata", "id", "presa", "quota"]
    f = quote_vere.cartella(stagione) / "theoddsapi.csv"
    if not f.exists():
        return pd.DataFrame(columns=col)
    r = pd.read_csv(f, dtype={"evento": str}, low_memory=False)
    r = r[r["id"].notna() & r["quota"].notna()]
    if "fuori_squadra" in r:                     # abbinati a un giocatore di un'altra squadra: dubbi
        r = r[~r["fuori_squadra"].fillna(False).astype(bool)]
    if "giornata" not in r:
        r["giornata"] = np.nan
    manca = r["giornata"].isna()
    if manca.any():
        cal = quote_vere.calendario(stagione)
        coppie = r.loc[manca, ["casa", "trasferta"]].drop_duplicates().itertuples(index=False)
        g = {(a, b): quote_vere.giornata_evento({"home_team": a, "away_team": b}, cal) for a, b in coppie}
        r.loc[manca, "giornata"] = [g[(a, b)] for a, b in zip(r.loc[manca, "casa"], r.loc[manca, "trasferta"])]
    r = r[r["giornata"].notna()]
    return r.assign(giornata=r["giornata"].astype(int), id=r["id"].astype(int))[col].reset_index(drop=True)


def _ultime_vere(vere: pd.DataFrame) -> pd.DataFrame:
    """Per giornata e giocatore la foto più recente, mediana fra i bookmaker: giornata, id, quota_vera."""
    if not len(vere):
        return pd.DataFrame(columns=["giornata", "id", "quota_vera"])
    t = pd.to_datetime(vere["presa"], utc=True, format="mixed")
    v = vere[t == t.groupby([vere["giornata"], vere["id"]]).transform("max")]
    return v.groupby(["giornata", "id"], as_index=False)["quota"].median().rename(columns={"quota": "quota_vera"})


def _listini(stagione: str) -> dict:
    out = {}
    for f in sorted(cartella(stagione).glob("listino_g*.json")):
        lis = ottimo.leggi_listino(f)
        out[int(lis["giornata"])] = lis
    return out


def listino_pagina(stagione: str) -> dict:
    """Il listino della giornata da giocare (decisa e non regolata) per live.html: i titolari con
    la quota minima alle quote vere e, dove c'è, l'ultima quota vera vista (The Odds API).
    Il margine dei bookmaker veri si stima su tutti i listini con le quote vere raccolte."""
    gior = _leggi(stagione, "giornate", COL_GIORNATE)
    aperte = gior[gior["regolata"].fillna(0).astype(int) == 0]
    listini = _listini(stagione)
    t = int(aperte["giornata"].max()) if len(aperte) else None
    if t is None or t not in listini:
        return {"giornata": t, "giocatori": []}
    try:
        vere = _ultime_vere(quote_vere_giornate(stagione))
    except Exception as e:                       # la pagina si scrive lo stesso, con il margine iniziale
        log_.warning(f"[paper] quote vere per il listino non disponibili: {e}")
        vere = _ultime_vere(pd.DataFrame(columns=["giornata", "id", "presa", "quota"]))
    sim = pd.concat([pd.DataFrame(l["giocatori"])[["id", "quota_simulata"]].assign(giornata=g)
                     for g, l in listini.items() if l["giocatori"]], ignore_index=True)
    coppie = sim.merge(vere, on=["giornata", "id"])
    fonte = (f"{len(coppie)} titolari delle giornate {', '.join(str(g) for g in sorted(coppie['giornata'].unique()))}"
             if len(coppie) else "")
    lis = ottimo.con_quote_minime(listini[t], ottimo.demargine(coppie, fonte))
    qv = vere[vere["giornata"] == t].set_index("id")["quota_vera"]
    for g in lis["giocatori"]:
        g["quota_vera"] = float(qv[g["id"]]) if g["id"] in qv.index else None
    return lis


def _stimati(stagione: str) -> dict:
    """Listone e priori della stagione: non cambiano, si calcolano una volta e si salvano."""
    f = cartella(stagione) / "modello.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    pr = vivo.priori(stagione)
    car = tasso.caratteri(stagione)
    m = {"listone": {"giocatori": int(len(car)),
                     "per_ruolo": {k: int(v) for k, v in car["role"].value_counts().items()}},
         "priori": {"stagione_stima": dati.stagione_precedente(stagione),
                    "tasso_ruolo": {k: float(np.exp(v)) for k, v in pr.ruolo.items()},
                    "coef": {k: float(v) for k, v in pr.coef.items()},
                    "forma": {k: float(v) for k, v in pr.forma.items()}}}
    _scrivi_file(f, json.dumps(m, ensure_ascii=False))
    return m


def giocatori(stagione: str) -> list:
    """Il listone per il modulo delle schedine vere (live.html): id, nome, squadra, ruolo."""
    from fantarepo.titoli import quote_vere       # qui: quote_vere non serve al resto della pagina
    u = quote_vere.universo(stagione).sort_values(["team", "name"])
    return [{"id": int(r.id), "nome": str(r.name), "squadra": str(r.team), "ruolo": str(r.role)}
            for r in u.itertuples()]


def modello(stagione: str) -> dict:
    """I parametri in uso, per la pagina del modello."""
    dc = DCParams()
    base, sg, sp = mercato.SCENARI[SCENARIO]
    m = {"dixon_coles": {"half_life": dc.half_life, "sigma": dc.sigma, "w_goals": dc.w_goals, "rho": dc.rho,
                         "promoted": dc.promoted, "stretch": dc.stretch, "window_days": dc.window_days},
         "previsore": {"lambda_presenze": previsore.LAMBDA_PART, "quantile_prudente": previsore.ALPHA_PRUDENTE,
                       "p_gioca_nuovo": previsore.P_PLAY_NUOVO},
         "mercato": {"scenario": SCENARIO, "lento": mercato.LENTO, "aggio": mercato.AGGIO,
                     "esponente": mercato.ESPONENTE, "sigma_giocatore": sg, "sigma_partita": sp,
                     "p_gioca_quotato": mercato.P_PLAY_QUOTATO, "z_prudente": mercato.Z_PRUDENTE},
         "kelly": {"max_scommesse": KP.max_scommesse, "e_min": KP.e_min},
         "orari": {"ore_voti": vivo.ORE_VOTI, "giorni_recupero": vivo.GIORNI_RECUPERO,
                   "giri": os.environ.get("TITOLI_ORARI", servizio.DEFAULT_ORARI)}}
    try:
        m.update(_stimati(stagione))
    except Exception as e:                  # la pagina si scrive lo stesso
        log_.warning(f"[paper] priori e listone per la pagina non disponibili: {e}")
    return m


def pagina(stagione: str, stato: str = "", ora: pd.Timestamp | None = None) -> Path:
    """Scrive dati.json e copia i file del sito (fantarepo/titoli/sito/) nella cartella della pagina."""
    ora = ora if ora is not None else pd.Timestamp.now(tz="UTC")
    d = cartella_pagina()
    giornate, partite = _giornate_pagina(stagione)
    out = {
        "stagione": stagione, "aggiornata": _iso(ora), "stato": stato[:1].upper() + stato[1:],
        "budget": BUDGET, "puntata_minima": PUNTATA_MINIMA, "ora_decisione": ORA_DECISIONE,
        "kelly": {"c": KP.c, "cap_giocatore": KP.cap_giocatore, "cap_squadra": KP.cap_squadra,
                  "cap_giornata": KP.cap_giornata, "p_gioca_min": KP.p_play_min,
                  "n_scenari": N_SCENARI, "quantile_prudente": previsore.ALPHA_PRUDENTE},
        "giornate": giornate,
        "partite": partite,
        "puntate": _record(_leggi(stagione, "puntate", COL_PUNTATE)),
        "candidati": _record(_leggi(stagione, "candidati", COL_CANDIDATI)),
        "qualita": _record(qualita(stagione)),
        "modello": modello(stagione),
    }
    # "2027-01-02 14:00:00+00:00" dal CSV: con la T in mezzo lo legge anche Safari
    for r in out["puntate"] + out["candidati"]:
        if isinstance(r.get("calcio_inizio"), str):
            r["calcio_inizio"] = r["calcio_inizio"].replace(" ", "T", 1)
    _scrivi_file(d / "dati.json", json.dumps(out, ensure_ascii=False))
    try:
        _scrivi_file(d / "giocatori.json", json.dumps(giocatori(stagione), ensure_ascii=False))
    except Exception as e:                  # la pagina si scrive lo stesso
        log_.warning(f"[paper] listone per le schedine vere non disponibile: {e}")
    try:
        _scrivi_file(d / "listino.json", json.dumps(listino_pagina(stagione), ensure_ascii=False))
    except Exception as e:
        log_.warning(f"[paper] listino per le quote vere non disponibile: {e}")
    for f in SITO.rglob("*"):              # anche katex/ con i suoi font
        if f.is_file():
            dest = d / f.relative_to(SITO)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".tmp")
            shutil.copyfile(f, tmp)
            os.replace(tmp, dest)
    return d


# --------------------------------------------------------------------------- comandi

def esegui(stagione: str, ora: pd.Timestamp | None = None, log: Callable = print) -> str:
    gior = _leggi(stagione, "giornate", COL_GIORNATE)
    ultima = int(dati.presenze(stagione)["matchday"].max())
    # si ricostruisce se il registro non parte dalla 1ª o è di una versione senza i candidati
    if ultima >= 1 and (gior.empty or int(gior["giornata"].min()) > 1
                        or not (cartella(stagione) / "candidati.csv").exists()):
        ricostruisci(stagione, log)
    regola(stagione, log)
    stato = decidi(stagione, ora, log)
    pagina(stagione, stato, ora)
    return stato


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("comando", choices=["esegui", "ricostruisci", "stato", "pagina"])
    ap.add_argument("--stagione", default=config.CURRENT_SEASON)
    ap.add_argument("--log", action="store_true", help="scrive anche in data/titoli_vivo/log/")
    a = ap.parse_args(argv)
    pd.set_option("display.width", 200)

    log_.setLevel(logging.INFO)
    log_.propagate = False
    log_.handlers.clear()
    if sys.stderr is not None:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(message)s"))
        log_.addHandler(h)
    if a.log:
        (vivo.RADICE / "log").mkdir(parents=True, exist_ok=True)
        h = logging.FileHandler(vivo.RADICE / "log" / f"{pd.Timestamp.now():%Y-%m}.log", encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log_.addHandler(h)
    log = log_.info
    try:
        if a.comando == "esegui":
            esegui(a.stagione, log=log)
        elif a.comando == "ricostruisci":
            ricostruisci(a.stagione, log)
            pagina(a.stagione, "portafoglio ricostruito")
        elif a.comando == "pagina":
            log(f"[paper] pagina: {pagina(a.stagione)}")
        else:
            gior = _leggi(a.stagione, "giornate", COL_GIORNATE)
            log(f"[paper] saldo {saldo(gior):.2f} €")
            if len(gior):
                log(gior.drop(columns=["primo_calcio", "escluse_iniziate"]).to_string(index=False))
    except Exception:
        log_.exception(f"[paper] {a.comando} fallito")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
