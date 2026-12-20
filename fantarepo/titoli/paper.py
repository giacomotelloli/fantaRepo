"""Simulazione in paper delle puntate dal vivo, contro quote simulate.

    python -m fantarepo.titoli.paper esegui [--log]   regola, decide se è ora, rifà la pagina
    python -m fantarepo.titoli.paper stato            saldo e giornate
    python -m fantarepo.titoli.paper pagina           rifà solo la pagina

Ogni giornata si decide una volta, la mattina del giorno della sua prima partita
(dalle ORA_DECISIONE), con Kelly vincolato su tutto il listone come la politica
kelly_listone del backtest:
- probabilità del modello dalla tabella del previsore, con i soli voti e risultati
  di prima della giornata (le stesse delle previsioni di vivo.py);
- quote simulate dal mercato "lento" di mercato.py, l'unico dei tre che si può
  calcolare prima della partita: un bookmaker che segue la stagione ma reagisce alla
  forma più piano del modello, con aggio e rumore. Il rumore è fisso per giocatore e
  per partita, così ogni giro vede le stesse quote;
- combinatore modello-mercato calibrato sulla stagione prima e sulle giornate già
  giocate, con le stesse quote simulate.
Le partite già iniziate quando si decide restano fuori.

Quando escono i voti (gli esiti di vivo.py) la giornata si regola: chi non è entrato
ha la puntata annullata, chi è entrato vince (quota − 1) × puntata se segna, altrimenti
la perde.

Le quote sono simulate: il conto misura quanto rende il modello, sugli esiti veri,
contro un mercato più lento di lui. Non dice che un bookmaker vero pagherebbe.

File in data/titoli_vivo/<stagione>/paper/:
- giornate.csv          una riga per giornata decisa: quando, saldo prima, puntate,
                        puntato; dopo i voti vinte, utile, saldo dopo.
- puntate.csv           una riga per puntata; dopo i voti entrato, segna, utile.
- prec_<stagione>.csv   la tabella della stagione prima con le quote, per calibrare.
La pagina è data/titoli_vivo/pagina/index.html.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from html import escape
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from fantarepo import config
from fantarepo.datasets.calendar import load_calendar
from fantarepo.titoli import dati, mercato, portafoglio, previsore, vivo
from fantarepo.titoli.portafoglio import ParametriKelly

BUDGET = 100.0
PUNTATA_MINIMA = 1.0          # sotto un euro il bookmaker non accetta la puntata
ORA_DECISIONE = 8             # dalle 8 del giorno della prima partita della giornata
N_SCENARI = 2000
SCENARIO = "lento"
KP = ParametriKelly()
PAGINA = vivo.RADICE / "pagina" / "index.html"

COL_GIORNATE = ["giornata", "decisa", "primo_calcio", "saldo_prima", "candidati", "puntate",
                "puntato", "escluse_iniziate", "w_modello", "regolata", "vinte", "annullate",
                "utile", "saldo_dopo"]
COL_PUNTATE = ["giornata", "id", "nome", "ruolo", "squadra", "avversaria", "casa", "calcio_inizio",
               "quota", "p_gioca", "p", "p_mercato", "p_comb", "vantaggio", "vantaggio_prudente",
               "puntata", "entrato", "segna", "utile"]

log_ = logging.getLogger("fantarepo.titoli.paper")


def cartella(stagione: str) -> Path:
    d = vivo.cartella(stagione) / "paper"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _leggi(stagione: str, nome: str, colonne: list) -> pd.DataFrame:
    f = cartella(stagione) / f"{nome}.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame(columns=colonne)


def _scrivi(stagione: str, nome: str, df: pd.DataFrame) -> None:
    f = cartella(stagione) / f"{nome}.csv"
    tmp = f.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, f)


def saldo(giornate: pd.DataFrame) -> float:
    reg = giornate[giornate["regolata"].fillna(0).astype(int) == 1]
    return round(BUDGET + float(reg["utile"].sum()), 2)


# --------------------------------------------------------------------------- quote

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


def inizi(stagione: str, giornata: int) -> pd.Series:
    """Calcio d'inizio (UTC) per squadra nella giornata; NaT se football-data non lo ha ancora."""
    cal = load_calendar(dati.HISTORY_DIR / f"seriea_calendar_{dati._tag(stagione)}.xlsx")
    p = cal[cal["matchday"] == giornata].merge(vivo.orari(stagione), left_on=["team1", "team2"],
                                               right_on=["home", "away"], how="left")
    ko = pd.to_datetime(p["kickoff"], utc=True)
    return pd.concat([pd.Series(ko.to_numpy(), index=p["team1"]),
                      pd.Series(ko.to_numpy(), index=p["team2"])])


# --------------------------------------------------------------------------- decisione

def decidi_giornata(tab: pd.DataFrame, prec: pd.DataFrame, t: int, W: float, ora: pd.Timestamp,
                    kickoff: pd.Series, seme: int) -> tuple:
    """Le puntate della giornata t con il saldo W. tab ha già la colonna o delle quote.

    Ritorna (puntate, info). Come kelly_listone nel backtest, più la puntata minima e
    l'esclusione delle partite iniziate prima di ora.
    """
    def giocate(d):
        d = d[d["o"].notna() & d["played"].astype(bool)]
        return d[["p", "o", "segna"]]

    allena = pd.concat([giocate(prec), giocate(tab[tab["matchday"] < t])], ignore_index=True)
    comb = mercato.Combinatore().fit(allena["p"], allena["o"], allena["segna"].astype(float))
    oggi = tab[(tab["matchday"] == t) & tab["o"].notna()].copy()
    oggi["kickoff"] = pd.to_datetime(oggi["team"].map(kickoff), utc=True)
    iniziate = oggi["kickoff"].notna() & (oggi["kickoff"] <= ora)
    oggi = oggi[~iniziate]
    oggi["p_c"] = comb.combina(oggi["p"], oggi["o"])
    oggi["p_mkt"] = comb.mercato(oggi["o"])
    oggi["e"] = oggi["p_c"] * oggi["o"] - 1.0
    oggi["e_lo"] = comb.combina_prudente(oggi["p_lo"], oggi["o"]) * oggi["o"] - 1.0

    cand = oggi[(oggi["p_play"] >= KP.p_play_min) & (oggi["e_lo"] > KP.e_min)
                & oggi["o"].between(KP.quota_min, KP.quota_max)]
    cand = cand.nlargest(KP.max_scommesse, "e_lo").reset_index(drop=True)
    cand["puntata"] = 0.0
    if len(cand):
        R = portafoglio.scenari(cand, N_SCENARI, np.random.default_rng([seme, 3, t]))
        f = KP.c * portafoglio.kelly(R, np.full(len(cand), KP.cap_giocatore / KP.c),
                                     cand["team"].to_numpy(), KP.cap_squadra / KP.c,
                                     KP.cap_giornata / KP.c)
        s = np.round(f * W, 2)
        s[s < PUNTATA_MINIMA] = 0.0
        cand["puntata"] = s
    scelte = cand[cand["puntata"] > 0]
    puntate = pd.DataFrame({
        "giornata": t, "id": scelte["id"].to_numpy(), "nome": scelte["name"].to_numpy(),
        "ruolo": scelte["role"].to_numpy(), "squadra": scelte["team"].to_numpy(),
        "avversaria": scelte["opp"].to_numpy(), "casa": scelte["casa"].to_numpy(),
        "calcio_inizio": scelte["kickoff"].to_numpy(), "quota": scelte["o"].to_numpy(),
        "p_gioca": scelte["p_play"].round(4).to_numpy(), "p": scelte["p"].round(4).to_numpy(),
        "p_mercato": scelte["p_mkt"].round(4).to_numpy(), "p_comb": scelte["p_c"].round(4).to_numpy(),
        "vantaggio": scelte["e"].round(4).to_numpy(), "vantaggio_prudente": scelte["e_lo"].round(4).to_numpy(),
        "puntata": scelte["puntata"].to_numpy(), "entrato": np.nan, "segna": np.nan, "utile": np.nan,
    }, columns=COL_PUNTATE)
    info = {"candidati": int(len(cand)), "puntate": int(len(puntate)),
            "puntato": round(float(puntate["puntata"].sum()), 2),
            "escluse_iniziate": int(iniziate.sum()), "w_modello": round(comb.w, 3)}
    return puntate, info


def decidi(stagione: str, ora: pd.Timestamp | None = None, log: Callable = print) -> str:
    """Decide la prossima giornata se è ora. Ritorna una riga di stato per la pagina."""
    ora = ora if ora is not None else pd.Timestamp.now(tz="UTC")
    t = int(dati.presenze(stagione)["matchday"].max()) + 1
    if t > dati.GIORNATE:
        return "stagione finita"
    gior = _leggi(stagione, "giornate", COL_GIORNATE)
    if t in set(gior["giornata"].astype(int)):
        return f"giornata {t} decisa, in attesa dei voti"
    ko = inizi(stagione, t)
    if ko.isna().all():
        msg = f"giornata {t}: orari non ancora su football-data, si decide più avanti"
        log(f"[paper] {msg}")
        return msg
    primo = ko.min()
    apertura = (primo.tz_convert(vivo.TZ).normalize() + pd.Timedelta(hours=ORA_DECISIONE)).tz_convert("UTC")
    if ora < apertura:
        msg = (f"giornata {t}: prima partita il {primo.tz_convert(vivo.TZ):%d/%m alle %H:%M}, "
               f"puntate decise dalle {apertura.tz_convert(vivo.TZ):%H:%M} di quel giorno")
        log(f"[paper] {msg}")
        return msg

    pros = vivo.contesto_giornata(stagione, t)
    tab = previsore.tabella(stagione, vivo.priori(stagione), prossima=pros)
    tab["o"] = quote_fisse(tab, stagione)
    W = saldo(gior)
    puntate, info = decidi_giornata(tab, _tabella_prec(stagione, log), t, W, ora, ko,
                                    seme=int(stagione[:4]))
    riga = {"giornata": t, "decisa": ora.tz_convert(vivo.TZ).isoformat(timespec="seconds"),
            "primo_calcio": primo.tz_convert(vivo.TZ).isoformat(timespec="minutes"),
            "saldo_prima": W, **info, "regolata": 0, "vinte": np.nan, "annullate": np.nan,
            "utile": np.nan, "saldo_dopo": np.nan}
    punt = _leggi(stagione, "puntate", COL_PUNTATE)
    _scrivi(stagione, "puntate", pd.concat([punt, puntate], ignore_index=True) if len(punt) else puntate)
    _scrivi(stagione, "giornate", pd.concat([gior, pd.DataFrame([riga])], ignore_index=True)
            if len(gior) else pd.DataFrame([riga], columns=COL_GIORNATE))
    log(f"[paper] giornata {t}: {info['puntate']} puntate per {info['puntato']:.2f} € su un saldo di "
        f"{W:.2f} € ({info['candidati']} candidati, peso del modello {info['w_modello']:.2f}"
        + (f", {info['escluse_iniziate']} giocatori di partite già iniziate esclusi" if info["escluse_iniziate"] else "")
        + ")")
    if len(puntate):
        log(puntate.sort_values("puntata", ascending=False).head(10)[
            ["nome", "squadra", "avversaria", "quota", "p", "p_comb", "vantaggio", "puntata"]].to_string(index=False))
    return f"giornata {t} decisa: {info['puntate']} puntate per {info['puntato']:.2f} €".replace(".", ",")


# --------------------------------------------------------------------------- regolamento

def regola(stagione: str, log: Callable = print) -> int:
    """Regola le giornate decise di cui vivo.py ha scritto gli esiti. Ritorna quante."""
    gior = _leggi(stagione, "giornate", COL_GIORNATE)
    if gior.empty:
        return 0
    punt = _leggi(stagione, "puntate", COL_PUNTATE)
    n = 0
    for i in gior.index[gior["regolata"].fillna(0).astype(int) == 0]:
        g = int(gior.at[i, "giornata"])
        f = vivo._file(stagione, "esiti", g)
        if not f.exists():
            continue
        es = pd.read_csv(f).drop_duplicates("id").set_index("id")
        m = punt["giornata"].astype(int) == g
        ids = punt.loc[m, "id"]
        mancano = int((~ids.isin(es.index)).sum())
        entrato = ids.map(es["entrato"]).fillna(False).astype(bool).to_numpy()
        segna = ids.map(es["segna"]).fillna(False).astype(bool).to_numpy()
        s, o = punt.loc[m, "puntata"].to_numpy(float), punt.loc[m, "quota"].to_numpy(float)
        utile = np.round(np.where(entrato, np.where(segna, s * (o - 1.0), -s), 0.0), 2)
        punt.loc[m, "entrato"] = entrato.astype(int)
        punt.loc[m, "segna"] = (entrato & segna).astype(int)
        punt.loc[m, "utile"] = utile
        tot = round(float(utile.sum()), 2)
        gior.loc[i, ["regolata", "vinte", "annullate", "utile"]] = [1, int((entrato & segna).sum()),
                                                                  int((~entrato).sum()), tot]
        gior.at[i, "saldo_dopo"] = round(float(gior.at[i, "saldo_prima"]) + tot, 2)
        n += 1
        log(f"[paper] giornata {g} regolata: {int((entrato & segna).sum())} vinte su {len(s)}, "
            f"{int((~entrato).sum())} annullate, utile {tot:+.2f} €, saldo {gior.at[i, 'saldo_dopo']:.2f} €"
            + (f" ({mancano} giocatori senza esito, contati come annullati)" if mancano else ""))
    if n:
        _scrivi(stagione, "puntate", punt)
        _scrivi(stagione, "giornate", gior)
    return n


# --------------------------------------------------------------------------- pagina

def _eur(x: float, segno: bool = False) -> str:
    s = f"{x:+,.2f}" if segno else f"{x:,.2f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".").replace("-", "−") + " €"


def _pct(x: float, cifre: int = 1, segno: bool = False) -> str:
    s = f"{100 * x:+.{cifre}f}" if segno else f"{100 * x:.{cifre}f}"
    return s.replace(".", ",").replace("-", "−") + "%"


def _num(x: float, cifre: int = 2) -> str:
    return f"{x:.{cifre}f}".replace(".", ",")


def _ora(x) -> str:
    t = pd.Timestamp(x)
    if pd.isna(t):
        return "—"
    t = t.tz_localize("UTC") if t.tzinfo is None else t
    giorni = ["lun", "mar", "mer", "gio", "ven", "sab", "dom"]
    t = t.tz_convert(vivo.TZ)
    return f"{giorni[t.weekday()]} {t:%d/%m %H:%M}"


def _grafico(gior: pd.DataFrame) -> str:
    reg = gior[gior["regolata"].fillna(0).astype(int) == 1].sort_values("giornata")
    if reg.empty:
        return '<p class="vuoto">Il grafico del saldo compare dopo la prima giornata regolata.</p>'
    x = [int(reg["giornata"].iloc[0]) - 1] + reg["giornata"].astype(int).tolist()
    y = [float(reg["saldo_prima"].iloc[0])] + reg["saldo_dopo"].astype(float).tolist()
    L, R, T, B, Wd, H = 56, 16, 16, 34, 720, 260
    lo, hi = min(min(y), BUDGET), max(max(y), BUDGET)
    pad = max((hi - lo) * 0.12, 2.0)
    lo, hi = lo - pad, hi + pad
    passo = next(p for p in (1, 2, 5, 10, 20, 25, 50, 100, 200, 500, 1000) if (hi - lo) / p <= 6)
    sx = lambda v: L + (v - x[0]) / max(x[-1] - x[0], 1) * (Wd - L - R)
    sy = lambda v: T + (hi - v) / (hi - lo) * (H - T - B)
    g = []
    for v in np.arange(np.ceil(lo / passo) * passo, hi, passo):
        g.append(f'<line class="griglia" x1="{L}" x2="{Wd - R}" y1="{sy(v):.1f}" y2="{sy(v):.1f}"/>'
                 f'<text class="asse" x="{L - 8}" y="{sy(v) + 4:.1f}" text-anchor="end">{v:.0f} €</text>')
    g.append(f'<line class="base" x1="{L}" x2="{Wd - R}" y1="{sy(BUDGET):.1f}" y2="{sy(BUDGET):.1f}"/>'
             f'<text class="asse" x="{Wd - R}" y="{sy(BUDGET) - 6:.1f}" text-anchor="end">100 € iniziali</text>')
    etich = x if len(x) <= 12 else x[:: int(np.ceil(len(x) / 12))]
    for v in etich:
        g.append(f'<text class="asse" x="{sx(v):.1f}" y="{H - 10}" text-anchor="middle">{"inizio" if v == x[0] else f"{v}ª"}</text>')
    punti = " ".join(f"{sx(a):.1f},{sy(b):.1f}" for a, b in zip(x, y))
    g.append(f'<polyline class="linea" points="{punti}"/>')
    for a, b, r in zip(x, y, [None] + list(reg.itertuples())):
        testo = (f"Inizio: {_eur(b)}" if r is None else
                 f"{a}ª giornata: saldo {_eur(b)}, utile {_eur(r.utile, True)}, "
                 f"{int(r.puntate)} puntate, {int(r.vinte)} vinte")
        g.append(f'<g class="punto" tabindex="0"><circle class="area" cx="{sx(a):.1f}" cy="{sy(b):.1f}" r="12"/>'
                 f'<circle class="segno" cx="{sx(a):.1f}" cy="{sy(b):.1f}" r="4"/><title>{escape(testo)}</title></g>')
    return (f'<svg viewBox="0 0 {Wd} {H}" role="img" aria-label="Saldo dopo ogni giornata regolata">'
            + "".join(g) + "</svg>")


def _tabella(intestazione: list, righe: list, classi: list | None = None) -> str:
    classi = classi or [""] * len(intestazione)
    th = "".join(f'<th class="{c}">{escape(h)}</th>' for h, c in zip(intestazione, classi))
    tr = "".join("<tr>" + "".join(f'<td class="{c}">{v}</td>' for v, c in zip(r, classi)) + "</tr>"
                 for r in righe)
    return f'<div class="scorre"><table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def pagina(stagione: str, stato: str = "", ora: pd.Timestamp | None = None) -> Path:
    ora = ora if ora is not None else pd.Timestamp.now(tz="UTC")
    gior = _leggi(stagione, "giornate", COL_GIORNATE)
    punt = _leggi(stagione, "puntate", COL_PUNTATE)
    regolate = gior[gior["regolata"].fillna(0).astype(int) == 1]
    pr = punt[punt["giornata"].isin(regolate["giornata"])] if len(punt) else punt
    W = saldo(gior)
    puntato = float(pr["puntata"].sum()) if len(pr) else 0.0
    giocate = pr[pr["entrato"] == 1] if len(pr) else pr
    utile = float(regolate["utile"].sum()) if len(regolate) else 0.0

    tiles = [("Saldo", _eur(W), f"partito da {_eur(BUDGET)}"),
             ("Utile", _eur(utile, True), "1 giornata regolata" if len(regolate) == 1
              else f"{len(regolate)} giornate regolate"),
             ("Rendimento sul puntato", _pct(utile / puntato, 1, True) if puntato else "—",
              f"{_eur(puntato)} puntati"),
             ("Puntate vinte", f"{int(giocate['segna'].sum())} su {len(giocate)}" if len(giocate) else "—",
              "esclusi chi non è entrato")]
    kpi = "".join(f'<div class="tile"><div class="t-nome">{a}</div><div class="t-val">{b}</div>'
                  f'<div class="t-nota">{c}</div></div>' for a, b, c in tiles)

    aperte = gior[gior["regolata"].fillna(0).astype(int) == 0]
    if len(aperte):
        g = int(aperte["giornata"].max())
        r = aperte[aperte["giornata"] == g].iloc[0]
        pa = punt[punt["giornata"] == g].sort_values(["calcio_inizio", "puntata"], ascending=[True, False])
        righe = [[f"{escape(str(p.nome))} <span class='ruolo'>{escape(str(p.ruolo))}</span>",
                  f"{escape(str(p.squadra))} – {escape(str(p.avversaria))}" if p.casa else
                  f"{escape(str(p.avversaria))} – {escape(str(p.squadra))}",
                  _ora(p.calcio_inizio), _num(p.quota), _pct(p.p), _pct(p.p_comb),
                  _pct(p.vantaggio, 0, True), _eur(p.puntata)] for p in pa.itertuples()]
        sez_aperta = (f"<h2>Puntate della {g}ª giornata</h2>"
                      f"<p class='nota'>Decise {_ora(r.decisa)} su un saldo di {_eur(r.saldo_prima)}: "
                      f"{int(r.puntate)} puntate per {_eur(r.puntato)} su {int(r.candidati)} candidati. "
                      "Si regolano quando escono i voti.</p>"
                      + (_tabella(["Giocatore", "Partita", "Inizio", "Quota", "P(gol) modello",
                                   "P(gol) combinata", "Vantaggio", "Puntata"], righe,
                                  ["", "", "", "num", "num", "num", "num", "num"])
                         if righe else "<p class='vuoto'>Nessuna puntata con vantaggio prudente positivo.</p>"))
    else:
        sez_aperta = "<h2>Prossima giornata</h2><p class='vuoto'>Nessuna giornata in corso.</p>"

    if len(regolate):
        ultima = int(regolate["giornata"].max())
        pu = punt[punt["giornata"] == ultima].sort_values("utile", ascending=False)
        esito = lambda p: "annullata" if p.entrato == 0 else ("vinta" if p.segna == 1 else "persa")
        righe = [[f"{escape(str(p.nome))} <span class='ruolo'>{escape(str(p.ruolo))}</span>",
                  escape(str(p.squadra)), _num(p.quota), _eur(p.puntata),
                  f"<span class='esito {esito(p)}'>{esito(p)}</span>", _eur(p.utile, True)]
                 for p in pu.itertuples()]
        sez_ultima = (f"<h2>Com'è andata la {ultima}ª giornata</h2>"
                      + _tabella(["Giocatore", "Squadra", "Quota", "Puntata", "Esito", "Utile"], righe,
                                 ["", "", "num", "num", "", "num"]))
        righe = [[f"{int(r.giornata)}ª", _ora(r.decisa), str(int(r.puntate)), _eur(r.puntato),
                  str(int(r.vinte)), str(int(r.annullate)), _eur(r.utile, True), _eur(r.saldo_dopo)]
                 for r in regolate.sort_values("giornata", ascending=False).itertuples()]
        sez_giornate = ("<h2>Giornate regolate</h2>"
                        + _tabella(["Giornata", "Decisa", "Puntate", "Puntato", "Vinte", "Annullate",
                                    "Utile", "Saldo"], righe,
                                   ["", "", "num", "num", "num", "num", "num", "num"]))
    else:
        sez_ultima = sez_giornate = ""

    fq = vivo.cartella(stagione) / "qualita.csv"
    sez_qualita = ""
    if fq.exists():
        q = pd.read_csv(fq)
        righe = [[("Totale" if str(r.giornata) == "totale" else f"{r.giornata}ª"), str(int(r.n)),
                  _pct(r.p_media), _pct(r.frequenza), _num(r.brier_modello, 4), _num(r.brier_ruolo, 4),
                  _pct(r.skill, 1, True)] for r in q.itertuples()]
        sez_qualita = ("<h2>Qualità delle previsioni</h2><p class='nota'>Sui giocatori entrati in campo. "
                       "Skill: quanto il Brier del modello è più basso di quello della frequenza di gol "
                       "del ruolo.</p>"
                       + _tabella(["Giornata", "Giocatori", "P(gol) media", "Frequenza", "Brier modello",
                                   "Brier ruolo", "Skill"], righe,
                                  ["", "num", "num", "num", "num", "num", "num"]))

    html = PAGINA_HTML.format(
        stagione=escape(stagione), aggiornata=_ora(ora), stato=escape(stato[:1].upper() + stato[1:]), kpi=kpi,
        grafico=_grafico(gior), aperta=sez_aperta, ultima=sez_ultima, giornate=sez_giornate,
        qualita=sez_qualita, kelly=f"Kelly {_num(KP.c, 1)}, tetti {_pct(KP.cap_giocatore, 0)} a giocatore, "
                                    f"{_pct(KP.cap_squadra, 0)} a squadra, {_pct(KP.cap_giornata, 0)} a giornata")
    PAGINA.parent.mkdir(parents=True, exist_ok=True)
    tmp = PAGINA.with_suffix(".tmp")
    tmp.write_text(html, encoding="utf-8")
    os.replace(tmp, PAGINA)
    return PAGINA


PAGINA_HTML = """<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Giocatori come titoli: simulazione in paper</title>
<style>
:root {{ --sfondo:#f7f6f2; --carta:#ffffff; --ink:#1d1c1a; --ink2:#5d5a54; --ink3:#8a867e; --riga:#e4e1da;
  --serie:#2a6fdb; --pos:#1f7a4d; --neg:#b3412e; --neutro:#8a867e; }}
@media (prefers-color-scheme: dark) {{ :root {{ --sfondo:#141413; --carta:#1e1d1b; --ink:#eceae4; --ink2:#b4b0a7;
  --ink3:#8a867e; --riga:#34322e; --serie:#6b9ff0; --pos:#5cc08c; --neg:#ec8a73; }} }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--sfondo); color:var(--ink); font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }}
main {{ max-width:980px; margin:0 auto; padding:24px 16px 48px; }}
h1 {{ font-size:24px; margin:0 0 4px; }} h2 {{ font-size:18px; margin:32px 0 8px; }}
.sotto {{ color:var(--ink2); margin:0 0 16px; }}
.avviso {{ background:var(--carta); border:1px solid var(--riga); border-left:4px solid var(--serie); padding:10px 14px; border-radius:6px; color:var(--ink2); }}
.stato {{ color:var(--ink2); font-size:14px; margin:12px 0 0; }}
.kpi {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin:20px 0; }}
.tile {{ background:var(--carta); border:1px solid var(--riga); border-radius:8px; padding:12px 14px; }}
.t-nome {{ color:var(--ink2); font-size:13px; }} .t-val {{ font-size:24px; font-weight:600; font-variant-numeric:tabular-nums; }}
.t-nota {{ color:var(--ink3); font-size:12px; }}
.grafico {{ background:var(--carta); border:1px solid var(--riga); border-radius:8px; padding:8px; }}
svg {{ width:100%; height:auto; display:block; }}
.griglia {{ stroke:var(--riga); stroke-width:1; }} .base {{ stroke:var(--ink3); stroke-dasharray:4 4; }}
.asse {{ fill:var(--ink3); font-size:12px; }}
.linea {{ fill:none; stroke:var(--serie); stroke-width:2; stroke-linejoin:round; }}
.punto .area {{ fill:transparent; }} .punto .segno {{ fill:var(--serie); stroke:var(--carta); stroke-width:2; }}
.punto:hover .segno, .punto:focus .segno {{ r:6; }} .punto:focus {{ outline:none; }}
.scorre {{ overflow-x:auto; background:var(--carta); border:1px solid var(--riga); border-radius:8px; }}
table {{ border-collapse:collapse; width:100%; font-size:14px; }}
th, td {{ padding:7px 10px; border-bottom:1px solid var(--riga); text-align:left; white-space:nowrap; }}
th {{ color:var(--ink2); font-weight:600; font-size:13px; }} tr:last-child td {{ border-bottom:none; }}
.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
.ruolo {{ color:var(--ink3); font-size:12px; margin-left:4px; }}
.esito.vinta {{ color:var(--pos); }} .esito.persa {{ color:var(--neg); }} .esito.annullata {{ color:var(--neutro); }}
.nota, .vuoto {{ color:var(--ink2); font-size:14px; }}
footer {{ margin-top:40px; color:var(--ink3); font-size:13px; }}
</style>
</head>
<body>
<main>
<h1>Giocatori come titoli: simulazione in paper</h1>
<p class="sotto">Stagione {stagione}. Puntate finte sul "giocatore segna", con Kelly su tutto il listone, partendo da 100 €.</p>
<div class="avviso"><strong>Le quote sono simulate.</strong> Vengono da un bookmaker finto che segue la stagione ma
reagisce alla forma più piano del modello, con il suo margine. Gli esiti invece sono veri: il conto dice quanto
rende il modello contro un mercato così, non che un bookmaker vero pagherebbe.</div>
<p class="stato">Aggiornata {aggiornata}. {stato}</p>
<div class="kpi">{kpi}</div>
<h2>Saldo dopo ogni giornata</h2>
<div class="grafico">{grafico}</div>
{aperta}
{ultima}
{giornate}
{qualita}
<footer>Le puntate si decidono la mattina del giorno della prima partita della giornata e si regolano con i voti
di fantacalcio.it: chi non entra in campo ha la puntata annullata. {kelly}, puntata minima 1 €.</footer>
</main>
</body>
</html>
"""


# --------------------------------------------------------------------------- comandi

def esegui(stagione: str, ora: pd.Timestamp | None = None, log: Callable = print) -> str:
    regola(stagione, log)
    stato = decidi(stagione, ora, log)
    pagina(stagione, stato, ora)
    return stato


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("comando", choices=["esegui", "stato", "pagina"])
    ap.add_argument("--stagione", default=config.CURRENT_SEASON)
    ap.add_argument("--log", action="store_true", help="scrive anche in data/titoli_vivo/log/")
    a = ap.parse_args(argv)
    pd.set_option("display.width", 160)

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
        elif a.comando == "pagina":
            log(f"[paper] pagina: {pagina(a.stagione)}")
        else:
            gior = _leggi(a.stagione, "giornate", COL_GIORNATE)
            log(f"[paper] saldo {saldo(gior):.2f} €")
            if len(gior):
                log(gior.to_string(index=False))
    except Exception:
        log_.exception(f"[paper] {a.comando} fallito")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
