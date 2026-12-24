"""Le puntate ottime con le quote di un bookmaker vero (Snai o un altro), per la giornata da giocare.

Quando decide una giornata, paper.py ne salva il listino: i titolari delle partite non ancora
iniziate con le probabilità del modello, i gol attesi delle due squadre e il combinatore
modello-mercato calibrato. Con le quote che si leggono sul bookmaker si rifà la stessa decisione
di paper.decidi_giornata (vantaggio prudente sopra la soglia, Kelly vincolato sugli scenari
della giornata, puntata minima), sul saldo vero del conto live invece che su quello in paper.

Il combinatore è calibrato su quote simulate con un margine del 3%. I bookmaker veri sul
marcatore ne tengono molto di più: sulla 17ª le probabilità implicite di BetRivers sono in
media il doppio di quelle simulate per gli stessi giocatori. Una quota vera, usata così com'è
nel combinatore, farebbe credere al mercato più di quanto dice. Per questo la quota vera si
riporta sulla scala delle quote simulate con la retta

    logit(1/o_vera) = a + b logit(1/o_simulata)

stimata su tutte le quote vere raccolte (The Odds API) per i titolari dei listini: è il
margine tipico di un bookmaker vero, che si toglie prima di combinare. Il guadagno invece si
calcola con la quota vera, quella che il bookmaker paga. Così il mercato conta per le differenze
fra un giocatore e l'altro, non per il suo margine; se Snai tiene un margine diverso da
BetRivers la correzione è un po' sbagliata, e si saprà solo con le giornate giocate.

Solo numpy, pandas e scipy: il servizio live lo importa alla prima richiesta.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

from fantarepo.titoli import mercato, portafoglio
from fantarepo.titoli.portafoglio import ParametriKelly

KP = ParametriKelly()
N_SCENARI = 2000                 # come paper.N_SCENARI
PUNTATA_MINIMA = 1.0             # come paper.PUNTATA_MINIMA
DEMARGINE = {"a": 0.31, "b": 0.73, "n": 0, "fonte": "17ª giornata, BetRivers (valore iniziale)"}
MIN_COPPIE = 100                 # sotto, la retta stimata sui dati è troppo incerta: vale DEMARGINE
QUOTA_LIMITE = 1000.0
COL_LISTINO = ["id", "nome", "ruolo", "squadra", "avversaria", "casa", "calcio_inizio",
               "mu", "mu_opp", "p", "p_lo", "p_gioca", "quota_simulata"]


# --------------------------------------------------------------------------- combinatore e margine

def combinatore_in_dict(c: mercato.Combinatore) -> dict:
    return {"k0": c.k0, "k1": c.k1, "w": c.w, "cov": np.asarray(c.cov, float).tolist()}


def combinatore(d: dict) -> mercato.Combinatore:
    return mercato.Combinatore(k0=float(d["k0"]), k1=float(d["k1"]), w=float(d["w"]),
                               cov=np.asarray(d["cov"], float))


def _lg(p):
    return logit(np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6))


def simulata(o_vera, dm: dict) -> np.ndarray:
    """La quota vera riportata sulla scala delle quote simulate (senza il margine in più)."""
    return 1.0 / expit((_lg(1.0 / np.asarray(o_vera, float)) - dm["a"]) / dm["b"])


def demargine(coppie: pd.DataFrame, fonte: str = "") -> dict:
    """La retta logit(1/o_vera) = a + b logit(1/o_simulata) sulle coppie (quota_simulata, quota_vera);
    con meno di MIN_COPPIE coppie vale DEMARGINE."""
    c = coppie.dropna(subset=["quota_simulata", "quota_vera"])
    c = c[(c["quota_simulata"] > 1) & (c["quota_vera"] > 1)]
    if len(c) < MIN_COPPIE:
        return dict(DEMARGINE)
    b, a = np.polyfit(_lg(1.0 / c["quota_simulata"]), _lg(1.0 / c["quota_vera"]), 1)
    if not 0.3 <= b <= 2.0:                  # una retta così vuol dire dati sbagliati, non un margine
        return dict(DEMARGINE)
    imp_s, imp_v = (1.0 / c["quota_simulata"]).mean(), (1.0 / c["quota_vera"]).mean()
    return {"a": round(float(a), 4), "b": round(float(b), 4), "n": int(len(c)), "fonte": fonte,
            "implicita_simulata": round(float(imp_s), 4), "implicita_vera": round(float(imp_v), 4)}


def valuta(righe: pd.DataFrame, quote, comb: mercato.Combinatore, dm: dict) -> pd.DataFrame:
    """p_mercato, p_comb, vantaggio e vantaggio prudente alla quota vera (righe con p, p_lo)."""
    o = np.asarray(quote, float)
    eq = simulata(o, dm)
    return pd.DataFrame({"p_mercato": comb.mercato(eq), "p_comb": comb.combina(righe["p"].to_numpy(float), eq),
                         "vantaggio": comb.combina(righe["p"].to_numpy(float), eq) * o - 1.0,
                         "vantaggio_prudente": comb.combina_prudente(righe["p_lo"].to_numpy(float), eq) * o - 1.0},
                        index=righe.index)


def quota_minima(p_lo: float, comb: mercato.Combinatore, dm: dict, e_min: float = KP.e_min) -> float | None:
    """La quota vera più bassa a cui il vantaggio prudente supera e_min; None se non ci arriva."""
    def f(o):
        return float(comb.combina_prudente(np.array([p_lo]), simulata(np.array([o]), dm))[0] * o - 1.0 - e_min)
    lo = max(KP.quota_min, 1.01)
    hi = min(KP.quota_max, QUOTA_LIMITE)
    if f(hi) <= 0:
        return None
    if f(lo) > 0:
        return lo
    return float(np.ceil(brentq(f, lo, hi, xtol=1e-4) * 100) / 100)


# --------------------------------------------------------------------------- Kelly

def kelly_giornata(cand: pd.DataFrame, W: float, rng: np.random.Generator, kp: ParametriKelly = KP,
                   n_scenari: int = N_SCENARI, minima: float = PUNTATA_MINIMA) -> tuple:
    """(frazioni, puntate in euro) di Kelly vincolato sugli scenari della giornata.
    cand: team, opp, casa, mu, mu_opp, p_c, p_play, o. Sotto la puntata minima la puntata è 0."""
    if not len(cand):
        return np.zeros(0), np.zeros(0)
    R = portafoglio.scenari(cand, n_scenari, rng)
    f = kp.c * portafoglio.kelly(R, np.full(len(cand), kp.cap_giocatore / kp.c), cand["team"].to_numpy(),
                                 kp.cap_squadra / kp.c, kp.cap_giornata / kp.c)
    s = np.round(f * W, 2)
    s[s < minima] = 0.0
    return f, s


# --------------------------------------------------------------------------- listino

def listino(oggi: pd.DataFrame, comb: mercato.Combinatore, giornata: int, kp: ParametriKelly = KP) -> dict:
    """Il listino della giornata da salvare alla decisione: i titolari delle partite non iniziate."""
    t = oggi[oggi["p_play"] >= kp.p_play_min]
    g = pd.DataFrame({"id": t["id"].astype(int), "nome": t["name"], "ruolo": t["role"], "squadra": t["team"],
                      "avversaria": t["opp"], "casa": t["casa"].astype(bool),
                      "calcio_inizio": pd.to_datetime(t["kickoff"], utc=True).map(
                          lambda x: x.isoformat() if pd.notna(x) else None),
                      "mu": t["mu"].round(4), "mu_opp": t["mu_opp"].round(4), "p": t["p"].round(5),
                      "p_lo": t["p_lo"].round(5), "p_gioca": t["p_play"].round(4),
                      "quota_simulata": t["o"]}, columns=COL_LISTINO)
    return {"giornata": int(giornata), "combinatore": combinatore_in_dict(comb),
            "giocatori": json.loads(g.to_json(orient="records", force_ascii=False))}


def leggi_listino(f: Path) -> dict | None:
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def con_quote_minime(lis: dict, dm: dict) -> dict:
    """Il listino per la pagina: la quota minima di ogni giocatore con il margine di adesso."""
    comb = combinatore(lis["combinatore"])
    out = dict(lis, demargine=dm, giocatori=[])
    for g in lis["giocatori"]:
        out["giocatori"].append(dict(g, quota_minima=quota_minima(g["p_lo"], comb, dm)))
    return out


# --------------------------------------------------------------------------- puntate ottime

def ottimizza(lis: dict, quote: dict, saldo: float, ora: pd.Timestamp | None = None,
              seme: int = 0, kp: ParametriKelly = KP) -> dict:
    """Le puntate ottime sul saldo con le quote vere {id: quota} di alcuni giocatori del listino.

    Come paper.decidi_giornata: fuori le partite iniziate, candidati i titolari con vantaggio
    prudente sopra kp.e_min e quota nei limiti (al più kp.max_scommesse), Kelly vincolato sugli
    scenari della giornata con i tetti per giocatore, squadra e giornata, puntata minima.
    """
    ora = ora if ora is not None else pd.Timestamp.now(tz="UTC")
    comb = combinatore(lis["combinatore"])
    dm = lis.get("demargine") or DEMARGINE
    q = {int(k): float(v) for k, v in quote.items()}
    tutti = pd.DataFrame(lis["giocatori"], columns=COL_LISTINO)
    tutti["id"] = tutti["id"].astype(int)
    ko = pd.to_datetime(tutti["calcio_inizio"], utc=True)
    iniziati = set(tutti.loc[ko.notna() & (ko <= ora), "id"])
    g = tutti[tutti["id"].isin(list(q)) & ~tutti["id"].isin(iniziati)].copy()
    g["quota"] = g["id"].map(q)
    g = g.join(valuta(g, g["quota"], comb, dm)) if len(g) else g.assign(
        p_mercato=0.0, p_comb=0.0, vantaggio=0.0, vantaggio_prudente=0.0)
    dentro = (g["vantaggio_prudente"] > kp.e_min) & g["quota"].between(kp.quota_min, kp.quota_max)
    cand = g[dentro].nlargest(kp.max_scommesse, "vantaggio_prudente").reset_index(drop=True)
    cand = cand.assign(team=cand["squadra"], opp=cand["avversaria"], p_c=cand["p_comb"], p_play=cand["p_gioca"],
                       o=cand["quota"])
    f, s = kelly_giornata(cand, saldo, np.random.default_rng([seme, 3, int(lis["giornata"])]), kp)
    cand["kelly"], cand["puntata"] = f, s
    cand["utile_atteso"] = cand["puntata"] * cand["p_gioca"] * cand["vantaggio"]

    def num(x, n):
        return round(float(x), n)
    righe = [{"id": int(r.id), "nome": r.nome, "squadra": r.squadra, "avversaria": r.avversaria,
              "casa": bool(r.casa), "calcio_inizio": r.calcio_inizio, "quota": float(r.quota),
              "p_gioca": num(r.p_gioca, 4), "p": num(r.p, 4), "p_mercato": num(r.p_mercato, 4),
              "p_comb": num(r.p_comb, 4), "vantaggio": num(r.vantaggio, 4),
              "vantaggio_prudente": num(r.vantaggio_prudente, 4), "kelly": num(r.kelly, 5),
              "puntata": float(r.puntata), "utile_atteso": num(r.utile_atteso, 4)} for r in cand.itertuples()]
    scartate = [{"id": int(r.id), "nome": r.nome, "quota": float(r.quota),
                 "vantaggio_prudente": num(r.vantaggio_prudente, 4)} for r in g[~dentro].itertuples()]
    giocate = [r for r in righe if r["puntata"] > 0]
    return {"giornata": int(lis["giornata"]), "saldo": round(float(saldo), 2), "demargine": dm,
            "puntate": righe, "scartate": scartate,
            "iniziate": sorted(i for i in q if i in iniziati),
            "sconosciuti": sorted(i for i in q if i not in set(tutti["id"])),
            "puntato": round(sum(r["puntata"] for r in giocate), 2),
            "utile_atteso": round(sum(r["utile_atteso"] for r in giocate), 4)}
