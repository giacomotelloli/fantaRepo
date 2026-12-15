"""Backtest di una stagione, giornata per giornata (doc, sezioni 5 e 7).

Per ogni scenario di mercato e seme del rumore delle quote si confrontano, sugli
stessi esiti reali e sulle stesse quote:

- kelly_pool:       Kelly vincolato sui giocatori del pool, rivisto ogni `ogni` giornate
- kelly_pool_fisso: lo stesso pool scelto alla prima giornata, mai rivisto
- kelly_listone:    Kelly vincolato su tutti i giocatori quotati
- recupero:         la regola a recupero delle perdite sui migliori marcatori previsti,
                    con un sottoconto per giocatore e stop ai gol previsti

Tutto ciò che decide la giornata t usa solo le giornate precedenti e la stagione
prima (calibrazione del mercato e peso w del modello).
"""

from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fantarepo.titoli import dati, mercato, portafoglio, previsore, tasso
from fantarepo.titoli.portafoglio import ParametriKelly

POLITICHE_KELLY = ("kelly_pool", "kelly_pool_fisso", "kelly_listone")
POLITICHE = POLITICHE_KELLY + ("recupero",)


@dataclass
class Impostazioni:
    stagione: str = "2023-24"
    budget: float = 1000.0
    n_scenari: int = 2000
    kelly: ParametriKelly = field(default_factory=ParametriKelly)
    dim_pool: int = 20
    ogni: int = 4                      # giornate fra due revisioni del pool
    n_recupero: int = 10               # giocatori della regola a recupero
    guadagno_recupero: float = 0.02    # g, frazione del sottoconto
    aggio: float = mercato.AGGIO
    puntata_minima: float = 0.0        # sotto questa cifra il bookmaker non accetta la puntata


@dataclass
class Preparato:
    tab: pd.DataFrame                  # stagione di prova
    tab_prec: pd.DataFrame             # stagione prima: serve a calibrare il mercato
    priori: tasso.Priori


def prepara(stagione: str) -> Preparato:
    """Priori stimata sulla stagione prima (con la storia di quella ancora prima)."""
    prec = dati.stagione_precedente(stagione)
    car = tasso.caratteri(prec)
    S, E = previsore.totali(prec)
    pr = tasso.stima_priori(car, S, E)
    return Preparato(previsore.tabella(stagione, pr), previsore.tabella(prec, pr), pr)


def _esito(puntata, o, giocato, segnato):
    return np.where(giocato, np.where(segnato, puntata * (o - 1.0), -puntata), 0.0)


def esegui(prep: Preparato, scenario: str, seme: int, imp: Impostazioni,
           esiti_simulati: bool = False) -> dict:
    """Una stagione. Ritorna registro delle puntate, traiettorie del budget e log del pool.

    Con esiti_simulati=True presenze e previsioni restano quelle reali, ma chi
    entra in campo segna con probabilità p_or (la posteriori con tutta la stagione
    tranne la partita): una stagione diversa per ogni seme, per misurare il rischio.
    """
    kp = imp.kelly
    tab = prep.tab.copy()
    if esiti_simulati:
        sim = np.random.default_rng(1000 * seme + 4)
        tab["segna"] = tab["played"].to_numpy() & (sim.uniform(size=len(tab)) < tab["p_or"].to_numpy())
        tab["goals"] = tab["segna"].astype(int)
    tab["o"] = mercato.quote(tab, scenario, 1000 * seme + 1, imp.aggio)
    prec = prep.tab_prec.copy()
    prec["o"] = mercato.quote(prec, scenario, 1000 * seme + 2, imp.aggio)
    allena_prec = prec[prec["o"].notna() & prec["played"]]
    rng = np.random.default_rng(1000 * seme + 3)

    W = {p: imp.budget for p in POLITICHE_KELLY}
    pool = {"kelly_pool": [], "kelly_pool_fisso": []}
    rec = None
    registro, traiettorie, pool_log = [], [], []

    for t in range(1, int(tab["matchday"].max()) + 1):     # stagione in corso: fin dove ci sono i voti
        tutti = tab[tab["matchday"] == t]
        oggi = tutti[tutti["o"].notna()].copy()
        allena = pd.concat([allena_prec,
                            tab[(tab["matchday"] < t) & tab["o"].notna() & tab["played"]]])
        comb = mercato.Combinatore().fit(allena["p"], allena["o"], allena["segna"])
        oggi["p_c"] = comb.combina(oggi["p"], oggi["o"])
        oggi["p_mkt"] = comb.mercato(oggi["o"])
        oggi["e"] = oggi["p_c"] * oggi["o"] - 1.0
        oggi["e_lo"] = comb.combina_prudente(oggi["p_lo"], oggi["o"]) * oggi["o"] - 1.0

        # --- pool: Γ = crescita attesa per scommessa × presenze attese che restano
        if (t - 1) % imp.ogni == 0:
            dis = mercato.Disaccordo().fit(allena["id"], allena["p"], allena["o"])
            el = oggi[oggi["p_play"] >= kp.p_play_min]
            g = portafoglio.crescita_attesa(el["p"], dis.media_di(el["id"]), dis.dev, comb, kp.c)
            gamma = pd.Series(g * el["p_play"].to_numpy() * (dati.GIORNATE + 1 - t),
                              index=el["id"].to_numpy())
            prima = set(pool["kelly_pool"])
            pool["kelly_pool"] = portafoglio.rivedi_pool(pool["kelly_pool"], gamma, imp.dim_pool)
            if t == 1:
                pool["kelly_pool_fisso"] = list(pool["kelly_pool"])
            u_prec = tab[(tab["matchday"] == t - 1) & tab["id"].isin(prima)]["u_dopo"]
            pool_log.append({"matchday": t, "entrati": len(set(pool["kelly_pool"]) - prima),
                             "usciti": len(prima - set(pool["kelly_pool"])),
                             "u_media_pool": float(u_prec.mean()) if len(u_prec) else np.nan,
                             "w_modello": comb.w})

        # --- regola a recupero: i migliori marcatori previsti alla prima giornata
        if t == 1:
            el = oggi[oggi["p_play"] >= kp.p_play_min].copy()
            prev = el.apply(previsore.gol_stagionali, axis=1, result_type="expand")
            el["media"], el["mediana"] = prev[0], prev[1]
            scelti = el.nlargest(imp.n_recupero, "media")
            rec = portafoglio.Recupero({i: max(1, int(m)) for i, m in zip(scelti["id"], scelti["mediana"])},
                                       imp.budget, imp.guadagno_recupero)

        # --- Kelly: scenari per i candidati di tutte le politiche
        cand = oggi[(oggi["p_play"] >= kp.p_play_min) & (oggi["e_lo"] > kp.e_min)
                    & oggi["o"].between(kp.quota_min, kp.quota_max)]
        nel_pool = set(pool["kelly_pool"]) | set(pool["kelly_pool_fisso"])
        cand = pd.concat([cand.nlargest(kp.max_scommesse, "e_lo"),
                          cand[cand["id"].isin(nel_pool)]]).drop_duplicates("id")
        cand = cand.reset_index(drop=True)
        R = portafoglio.scenari(cand, imp.n_scenari, rng) if len(cand) else np.zeros((0, 0))
        primi = set(cand.nlargest(kp.max_scommesse, "e_lo")["id"]) if len(cand) else set()

        for pol in POLITICHE_KELLY:
            if pol == "kelly_listone":
                ok = cand["id"].isin(primi).to_numpy()
            else:
                ok = cand["id"].isin(pool[pol]).to_numpy()
            sub = cand[ok]
            if len(sub):
                f = kp.c * portafoglio.kelly(R[:, ok], np.full(len(sub), kp.cap_giocatore / kp.c),
                                             sub["team"].to_numpy(), kp.cap_squadra / kp.c,
                                             kp.cap_giornata / kp.c)
                puntata = np.round(f * W[pol], 2)
                puntata[puntata < imp.puntata_minima] = 0.0    # Kelly non arrotonda per eccesso
                utile = _esito(puntata, sub["o"].to_numpy(), sub["played"].to_numpy(),
                               sub["segna"].to_numpy())
                for r, s, u in zip(sub.itertuples(), puntata, utile):
                    if s > 0:
                        registro.append((scenario, seme, pol, t, r.id, r.name, r.role, r.o, r.p,
                                         r.p_c, r.p_mkt, r.e, r.e_lo, s, r.played, r.segna, u))
                W[pol] += float(utile.sum())
            traiettorie.append((scenario, seme, pol, t, W[pol]))

        # --- regola a recupero
        for r in oggi[oggi["id"].isin(list(rec.obiettivi))].itertuples():
            s = round(rec.puntata(r.id, r.o), 2)
            if 0 < s < imp.puntata_minima:                   # chi recupera punta almeno il minimo
                s = imp.puntata_minima if rec.saldo[r.id] >= imp.puntata_minima else 0.0
            u = rec.regola(r.id, s, r.o, r.played, r.segna)
            if s > 0:
                registro.append((scenario, seme, "recupero", t, r.id, r.name, r.role, r.o, r.p,
                                 r.p_c, r.p_mkt, r.e, r.e_lo, s, r.played, r.segna, u))
        for r in tutti[tutti["id"].isin(list(rec.obiettivi))].itertuples():
            rec.conta_gol(r.id, r.goals)
        traiettorie.append((scenario, seme, "recupero", t, rec.totale))

    reg = pd.DataFrame(registro, columns=["scenario", "seme", "politica", "matchday", "id", "name",
                                          "role", "o", "p", "p_c", "p_mkt", "e", "e_lo", "puntata",
                                          "played", "segna", "utile"])
    traj = pd.DataFrame(traiettorie, columns=["scenario", "seme", "politica", "matchday", "W"])
    plog = pd.DataFrame(pool_log).assign(scenario=scenario, seme=seme)
    return {"registro": reg, "traiettorie": traj, "pool": plog}


# I processi figli ricevono prep e impostazioni una volta sola (initializer).
_PREP = _IMP = None


def _avvia(prep, imp):
    global _PREP, _IMP
    _PREP, _IMP = prep, imp
    warnings.filterwarnings("ignore")


def _una(arg):
    scenario, seme, simulati = arg
    return esegui(_PREP, scenario, seme, _IMP, esiti_simulati=simulati)


def esegui_molti(prep: Preparato, imp: Impostazioni, scenari, semi: int, esiti_simulati: bool,
                 processi: int = 1) -> dict:
    """Tutte le combinazioni scenario × seme, in parallelo se processi > 1; tabelle concatenate."""
    lavori = [(sc, s, esiti_simulati) for sc in scenari for s in range(semi)]
    if processi > 1:
        with ProcessPoolExecutor(processi, initializer=_avvia, initargs=(prep, imp)) as ex:
            uscite = list(ex.map(_una, lavori))
    else:
        uscite = [esegui(prep, sc, s, imp, esiti_simulati=sim) for sc, s, sim in lavori]
    return {k: pd.concat([u[k] for u in uscite], ignore_index=True)
            for k in ("registro", "traiettorie", "pool")}


def riassunto(traj: pd.DataFrame, reg: pd.DataFrame, budget: float) -> pd.DataFrame:
    """Per scenario e politica: distribuzione del budget finale sui semi e statistiche delle puntate."""
    fine = traj[traj["matchday"] == traj["matchday"].max()]

    def dd(g):
        w = np.concatenate([[budget], g.sort_values("matchday")["W"].to_numpy()])
        return float(np.min(w / np.maximum.accumulate(w) - 1.0))

    mdd = traj.groupby(["scenario", "politica", "seme"]).apply(dd).rename("max_dd").reset_index()
    per_seme = fine.merge(mdd, on=["scenario", "politica", "seme"])
    stat = reg.groupby(["scenario", "politica", "seme"]).agg(
        scommesse=("puntata", "size"), puntato=("puntata", "sum"), utile=("utile", "sum"),
        vinte=("segna", "sum"), giocate=("played", "sum")).reset_index()
    per_seme = per_seme.merge(stat, on=["scenario", "politica", "seme"], how="left").fillna(0)
    out = per_seme.groupby(["scenario", "politica"]).agg(
        W_mediana=("W", "median"), W_p10=("W", lambda s: s.quantile(0.1)),
        W_p90=("W", lambda s: s.quantile(0.9)), quota_in_perdita=("W", lambda s: (s < budget).mean()),
        max_dd_mediano=("max_dd", "median"), scommesse=("scommesse", "median"),
        puntato=("puntato", "median"), utile=("utile", "sum"), puntato_tot=("puntato", "sum"))
    out["rendimento_puntato"] = out["utile"] / out["puntato_tot"].replace(0, np.nan)
    return out.drop(columns=["utile", "puntato_tot"]).reset_index()


def diagnostica(tab: pd.DataFrame) -> dict:
    """Qualità delle previsioni sulle presenze: Brier e log-loss, posizione di fine stagione."""
    g = tab[tab["played"]]
    y = g["segna"].to_numpy(float)
    out = {}
    for nome, col in (("modello", "p"), ("priori", "p_stat"), ("oracolo", "p_or")):
        p = np.clip(g[col].to_numpy(), 1e-6, 1 - 1e-6)
        out[nome] = {"brier": float(np.mean((p - y) ** 2)),
                     "logloss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
                     "media": float(p.mean())}
    out["frequenza"] = float(y.mean())
    fin = tab[(tab["matchday"] == tab["matchday"].max()) & (tab["E_prima"] > 5)]
    out["pit_decili"] = np.histogram(fin["u_dopo"], bins=10, range=(0, 1))[0].tolist()
    out["pit_media"] = float(fin["u_dopo"].mean())
    return out
