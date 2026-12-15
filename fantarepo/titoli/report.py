"""Dati della pagina doc/titoli_backtest_<stagione>.html.

    python -m fantarepo.titoli.report --stagione 2023-24
    python -m fantarepo.titoli.report --stagione 2023-24 \
        --stagioni 2023-24,2024-25,2025-26,2026-27 --budget 100 --puntata-minima 1

Legge i risultati di `python -m fantarepo.titoli` (data/outputs/titoli/<stagione>/)
e riscrive il blocco <script id="dati" type="application/json"> della pagina. Con
--stagioni riscrive anche il blocco <script id="stagioni">: le stesse prove su più
stagioni, ognuna ripartendo da `budget` (cartelle <stagione>_budget<budget>/). Il
resto della pagina (grafici, testi) non viene toccato.
"""

from __future__ import annotations

import argparse
import json
from datetime import date

import numpy as np
import pandas as pd

from fantarepo import config
from fantarepo.titoli import backtest, dati, mercato, previsore
from fantarepo.titoli.__main__ import cartella

INIZIO = '<script id="dati" type="application/json">'
INIZIO_STAGIONI = '<script id="stagioni" type="application/json">'
# tre giornate vere per l'esempio dello schema di gestione (Kelly sul listone, esiti reali)
ESEMPIO = {"stagione": "2024-25", "mercato": "lento", "seme": 0, "giornate": (14, 15, 16)}
FINE = "</script>"


def _r(x, n=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def _previsioni(tab: pd.DataFrame, stagione: str) -> dict:
    g = tab[tab["played"]]
    y = g["segna"].to_numpy(float)
    prev = dati.presenze(dati.stagione_precedente(stagione))
    prev = prev[prev["role"].isin(dati.RUOLI)]
    freq_ruolo = prev.groupby("role")["goals"].apply(lambda s: (s >= 1).mean())
    colonne = {"ruolo": g["role"].map(freq_ruolo).to_numpy(), "priori": g["p_stat"].to_numpy(),
               "modello": g["p"].to_numpy(), "oracolo": g["p_or"].to_numpy()}

    def punteggi(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.mean((p - y) ** 2), -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    b0, l0 = punteggi(colonne["ruolo"])
    righe = []
    for nome, p in colonne.items():
        b, l = punteggi(p)
        righe.append({"nome": nome, "brier": _r(b, 5), "logloss": _r(l, 5),
                      "skill_brier": _r(1 - b / b0), "skill_logloss": _r(1 - l / l0),
                      "media": _r(p.mean())})
    dec = g.assign(d=pd.qcut(g["p"], 10, labels=False)).groupby("d").agg(
        p=("p", "mean"), freq=("segna", "mean"), n=("p", "size"))
    fin = tab[(tab["matchday"] == tab["matchday"].max()) & (tab["E_prima"] > 5)]
    pit = np.histogram(fin["u_dopo"], bins=10, range=(0, 1))[0]
    return {"punteggi": righe, "frequenza": _r(y.mean()), "presenze": int(len(y)),
            "calibrazione": [{"p": _r(r.p), "freq": _r(r.freq), "n": int(r.n)} for r in dec.itertuples()],
            "pit": [int(v) for v in pit], "pit_n": int(len(fin)), "pit_media": _r(fin["u_dopo"].mean(), 3)}


def _risultati(out_dir, esiti: str, budget: float) -> dict:
    ria = pd.read_csv(out_dir / f"riassunto_{esiti}.csv")
    traj = pd.read_parquet(out_dir / f"traiettorie_{esiti}.parquet")
    reg = pd.read_parquet(out_dir / f"registro_{esiti}.parquet")
    semi = int(traj["seme"].nunique())

    riass = {}
    for r in ria.itertuples():
        riass.setdefault(r.scenario, {})[r.politica] = {
            "mediana": _r(r.W_mediana, 1), "p10": _r(r.W_p10, 1), "p90": _r(r.W_p90, 1),
            "perdita": _r(r.quota_in_perdita, 3), "max_dd": _r(r.max_dd_mediano, 3),
            "scommesse": _r(r.scommesse, 1), "puntato": _r(r.puntato, 1),
            "rendimento": _r(r.rendimento_puntato, 3)}

    tr = {}
    q = traj.groupby(["scenario", "politica", "matchday"])["W"].quantile([0.1, 0.5, 0.9]).unstack()
    for (sc, pol), d in q.groupby(level=[0, 1]):
        d = d.droplevel([0, 1]).sort_index()
        tr.setdefault(sc, {})[pol] = {k: [budget] + [_r(v, 1) for v in d[c]]
                                      for k, c in (("p10", 0.1), ("mediana", 0.5), ("p90", 0.9))}

    gioc = reg[reg["played"]]
    sc_tab = (gioc.groupby(["scenario", "politica"])
              .agg(n=("p", "size"), p_c=("p_c", "mean"), impl=("o", lambda o: (1 / o).mean()),
                   freq=("segna", "mean")).reset_index())
    scommesse = [{"scenario": r.scenario, "politica": r.politica, "n": _r(r.n / semi, 1),
                  "p_c": _r(r.p_c), "impl": _r(r.impl), "freq": _r(r.freq)} for r in sc_tab.itertuples()]

    giocatori = []
    sel = reg[(reg["scenario"] == "lento") & (reg["politica"] == "kelly_listone")]
    if len(sel):
        gg = (sel.groupby(["name", "role"]).agg(n=("puntata", "size"), utile=("utile", "sum"),
                                               vinte=("segna", "sum")).reset_index())
        gg[["n", "utile", "vinte"]] = gg[["n", "utile", "vinte"]] / semi
        giocatori = [{"nome": r.name, "ruolo": r.role, "n": _r(r.n, 1), "vinte": _r(r.vinte, 1),
                      "utile": _r(r.utile, 0)} for r in gg.nlargest(10, "n").itertuples()]
    return {"semi": semi, "riassunto": riass, "traiettorie": tr, "scommesse": scommesse,
            "giocatori_lento": giocatori}


def raccogli(stagione: str) -> dict:
    out_dir = config.OUT_DIR / "titoli" / stagione
    imp = backtest.Impostazioni(stagione=stagione)
    prep = backtest.prepara(stagione)
    pool = pd.read_csv(out_dir / "pool_reali.csv")
    w = pool.groupby("scenario")["w_modello"].median()
    u = pool.groupby(["scenario", "matchday"])["u_media_pool"].median()
    monitor = {sc: [{"g": int(g), "u": _r(v, 3)} for g, v in d.droplevel(0).items() if not np.isnan(v)]
               for sc, d in u.groupby(level=0)}
    kp = imp.kelly
    return {
        "stagione": stagione,
        "generato": date.today().isoformat(),
        "priori": prep.priori.descrizione(),
        "impostazioni": {"budget": imp.budget, "c": kp.c, "cap_giocatore": kp.cap_giocatore,
                         "cap_squadra": kp.cap_squadra, "cap_giornata": kp.cap_giornata,
                         "p_play_min": kp.p_play_min, "dim_pool": imp.dim_pool, "ogni": imp.ogni,
                         "n_recupero": imp.n_recupero, "guadagno_recupero": imp.guadagno_recupero,
                         "aggio": mercato.AGGIO, "esponente": mercato.ESPONENTE,
                         "n_scenari": imp.n_scenari, "max_scommesse": kp.max_scommesse,
                         "alfa_prudente": previsore.ALPHA_PRUDENTE, "lambda_presenze": previsore.LAMBDA_PART},
        "mercati": {k: {"base": v[0], "sigma_giocatore": v[1], "sigma_partita": v[2]}
                    for k, v in mercato.SCENARI.items()},
        "previsioni": _previsioni(prep.tab, stagione),
        "peso_modello": {k: _r(v, 3) for k, v in w.items()},
        "monitor": monitor,
        "esiti": {e: _risultati(out_dir, e, imp.budget) for e in ("simulati", "reali")},
    }


def _quantili(v: pd.Series, budget: float) -> dict:
    return {"mediana": _r(v.median(), 1), "p10": _r(v.quantile(0.1), 1), "p90": _r(v.quantile(0.9), 1),
            "media": _r(v.mean(), 1), "perdita": _r((v < 0).mean() if budget == 0 else (v < budget).mean(), 3)}


def raccogli_stagioni(stagioni: list, budget: float, puntata_minima: float) -> dict:
    """Ogni stagione riparte da `budget`; il totale somma, seme per seme, il guadagno di ogni stagione."""
    voci, netti = [], {}
    for st in stagioni:
        out_dir = cartella(st, budget)
        prep = backtest.prepara(st)
        prev = _previsioni(prep.tab, st)
        pt = {r["nome"]: r for r in prev["punteggi"]}
        pool = pd.read_csv(out_dir / "pool_reali.csv")
        voce = {"stagione": st, "giornate": int(prep.tab["matchday"].max()),
                "previsioni": {"skill_modello": pt["modello"]["skill_brier"], "skill_priori": pt["priori"]["skill_brier"],
                               "skill_oracolo": pt["oracolo"]["skill_brier"], "media": pt["modello"]["media"],
                               "frequenza": prev["frequenza"], "presenze": prev["presenze"]},
                "peso": {k: _r(v, 3) for k, v in pool.groupby("scenario")["w_modello"].median().items()},
                "esiti": {}}
        for e in ("simulati", "reali"):
            traj = pd.read_parquet(out_dir / f"traiettorie_{e}.parquet")
            ria = pd.read_csv(out_dir / f"riassunto_{e}.csv")
            fine = traj[traj["matchday"] == traj["matchday"].max()]
            for r in fine.itertuples():
                netti.setdefault((e, r.scenario, r.politica), {}).setdefault(r.seme, 0.0)
                netti[(e, r.scenario, r.politica)][r.seme] += r.W - budget
            q = traj.groupby(["scenario", "politica", "matchday"])["W"].quantile([0.1, 0.5, 0.9]).unstack()
            tr = {}
            for (sc, pol), d in q.groupby(level=[0, 1]):
                d = d.droplevel([0, 1]).sort_index()
                tr.setdefault(sc, {})[pol] = {k: [budget] + [_r(v, 2) for v in d[c]]
                                              for k, c in (("p10", 0.1), ("mediana", 0.5), ("p90", 0.9))}
            fin = {}
            for r in ria.itertuples():
                fin.setdefault(r.scenario, {})[r.politica] = {
                    "mediana": _r(r.W_mediana, 2), "p10": _r(r.W_p10, 2), "p90": _r(r.W_p90, 2),
                    "perdita": _r(r.quota_in_perdita, 3), "max_dd": _r(r.max_dd_mediano, 3),
                    "scommesse": _r(r.scommesse, 1), "rendimento": _r(r.rendimento_puntato, 3)}
            voce["esiti"][e] = {"semi": int(traj["seme"].nunique()), "fine": fin, "traiettorie": tr}
        voci.append(voce)
    totale = {}
    for (e, sc, pol), per_seme in netti.items():
        totale.setdefault(e, {}).setdefault(sc, {})[pol] = _quantili(pd.Series(per_seme), 0)
    imp = backtest.Impostazioni()
    return {"generato": date.today().isoformat(), "budget": budget, "esempio": _esempio(stagioni, budget),
            "puntata_minima": puntata_minima, "c": imp.kelly.c,
            "stagioni": voci, "totale": totale}


def _esempio(stagioni: list, budget: float) -> dict | None:
    """Le puntate di Kelly sul listone in alcune giornate vere, con il budget prima e dopo."""
    st = ESEMPIO["stagione"]
    if st not in stagioni:
        return None
    d = cartella(st, budget)

    def filtro(x):
        return x[(x["scenario"] == ESEMPIO["mercato"]) & (x["seme"] == ESEMPIO["seme"])
                 & (x["politica"] == "kelly_listone")]

    reg = filtro(pd.read_parquet(d / "registro_reali.parquet"))
    w = filtro(pd.read_parquet(d / "traiettorie_reali.parquet")).set_index("matchday")["W"]
    giornate = []
    for g in ESEMPIO["giornate"]:
        q = reg[reg["matchday"] == g]
        giornate.append({"g": g, "prima": _r(w.get(g - 1, budget), 2), "dopo": _r(w[g], 2), "puntate": [
            {"nome": r.name, "ruolo": r.role, "quota": _r(r.o, 2), "p": _r(r.p_c, 3), "p_merc": _r(r.p_mkt, 3),
             "puntata": _r(r.puntata, 2), "giocato": bool(r.played), "segna": bool(r.segna), "utile": _r(r.utile, 2)}
            for r in q.itertuples()]})
    return {"stagione": st, "mercato": ESEMPIO["mercato"], "giornate": giornate}


def _sostituisci(testo: str, inizio: str, contenuto: dict) -> str:
    a = testo.index(inizio) + len(inizio)
    b = testo.index(FINE, a)
    js = json.dumps(contenuto, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return testo[:a] + js + testo[b:]


def scrivi(stagione: str, stagioni: list | None = None, budget: float = 100.0,
           puntata_minima: float = 1.0) -> None:
    pagina = config.ROOT / "doc" / f"titoli_backtest_{stagione.replace('-', '_')}.html"
    testo = _sostituisci(pagina.read_text(encoding="utf-8"), INIZIO, raccogli(stagione))
    if stagioni:
        testo = _sostituisci(testo, INIZIO_STAGIONI, raccogli_stagioni(stagioni, budget, puntata_minima))
    pagina.write_text(testo, encoding="utf-8", newline="\n")
    print(f"Aggiornata {pagina}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stagione", default="2023-24")
    ap.add_argument("--stagioni", default="", help="elenco separato da virgole, per la sezione su più stagioni")
    ap.add_argument("--budget", type=float, default=100.0, help="budget di ogni stagione nella sezione su più stagioni")
    ap.add_argument("--puntata-minima", type=float, default=1.0, help="quella usata nelle prove su più stagioni")
    a = ap.parse_args()
    scrivi(a.stagione, [x for x in a.stagioni.split(",") if x], a.budget, a.puntata_minima)
