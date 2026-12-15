"""Previsore e monitor (doc, sezioni 3.3-3.6).

tabella(stagione, priori) percorre la stagione giornata per giornata e, per ogni
giocatore dell'universo, registra ciò che si sa *prima* della giornata:

- p_play: probabilità di entrare in campo (media mobile esponenziale delle
  presenze, partendo dalla quota di presenze della stagione prima);
- a, b: parametri della Gamma a posteriori del tasso;
- p: probabilità di segnare se entra in campo, eq. (5) del documento;
- p_lo: la stessa probabilità con il tasso al quantile ALPHA_PRUDENTE della
  posteriori, per il vantaggio prudente;

e, dopo la giornata, la posizione u nella distribuzione prevista a inizio
stagione (eq. 7, trasformata integrale randomizzata).

Per le quote sintetiche (modulo mercato) registra anche due probabilità che il
previsore non usa:
- p_stat: la priori senza aggiornamenti (un mercato che non segue la stagione);
- p_or: la posteriori con tutta la stagione tranne la partita stessa (un mercato
  che sa più di noi).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import gamma as gamma_dist
from scipy.stats import nbinom

from fantarepo.titoli import dati, tasso


LAMBDA_PART = 0.6         # peso del passato nella media mobile delle presenze
ALPHA_PRUDENTE = 0.3      # quantile del tasso per la probabilità prudente
P_PLAY_NUOVO = 0.3        # partecipazione iniziale di chi non ha storia
P_PLAY_MIN = 0.02         # sotto questa soglia il giocatore non entra nella tabella


def scala(ctx: pd.DataFrame) -> pd.Series:
    """Gol attesi medi della lega fino a ogni giornata compresa (indice: giornata).

    Normalizzare per questa media toglie il livello del Dixon-Coles, che cambia da
    una stagione all'altra (1,40 gol attesi a squadra nel 2022-23 contro 1,28 reali),
    e usa solo previsioni già disponibili alla giornata.
    """
    g = ctx.groupby("matchday")["mu"].agg(["sum", "size"]).sort_index()
    return g["sum"].cumsum() / g["size"].cumsum()


def esposizioni(pres: pd.DataFrame, ctx: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge a ogni presenza l'esposizione w della partita."""
    j = pres.merge(ctx[["matchday", "team", "mu"]], on=["matchday", "team"], how="left")
    j["w"] = (j["mu"] / j["matchday"].map(scala(ctx))).fillna(1.0)
    return j


def totali(stagione: str) -> tuple:
    """Gol ed esposizione stagionali per giocatore (per la stima della priori)."""
    pres = dati.presenze(stagione)
    pres = esposizioni(pres[pres["role"].isin(dati.RUOLI)], dati.contesto(stagione))
    g = pres.groupby("id")
    return g["goals"].sum(), g["w"].sum()


def _pit(S, E, a0, b0, V):
    """u = F(S−1) + V [F(S) − F(S−1)], F binomiale negativa della priori con esposizione E."""
    pr = b0 / (b0 + E)
    hi = nbinom.cdf(S, a0, pr)
    lo = np.where(S > 0, nbinom.cdf(S - 1, a0, pr), 0.0)
    return lo + V * (hi - lo)


def tabella(stagione: str, priori: tasso.Priori, delta: float = 1.0, seme: int = 0,
            prossima: pd.DataFrame | None = None) -> pd.DataFrame:
    """Una riga per giocatore e giornata (vedi il docstring del modulo).

    prossima: il contesto (colonne di dati.contesto) della giornata dopo l'ultima con
    i voti, ancora da giocare. Se c'è, la tabella ha anche le sue righe, con quello che
    si sa prima: played False, u_dopo NaN, da_giocare True. Serve alla modalità dal vivo.
    """
    car = tasso.caratteri(stagione)
    ctx = dati.contesto(stagione)
    pres = dati.presenze(stagione)
    ultima = int(pres["matchday"].max())                # stagione in corso: fin dove ci sono i voti
    if prossima is not None:
        if not (prossima["matchday"] == ultima + 1).all():
            raise ValueError(f"prossima deve essere la giornata {ultima + 1}")
        ctx = pd.concat([ctx[ctx["matchday"] <= ultima], prossima[ctx.columns]], ignore_index=True)
    pres = esposizioni(pres[pres["role"].isin(dati.RUOLI)], ctx)
    rng = np.random.default_rng(seme)

    ids = car.index.to_numpy()
    pos = {i: k for k, i in enumerate(ids)}
    n = len(ids)
    a0, b0 = priori.parametri(car)
    a, b = a0.copy(), b0.copy()
    S, E = np.zeros(n), np.zeros(n)
    team = car["team"].to_numpy(object).copy()
    conosciuto = car["apps_prev"].to_numpy() > 0
    p_play = np.where(conosciuto, np.clip(car["quota_presenze_prev"].to_numpy(), 0.05, 0.9),
                      np.where(car["qt"].notna().to_numpy(), P_PLAY_NUOVO, 0.0))
    mu = {(r.matchday, r.team): (r.mu, r.mu_opp, r.opp, r.casa) for r in ctx.itertuples()}
    livello = scala(ctx)

    blocchi = []
    for t in range(1, ultima + 1 + (prossima is not None)):
        oggi = pres[(pres["matchday"] == t) & pres["id"].isin(pos)]
        k_oggi = oggi["id"].map(pos).to_numpy(int)
        giocato = np.zeros(n, bool)
        giocato[k_oggi] = True
        gol = np.zeros(n)
        gol[k_oggi] = oggi["goals"].to_numpy()
        team_t = team.copy()
        team_t[k_oggi] = oggi["team"].to_numpy()        # chi gioca, gioca per la sua squadra di oggi

        info = [mu.get((t, s)) for s in team_t]
        ok = np.array([x is not None for x in info])
        mu_t = np.array([x[0] if x else np.nan for x in info])
        w = mu_t / livello[t]
        p = tasso.psi(a, b, w)
        theta_q = gamma_dist.ppf(ALPHA_PRUDENTE, a, scale=1.0 / b)
        p_lo = 1.0 - np.exp(-theta_q * w)

        sel = ok & ((p_play >= P_PLAY_MIN) | giocato)
        blocchi.append(pd.DataFrame({
            "stagione": stagione, "matchday": t, "id": ids[sel],
            "name": car["name"].to_numpy()[sel], "role": car["role"].to_numpy()[sel],
            "team": team_t[sel], "opp": [info[k][2] for k in np.flatnonzero(sel)],
            "casa": [info[k][3] for k in np.flatnonzero(sel)],
            "mu": mu_t[sel], "mu_opp": [info[k][1] for k in np.flatnonzero(sel)],
            "w": w[sel], "a": a[sel], "b": b[sel], "a0": a0[sel], "b0": b0[sel],
            "p": p[sel], "p_lo": p_lo[sel], "p_play": p_play[sel],
            "played": giocato[sel], "goals": gol[sel], "S_prima": S[sel], "E_prima": E[sel],
        }))

        # aggiornamento dopo la giornata
        a = np.where(giocato, delta * a + gol, a)
        b = np.where(giocato, delta * b + np.nan_to_num(w), b)
        S += gol
        E += np.where(giocato, np.nan_to_num(w), 0.0)
        p_play = LAMBDA_PART * p_play + (1 - LAMBDA_PART) * giocato
        team = team_t
        u = _pit(S, E, a0, b0, rng.uniform(size=n))
        blocchi[-1]["u_dopo"] = u[sel] if t <= ultima else np.nan

    tab = pd.concat(blocchi, ignore_index=True)
    tab["da_giocare"] = tab["matchday"] > ultima
    tab["segna"] = tab["played"] & (tab["goals"] >= 1)

    # probabilità per le quote sintetiche
    tab["p_stat"] = tasso.psi(tab["a0"], tab["b0"], tab["w"])
    tab["w_gioc"] = np.where(tab["played"], tab["w"], 0.0)
    tot = tab.groupby("id").agg(S_tot=("goals", "sum"), E_tot=("w_gioc", "sum"))
    tab = tab.join(tot, on="id")
    a_or = tab["a0"] + tab["S_tot"] - tab["goals"]
    b_or = tab["b0"] + tab["E_tot"] - tab["w_gioc"]
    tab["p_or"] = tasso.psi(a_or, b_or, tab["w"])
    return tab.drop(columns=["S_tot", "E_tot", "w_gioc"])


def gol_stagionali(riga_inizio: pd.Series, giornate: int = dati.GIORNATE) -> tuple:
    """Distribuzione dei gol stagionali prevista a inizio stagione: (media, mediana).

    Esposizione attesa = giornate × p_play × w della prima giornata; binomiale
    negativa della priori (eq. 6 con t = 0).
    """
    Ee = giornate * riga_inizio["p_play"] * riga_inizio["w"]
    a0, b0 = riga_inizio["a0"], riga_inizio["b0"]
    pr = b0 / (b0 + Ee)
    return a0 * Ee / b0, float(nbinom.median(a0, pr))
