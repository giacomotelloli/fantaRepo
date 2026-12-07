"""Test del modello 1/X/2 v2, dei dati football-data e del confronto.

I campionati qui sono costruiti a mano per verificare la logica (nessuna
sbirciata al futuro, prior, metriche): i numeri veri sono nel README.
"""

import numpy as np
import pandas as pd
import pytest

from fantarepo.datasets import football_data as fd
from fantarepo.models import confronto as C
from fantarepo.models import dixon_coles as dc
from fantarepo.models.match_outcome import outcome_probs as old_outcome_probs


def lega(n_turni=30, seed=0, forti=("A",), deboli=("D",)):
    """Campionato a 4 squadre, un turno a settimana, gol di Poisson."""
    rng = np.random.default_rng(seed)
    teams = ["A", "B", "C", "D"]
    att = {t: (0.5 if t in forti else -0.4 if t in deboli else 0.0) for t in teams}
    rows, day = [], pd.Timestamp("2020-01-05")
    for k in range(n_turni):
        rng.shuffle(teams)
        for h, a in ((teams[0], teams[1]), (teams[2], teams[3])):
            lh, la = np.exp(0.25 + 0.2 + att[h] - att[a] / 2), np.exp(0.25 + att[a] - att[h] / 2)
            hg, ag = rng.poisson(lh), rng.poisson(la)
            rows.append({"season": "2019-20", "date": day, "home": h, "away": a,
                         "hg": hg, "ag": ag, "hst": hg * 3 + 1, "ast": ag * 3 + 1,
                         "mkt_1": 0.45, "mkt_X": 0.27, "mkt_2": 0.28, "mkt_fonte": "test"})
        day += pd.Timedelta(days=7)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ probabilità

def test_probabilita_sommano_a_uno_e_rho_zero_come_il_vecchio_modello():
    p1, px, p2, m = dc.outcome_probs(1.6, 1.1, rho=0.0)
    assert abs(p1 + px + p2 - 1) < 1e-12 and abs(m.sum() - 1) < 1e-12
    o1, ox, o2, _ = old_outcome_probs(1.6, 1.1)
    assert max(abs(p1 - o1), abs(px - ox), abs(p2 - o2)) < 1e-4


def test_rho_negativo_alza_i_pareggi_bassi():
    _, px0, _, m0 = dc.outcome_probs(1.3, 1.0, rho=0.0)
    _, px1, _, m1 = dc.outcome_probs(1.3, 1.0, rho=-0.1)
    assert m1[0, 0] > m0[0, 0] and m1[1, 1] > m0[1, 1]
    assert m1[1, 0] < m0[1, 0] and m1[0, 1] < m0[0, 1]
    assert px1 > px0


# ------------------------------------------------------------------ stima

def test_la_squadra_forte_ha_attacco_piu_alto():
    m = dc.DixonColes(dc.DCParams(w_goals=1.0)).fit(lega(60))
    r = m.ratings()
    assert r.loc["A", "attacco"] > r.loc["B", "attacco"] > r.loc["D", "attacco"]
    p = m.predict_match("A", "D")
    assert p["p1"] > p["p2"]


def test_nessuna_sbirciata_al_futuro():
    """La previsione di una partita non cambia se si altera il suo risultato
    o quello delle partite successive."""
    df = lega(30)
    d0 = df["date"].iloc[40]
    a = dc.walk_forward(df, d0, d0 + pd.Timedelta(days=1))
    falsato = df.copy()
    futuro = falsato["date"] >= d0
    falsato.loc[futuro, "hg"] = 9
    falsato.loc[futuro, "hst"] = 30
    b = dc.walk_forward(falsato, d0, d0 + pd.Timedelta(days=1))
    assert np.allclose(a[["p1", "pX", "p2"]].to_numpy(), b[["p1", "pX", "p2"]].to_numpy())


def test_neopromossa_parte_dal_prior_sotto_la_media():
    df = lega(40)
    m = dc.DixonColes(dc.DCParams(promoted=-0.3)).fit(df, teams=["Neo"])
    r = m.ratings()
    assert r.loc["Neo", "attacco"] == pytest.approx(-0.3)
    assert r.loc["Neo", "difesa"] == pytest.approx(-0.3)
    lh, la = m.lambdas("B", "Neo")
    lh2, la2 = m.lambdas("B", "C")
    assert lh > lh2 and la < la2


def test_stretch_non_sposta_il_livello_medio_dei_gol():
    df = lega(50)
    base = dc.DixonColes(dc.DCParams(stretch=1.0)).fit(df)
    largo = dc.DixonColes(dc.DCParams(stretch=1.4)).fit(df)
    teams = base.teams
    def media(m):
        return np.mean([np.log(m.lambdas(h, a)[0]) for h in teams for a in teams if h != a])
    assert media(base) == pytest.approx(media(largo), abs=0.02)
    # ma le differenze sono più ampie
    assert largo.predict_match("A", "D")["p1"] > base.predict_match("A", "D")["p1"]


def test_previsione_di_giornata_giocata_usa_i_dati_del_giorno_prima():
    df = lega(30)
    cal = pd.DataFrame({"matchday": [1, 1], "team1": df["home"].iloc[[50, 51]].tolist(),
                        "team2": df["away"].iloc[[50, 51]].tolist()})
    out = dc.MatchdayPredictor(df).predict_matchday(cal, 1, season="2019-20")
    giorno = df["date"].iloc[50]
    # se la coppia si ripete nella stagione si prende la prima occorrenza
    prima = df[(df.home == cal.team1[0]) & (df.away == cal.team2[0])]["date"].min()
    assert out["Dati fino al"].iloc[0] == (prima - pd.Timedelta(days=1)).date()
    assert out["Risultato"].notna().all()
    assert giorno >= prima


# ------------------------------------------------------------------ dati e metriche

def test_codici_stagione():
    assert fd.season_code("2025-26") == "2526"
    assert fd.season_label("0506") == "2005-06"
    assert fd.all_seasons("2007-08") == ["2005-06", "2006-07", "2007-08"]


def test_probabilita_implicite_senza_aggio_e_fonte_di_ripiego():
    d = pd.DataFrame({"AvgCH": [2.0, np.nan], "AvgCD": [3.5, np.nan], "AvgCA": [4.0, np.nan],
                      "PSCH": [9.0, 1.8], "PSCD": [9.0, 3.6], "PSCA": [9.0, 4.5]})
    p = fd._implied(d, fd.MARKET_SOURCES)
    assert p[["mkt_1", "mkt_X", "mkt_2"]].sum(axis=1).round(12).eq(1).all()
    inv = np.array([1 / 2.0, 1 / 3.5, 1 / 4.0])
    assert p.loc[0, "mkt_1"] == pytest.approx(inv[0] / inv.sum())
    assert p.loc[0, "mkt_fonte"] == "media chiusura"
    assert p.loc[1, "mkt_fonte"] == "Pinnacle chiusura"


def test_rps():
    res = np.array([0, 1, 2])
    perfetto = np.eye(3)
    assert C.scores(perfetto, res)["rps"].sum() == 0
    # previsione "1" sicura: sbagliare con X costa meno che con 2
    sicuro_1 = np.tile([1.0, 0.0, 0.0], (3, 1))
    s = C.scores(sicuro_1, res)["rps"].to_numpy()
    assert s[0] == 0 and s[1] == pytest.approx(0.5) and s[2] == pytest.approx(1.0)


def test_confronto_stesse_partite_per_tutti():
    df = lega(30)
    det = C.compare(df, df["date"].iloc[20], None)
    tab = C.summary(det)
    assert set(tab["modello"]) == {C.LABELS["dc"], C.LABELS["attuale"], C.LABELS["mercato"]}
    assert tab["partite"].nunique() == 1
    d = C.paired(det, "dc", "mercato")
    assert d["partite"] == len(det)
