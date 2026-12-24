"""Puntate ottime alle quote di un bookmaker vero: margine, quota minima, Kelly sul saldo vero."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from fantarepo.titoli import mercato, ottimo

ORA = pd.Timestamp("2027-01-02 10:00", tz="UTC")
COMB = {"k0": 0.0, "k1": 1.0, "w": 0.8, "cov": [[0.004, 0.001], [0.001, 0.002]]}
DM = {"a": 0.3, "b": 0.75, "n": 300, "fonte": "prova"}


def _g(i, nome, squadra, avv, casa, p, inizio="2027-01-02T14:00:00+00:00", mu=1.6, mu_opp=1.1, p_gioca=1.0):
    return {"id": i, "nome": nome, "ruolo": "A", "squadra": squadra, "avversaria": avv, "casa": casa,
            "calcio_inizio": inizio, "mu": mu, "mu_opp": mu_opp, "p": p, "p_lo": p * 0.92, "p_gioca": p_gioca,
            "quota_simulata": round(1 / p, 2)}


LISTINO = {"giornata": 17, "combinatore": COMB, "demargine": DM, "giocatori": [
    _g(1, "Uno", "Inter", "Roma", True, 0.50), _g(2, "Due", "Inter", "Roma", True, 0.30),
    _g(3, "Tre", "Roma", "Inter", False, 0.35, mu=1.1, mu_opp=1.6),
    _g(4, "Quattro", "Lazio", "Milan", True, 0.40, inizio="2027-01-02T09:00:00+00:00")]}


def test_la_quota_vera_torna_sulla_scala_simulata():
    o_sim = np.array([1.5, 2.5, 6.0, 15.0])
    o_vera = 1 / expit(DM["a"] + DM["b"] * logit(1 / o_sim))
    assert np.allclose(ottimo.simulata(o_vera, DM), o_sim)
    # il margine pesa di più sulle quote lunghe: la vera è più bassa della simulata
    assert (o_vera < o_sim).all() and (o_vera / o_sim)[-1] < (o_vera / o_sim)[0]


def test_demargine_stima_la_retta_e_ripiega_con_pochi_dati():
    rng = np.random.default_rng(1)
    o_sim = np.exp(rng.uniform(np.log(1.4), np.log(20), 400))
    x = logit(1 / o_sim)
    o_vera = 1 / expit(0.31 + 0.73 * x + rng.normal(0, 0.05, len(x)))
    d = ottimo.demargine(pd.DataFrame({"quota_simulata": o_sim, "quota_vera": o_vera}), "prova")
    assert d["a"] == pytest.approx(0.31, abs=0.03) and d["b"] == pytest.approx(0.73, abs=0.02)
    assert d["n"] == 400 and d["fonte"] == "prova" and d["implicita_vera"] > d["implicita_simulata"]
    poche = pd.DataFrame({"quota_simulata": o_sim[:20], "quota_vera": o_vera[:20]})
    assert ottimo.demargine(poche) == ottimo.DEMARGINE


def test_quota_minima_e_la_soglia_del_vantaggio_prudente():
    comb = ottimo.combinatore(COMB)
    q = ottimo.quota_minima(0.3, comb, DM)
    assert q is not None

    def e_lo(o):
        return float(comb.combina_prudente(np.array([0.3]), ottimo.simulata(np.array([o]), DM))[0] * o - 1)
    assert e_lo(q) > 0 > e_lo(q - 0.02)
    assert ottimo.quota_minima(1e-5, comb, DM) is None            # non conviene a nessuna quota


def test_combinatore_va_e_torna_dal_json():
    c = mercato.Combinatore(k0=-0.1, k1=0.95, w=0.7, cov=np.array([[0.01, 0.0], [0.0, 0.02]]))
    d = ottimo.combinatore_in_dict(c)
    assert ottimo.combinatore(d).combina(0.3, 3.0) == pytest.approx(c.combina(0.3, 3.0))


def test_ottimizza_punta_solo_sopra_la_minima_e_nei_tetti():
    comb = ottimo.combinatore(COMB)
    alta = {1: 3.0, 2: 1.5, 3: 6.0, 4: 5.0, 99: 2.0}
    r = ottimo.ottimizza(LISTINO, alta, 200.0, ORA, seme=7)
    ids = {p["id"] for p in r["puntate"]}
    assert 4 not in ids and r["iniziate"] == [4] and r["sconosciuti"] == [99]
    assert {s["id"] for s in r["scartate"]} == {2}                 # 1,5 per uno che segna al 30%: sotto la minima
    assert ids == {1, 3}
    for p in r["puntate"]:
        assert p["vantaggio_prudente"] > 0 and p["quota"] >= ottimo.quota_minima(
            next(g for g in LISTINO["giocatori"] if g["id"] == p["id"])["p_lo"], comb, DM)
        assert p["puntata"] <= ottimo.KP.cap_giocatore * 200 + 0.01
    assert r["puntato"] <= ottimo.KP.cap_giornata * 200 + 0.01 and r["puntato"] > 0 and r["utile_atteso"] > 0
    # le stesse quote danno le stesse puntate; sotto la puntata minima la cifra è zero
    assert ottimo.ottimizza(LISTINO, alta, 200.0, ORA, seme=7)["puntate"] == r["puntate"]
    piccolo = ottimo.ottimizza(LISTINO, alta, 20.0, ORA, seme=7)
    assert all(p["puntata"] == 0 for p in piccolo["puntate"]) and piccolo["puntato"] == 0


def test_ottimizza_senza_vantaggio_non_punta():
    r = ottimo.ottimizza(LISTINO, {1: 1.6, 3: 2.0}, 100.0, ORA)
    assert r["puntate"] == [] and r["puntato"] == 0 and len(r["scartate"]) == 2
    r = ottimo.ottimizza(LISTINO, {4: 9.0}, 100.0, ORA)            # solo una partita già iniziata
    assert r["puntate"] == [] and r["scartate"] == [] and r["iniziate"] == [4]


def test_listino_dai_titolari_della_giornata():
    oggi = pd.DataFrame({"id": [1, 2], "name": ["Uno", "Panchina"], "role": ["A", "C"], "team": ["Inter", "Inter"],
                         "opp": ["Roma", "Roma"], "casa": [True, True],
                         "kickoff": pd.to_datetime(["2027-01-02 14:00", "2027-01-02 14:00"], utc=True),
                         "mu": [1.6, 1.6], "mu_opp": [1.1, 1.1], "p": [0.5, 0.2], "p_lo": [0.45, 0.15],
                         "p_play": [0.95, 0.3], "o": [2.1, 5.0]})
    lis = ottimo.listino(oggi, ottimo.combinatore(COMB), 17)
    assert lis["giornata"] == 17 and [g["id"] for g in lis["giocatori"]] == [1]
    g = lis["giocatori"][0]
    assert list(g) == ottimo.COL_LISTINO and g["calcio_inizio"].startswith("2027-01-02T14:00") and g["casa"] is True
    pag = ottimo.con_quote_minime(lis, DM)
    assert pag["demargine"] == DM and pag["giocatori"][0]["quota_minima"] > 1
