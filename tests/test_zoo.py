"""Test del Forecast Zoo: segnali, punteggi, scelta delle partite, schema."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import poisson

from fantarepo.models import dixon_coles as dc
from fantarepo.zoo import forecasters as F
from fantarepo.zoo import scoring as SC
from fantarepo.zoo import signals as S
from fantarepo.zoo import store


# --------------------------------------------------------------------------- segnali

def test_segnali_dalla_matrice_coerenti_con_poisson():
    m = dc.score_matrix(1.6, 1.1, rho=0.0)
    s = S.from_score_matrix(m, 1.6, 1.1)
    assert sum(s["match_1x2"].values()) == pytest.approx(1)
    assert sum(s["match_score"].values()) == pytest.approx(1)
    # senza correzione rho le due squadre sono Poisson indipendenti
    p0h, p0a = poisson.pmf(0, 1.6), poisson.pmf(0, 1.1)
    assert s["match_btts"]["yes"] == pytest.approx((1 - p0h) * (1 - p0a), abs=1e-6)
    assert s["match_ou25"]["over"] == pytest.approx(1 - poisson.cdf(2, 2.7), abs=1e-6)


def test_esiti_osservati():
    r = S.realized(2, 1)
    assert r["match_1x2"] == {"1": 1.0}
    assert r["match_ou25"] == {"over": 1.0}
    assert r["match_btts"] == {"yes": 1.0}
    assert r["match_score"] == {"2-1": 1.0}
    assert S.realized(6, 0)["match_score"] == {"altro": 1.0}
    assert S.realized(0, 0)["match_1x2"] == {"X": 1.0}


def test_punteggi():
    perfetta = S.score("match_1x2", {"1": 1, "X": 0, "2": 0}, {"1": 1.0})
    assert perfetta["rps"] == 0 and perfetta["brier"] == 0 and perfetta["hit"] == 1
    # RPS: sbagliare "1" quando esce "X" costa meno che quando esce "2"
    a = S.score("match_1x2", {"1": 1, "X": 0, "2": 0}, {"X": 1.0})["rps"]
    b = S.score("match_1x2", {"1": 1, "X": 0, "2": 0}, {"2": 1.0})["rps"]
    assert a < b
    assert S.score("match_ou25", {"over": 0.7}, {"over": 0.0})["brier"] == pytest.approx(0.49)
    g = S.score("match_goals", {"home": 1.5, "away": 1.0}, {"home": 2.0, "away": 0.0})
    assert g["poisson"] == pytest.approx(-(poisson.logpmf(2, 1.5) + poisson.logpmf(0, 1.0)))
    assert S.skill(0.19, 0.23) == pytest.approx(1 - 0.19 / 0.23)


# --------------------------------------------------------------------------- previsione valida

def test_vale_l_ultima_prima_del_fischio_e_conta_quando_e_registrata():
    t0 = pd.Timestamp("2026-12-13 14:00", tz="UTC")
    ev = pd.DataFrame({"event_id": ["e"], "starts_at": [t0]})
    def riga(ore, p1, registrata):
        return [{"issued_at": t0 + pd.Timedelta(hours=ore), "event_id": "e", "signal_id": "match_1x2",
                 "outcome": o, "forecaster_id": "m", "value": v,
                 "recorded_at": t0 + pd.Timedelta(hours=registrata)}
                for o, v in zip("1X2", (p1, (1 - p1) / 2, (1 - p1) / 2))]
    fc = pd.DataFrame(riga(-48, 0.4, -48) + riga(-2, 0.6, -2) + riga(+1, 0.9, +1))
    out = pd.DataFrame({"event_id": ["e"], "signal_id": ["match_1x2"], "outcome": ["1"], "value": [1.0]})
    s = SC.score_frame(fc, out, ev)
    assert set(s["issued_at"]) == {t0 - pd.Timedelta(hours=2)}       # non quella dopo l'inizio
    assert s["live"].all()
    # la stessa previsione ricostruita dopo la partita non è "dal vivo"
    fc2 = pd.DataFrame(riga(-2, 0.6, +30))
    assert not SC.score_frame(fc2, out, ev)["live"].any()


def test_classifica_solo_sulle_partite_comuni():
    rows = []
    for e, fids in (("e1", ("a", "b")), ("e2", ("a",))):
        for f in fids:
            rows.append({"starts_at": pd.Timestamp("2026-01-01", tz="UTC"), "event_id": e,
                         "signal_id": "match_ou25", "forecaster_id": f, "metric": "brier",
                         "value": 0.2 if f == "a" else 0.25, "issued_at": pd.Timestamp("2026-01-01", tz="UTC"),
                         "live": True})
    lb = SC.leaderboard(pd.DataFrame(rows), reference="b")
    assert set(lb["n"]) == {1}
    assert lb.loc[lb["forecaster_id"] == "a", "skill"].iloc[0] == pytest.approx(0.2)


# --------------------------------------------------------------------------- tempi e id

def test_ora_delle_quote_pre_partita():
    # domenica -> venerdì alle 15 inglesi; mercoledì -> martedì
    assert F.market_pre_time("2026-12-13") == pd.Timestamp("2026-12-11 15:00", tz="UTC")
    assert F.market_pre_time("2026-12-16").day_name() == "Tuesday"
    assert F.event_id("2026-27", "Inter", "AC Milan") == "seriea:2026-27:inter-acmilan"


# --------------------------------------------------------------------------- partite da prevedere

def _campionato(started_md4: int):
    """8 squadre: tre stagioni passate e la corrente con giornate 1-3 giocate.
    Della giornata 4 `started_md4` partite sono già iniziate (senza risultato)."""
    rng = np.random.default_rng(3)
    teams = list("ABCDEFGH")
    rounds = []                               # metodo del cerchio
    t = teams[:]
    for _ in range(7):
        rounds.append([(t[i], t[-1 - i]) for i in range(4)])
        t = [t[0]] + [t[-1]] + t[1:-1]
    rounds += [[(a, h) for h, a in r] for r in rounds]
    rows = []
    for y, season in enumerate(("2023-24", "2024-25", "2025-26", "2026-27")):
        for k, rnd in enumerate(rounds):
            if season == "2026-27" and k >= 3:
                break
            for h, a in rnd:
                rows.append({"season": season, "date": pd.Timestamp(f"{2023 + y}-09-01") + pd.Timedelta(days=7 * k),
                             "home": h, "away": a, "hg": int(rng.poisson(1.4)), "ag": int(rng.poisson(1.1)),
                             "hst": 4.0, "ast": 3.0})
    matches = pd.DataFrame(rows)
    cal = pd.DataFrame([{"matchday": k + 1, "team1": h, "team2": a}
                        for k, rnd in enumerate(rounds) for h, a in rnd])
    now = pd.Timestamp("2026-09-25 12:00", tz="UTC")
    fx = pd.DataFrame([{"date": now.normalize().tz_localize(None), "home": h, "away": a,
                        "kickoff": now + pd.Timedelta(hours=-1 if i < started_md4 else 30),
                        "mkt_1": 0.4, "mkt_X": 0.3, "mkt_2": 0.3, "mkt_fonte": "media", "mkt_over25": 0.5}
                       for i, (h, a) in enumerate(rounds[3])])
    return matches, fx, cal, now


@pytest.mark.parametrize("started, attese", [(4, {5}), (1, {4, 5}), (0, {4})])
def test_giornate_da_prevedere(started, attese):
    matches, fx, cal, now = _campionato(started)
    ev, fc = F.upcoming_frames(matches, fx, cal, "2026-27", now=now, log=lambda *a: None)
    assert set(ev["round"]) == attese
    assert (ev.loc[ev["round"] == 4, "starts_at"] > now).all()
    assert {"dixon_coles", "climatology"} <= set(fc["forecaster_id"])
    assert (fc.groupby(["event_id", "forecaster_id"])["issued_at"].nunique() == 1).all()


# --------------------------------------------------------------------------- schema

def test_schema_separa_timescale_e_fallback():
    st = store._statements(store.SCHEMA_FILE.read_text(encoding="utf-8"))
    tags = {}
    for tag, s in st:
        tags.setdefault(tag, []).append(s)
    solo_ts = ("create_hypertable", "timescaledb", "add_continuous_aggregate_policy")
    assert all(any(k in s for k in solo_ts) for s in tags["timescale"])
    assert not any("create_hypertable" in s or "time_bucket" in s for s in tags[None])
    assert any("date_trunc" in s for s in tags["fallback"])
    assert any("CREATE TABLE IF NOT EXISTS zoo.forecast" in s for s in tags[None])


# --------------------------------------------------------------------------- pianificatore

def test_prossimo_orario():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from fantarepo.zoo.pipeline import _next_time
    tz = ZoneInfo("Europe/Rome")
    orari = ["09:30", "20:15"]
    assert _next_time(orari, datetime(2026, 12, 7, 10, 0, tzinfo=tz)) == datetime(2026, 12, 7, 20, 15, tzinfo=tz)
    assert _next_time(orari, datetime(2026, 12, 7, 21, 0, tzinfo=tz)) == datetime(2026, 12, 8, 9, 30, tzinfo=tz)
    # esattamente all'orario: la prossima è quella dopo, non la stessa
    assert _next_time(orari, datetime(2026, 12, 7, 9, 30, tzinfo=tz)) == datetime(2026, 12, 7, 20, 15, tzinfo=tz)
