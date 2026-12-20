"""Quote vere da odds-api.io: lettura, abbinamento al listone, chiave mai nei messaggi.

Nessuna chiamata vera: una sessione finta risponde con il formato della documentazione.
"""

import gzip
import json

import pandas as pd
import pytest
import requests

from fantarepo.titoli import quote_vere as qv

LISTONE = pd.DataFrame({
    "id": [1, 2, 3, 4, 5, 6, 7],
    "role": ["A", "A", "C", "C", "A", "D", "A"],
    "name": ["Lautaro", "Thuram M.", "Pellegrini Lo.", "Pellegrini Lu.", "Kolo Muani", "Carlos Augusto", "Dovbyk"],
    "team": ["Inter", "Inter", "Roma", "Roma", "Juventus", "Inter", "Roma"],
    "qt": [30, 25, 15, 8, 20, 10, 22],
})

EVENTO = {
    "id": 101, "home": "Inter Milan", "away": "AS Roma", "date": "2026-12-27T19:45:00Z", "status": "pending",
    "bookmakers": {
        "Snai IT": [
            {"name": "ML", "odds": [{"home": "1.80", "draw": "3.60", "away": "4.50"}]},
            {"name": "Anytime Goalscorer", "updatedAt": "2026-12-26T10:00:00Z", "odds": [
                {"label": "Lautaro Martinez", "hdp": 0.5, "over": "2.10"},
                {"label": "Marcus Thuram", "hdp": 0.5, "over": "2.60", "under": "1.45"},
                {"label": "Lorenzo Pellegrini", "hdp": 0.5, "over": "4.75"},
                {"label": "Artem Dovbyk", "yes": "2.90"},
                {"label": "Senza Quota", "hdp": 0.5},
            ]},
        ],
        "Betfair Exchange": [
            {"name": "Anytime Goalscorer incl. Substitute", "odds": [{"label": "Lautaro Martinez", "hdp": 0.5, "over": 2.2}]},
        ],
    },
}


def test_righe_marcatore_legge_le_quote_del_si():
    t = qv.righe_marcatore(EVENTO)
    assert len(t) == 5                                    # niente ML, niente giocatore senza quota
    assert set(t["mercato"]) == set(qv.MERCATI)
    r = t.set_index(["bookmaker", "giocatore"])
    assert r.loc[("Snai IT", "Marcus Thuram"), "quota"] == 2.60       # il sì, non il no
    assert r.loc[("Snai IT", "Artem Dovbyk"), "campo"] == "yes"
    assert r.loc[("Betfair Exchange", "Lautaro Martinez"), "quota"] == 2.2
    assert qv.righe_marcatore({}).empty


def test_squadre_del_bookmaker():
    sq = sorted(LISTONE["team"].unique()) + ["Milan", "Como", "Napoli"]
    assert qv.squadra_listone("Inter Milan", sq) == "Inter"
    assert qv.squadra_listone("AC Milan", sq) == "Milan"
    assert qv.squadra_listone("Internazionale", sq) == "Inter"
    assert qv.squadra_listone("AS Roma", sq) == "Roma"
    assert qv.squadra_listone("Como 1907", sq) == "Como"
    assert qv.squadra_listone("SSC Napoli", sq) == "Napoli"
    assert qv.squadra_listone("Real Madrid", sq) is None


def test_abbina_giocatore_con_iniziali_e_nomi_composti():
    assert qv.abbina_giocatore("Lautaro Martinez", LISTONE) == 1
    assert qv.abbina_giocatore("Marcus Thuram", LISTONE) == 2
    assert qv.abbina_giocatore("Lorenzo Pellegrini", LISTONE) == 3      # Lo. e non Lu.
    assert qv.abbina_giocatore("Pellegrini, Lucas", LISTONE) == 4
    assert qv.abbina_giocatore("Randal Kolo Muani", LISTONE) == 5
    assert qv.abbina_giocatore("Carlos Augusto", LISTONE) == 6
    assert qv.abbina_giocatore("Pellegrini", LISTONE) is None           # due Pellegrini: nel dubbio niente
    assert qv.abbina_giocatore("Kylian Mbappé", LISTONE) is None


def test_abbina_cerca_prima_nelle_due_squadre():
    t = qv.abbina(qv.righe_marcatore(EVENTO), LISTONE)
    assert t["id"].notna().all()
    assert not t["fuori_squadra"].any()
    assert t.loc[t["giocatore"] == "Artem Dovbyk", "team"].iloc[0] == "Roma"


class Risposta:
    def __init__(self, stato, corpo, intestazioni=None):
        self.status_code, self._corpo, self.headers = stato, corpo, intestazioni or {}
        self.text = json.dumps(corpo)

    def json(self):
        return self._corpo


class Sessione:
    """Risponde come odds-api.io e si segna le chiamate."""

    def __init__(self):
        self.chiamate = []

    def get(self, url, params=None, timeout=None):
        self.chiamate.append((url, dict(params or {})))
        p = url.replace(qv.BASE, "")
        if p == "/leagues":
            return Risposta(200, [{"name": "Italy - Serie A", "slug": "italy-serie-a", "eventsCount": 10}])
        if p == "/bookmakers/selected":
            return Risposta(200, {"bookmakers": ["Snai IT", "Betfair Exchange"]})
        if p == "/events":
            return Risposta(200, [{k: v for k, v in EVENTO.items() if k != "bookmakers"}])
        if p == "/odds/multi":
            return Risposta(200, [EVENTO], {"x-ratelimit-remaining": "4990"})
        return Risposta(404, {"error": "Not found"})

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_la_chiave_non_esce_negli_errori(monkeypatch):
    monkeypatch.setattr(qv.config, "ODDS_API_IO_KEY", "SEGRETO123")

    class Rotta:
        def get(self, url, params=None, timeout=None):
            raise requests.ConnectionError(f"Max retries exceeded with url: /v3/odds?apiKey={params['apiKey']}")

    with pytest.raises(qv.ErroreQuote) as e:
        qv.chiama("/odds", Rotta(), eventId=1)
    assert "SEGRETO123" not in str(e.value) and "***" in str(e.value)

    class Rifiuta:
        def get(self, url, params=None, timeout=None):
            return Risposta(401, {"error": f"Invalid API key SEGRETO123"})

    with pytest.raises(qv.ErroreQuote) as e:
        qv.chiama("/odds", Rifiuta(), eventId=1)
    assert "401" in str(e.value) and "SEGRETO123" not in str(e.value)


def test_senza_chiave_si_ferma_prima_di_chiamare(monkeypatch):
    monkeypatch.setattr(qv.config, "ODDS_API_IO_KEY", "")
    s = Sessione()
    with pytest.raises(qv.ErroreQuote, match="ODDS_API_IO_KEY"):
        qv.chiama("/events", s)
    assert s.chiamate == []


def test_prova_salva_il_grezzo_e_abbina(tmp_path, monkeypatch):
    monkeypatch.setattr(qv.config, "ODDS_API_IO_KEY", "SEGRETO123")
    monkeypatch.setattr(qv.vivo, "RADICE", tmp_path)
    monkeypatch.setattr(qv.dati, "quotazioni", lambda stagione: LISTONE)
    s = Sessione()
    monkeypatch.setattr(qv.requests, "Session", lambda: s)
    righe = []
    tab = qv.prova("2026-27", [], log=righe.append)
    assert len(tab) == 5 and tab["id"].notna().all()
    multi = [p for u, p in s.chiamate if u.endswith("/odds/multi")][0]
    assert multi["bookmakers"] == "Snai IT,Betfair Exchange" and multi["eventIds"] == "101"
    assert multi["markets"] == ",".join(qv.MERCATI)
    grezzi = list((tmp_path / "2026-27" / "quote_vere" / "prove").glob("*.json.gz"))
    assert len(grezzi) == 1
    with gzip.open(grezzi[0], "rt", encoding="utf-8") as fh:
        assert json.load(fh)[0]["id"] == 101
    assert (tmp_path / "2026-27" / "quote_vere" / "prove.csv").exists()
    testo = "\n".join(righe)
    assert "Abbinati al listone: 100%" in testo and "SEGRETO123" not in testo
