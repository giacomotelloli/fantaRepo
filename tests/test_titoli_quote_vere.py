"""Quote vere da odds-api.io: lettura, abbinamento al listone, chiave mai nei messaggi.

Nessuna chiamata vera: una sessione finta risponde con il formato della documentazione.
"""

import gzip
import json

import pandas as pd
import pytest
import requests

from fantarepo.titoli import quote_vere as qv
from fantarepo.titoli import servizio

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
    monkeypatch.setattr(qv, "universo", lambda stagione: LISTONE)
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


# --------------------------------------------------------------------------- The Odds API

EVENTO_TOA = {
    "id": "abc123", "sport_key": "soccer_italy_serie_a", "commence_time": "2027-01-02T11:30:00Z",
    "home_team": "Cagliari", "away_team": "Genoa",
    "bookmakers": [
        {"key": "betrivers", "title": "BetRivers", "markets": [
            {"key": "player_goal_scorer_anytime", "last_update": "2026-12-20T20:56:10Z", "outcomes": [
                {"name": "Yes", "description": "Johan Vazquez", "price": 11.0},
                {"name": "Yes", "description": "Hamed Traore", "price": 5.0},
                {"name": "Yes", "description": "Jose Pedro da Silva Figueiredo Freitas", "price": 12.0},
                {"name": "No", "description": "Hamed Traore", "price": 1.15},
                {"name": "Yes", "description": "Senza Prezzo"},
            ]},
        ]},
        {"key": "pinnacle", "markets": [{"key": "h2h", "outcomes": [{"name": "Cagliari", "price": 2.5}]}]},
    ],
}

LISTONE_SA = pd.DataFrame({
    "id": [10, 11, 12, 13, 14],
    "name": ["Vasquez", "Traoré Hj.", "Zé Pedro", "Pellegrini Lu.", "Ehizibue"],
    "team": ["Genoa", "Genoa", "Cagliari", "Lazio", "Udinese"],
    "role": ["D", "C", "D", "D", "D"],
})


def test_righe_toa_prende_solo_il_si():
    t = qv.righe_toa(EVENTO_TOA)
    assert list(t["giocatore"]) == ["Johan Vazquez", "Hamed Traore", "Jose Pedro da Silva Figueiredo Freitas"]
    assert t.loc[t["giocatore"] == "Hamed Traore", "quota"].iloc[0] == 5.0
    assert set(t["casa"]) == {"Cagliari"} and set(t["bookmaker"]) == {"betrivers"}
    assert qv.righe_toa({}).empty


def test_abbina_grafie_doppie_iniziali_e_soprannomi():
    t = qv.abbina(qv.righe_toa(EVENTO_TOA), LISTONE_SA).set_index("giocatore")
    assert t.loc["Johan Vazquez", "id"] == 10            # grafia diversa, ma fra le due squadre
    assert t.loc["Hamed Traore", "id"] == 11             # Hj. = due iniziali
    assert t.loc["Jose Pedro da Silva Figueiredo Freitas", "id"] == 12   # soprannome
    assert not t["fuori_squadra"].any()


def test_le_scorciatoie_non_inventano_abbinamenti():
    # Lu. è l'inizio di un nome (Lucas), non due iniziali: Lorenzo non è lui
    assert qv.abbina_giocatore("Lorenzo Pellegrini", LISTONE_SA, sfumato=True) is None
    # la grafia simile vale solo fra le due squadre della partita
    assert qv.abbina_giocatore("Johan Vazquez", LISTONE_SA) is None
    assert qv.abbina_giocatore("Kingsley Ehizibue", LISTONE_SA) == 14


def test_cognomi_scritti_con_o_senza_spazi():
    l = pd.DataFrame({"id": [20, 21, 22], "name": ["N'Dicka", "Delprato", "Di Lorenzo"],
                      "team": ["Roma", "Parma", "Napoli"], "role": ["D", "D", "D"]})
    assert qv.abbina_giocatore("Evan Ndicka", l) == 20
    assert qv.abbina_giocatore("Enrico del Prato", l) == 21
    assert qv.abbina_giocatore("Giovanni Di Lorenzo", l) == 22
    assert qv.abbina_giocatore("Giovanni Dilor", l) is None          # un pezzo di cognome non basta


def test_con_un_omonimo_in_campo_non_cerca_in_altre_squadre():
    l = pd.DataFrame({"id": [30, 31, 32], "name": ["Kone B.", "Kouadio", "Rossi"],
                      "team": ["Frosinone", "Monza", "Monza"], "role": ["C", "D", "C"]})
    righe = pd.DataFrame({"giocatore": ["Ibrahim Kouadio Kone", "Mario Rossi"], "casa": ["AS Roma"] * 2,
                          "trasferta": ["Frosinone"] * 2, "quota": [3.0, 4.0]})
    t = qv.abbina(righe, l).set_index("giocatore")
    assert pd.isna(t.loc["Ibrahim Kouadio Kone", "id"])           # un Kone gioca: non è Kouadio del Monza
    assert t.loc["Mario Rossi", "id"] == 32 and t.loc["Mario Rossi", "fuori_squadra"]   # trasferito


def test_universo_aggiunge_chi_e_sceso_in_campo_e_aggiorna_la_squadra(monkeypatch):
    q = pd.DataFrame({"id": [1, 2], "role": ["A", "C"], "name": ["Dovbyk", "Grandu"], "team": ["Roma", "Cagliari"], "qt": [20, 5]})
    p = pd.DataFrame({"matchday": [1, 9, 3, 4], "id": [1, 1, 3, 4], "name": ["Dovbyk", "Dovbyk", "Nzola", "Portiere"],
                      "role": ["A", "A", "A", "P"], "team": ["Roma", "Genoa", "Cagliari", "Lecce"],
                      "goals": [0, 1, 0, 0], "pen": [0, 0, 0, 0], "sv": [0, 0, 0, 0]})
    monkeypatch.setattr(qv.dati, "quotazioni", lambda s: q)
    monkeypatch.setattr(qv.dati, "presenze", lambda s: p)
    u = qv.universo("2026-27").set_index("id")
    assert u.loc[1, "team"] == "Genoa"                   # squadra dell'ultima presenza
    assert u.loc[3, "name"] == "Nzola"                   # non era nel listone
    assert 4 not in u.index                              # i portieri no


class SessioneTOA:
    def __init__(self):
        self.chiamate = []

    def get(self, url, params=None, timeout=None):
        self.chiamate.append((url, dict(params or {})))
        if url.endswith("/events"):
            return Risposta(200, [{k: v for k, v in EVENTO_TOA.items() if k != "bookmakers"}],
                            {"x-requests-last": "0", "x-requests-remaining": "490"})
        if url.endswith("/odds"):
            return Risposta(200, EVENTO_TOA, {"x-requests-last": "1", "x-requests-remaining": "489"})
        return Risposta(404, {"message": "Unknown"})

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_foto_spende_un_credito_a_partita_e_salva(tmp_path, monkeypatch):
    monkeypatch.setattr(qv.config, "THE_ODDS_API_KEY", "CHIAVETOA")
    monkeypatch.setattr(qv.vivo, "RADICE", tmp_path)
    monkeypatch.setattr(qv, "universo", lambda stagione: LISTONE_SA)
    monkeypatch.setattr(qv, "calendario", lambda stagione: CAL)
    s = SessioneTOA()
    monkeypatch.setattr(qv.requests, "Session", lambda: s)
    righe = []
    tab = qv.foto("2026-27", log=righe.append)
    assert len(tab) == 3 and tab["id"].notna().all()
    odds = [p for u, p in s.chiamate if u.endswith("/odds")][0]
    assert odds["markets"] == qv.TOA_MERCATO and len(odds["bookmakers"].split(",")) <= 10
    assert all(p["apiKey"] == "CHIAVETOA" for _, p in s.chiamate)
    assert len(list((tmp_path / "2026-27" / "quote_vere" / "theoddsapi").glob("*.json.gz"))) == 1
    testo = "\n".join(righe)
    assert "crediti spesi 1, rimasti 489" in testo and "CHIAVETOA" not in testo


def test_errori_toa_senza_chiave(monkeypatch):
    monkeypatch.setattr(qv.config, "THE_ODDS_API_KEY", "CHIAVETOA")

    class Rifiuta:
        def get(self, url, params=None, timeout=None):
            return Risposta(401, {"message": "API key CHIAVETOA is not valid", "error_code": "INVALID_KEY"})

    with pytest.raises(qv.ErroreQuote) as e:
        qv.chiama_toa("/sports", Rifiuta())
    assert "401" in str(e.value) and "CHIAVETOA" not in str(e.value)


# --------------------------------------------------------------------------- foto automatiche

ORA = pd.Timestamp("2027-01-02T11:15:00Z")
CAL = pd.DataFrame({"matchday": [17, 17, 18], "team1": ["Cagliari", "Como", "Roma"],
                    "team2": ["Genoa", "Lecce", "Lazio"]})
PARTITE = [  # tra 15 minuti, domani (giornata decisa), fra tre giorni (giornata da decidere)
    {"id": "e1", "commence_time": "2027-01-02T11:30:00Z", "home_team": "Cagliari", "away_team": "Genoa"},
    {"id": "e2", "commence_time": "2027-01-03T14:00:00Z", "home_team": "Como", "away_team": "Lecce"},
    {"id": "e3", "commence_time": "2027-01-05T19:45:00Z", "home_team": "AS Roma", "away_team": "Lazio"},
]


class SessioneGiro(SessioneTOA):
    """e1 ha le quote, e2 non ancora (risposta vuota, gratis)."""

    def get(self, url, params=None, timeout=None):
        self.chiamate.append((url, dict(params or {})))
        if url.endswith("/events"):
            return Risposta(200, PARTITE, {"x-requests-last": "0", "x-requests-remaining": "480"})
        if url.endswith("/e1/odds"):
            return Risposta(200, {**EVENTO_TOA, "id": "e1"}, {"x-requests-last": "1", "x-requests-remaining": "479"})
        return Risposta(200, {"id": url.split("/")[-2], "bookmakers": []},
                        {"x-requests-last": "0", "x-requests-remaining": "479"})


def _prepara_giro(tmp_path, monkeypatch):
    monkeypatch.setattr(qv.config, "THE_ODDS_API_KEY", "CHIAVETOA")
    monkeypatch.setattr(qv.vivo, "RADICE", tmp_path)
    monkeypatch.setattr(qv, "universo", lambda stagione: LISTONE_SA)
    monkeypatch.setattr(qv, "calendario", lambda stagione: CAL)
    (tmp_path / "2026-27" / "paper").mkdir(parents=True)
    pd.DataFrame({"giornata": [16, 17], "modo": ["dal vivo"] * 2}).to_csv(
        tmp_path / "2026-27" / "paper" / "giornate.csv", index=False)
    s = SessioneGiro()
    monkeypatch.setattr(qv.requests, "Session", lambda: s)
    return s


def test_giornata_di_una_partita_dal_calendario():
    assert qv.giornata_evento(PARTITE[2], CAL) == 18                  # "AS Roma" è la Roma
    assert qv.giornata_evento({"home_team": "Genoa", "away_team": "Cagliari"}, CAL) is None   # il ritorno no


def test_giro_fa_chiusura_e_decisione_una_volta_sola(tmp_path, monkeypatch):
    s = _prepara_giro(tmp_path, monkeypatch)
    righe = []
    tab = qv.giro("2026-27", ora=ORA, log=righe.append)
    odds = [u.split("/")[-2] for u, _ in s.chiamate if u.endswith("/odds")]
    assert odds == ["e1", "e2"]                       # e3 è di una giornata non ancora decisa
    assert set(tab["momento"]) == {"chiusura"} and set(tab["giornata"]) == {17}
    reg = pd.read_csv(tmp_path / "2026-27" / "quote_vere" / "foto.csv").set_index("evento")
    assert reg.loc["e1", "momento"] == "chiusura" and reg.loc["e1", "quote"] == 3 and reg.loc["e1", "crediti"] == 1
    assert reg.loc["e2", "momento"] == "decisione" and reg.loc["e2", "quote"] == 0
    assert "crediti spesi 1, rimasti 479" in "\n".join(righe) and "CHIAVETOA" not in "\n".join(righe)
    # i calci d'inizio per il pianificatore, nel formato che legge servizio
    calci = servizio.fischi(tmp_path / "fischi.json")
    assert [c.isoformat() for c in calci] == [pd.Timestamp(p["commence_time"]).isoformat() for p in PARTITE]
    # e le partite con giornata e squadre del calendario, per la pagina
    pp = json.loads((tmp_path / "fischi.json").read_text(encoding="utf-8"))["partite"]
    assert [(p["giornata"], p["casa"], p["trasferta"]) for p in pp] == [
        (17, "Cagliari", "Genoa"), (17, "Como", "Lecce"), (18, "Roma", "Lazio")]

    # al giro dopo: la chiusura di e1 c'è già, la decisione di e2 era vuota e si riprova
    s.chiamate.clear()
    qv.giro("2026-27", ora=ORA + pd.Timedelta(minutes=5), log=righe.append)
    assert [u.split("/")[-2] for u, _ in s.chiamate if u.endswith("/odds")] == ["e2"]


def test_giro_senza_niente_da_fare_non_spende(tmp_path, monkeypatch):
    s = _prepara_giro(tmp_path, monkeypatch)
    (tmp_path / "2026-27" / "paper" / "giornate.csv").unlink()            # nessuna giornata decisa
    righe = []
    qv.giro("2026-27", ora=ORA - pd.Timedelta(hours=3), log=righe.append)  # e1 fra 3 ore e 15
    assert not [u for u, _ in s.chiamate if u.endswith("/odds")]
    assert "nessuna foto da fare: 3 partite" in righe[-1]


def test_finestra_di_chiusura_copre_la_sveglia():
    assert qv.FINESTRA_CHIUSURA > pd.Timedelta(servizio.ANTICIPO_FISCHIO)
    assert servizio.FISCHI == qv.vivo.RADICE / "fischi.json"


def test_accoda_con_colonne_nuove_riscrive(tmp_path, monkeypatch):
    monkeypatch.setattr(qv.vivo, "RADICE", tmp_path)
    qv.accoda("2026-27", "t.csv", pd.DataFrame({"a": [1], "b": [2]}))
    qv.accoda("2026-27", "t.csv", pd.DataFrame({"b": [4], "a": [3]}))            # stesso insieme, altro ordine
    qv.accoda("2026-27", "t.csv", pd.DataFrame({"a": [5], "b": [6], "c": ["x"]}))
    t = pd.read_csv(tmp_path / "2026-27" / "quote_vere" / "t.csv")
    assert t.columns.tolist() == ["a", "b", "c"] and t["a"].tolist() == [1, 3, 5] and t["c"].isna().sum() == 2
