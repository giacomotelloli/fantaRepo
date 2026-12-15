"""Test del registro in avanti e del parser delle probabili formazioni."""

import json

import numpy as np
import pandas as pd
import pytest

from fantarepo.models import registro_1x2 as reg
from fantarepo.models.dixon_coles import MatchdayPredictor
from fantarepo.scraping.probabili import parse_probabili


def campionato():
    """4 squadre, girone di andata e ritorno: giornate 1-5 giocate, la 6 da giocare.
    Come in un campionato vero, ogni coppia casa-ospite compare una sola volta."""
    rng = np.random.default_rng(1)
    pairs = [("A", "B"), ("C", "D"), ("A", "C"), ("B", "D"), ("A", "D"), ("B", "C"),
             ("B", "A"), ("D", "C"), ("C", "A"), ("D", "B"), ("D", "A"), ("C", "B")]
    rows, cal = [], []
    for k in range(6):
        for h, a in pairs[2 * k: 2 * k + 2]:
            cal.append({"matchday": k + 1, "team1": h, "team2": a})
            if k < 5:
                rows.append({"season": "2026-27", "date": pd.Timestamp("2026-08-23") + pd.Timedelta(days=7 * k),
                             "home": h, "away": a, "hg": int(rng.poisson(1.4)), "ag": int(rng.poisson(1.1)),
                             "hst": 4.0, "ast": 3.0, "mkt_1": 0.45, "mkt_X": 0.27, "mkt_2": 0.28,
                             "mkt_fonte": "test"})
    return pd.DataFrame(rows), pd.DataFrame(cal)


def test_catena_scopre_le_modifiche(tmp_path):
    R = reg.registro(tmp_path)
    R.aggiungi("prova", x=1)
    R.aggiungi("prova", x=2)
    assert R.verifica()[0]
    righe = R.path.read_text(encoding="utf-8").splitlines()
    r = json.loads(righe[0])
    r["x"] = 99
    righe[0] = json.dumps(r)
    R.path.write_text("\n".join(righe) + "\n", encoding="utf-8")
    assert not R.verifica()[0]


def test_previsioni_senza_doppioni_e_mai_dopo_il_fischio(tmp_path):
    matches, cal = campionato()
    R = reg.registro(tmp_path)
    P = MatchdayPredictor(matches)
    now = pd.Timestamp("2026-10-03 09:00", tz="UTC")
    n1 = reg.registra_previsioni(R, P, cal, "2026-27", now=now, log=lambda *a: None)
    assert n1 == 2
    # stessa esecuzione, stessi dati: niente righe nuove
    assert reg.registra_previsioni(R, P, cal, "2026-27", now=now, log=lambda *a: None) == 0
    # con l'orario noto e già passato, nessuna previsione
    prob = pd.DataFrame({"casa": ["D", "C"], "ospite": ["A", "B"],
                         "calcio_inizio": [pd.Timestamp("2026-10-04 15:00", tz="Europe/Rome")] * 2})
    R2 = reg.registro(tmp_path / "altro")
    tardi = pd.Timestamp("2026-10-04 14:00", tz="UTC")       # 16:00 a Roma
    assert reg.registra_previsioni(R2, P, cal, "2026-27", prob=prob, now=tardi, log=lambda *a: None) == 0
    # senza probabili (es. pagina bloccata) vale l'orario di football-data
    fx = pd.DataFrame({"home": ["D", "C"], "away": ["A", "B"],
                       "kickoff": [pd.Timestamp("2026-10-04 13:00", tz="UTC")] * 2,
                       "mkt_1": 0.4, "mkt_X": 0.3, "mkt_2": 0.3})
    P_fx = MatchdayPredictor(matches, fixtures=fx)
    R3 = reg.registro(tmp_path / "terzo")
    assert reg.registra_previsioni(R3, P_fx, cal, "2026-27", now=tardi, log=lambda *a: None) == 0
    assert reg.registra_previsioni(R3, P_fx, cal, "2026-27", now=now, log=lambda *a: None) == 2


def test_esito_usa_l_ultima_previsione_prima_del_calcio_d_inizio(tmp_path):
    matches, cal = campionato()
    R = reg.registro(tmp_path)
    R.aggiungi("previsione", stagione="2026-27", giornata=7, casa="A", ospite="B",
               calcio_inizio="2026-10-04T15:00:00+02:00", p=[0.5, 0.3, 0.2], mercato=[None] * 3,
               versione="v", dati_fino_al="2026-09-27")
    # riga scritta "dopo" il fischio: va ignorata anche se è l'ultima
    r = R.aggiungi("previsione", stagione="2026-27", giornata=7, casa="A", ospite="B",
                   calcio_inizio="2026-10-04T15:00:00+02:00", p=[0.9, 0.05, 0.05], mercato=[None] * 3,
                   versione="v", dati_fino_al="2026-09-27")
    righe = [json.loads(x) for x in R.path.read_text(encoding="utf-8").splitlines()]
    righe[1]["ts"] = "2026-10-04T14:00:00+00:00"
    righe[1]["hash"] = reg.Registro._hash(righe[1])
    R.path.write_text("\n".join(json.dumps(x) for x in righe) + "\n", encoding="utf-8")
    giocata = pd.DataFrame([{"season": "2026-27", "date": pd.Timestamp("2026-10-04"), "home": "A",
                             "away": "B", "hg": 2, "ag": 0, "mkt_1": 0.5, "mkt_X": 0.3, "mkt_2": 0.2}])
    # la prima riga ha il ts di "adesso" (dopo il 2026-10-04): la rendo precedente
    righe[0]["ts"] = "2026-10-01T08:00:00+00:00"
    righe[0]["hash"] = reg.Registro._hash(righe[0])
    righe[1]["prev"] = righe[0]["hash"]
    righe[1]["hash"] = reg.Registro._hash(righe[1])
    R.path.write_text("\n".join(json.dumps(x) for x in righe) + "\n", encoding="utf-8")
    assert R.verifica()[0]
    assert reg.registra_esiti(R, giocata, log=lambda *a: None) == 1
    e = R.di_tipo("esito")[0]
    assert e["previsione_n"] == 1 and e["p"] == [0.5, 0.3, 0.2] and e["esito"] == "1"
    assert e["rps_modello"] == pytest.approx(((0.5 - 1) ** 2 + (0.8 - 1) ** 2) / 2)
    # una seconda volta non si riscrive
    assert reg.registra_esiti(R, giocata, log=lambda *a: None) == 0


def test_rinvio_non_fa_saltare_la_giornata():
    matches, cal = campionato()
    played = matches[~((matches.home == "B") & (matches.away == "D"))]     # giornata 2 rinviata a metà
    assert reg.prossime_giornate(cal, played, lambda x: x) == [2, 6]
    assert reg.prossime_giornate(cal, matches, lambda x: x) == [6]


HTML = """
<ul class="match-list"><li class="match match-item" data-match-id="1" data-match-hash="VEN-UDI">
 <div class="matchweek">11</div>
 <div class="match-info"><div class="match-date">venerdì 06 novembre, 20:45</div></div>
 <div class="row col-sm">
  <div class="card team-card"><header><h3 class="team-name">Venezia</h3></header>
   <ul class="player-list starters"><li class="player-item"><span class="role" data-value="p"></span>
     <a class="player-name"><span>Stankovic F.</span></a>
     <div class="progress"><div class="progress-bar" aria-valuenow="90"></div></div></li></ul>
   <ul class="player-list reserves"><li class="player-item"><span class="role" data-value="d"></span>
     <a class="player-name"><span>Haps</span></a>
     <div class="progress"><div class="progress-bar" aria-valuenow="40"></div></div></li></ul></div>
  <div class="card team-card"><header><h3 class="team-name">Udinese</h3></header>
   <ul class="player-list starters"><li class="player-item"><span class="role" data-value="a"></span>
     <a class="player-name"><span>Davis K.</span></a>
     <div class="progress"><div class="progress-bar" aria-valuenow="65"></div></div></li></ul></div>
 </div>
 <div class="last-update"><span class="date">05/11/2026 - 10:49</span></div>
 <section class="suspendeds"><div class="content"><span>Nessun calciatore</span></div>
   <div class="content"><ul><li><a class="player-name"><span>Karlstrom</span></a></li></ul></div></section>
 <section class="injureds"><div class="content"><ul class="injured-list"><li>
   <a class="player-name"><span>Sverko</span></a><p class="description">rientro metà novembre</p></li></ul></div>
   <div class="content"></div></section>
</li></ul>
"""


def test_parser_probabili():
    d = parse_probabili(HTML, season="2026-27")
    assert set(d["stato"]) == {"titolare", "panchina", "squalificato", "infortunato"}
    r = d.set_index("giocatore")
    assert r.loc["Stankovic F.", "squadra"] == "Venezia" and r.loc["Stankovic F.", "percentuale"] == 90
    assert r.loc["Stankovic F.", "ruolo"] == "P"
    assert r.loc["Haps", "stato"] == "panchina"
    assert r.loc["Karlstrom", "squadra"] == "Udinese" and r.loc["Karlstrom", "stato"] == "squalificato"
    assert r.loc["Sverko", "nota"] == "rientro metà novembre"
    k = d["calcio_inizio"].iloc[0]
    assert k == pd.Timestamp("2026-11-06 20:45", tz="Europe/Rome")
    assert d["aggiornata"].iloc[0] == pd.Timestamp("2026-11-05 10:49")
