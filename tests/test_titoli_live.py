"""Schedine vere: controlli, esiti con i voti, conto e il servizio HTTP della pagina live."""

import json
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone

import pandas as pd
import pytest

from fantarepo.titoli import live, vivo

ORA = datetime(2027, 1, 2, 10, 0, tzinfo=timezone.utc)
SINGOLE = {"giornata": 17, "bookmaker": " Snai ", "tipo": "singole", "giocate": [
    {"id": 1, "nome": "Lautaro", "squadra": "Inter", "quota": "2,10", "puntata": 2},
    {"id": 2, "nome": "Dovbyk", "squadra": "Roma", "quota": 3.5, "puntata": "1,50"},
    {"id": 3, "nome": "Kolo Muani", "squadra": "Juventus", "quota": 4, "puntata": 1}]}
MULTIPLA = {"giornata": 17, "tipo": "multipla", "puntata": 5, "giocate": [
    {"id": 1, "nome": "Lautaro", "quota": 2.1}, {"id": 3, "nome": "Kolo Muani", "quota": 4.0}]}
# Lautaro segna, Dovbyk gioca e non segna, Kolo Muani non entra
ESITI = {1: (True, True), 2: (True, False), 3: (False, False)}


def test_valida_pulisce_e_arrotonda():
    s = live.valida(SINGOLE, ORA)
    assert s["bookmaker"] == "Snai" and s["tipo"] == "singole" and s["creata"].startswith("2027-01-02T11:00")
    assert [g["quota"] for g in s["giocate"]] == [2.1, 3.5, 4.0]          # anche con la virgola
    assert [g["puntata"] for g in s["giocate"]] == [2.0, 1.5, 1.0]
    assert len(s["id"]) == 12 and live.valida(SINGOLE, ORA)["id"] != s["id"]
    m = live.valida(MULTIPLA, ORA)
    assert m["puntata"] == 5.0 and all("puntata" not in g for g in m["giocate"])


@pytest.mark.parametrize("modifica, messaggio", [
    (lambda d: d.update(tipo="sistema"), "tipo"),
    (lambda d: d.update(giornata=39), "giornata"),
    (lambda d: d.update(giornata=17.5), "intero"),
    (lambda d: d.update(giocate=[]), "almeno una"),
    (lambda d: d["giocate"][0].update(quota=1), "quota"),
    (lambda d: d["giocate"][0].update(quota="tanta"), "numero"),
    (lambda d: d["giocate"][0].update(puntata=0), "puntata"),
    (lambda d: d["giocate"][0].pop("id"), "giocatore"),
    (lambda d: d["giocate"][0].update(nome="  "), "nome"),
    (lambda d: d.update(nota="x" * 201), "nota"),
])
def test_valida_rifiuta(modifica, messaggio):
    d = json.loads(json.dumps(SINGOLE))
    modifica(d)
    with pytest.raises(live.Invalida, match=messaggio):
        live.valida(d, ORA)


def test_multipla_vuole_due_giocatori_diversi():
    with pytest.raises(live.Invalida, match="due giocate"):
        live.valida({**MULTIPLA, "giocate": MULTIPLA["giocate"][:1]}, ORA)
    with pytest.raises(live.Invalida, match="due volte"):
        live.valida({**MULTIPLA, "giocate": [MULTIPLA["giocate"][0]] * 2}, ORA)
    with pytest.raises(live.Invalida, match="puntata"):
        live.valida({k: v for k, v in MULTIPLA.items() if k != "puntata"}, ORA)


def test_singole_vinta_persa_annullata_e_in_attesa():
    s = live.valida(SINGOLE, ORA)
    r = live.regola(s, ESITI)
    assert [g["stato"] for g in r["giocate"]] == ["vinta", "persa", "annullata"]
    assert [g["utile"] for g in r["giocate"]] == [2.2, -1.5, 0.0]
    assert r["utile"] == 0.7 and r["puntata_totale"] == 4.5 and r["stato"] == "regolata"
    assert r["vincita_potenziale"] == round(2 * 2.1 + 1.5 * 3.5 + 4, 2)
    a = live.regola(s, None)
    assert a["stato"] == "in attesa" and a["utile"] is None and {g["stato"] for g in a["giocate"]} == {"in attesa"}
    # chi non ha voti nella giornata non è sceso in campo: annullata, ma segnalata
    x = live.regola(s, {1: (True, True)})
    assert x["giocate"][1]["stato"] == "annullata" and x["giocate"][1]["senza_esito"]


def test_multipla_le_annullate_valgono_uno():
    m = live.valida(MULTIPLA, ORA)
    r = live.regola(m, ESITI)                      # Lautaro vince, Kolo Muani annullata
    assert r["utile"] == round(5 * (2.1 - 1), 2) and r["quota_totale"] == 8.4 and r["vincita_potenziale"] == 42.0
    assert live.regola(m, {1: (True, False), 3: (True, True)})["utile"] == -5.0
    assert live.regola(m, {1: (False, False), 3: (False, False)})["utile"] == 0.0
    assert live.regola(m, {1: (True, True), 3: (True, True)})["utile"] == round(5 * (8.4 - 1), 2)


def test_conto_somma_le_regolate():
    s, m = live.valida(SINGOLE, ORA), live.valida({**MULTIPLA, "giornata": 18}, ORA)
    c = live.conto([live.regola(s, ESITI), live.regola(m, None)], {"budget_iniziale": 50})
    assert c["saldo"] == 50.7 and c["utile"] == 0.7 and c["in_gioco"] == 5.0 and c["puntato"] == 4.5
    assert (c["vinte"], c["perse"], c["annullate"], c["regolate"], c["schedine"]) == (1, 1, 1, 1, 2)


def test_esiti_dai_file_di_vivo(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "RADICE", tmp_path)
    (tmp_path / "2026-27").mkdir()
    assert live.esiti_giornata("2026-27", 17) is None
    pd.DataFrame({"id": [1, 2, 3], "entrato": [True, True, False], "gol": [1, 0, 0],
                  "segna": [True, False, False]}).to_csv(tmp_path / "2026-27" / "esiti_g17.csv", index=False)
    assert live.esiti_giornata("2026-27", 17) == ESITI
    assert live.RADICE != vivo.RADICE                # monkeypatch
    monkeypatch.undo()
    assert live.RADICE == vivo.RADICE                # la stessa cartella, senza importare pandas


# --------------------------------------------------------------------------- HTTP

@pytest.fixture
def servizio(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "RADICE", tmp_path)
    srv = live.server("2026-27", "127.0.0.1", 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", tmp_path
    srv.shutdown()
    srv.server_close()


def chiama(url, metodo="GET", corpo=None, tipo="application/json", pin=None):
    dati = json.dumps(corpo).encode() if corpo is not None else None
    intest = {"Content-Type": tipo} if dati else {}
    if pin is not None:
        intest["X-Pin"] = pin
    req = urllib.request.Request(url, data=dati, method=metodo, headers=intest)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_servizio_carica_regola_e_toglie(servizio):
    base, radice = servizio
    st, js = chiama(base + "/api/live")
    assert st == 200 and js["schedine"] == [] and js["conto"]["saldo"] == live.BUDGET
    st, js = chiama(base + "/api/schedine", "POST", SINGOLE)
    assert st == 201 and len(js["schedine"]) == 1 and js["conto"]["in_gioco"] == 4.5
    ident = js["aggiunta"]
    assert json.loads((radice / "2026-27" / "live" / "schedine.json").read_text(encoding="utf-8"))["schedine"][0]["id"] == ident
    # escono i voti: la schedina si regola da sola
    pd.DataFrame({"id": [1, 2, 3], "entrato": [True, True, False], "segna": [True, False, False]}).to_csv(
        radice / "2026-27" / "esiti_g17.csv", index=False)
    st, js = chiama(base + "/api/impostazioni", "PUT", {"budget_iniziale": "80"})
    assert st == 200 and js["conto"]["saldo"] == 80.7 and js["schedine"][0]["stato"] == "regolata"
    st, js = chiama(base + f"/api/schedine/{ident}", "DELETE")
    assert st == 200 and js["schedine"] == [] and js["conto"]["saldo"] == 80.0
    assert chiama(base + f"/api/schedine/{ident}", "DELETE")[0] == 404


def test_servizio_rifiuta_quello_che_non_va(servizio):
    base, _ = servizio
    st, js = chiama(base + "/api/schedine", "POST", {**SINGOLE, "tipo": "sistema"})
    assert st == 400 and "tipo" in js["errore"]
    st, js = chiama(base + "/api/schedine", "POST", SINGOLE, tipo="text/plain")   # un modulo di un altro sito
    assert st == 400 and "application/json" in js["errore"]
    assert chiama(base + "/api/schedine", "POST", "x" * (live.MAX_CORPO + 10))[0] == 400
    assert chiama(base + "/api/nulla")[0] == 404
    assert chiama(base + "/index.html")[0] == 404          # senza --sito non serve file
    assert chiama(base + "/api/live")[1]["schedine"] == []


def test_con_sito_serve_anche_la_pagina(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "RADICE", tmp_path)
    sito = tmp_path / "pagina"
    sito.mkdir()
    (sito / "live.html").write_text("<!DOCTYPE html><title>live</title>", encoding="utf-8")
    srv = live.server("2026-27", "127.0.0.1", 0, sito)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/live.html", timeout=5) as r:
            assert r.status == 200 and b"live" in r.read()
    finally:
        srv.shutdown()
        srv.server_close()


def test_con_il_pin_ogni_chiamata_lo_vuole(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "RADICE", tmp_path)
    monkeypatch.setattr(live, "ATTESA_PIN_SBAGLIATO", 0)
    monkeypatch.setattr(live, "MAX_ERRORI_PIN", 3)
    srv = live.server("2026-27", "127.0.0.1", 0, pin="4321")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        st, js = chiama(base + "/api/live")
        assert st == 401 and js["errore"] == "serve il PIN"           # la prima visita non conta come errore
        assert chiama(base + "/api/schedine", "POST", SINGOLE)[0] == 401
        assert not (tmp_path / "2026-27" / "live" / "schedine.json").exists()
        assert chiama(base + "/api/live", pin="4321")[0] == 200
        assert chiama(base + "/api/schedine", "POST", SINGOLE, pin="4321")[0] == 201
        ident = chiama(base + "/api/live", pin="4321")[1]["schedine"][0]["id"]
        assert chiama(base + f"/api/schedine/{ident}", "DELETE", pin="1234")[0] == 401
        assert chiama(base + "/api/impostazioni", "PUT", {"budget_iniziale": 5}, pin="0000")[0] == 401
        assert chiama(base + "/api/live", pin="9999")[1]["errore"] == "PIN sbagliato"
        # tre sbagliati nella finestra: si ferma tutto, anche il PIN giusto, finché la finestra non si svuota
        st, js = chiama(base + "/api/live", pin="4321")
        assert st == 429 and "riprova fra" in js["errore"]
        srv.errori_pin.clear()
        st, js = chiama(base + "/api/live", pin=" 4321 ")
        assert st == 200 and len(js["schedine"]) == 1 and js["conto"]["budget_iniziale"] == live.BUDGET
    finally:
        srv.shutdown()
        srv.server_close()


def test_puntate_ottime_dal_listino_e_dal_saldo_vero(servizio):
    from tests.test_titoli_ottimo import LISTINO
    base, radice = servizio
    corpo = {"giornata": 17, "quote": [{"id": 1, "quota": "3,0"}, {"id": 3, "quota": 6}, {"id": 2, "quota": 1.5}]}
    st, js = chiama(base + "/api/ottimizza", "POST", corpo)
    assert st == 400 and "listino" in js["errore"]                  # la giornata non è ancora decisa
    (radice / "pagina").mkdir()
    (radice / "pagina" / "listino.json").write_text(json.dumps(LISTINO), encoding="utf-8")
    chiama(base + "/api/impostazioni", "PUT", {"budget_iniziale": 200})
    chiama(base + "/api/schedine", "POST", SINGOLE)
    st, js = chiama(base + "/api/ottimizza", "POST", corpo)
    assert st == 200 and js["saldo"] == 200.0 and js["in_gioco"] == 4.5
    assert {p["id"] for p in js["puntate"]} == {1, 3} and js["puntato"] > 0
    assert [s["id"] for s in js["scartate"]] == [2]
    st, js = chiama(base + "/api/ottimizza", "POST", {**corpo, "giornata": 18})
    assert st == 400 and "17ª" in js["errore"]
    for male in ({"giornata": 17, "quote": []}, {"giornata": 17, "quote": [{"id": 1, "quota": 1}]},
                 {"giornata": 17, "quote": [{"id": 1}]}, {"giornata": 17, "quote": [5]},
                 {"giornata": 17, "quote": [{"id": 1, "quota": 2}] * (live.MAX_QUOTE + 1)}):
        assert chiama(base + "/api/ottimizza", "POST", male)[0] == 400
