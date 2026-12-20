"""Test della simulazione in paper (senza file di dati veri)."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from fantarepo.titoli import paper


def _tab(ids, giornate):
    righe = [(g, i) for g in giornate for i in ids]
    t = pd.DataFrame(righe, columns=["matchday", "id"])
    t["a0"], t["b0"], t["w"], t["p_play"] = 2.0, 20.0, 1.0, 0.9
    t["S_prima"] = t["matchday"] - 1
    t["E_prima"] = 2.0 * (t["matchday"] - 1)
    return t


def test_quote_fisse_non_dipendono_dalle_altre_righe():
    tutta = _tab([11, 22, 33], [1, 2, 3])
    q = paper.quote_fisse(tutta, "2026-27")
    parte = tutta[(tutta["id"] == 22) & (tutta["matchday"] == 3)]
    assert paper.quote_fisse(parte, "2026-27")[0] == q[parte.index[0]]
    assert np.all(q >= 1.01)
    # un'altra stagione ha un altro rumore
    assert not np.array_equal(paper.quote_fisse(tutta, "2025-26"), q)


def test_regola_annulla_vince_e_perde(tmp_path, monkeypatch):
    monkeypatch.setattr(paper.vivo, "RADICE", tmp_path)
    s = "2026-27"
    gior = pd.DataFrame([{"giornata": 16, "decisa": "x", "primo_calcio": "x", "saldo_prima": 100.0,
                          "candidati": 3, "puntate": 3, "puntato": 6.0, "escluse_iniziate": 0,
                          "w_modello": 0.8, "regolata": 0, "vinte": np.nan, "annullate": np.nan,
                          "utile": np.nan, "saldo_dopo": np.nan}], columns=paper.COL_GIORNATE)
    punt = pd.DataFrame({"giornata": 16, "id": [1, 2, 3], "quota": [3.0, 4.0, 5.0],
                         "puntata": [2.0, 1.5, 2.5]}).reindex(columns=paper.COL_PUNTATE)
    punt["giornata"] = 16
    paper._scrivi(s, "giornate", gior)
    paper._scrivi(s, "puntate", punt)
    assert paper.regola(s, log=lambda *_: None) == 0          # senza esiti non si regola

    # 1 entra e segna, 2 entra e non segna, 3 non entra
    pd.DataFrame({"id": [1, 2, 3], "entrato": [True, True, False], "gol": [1, 0, 0],
                  "segna": [True, False, False]}).to_csv(paper.vivo._file(s, "esiti", 16), index=False)
    assert paper.regola(s, log=lambda *_: None) == 1

    p = paper._leggi(s, "puntate", paper.COL_PUNTATE).set_index("id")
    assert p["utile"].to_dict() == {1: 4.0, 2: -1.5, 3: 0.0}
    g = paper._leggi(s, "giornate", paper.COL_GIORNATE).iloc[0]
    assert (g["regolata"], g["vinte"], g["annullate"]) == (1, 1, 1)
    assert g["utile"] == pytest.approx(2.5)
    assert paper.saldo(paper._leggi(s, "giornate", paper.COL_GIORNATE)) == pytest.approx(102.5)
    assert paper.regola(s, log=lambda *_: None) == 0          # una volta sola


def test_regola_calcola_il_tasso_atteso_sulle_giocate(tmp_path, monkeypatch):
    punt = pd.DataFrame({"giornata": 16, "id": [1, 2, 3], "quota": [3.0, 4.0, 5.0], "puntata": [2.0, 1.5, 2.5],
                         "p_comb": [0.4, 0.2, 0.9]}).reindex(columns=paper.COL_PUNTATE)
    p, r = paper.regola_puntate(punt, [True, True, False], [True, False, True])
    assert r["p_attesa_giocate"] == pytest.approx(0.3)       # il 3 non è entrato: non conta
    assert p["segna"].tolist() == [1.0, 0.0, 0.0]             # senza entrare non segna
    assert (r["giocate"], r["vinte"], r["annullate"]) == (2, 1, 1)


def test_accoda_senza_avvisi_con_colonne_vuote():
    a = pd.DataFrame({"giornata": [1], "utile": [2.0]})
    b = pd.DataFrame({"giornata": [2], "utile": [np.nan]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = paper._accoda(a, pd.DataFrame(), b, colonne=["giornata", "utile"])
    assert d["giornata"].tolist() == [1, 2]
    assert paper._accoda(pd.DataFrame(), colonne=["x"]).columns.tolist() == ["x"]


def test_qualita_preferisce_il_vivo_e_pesa_il_totale(tmp_path, monkeypatch):
    monkeypatch.setattr(paper.vivo, "RADICE", tmp_path)
    s = "2026-27"
    riga = lambda g, n, bm, bb: {"giornata": g, "n": n, "p_media": 0.1, "frequenza": 0.1,
                                 "brier_modello": bm, "brier_ruolo": bb, "skill": 1 - bm / bb}
    paper._scrivi(s, "qualita", pd.DataFrame([riga(1, 100, 0.08, 0.10), riga(2, 300, 0.09, 0.10)])
                  .assign(modo=paper.RICOSTRUITA))
    pd.DataFrame([riga(2, 200, 0.06, 0.10), riga("totale", 200, 0.06, 0.10)]).to_csv(
        paper.vivo.cartella(s) / "qualita.csv", index=False)
    q = paper.qualita(s)
    assert q["giornata"].tolist() == [1, 2, "totale"]
    assert q["modo"].tolist()[:2] == [paper.RICOSTRUITA, paper.DAL_VIVO]
    tot = q.iloc[-1]
    assert tot["n"] == 300
    assert tot["brier_modello"] == pytest.approx((100 * 0.08 + 200 * 0.06) / 300)
    assert tot["skill"] == pytest.approx(1 - tot["brier_modello"] / 0.10)


def test_pagina_senza_dati(tmp_path, monkeypatch):
    monkeypatch.setattr(paper.vivo, "RADICE", tmp_path)
    d = paper.pagina("2026-27", "giornata 16: orari non ancora su football-data")
    dati = json.loads((d / "dati.json").read_text(encoding="utf-8"))
    assert dati["budget"] == paper.BUDGET and dati["giornate"] == [] and dati["puntate"] == []
    assert dati["candidati"] == [] and dati["kelly"]["cap_giocatore"] == paper.KP.cap_giocatore
    assert dati["stato"].startswith("Giornata 16")
    html = (d / "index.html").read_text(encoding="utf-8")
    assert "dati.json" in html and "quote sono simulate" in html and "Perché queste puntate" in html
    assert "modello.html" in html and "pipeline.html" in html and (d / "stile.css").exists()
    # le due pagine interattive usano la scheda comune e le formule disegnate da KaTeX (copiato con le sue cartelle)
    js = (d / "modello.js").read_text(encoding="utf-8")
    assert "COME È CALIBRATO" in js and "IL MODELLO MATEMATICO" in js and "Gli strumenti matematici" in js
    for pag in ("modello.html", "pipeline.html"):
        testo = (d / pag).read_text(encoding="utf-8")
        assert "modello.js" in testo and "katex/katex.min.js" in testo
    assert (d / "katex" / "katex.min.js").exists() and any((d / "katex" / "fonts").glob("*.woff2"))
    assert isinstance(dati["partite"], dict)
    m = dati["modello"]
    assert m["kelly"]["max_scommesse"] == paper.KP.max_scommesse and m["orari"]["ore_voti"] == paper.vivo.ORE_VOTI


def test_colonne_candidati_e_puntate():
    # le puntate sono i candidati con una puntata, più gli esiti
    assert paper.COL_PUNTATE[:len(paper.COL_CANDIDATI)] == paper.COL_CANDIDATI
    assert paper.COL_PUNTATE[len(paper.COL_CANDIDATI):] == ["entrato", "segna", "utile"]
