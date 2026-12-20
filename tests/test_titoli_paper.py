"""Test della simulazione in paper (senza file di dati veri)."""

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


def test_pagina_senza_dati(tmp_path, monkeypatch):
    monkeypatch.setattr(paper.vivo, "RADICE", tmp_path)
    monkeypatch.setattr(paper, "PAGINA", tmp_path / "pagina" / "index.html")
    f = paper.pagina("2026-27", "giornata 16: orari non ancora su football-data")
    testo = f.read_text(encoding="utf-8")
    assert "100,00 €" in testo and "quote sono simulate" in testo
