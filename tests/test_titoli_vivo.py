"""Test della modalità dal vivo dei titoli (senza file di dati veri)."""

import pandas as pd
import pytest

from fantarepo.titoli import vivo


def test_metriche():
    m = vivo.metriche([0.5, 0.5], [1, 0], [0.5, 0.5])
    assert m["brier_modello"] == pytest.approx(0.25)
    assert m["skill"] == pytest.approx(0.0)
    m = vivo.metriche([0.9, 0.1], [1, 0], [0.5, 0.5])
    assert m["skill"] == pytest.approx(1 - 0.01 / 0.25)


def test_fine_giornata_senza_recuperi():
    partite = pd.DataFrame({"team1": ["A", "C", "E"], "team2": ["B", "D", "F"]})
    orari = pd.DataFrame({"home": ["A", "C", "E"], "away": ["B", "D", "F"],
                          "kickoff": pd.to_datetime(["2026-12-12 14:00", "2026-12-14 19:45",
                                                     "2027-01-20 19:45"], utc=True)})
    # la terza partita è un recupero: la giornata finisce lunedì sera
    assert vivo._fine(partite, orari) == (pd.Timestamp("2026-12-14 19:45", tz="UTC"), 0)
    assert vivo._fine(partite, orari.iloc[:1]) == (pd.Timestamp("2026-12-12 14:00", tz="UTC"), 2)
    assert vivo._fine(partite, orari.iloc[:0]) == (None, 3)


def test_voti_attesi_dopo_ore_voti(monkeypatch):
    fine = pd.Timestamp("2026-12-14 19:45", tz="UTC")
    monkeypatch.setattr(vivo, "fine_giornata", lambda stagione, giornata: (fine, 0))
    presto = fine + pd.Timedelta(hours=vivo.ORE_VOTI - 1)
    assert not vivo.voti_attesi("2026-27", 15, ora=presto)[0]
    assert vivo.voti_attesi("2026-27", 15, ora=presto + pd.Timedelta(hours=1))[0]
    monkeypatch.setattr(vivo, "fine_giornata", lambda stagione, giornata: (None, 10))
    assert not vivo.voti_attesi("2026-27", 15)[0]      # orari ignoti: giornata non ancora giocata


def test_chiudi_scrive_esiti_e_qualita(tmp_path, monkeypatch):
    monkeypatch.setattr(vivo, "RADICE", tmp_path)
    pres = pd.DataFrame({"matchday": [1, 1, 1, 2, 2], "id": [1, 2, 3, 1, 3], "name": list("abcac"),
                         "role": ["A", "C", "D", "A", "D"], "team": "X", "goals": [1, 0, 0, 2, 0],
                         "pen": 0, "sv": False})
    monkeypatch.setattr(vivo.dati, "presenze", lambda stagione, rigenera=False: pres)
    prev = pd.DataFrame({"id": [1, 2, 3], "ruolo": ["A", "C", "D"], "tardiva": [False, False, True],
                         "p_gioca": [0.9, 0.5, 0.9], "p": [0.4, 0.2, 0.05]})
    prev.to_csv(vivo._file("2026-27", "previsioni", 2), index=False)
    prev.to_csv(vivo._file("2026-27", "previsioni", 3), index=False)     # giornata senza voti

    q = vivo.chiudi("2026-27", log=lambda *_: None)

    es = pd.read_csv(vivo._file("2026-27", "esiti", 2)).set_index("id")
    assert es["entrato"].to_dict() == {1: True, 2: False, 3: True}
    assert es["segna"].to_dict() == {1: True, 2: False, 3: False}
    assert not vivo._file("2026-27", "esiti", 3).exists()
    # qualità: conta solo il giocatore 1 (il 2 non è entrato, il 3 è tardivo)
    r = q[q["giornata"] == 2].iloc[0]
    assert r["n"] == 1
    assert r["brier_modello"] == pytest.approx(0.36)
    # p_gioca si misura su tutti i non tardivi: (0,9 − 1)² e (0,5 − 0)²
    assert r["brier_p_gioca"] == pytest.approx(0.13)
    assert (tmp_path / "2026-27" / "qualita.csv").exists()
