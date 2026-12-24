"""Pianificatore del server: giri a orario e sveglie per la foto di chiusura delle quote."""

import json
from datetime import datetime, timezone

from fantarepo.titoli import servizio

ORARI = ["08:40", "12:10", "16:10", "19:40"]


def _roma(g, h, m):
    return datetime(2027, 1, g, h, m, tzinfo=servizio.TZ)


def _utc(g, h, m):
    return datetime(2027, 1, g, h, m, tzinfo=timezone.utc)


def test_sveglia_prima_della_partita_se_viene_prima_del_giro():
    # 15:00 di Roma = 14:00 UTC: sveglia alle 14:40, prima del giro delle 16:10
    assert servizio.sveglia(_roma(2, 12, 30), ORARI, [_utc(2, 14, 0)]) == (_roma(2, 14, 40), True)


def test_il_giro_basta_se_coincide_o_viene_prima():
    # 12:30 di Roma: la sveglia cadrebbe alle 12:10, proprio il giro (che fa anche le quote)
    assert servizio.sveglia(_roma(2, 9, 0), ORARI, [_utc(2, 11, 30)]) == (_roma(2, 12, 10), False)
    # senza partite, o con partite lontane, i giri a orario
    assert servizio.sveglia(_roma(2, 9, 0), ORARI, []) == (_roma(2, 12, 10), False)
    assert servizio.sveglia(_roma(2, 9, 0), ORARI, [_utc(5, 19, 45)]) == (_roma(2, 12, 10), False)
    # una partita già passata non sveglia nessuno
    assert servizio.sveglia(_roma(2, 21, 0), ORARI, [_utc(2, 19, 45)]) == (_roma(3, 8, 40), False)


def test_fischi_letti_dal_file_e_file_assente(tmp_path):
    f = tmp_path / "fischi.json"
    assert servizio.fischi(f) == []
    f.write_text(json.dumps({"fischi": ["2027-01-02T14:00:00+00:00", "2027-01-02T11:30:00Z"]}))
    assert servizio.fischi(f) == [_utc(2, 11, 30), _utc(2, 14, 0)]
    f.write_text("{rotto")
    assert servizio.fischi(f) == []


def test_comandi_con_e_senza_quote():
    assert servizio.comandi(True, False)[-1][:2] == ["fantarepo.titoli.paper", "esegui"]
    c = servizio.comandi(False, True)
    assert c[-1] == servizio.QUOTE and "--voti" not in c[0]


def test_un_giro_alla_volta(tmp_path):
    import threading
    import time
    f = tmp_path / "giro.lock"
    ordine = []

    def giro(nome):
        with servizio.in_fila(f):
            ordine.append(nome + " inizia")
            time.sleep(0.2)
            ordine.append(nome + " finisce")
    a = threading.Thread(target=giro, args=("a",))
    a.start()
    time.sleep(0.05)
    giro("b")
    a.join()
    if hasattr(__import__("os"), "fork"):          # su Windows il lucchetto non c'è
        assert ordine == ["a inizia", "a finisce", "b inizia", "b finisce"]
