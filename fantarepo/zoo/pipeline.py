"""Forecast Zoo: la pipeline.

    python -m fantarepo.zoo init        crea o aggiorna lo schema nel database
    python -m fantarepo.zoo run         dati -> previsioni -> esiti -> punteggi
    python -m fantarepo.zoo pubblica    file JSON per il sito, caricati via FTP se configurato
    python -m fantarepo.zoo esporta     solo i file JSON, senza caricarli
    python -m fantarepo.zoo backfill    storico ricostruito dal 2019-20 (non dal vivo)
    python -m fantarepo.zoo stato       database, ultime esecuzioni, coda locale, classifica
    python -m fantarepo.zoo segnali     misura dei segnali (non serve il database)
    python -m fantarepo.zoo servizio    pianificatore: run + pubblica agli orari di ZOO_ORARI

Opzione comune: --log scrive anche in data/forecast_zoo/log/AAAA-MM.log.

`run`, ogni volta:
1. aggiorna risultati e quote (football-data), archivia le probabili
   formazioni e porta avanti il registro 1/X/2 (models/registro_1x2.py);
2. prevede le partite non ancora iniziate con tutti i previsori e mette le
   previsioni nella coda locale;
3. se il database risponde: svuota la coda, registra gli esiti delle partite
   giocate con le quote di chiusura e ricalcola i punteggi.
Se il database non risponde, il punto 3 salta e le previsioni restano in coda.

Le esecuzioni di run, pubblica e backfill si registrano nella tabella zoo.run
(inizio, fine, esito, conteggi, errore): è quello che mostra il pannello di
controllo.
"""

import argparse
import logging
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta
from typing import Callable

import pandas as pd

from fantarepo import config
from fantarepo.zoo import forecasters as F
from fantarepo.zoo import scoring, store

OUT_DIR = config.DATA_DIR / "forecast_zoo"
DEFAULT_ORARI = "09:30,12:00,14:30,17:30,20:15"   # mezz'ora prima degli orari tipici di inizio
log_ = logging.getLogger("forecast_zoo")


def _latest_probabili():
    from fantarepo.models.registro_1x2 import DIR
    files = sorted((DIR / "probabili").glob("*.parquet"))
    return pd.read_parquet(files[-1]) if files else None


def _update_data(log: Callable) -> None:
    """Dati freschi più registro 1/X/2; se il registro fallisce, almeno i dati."""
    from fantarepo.datasets import football_data as fd
    from fantarepo.models import registro_1x2
    # su un'installazione nuova mancano le stagioni passate: si scaricano una volta
    mancanti = [s for s in fd.all_seasons() if not fd.season_file(s).exists()
                and s != config.CURRENT_SEASON]
    if mancanti:
        log(f"scarico {len(mancanti)} stagioni passate da football-data")
        fd.download(seasons=mancanti, fixtures=False, log=log)
    try:
        registro_1x2.esegui(scarica=True, log=log)
    except Exception as e:
        log(f"registro 1/X/2 non eseguito ({e}): aggiorno solo i dati")
        try:
            fd.download(seasons=[config.CURRENT_SEASON], log=log)
        except Exception as e2:
            log(f"football-data non aggiornato ({e2}): uso i file su disco")


def run(download: bool = True, log: Callable = print) -> dict:
    from fantarepo.datasets import football_data as fd
    from fantarepo.datasets.calendar import load_calendar

    if download:
        _update_data(log)
    now = pd.Timestamp.now(tz="UTC")
    matches, fixtures = fd.load(), fd.load_fixtures()
    events, fc = F.upcoming_frames(matches, fixtures, load_calendar(), config.CURRENT_SEASON,
                                   prob=_latest_probabili(), now=now, log=log)
    fc["recorded_at"] = now
    store.spool_put(events, fc)
    res = {"partite_previste": int(events["event_id"].nunique()) if len(events) else 0,
           "previsioni_calcolate": len(fc), "in_coda": len(store.spool_pending())}

    ok, msg = store.ping()
    if not ok:
        log(f"database non raggiungibile ({msg}): {res['in_coda']} lotti restano in coda")
        res["database"] = "non raggiungibile"
        return res
    with store.connect() as c:
        res["previsioni_scritte"] = store.spool_flush(c, log=log)
        pending = store.unresolved_events(c)
        outs, close, evs = F.resolution_frames(matches, pending)
        store.upsert_events(c, evs)
        store.insert_forecasts(c, close, dedupe=False)
        store.insert_outcomes(c, outs)
        res["esiti"] = int(outs["event_id"].nunique())
        c.commit()
        res["punteggi"] = store.rescore(c, log=log)
        c.commit()
    res["in_coda"] = len(store.spool_pending())
    log(f"zoo: {res}")
    return res


def backfill(start: str = "2019-07-01", end=None, log: Callable = print) -> dict:
    """Storico ricostruito: ogni previsione usa solo i dati di prima della
    partita, ma è registrata adesso (recorded_at > starts_at), quindi nelle
    classifiche "dal vivo" non conta. Salta le partite già previste dal vivo."""
    from fantarepo.datasets import football_data as fd
    ev, fc, out = F.backfill_frames(fd.load(), start, end, log=log)
    with store.connect() as c:
        live = store.live_event_ids(c)
        if live:
            ev, fc, out = (d[~d["event_id"].isin(live)] for d in (ev, fc, out))
        fc = fc.assign(recorded_at=pd.Timestamp.now(tz="UTC"))
        store.upsert_events(c, ev)
        n_f = store.insert_forecasts(c, fc, dedupe=False)
        n_o = store.insert_outcomes(c, out)
        c.commit()
        n_s = store.rescore(c, log=log)
        c.commit()
    res = {"eventi": len(ev), "previsioni": n_f, "esiti": n_o, "punteggi": n_s}
    log(f"backfill: {res}")
    return res


def _fmt_leaderboard(lb: pd.DataFrame) -> str:
    cols = ["signal_id", "forecaster_id", "n", "metric", "score", "skill"]
    return lb[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}")


def status(log: Callable = print) -> int:
    ok, msg = store.ping()
    log(f"database {store.url().split('@')[-1]}: {msg}")
    log(f"coda locale: {len(store.spool_pending())} lotti da inviare")
    if not ok:
        return 1
    with store.connect() as c:
        n = store.read_df(c, """SELECT (SELECT count(*) FROM zoo.event) AS eventi,
                                       (SELECT count(*) FROM zoo.forecast) AS previsioni,
                                       (SELECT count(*) FROM zoo.outcome) AS esiti,
                                       (SELECT max(recorded_at) FROM zoo.forecast) AS ultima_previsione""")
        log("\n" + n.to_string(index=False))
        runs = store.read_df(c, """SELECT run_id, command, started_at, status,
                                          round(extract(epoch FROM finished_at - started_at)) AS secondi, error
                                   FROM zoo.run ORDER BY started_at DESC LIMIT 10""")
        if len(runs):
            runs["started_at"] = pd.to_datetime(runs["started_at"]).dt.tz_convert("Europe/Rome").dt.strftime("%d/%m %H:%M")
            runs["error"] = runs["error"].fillna("").str.slice(0, 60)
            log("\nUltime esecuzioni:\n" + runs.to_string(index=False))
        sc = store.scores(c)
    if sc.empty:
        return 0
    for live, title in ((False, "tutte (anche ricostruite)"), (True, "solo dal vivo")):
        s = sc[sc["live"]] if live else sc
        if len(s):
            log(f"\nClassifica, {title}, sulle stesse partite:\n" + _fmt_leaderboard(scoring.leaderboard(s)))
    return 0


def segnali(log: Callable = print) -> int:
    """Quali segnali si prevedono, e quanto (vedi measure.py)."""
    from fantarepo.zoo import measure
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    m = measure.match_report(log=log)
    m["leaderboard"].to_csv(OUT_DIR / "segnali_partite.csv", index=False)
    m["paired"].to_csv(OUT_DIR / "segnali_partite_confronti.csv", index=False)
    log("\nPARTITE (previsioni ricostruite giorno per giorno, dal 2019-20):\n"
        + _fmt_leaderboard(m["leaderboard"]))
    log("\nDifferenze appaiate (a - b, metrica principale; negativo = a meglio):\n"
        + m["paired"].to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    p = measure.player_report(log=log)
    p.to_csv(OUT_DIR / "segnali_giocatori.csv", index=False)
    log("\nGIOCATORI (chi e' sceso in campo; media del giocatore fino alla giornata prima):\n"
        + p.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    log(f"\nTabelle salvate in {OUT_DIR}")
    return 0


# --------------------------------------------------------------------------- pianificatore

def _next_time(orari, now: datetime) -> datetime:
    cands = []
    for day in (0, 1):
        d = now.date() + timedelta(days=day)
        for o in orari:
            h, m = map(int, o.split(":"))
            cands.append(datetime(d.year, d.month, d.day, h, m, tzinfo=now.tzinfo))
    return min(t for t in cands if t > now)


def servizio(log: Callable = print) -> int:
    """Gira per sempre: all'avvio e poi a ogni orario di ZOO_ORARI (ora
    italiana) esegue `run` e `pubblica`, ciascuno in un processo separato, così
    un errore o un crash di un'esecuzione non ferma il pianificatore."""
    from zoneinfo import ZoneInfo
    tz = ZoneInfo(F.TZ)
    orari = [o.strip() for o in os.getenv("ZOO_ORARI", DEFAULT_ORARI).split(",") if o.strip()]

    def esegui(*args) -> int:
        t0 = time.monotonic()
        rc = subprocess.run([sys.executable, "-m", "fantarepo.zoo", "--log", *args]).returncode
        log(f"[servizio] {' '.join(args)}: {'ok' if rc == 0 else f'ERRORE (codice {rc})'} "
            f"in {time.monotonic() - t0:.0f}s")
        return rc

    log(f"[servizio] orari: {', '.join(orari)} ({F.TZ})")
    for _ in range(30):                      # il database può metterci un po' a partire
        if esegui("init") == 0:
            break
        time.sleep(10)
    while True:
        if esegui("run") == 0 or store.ping()[0]:
            esegui("pubblica")
        nxt = _next_time(orari, datetime.now(tz))
        log(f"[servizio] prossima esecuzione: {nxt:%d/%m %H:%M}")
        while (wait := (nxt - datetime.now(tz)).total_seconds()) > 0:
            time.sleep(min(wait, 600))      # a piccoli passi: robusto a sospensioni e cambi d'ora


# --------------------------------------------------------------------------- riga di comando

def _tracked(command: str, fn, log: Callable) -> int:
    """Esegue e registra in zoo.run; il codice d'uscita è 1 se fallisce."""
    rid = store.run_start(command)
    try:
        res = fn()
        store.run_end(rid, True, res)
        return 0
    except Exception as e:
        log_.exception(f"{command} fallito")
        store.run_end(rid, False, error=f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
        return 1


def main(argv=None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    # SUPPRESS: altrimenti il default del sottocomando cancella un --log messo prima
    common.add_argument("--log", action="store_true", default=argparse.SUPPRESS,
                        help="scrive anche in data/forecast_zoo/log/")
    ap = argparse.ArgumentParser(prog="python -m fantarepo.zoo", parents=[common],
                                 description="Forecast Zoo: previsioni registrate nel tempo e misurate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", parents=[common], help="crea o aggiorna lo schema del database")
    r = sub.add_parser("run", parents=[common], help="aggiorna dati, previsioni, esiti e punteggi")
    r.add_argument("--senza-download", action="store_true")
    b = sub.add_parser("backfill", parents=[common], help="storico ricostruito (non dal vivo)")
    b.add_argument("--da", default="2019-07-01")
    b.add_argument("--a", default=None)
    sub.add_parser("esporta", parents=[common], help="scrive i file JSON per il sito")
    sub.add_parser("pubblica", parents=[common], help="esporta e carica via FTP")
    sub.add_parser("stato", parents=[common], help="database, esecuzioni, coda locale e classifica")
    sub.add_parser("segnali", parents=[common], help="misura dei segnali, senza database")
    sub.add_parser("servizio", parents=[common], help="pianificatore (per il container)")
    a = ap.parse_args(argv)

    handlers = [logging.StreamHandler()] if sys.stderr is not None else []   # pythonw: niente console
    if getattr(a, "log", False):
        (OUT_DIR / "log").mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(OUT_DIR / "log" / f"{pd.Timestamp.now():%Y-%m}.log",
                                            encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, handlers=handlers, format="%(asctime)s %(message)s")
    log = log_.info
    from fantarepo.zoo import export
    if a.cmd == "run":
        return _tracked("run", lambda: run(download=not a.senza_download, log=log), log)
    if a.cmd == "backfill":
        return _tracked("backfill", lambda: backfill(a.da, a.a, log=log), log)
    if a.cmd == "pubblica":
        return _tracked("pubblica", lambda: export.publish(log=log), log)
    try:
        if a.cmd == "init":
            store.init_schema(log=log)
        elif a.cmd == "esporta":
            export.export(log=log)
        elif a.cmd == "stato":
            return status(log=log)
        elif a.cmd == "segnali":
            return segnali(log=log)
        elif a.cmd == "servizio":
            return servizio(log=log)
        return 0
    except Exception:
        log_.exception(f"{a.cmd} fallito")
        return 1
