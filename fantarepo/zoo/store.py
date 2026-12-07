"""Archivio dello zoo: TimescaleDB (o un PostgreSQL qualsiasi) più una coda locale.

Connessione: variabile `ZOO_DB_URL` (anche nel file .env). Il valore
predefinito punta al container di `docker-compose.yml`:
    postgresql://zoo:zoo@localhost:5433/forecast_zoo

Coda locale: ogni esecuzione scrive prima le previsioni in
data/forecast_zoo/spool/ e poi le manda al database. Se il database è spento
(PC appena acceso, Docker non avviato) restano in coda e partono alla
prossima esecuzione, con la loro ora di registrazione originale: una
previsione fatta prima del fischio resta "dal vivo" anche se arriva al
database dopo. I file inviati si spostano in spool/inviati/ e fanno da copia
di sicurezza.
"""

import os
import re
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from fantarepo import config
from fantarepo.zoo import scoring
from fantarepo.zoo.forecasters import EVENT_COLUMNS, FORECASTERS, OUTCOME_COLUMNS
from fantarepo.zoo.signals import SIGNALS

SCHEMA_FILE = Path(__file__).with_name("schema.sql")
SPOOL = config.DATA_DIR / "forecast_zoo" / "spool"
DEFAULT_URL = "postgresql://zoo:zoo@localhost:5433/forecast_zoo"
READER = "zoo_reader"
FORECAST_DB_COLUMNS = ["issued_at", "event_id", "signal_id", "outcome", "forecaster_id",
                       "value", "model_version", "recorded_at"]


def url() -> str:
    return os.getenv("ZOO_DB_URL") or DEFAULT_URL


def connect(autocommit: bool = False):
    import psycopg
    return psycopg.connect(url(), autocommit=autocommit, connect_timeout=5)


def ping() -> tuple:
    """(raggiungibile, descrizione)."""
    try:
        with connect() as c:
            v = c.execute("SELECT version()").fetchone()[0].split(",")[0]
            ts = c.execute("SELECT extversion FROM pg_extension WHERE extname = 'timescaledb'").fetchone()
        return True, f"{v}" + (f", TimescaleDB {ts[0]}" if ts else ", senza TimescaleDB")
    except Exception as e:
        return False, str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__


# --------------------------------------------------------------------------- schema

def _statements(sql: str) -> list:
    """[(tag, istruzione)]: tag 'timescale', 'fallback' o None."""
    out = []
    for chunk in re.split(r";[ \t]*\r?\n", sql):
        code = [l for l in chunk.splitlines() if l.strip() and not l.strip().startswith("--")]
        if not code:
            continue
        marks = {l.strip() for l in chunk.splitlines()}
        tag = "timescale" if "-- @timescale" in marks else "fallback" if "-- @fallback" in marks else None
        out.append((tag, chunk.strip()))
    return out


def init_schema(log: Callable = print) -> bool:
    """Crea o aggiorna lo schema e il catalogo. Ritorna True se c'è TimescaleDB."""
    with connect(autocommit=True) as c:
        ts = c.execute("SELECT count(*) FROM pg_available_extensions "
                       "WHERE name = 'timescaledb'").fetchone()[0] > 0
        for tag, st in _statements(SCHEMA_FILE.read_text(encoding="utf-8")):
            if (tag == "timescale" and not ts) or (tag == "fallback" and ts):
                continue
            c.execute(st)
        sync_catalog(c)
        # utente di sola lettura per Grafana e simili, se esiste (lo crea deploy/db-init)
        if c.execute(f"SELECT 1 FROM pg_roles WHERE rolname = '{READER}'").fetchone():
            c.execute(f"GRANT USAGE ON SCHEMA zoo TO {READER}")
            c.execute(f"GRANT SELECT ON ALL TABLES IN SCHEMA zoo TO {READER}")
            c.execute(f"ALTER DEFAULT PRIVILEGES IN SCHEMA zoo GRANT SELECT ON TABLES TO {READER}")
    log("schema pronto " + ("(TimescaleDB: hypertable e aggregati continui)" if ts else
                             "(PostgreSQL senza TimescaleDB: tabelle e viste normali)"))
    return ts


# --------------------------------------------------------------------------- esecuzioni

def run_start(command: str) -> Optional[int]:
    """Registra l'inizio di un'esecuzione. None se il database non risponde:
    la pipeline va avanti lo stesso (la coda locale esiste per questo)."""
    import socket
    try:
        with connect() as c:
            rid = c.execute("INSERT INTO zoo.run (command, host) VALUES (%s, %s) RETURNING run_id",
                            (command, socket.gethostname())).fetchone()[0]
            c.commit()
            return rid
    except Exception:
        return None


def run_end(run_id: Optional[int], ok: bool, details=None, error: Optional[str] = None) -> None:
    if run_id is None:
        return
    import json
    try:
        with connect() as c:
            c.execute("UPDATE zoo.run SET finished_at = now(), status = %s, details = %s::jsonb, error = %s "
                      "WHERE run_id = %s",
                      ("ok" if ok else "errore", json.dumps(details, default=str), error, run_id))
            c.commit()
    except Exception:
        pass


def sync_catalog(c) -> None:
    with c.cursor() as cur:
        cur.executemany(
            "INSERT INTO zoo.signal (signal_id, entity, kind, outcomes, metric, description) "
            "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (signal_id) DO UPDATE SET "
            "entity = EXCLUDED.entity, kind = EXCLUDED.kind, outcomes = EXCLUDED.outcomes, "
            "metric = EXCLUDED.metric, description = EXCLUDED.description",
            [(s.id, s.entity, s.kind, list(s.outcomes), s.metric, s.description)
             for s in SIGNALS.values()])
        cur.executemany(
            "INSERT INTO zoo.forecaster (forecaster_id, family, description) VALUES (%s, %s, %s) "
            "ON CONFLICT (forecaster_id) DO UPDATE SET family = EXCLUDED.family, "
            "description = EXCLUDED.description",
            [(k, v["family"], v["description"]) for k, v in FORECASTERS.items()])


# --------------------------------------------------------------------------- lettura/scrittura

def read_df(c, query: str, params=None) -> pd.DataFrame:
    cur = c.execute(query, params)
    return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])


def _records(df: pd.DataFrame, cols: list):
    d = df[cols].astype(object)
    d = d.where(pd.notna(d), None)
    for row in d.itertuples(index=False, name=None):
        yield tuple(v.item() if isinstance(v, np.generic) else v for v in row)


def _copy_insert(c, table: str, df: pd.DataFrame, cols: list, conflict: str) -> int:
    """COPY in una tabella temporanea, poi INSERT ... ON CONFLICT: veloce anche
    per centinaia di migliaia di righe, e idempotente."""
    if df.empty:
        return 0
    tmp = "tmp_" + table.split(".")[-1]
    names = ", ".join(cols)
    c.execute(f"DROP TABLE IF EXISTS {tmp}")
    c.execute(f"CREATE TEMP TABLE {tmp} (LIKE {table} INCLUDING DEFAULTS)")
    with c.cursor() as cur:
        with cur.copy(f"COPY {tmp} ({names}) FROM STDIN") as cp:
            for r in _records(df, cols):
                cp.write_row(r)
        n = cur.execute(f"INSERT INTO {table} ({names}) SELECT {names} FROM {tmp} {conflict}").rowcount
    c.execute(f"DROP TABLE {tmp}")
    return n


def upsert_events(c, events: pd.DataFrame) -> int:
    ev = events.drop_duplicates("event_id", keep="last").copy()
    ev["round"] = ev["round"].astype("Int64")
    return _copy_insert(c, "zoo.event", ev, EVENT_COLUMNS,
                        "ON CONFLICT (event_id) DO UPDATE SET "
                        "starts_at = COALESCE(EXCLUDED.starts_at, zoo.event.starts_at), "
                        "round = COALESCE(EXCLUDED.round, zoo.event.round), updated_at = now()")


def _dedupe(c, df: pd.DataFrame) -> pd.DataFrame:
    """Toglie le previsioni identiche all'ultima già registrata (stessi valori,
    stessa versione): il registro cresce solo quando qualcosa cambia."""
    last = read_df(c, """
        SELECT DISTINCT ON (event_id, signal_id, forecaster_id, outcome)
               event_id, signal_id, forecaster_id, outcome, value AS value_db,
               model_version AS version_db
        FROM zoo.forecast WHERE event_id = ANY(%s)
        ORDER BY event_id, signal_id, forecaster_id, outcome, issued_at DESC""",
                   (df["event_id"].unique().tolist(),))
    if last.empty:
        return df
    key = ["event_id", "signal_id", "forecaster_id"]
    m = df.merge(last, on=key + ["outcome"], how="left")
    same = ((m["value"] - m["value_db"]).abs() < 1e-9) & (m["model_version"] == m["version_db"])
    unchanged = same.groupby([m[k] for k in key]).transform("all")
    return df[~unchanged.to_numpy()]


def insert_forecasts(c, df: pd.DataFrame, dedupe: bool = True) -> int:
    if df.empty:
        return 0
    df = df.copy()
    if "recorded_at" not in df.columns:
        df["recorded_at"] = pd.Timestamp.now(tz="UTC")
    if dedupe:
        df = _dedupe(c, df)
    return _copy_insert(c, "zoo.forecast", df, FORECAST_DB_COLUMNS, "ON CONFLICT DO NOTHING")


def insert_outcomes(c, df: pd.DataFrame) -> int:
    return _copy_insert(c, "zoo.outcome", df, OUTCOME_COLUMNS, "ON CONFLICT DO NOTHING")


def unresolved_events(c) -> pd.DataFrame:
    return read_df(c, """SELECT event_id, season, home, away, starts_at FROM zoo.event e
                         WHERE entity = 'match' AND NOT EXISTS
                         (SELECT 1 FROM zoo.outcome o WHERE o.event_id = e.event_id)""")


def live_event_ids(c) -> set:
    """Eventi con almeno una previsione registrata prima dell'inizio."""
    d = read_df(c, """SELECT DISTINCT f.event_id FROM zoo.forecast f JOIN zoo.event e USING (event_id)
                      WHERE e.starts_at IS NOT NULL AND f.recorded_at < e.starts_at""")
    return set(d["event_id"]) if len(d) else set()


def rescore(c, since: Optional[pd.Timestamp] = None, log: Callable = print) -> int:
    """Ricalcola i punteggi degli eventi chiusi: quelli mai valutati e quelli
    iniziati dopo `since` (le quote di chiusura arrivano dopo la partita)."""
    since = since if since is not None else pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=45)
    ev = read_df(c, """
        SELECT event_id, starts_at FROM zoo.event e
        WHERE starts_at IS NOT NULL
          AND EXISTS (SELECT 1 FROM zoo.outcome o WHERE o.event_id = e.event_id)
          AND (starts_at >= %s OR NOT EXISTS (SELECT 1 FROM zoo.score s WHERE s.event_id = e.event_id))""",
                 (since.to_pydatetime(),))
    if ev.empty:
        return 0
    ids = ev["event_id"].tolist()
    fc = read_df(c, """SELECT issued_at, event_id, signal_id, outcome, forecaster_id, value, recorded_at
                       FROM zoo.forecast WHERE event_id = ANY(%s)""", (ids,))
    out = read_df(c, "SELECT event_id, signal_id, outcome, value FROM zoo.outcome WHERE event_id = ANY(%s)",
                  (ids,))
    sc = scoring.score_frame(fc, out, ev)
    n = _copy_insert(c, "zoo.score", sc, scoring.SCORE_COLUMNS,
                     "ON CONFLICT (event_id, signal_id, forecaster_id, metric, starts_at) DO UPDATE SET "
                     "value = EXCLUDED.value, issued_at = EXCLUDED.issued_at, live = EXCLUDED.live")
    log(f"punteggi: {len(ev)} eventi, {n} righe")
    return n


def scores(c) -> pd.DataFrame:
    return read_df(c, """SELECT s.*, e.season FROM zoo.score s JOIN zoo.event e USING (event_id)""")


# --------------------------------------------------------------------------- coda locale

def spool_put(events: pd.DataFrame, forecasts: pd.DataFrame) -> Optional[str]:
    if forecasts.empty:
        return None
    SPOOL.mkdir(parents=True, exist_ok=True)
    stem = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S%fZ")
    # tipi espliciti: fastparquet (usato sul server, dove pyarrow non gira)
    # non indovina colonne miste come Timestamp/None
    events = events.assign(starts_at=pd.to_datetime(events["starts_at"], utc=True),
                           round=pd.to_numeric(events["round"], errors="coerce").astype(float))
    events.to_parquet(SPOOL / f"{stem}.events.parquet", index=False)
    forecasts.to_parquet(SPOOL / f"{stem}.forecasts.parquet", index=False)
    return stem


def spool_pending() -> list:
    return sorted(p.name[:-len(".forecasts.parquet")] for p in SPOOL.glob("*.forecasts.parquet"))


def spool_flush(c, log: Callable = print) -> int:
    """Manda al database le previsioni in coda, dalla più vecchia."""
    done = SPOOL / "inviati"
    n = 0
    for stem in spool_pending():
        ev = pd.read_parquet(SPOOL / f"{stem}.events.parquet")
        fc = pd.read_parquet(SPOOL / f"{stem}.forecasts.parquet")
        upsert_events(c, ev)
        n += insert_forecasts(c, fc, dedupe=True)
        c.commit()
        done.mkdir(parents=True, exist_ok=True)
        for kind in ("events", "forecasts"):
            (SPOOL / f"{stem}.{kind}.parquet").replace(done / f"{stem}.{kind}.parquet")
    if n:
        log(f"coda: {n} righe di previsione inviate al database")
    return n
