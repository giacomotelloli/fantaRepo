-- Forecast Zoo: schema TimescaleDB (PostgreSQL + estensione timescaledb).
--
-- Idempotente: si può rieseguire (python -m fantarepo.zoo init).
-- Ogni istruzione finisce con ';' a fine riga perché store.init_schema le
-- esegue una alla volta, fuori da transazioni (le continuous aggregate non si
-- possono creare dentro una transazione).
--
-- Le istruzioni precedute dalla riga "-- @timescale" girano solo se l'estensione c'è,
-- quelle marcate "-- @fallback" solo se manca. Così lo stesso schema funziona
-- su un PostgreSQL qualsiasi (tabelle normali, viste normali) e su TimescaleDB
-- (hypertable partizionate nel tempo, aggregati continui).
--
-- Due tempi per ogni previsione:
--   issued_at    quando la previsione era disponibile (tempo di validità)
--   recorded_at  quando è stata registrata (tempo di transazione)
-- Una previsione è "dal vivo" se recorded_at < inizio dell'evento: è la sola
-- prova che il previsore non ha visto il risultato.

-- @timescale
CREATE EXTENSION IF NOT EXISTS timescaledb;

CREATE SCHEMA IF NOT EXISTS zoo;

-- Catalogo: cosa si prevede ------------------------------------------------
CREATE TABLE IF NOT EXISTS zoo.signal (
    signal_id   text PRIMARY KEY,
    entity      text NOT NULL,           -- match | player_match | season
    kind        text NOT NULL,           -- categorical | binary | count
    outcomes    text[] NOT NULL,
    metric      text NOT NULL,           -- regola di punteggio principale (più basso = meglio)
    description text
);

-- Catalogo: chi prevede -----------------------------------------------------
CREATE TABLE IF NOT EXISTS zoo.forecaster (
    forecaster_id text PRIMARY KEY,
    family        text NOT NULL,         -- model | market | baseline | external
    description   text
);

-- Eventi: partite (più avanti giocatore-partita e stagioni) ------------------
CREATE TABLE IF NOT EXISTS zoo.event (
    event_id   text PRIMARY KEY,         -- es. seriea:2026-27:inter-milan
    league     text NOT NULL,
    season     text NOT NULL,
    entity     text NOT NULL,
    round      int,                      -- giornata
    home       text,
    away       text,
    starts_at  timestamptz,              -- calcio d'inizio (UTC)
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS event_season_idx ON zoo.event (league, season, round);

-- Previsioni: una riga per (evento, segnale, previsore, esito, istante) -------
CREATE TABLE IF NOT EXISTS zoo.forecast (
    issued_at     timestamptz NOT NULL,
    event_id      text NOT NULL REFERENCES zoo.event (event_id),
    signal_id     text NOT NULL REFERENCES zoo.signal (signal_id),
    outcome       text NOT NULL,
    forecaster_id text NOT NULL REFERENCES zoo.forecaster (forecaster_id),
    value         double precision NOT NULL,
    model_version text,
    recorded_at   timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (event_id, signal_id, forecaster_id, outcome, issued_at)
);

-- @timescale
SELECT create_hypertable('zoo.forecast', by_range('issued_at', INTERVAL '90 days'),
                         if_not_exists => TRUE);

-- @fallback
CREATE INDEX IF NOT EXISTS forecast_issued_idx ON zoo.forecast (issued_at DESC);

-- Esecuzioni della pipeline: il registro di controllo -------------------------
CREATE TABLE IF NOT EXISTS zoo.run (
    run_id      bigserial PRIMARY KEY,
    command     text NOT NULL,            -- run | pubblica | backfill | ...
    started_at  timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    status      text NOT NULL DEFAULT 'in corso',   -- in corso | ok | errore
    details     jsonb,
    error       text,
    host        text
);

CREATE INDEX IF NOT EXISTS run_started_idx ON zoo.run (started_at DESC);

-- Esiti osservati, nello stesso formato delle previsioni ---------------------
CREATE TABLE IF NOT EXISTS zoo.outcome (
    event_id    text NOT NULL REFERENCES zoo.event (event_id),
    signal_id   text NOT NULL REFERENCES zoo.signal (signal_id),
    outcome     text NOT NULL,
    value       double precision NOT NULL,
    resolved_at timestamptz NOT NULL,
    recorded_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (event_id, signal_id, outcome)
);

-- Punteggi: la previsione valida (ultima emessa entro l'inizio) contro l'esito -
CREATE TABLE IF NOT EXISTS zoo.score (
    starts_at     timestamptz NOT NULL,
    event_id      text NOT NULL,
    signal_id     text NOT NULL,
    forecaster_id text NOT NULL,
    metric        text NOT NULL,
    value         double precision NOT NULL,
    issued_at     timestamptz NOT NULL,   -- quale previsione è stata valutata
    live          boolean NOT NULL,       -- registrata prima del fischio?
    PRIMARY KEY (event_id, signal_id, forecaster_id, metric, starts_at)
);

-- @timescale
SELECT create_hypertable('zoo.score', by_range('starts_at', INTERVAL '1 year'),
                         if_not_exists => TRUE);

-- Viste per chi legge (sito, notebook, Grafana) ------------------------------

-- ultima previsione di ogni previsore, per evento e segnale
CREATE OR REPLACE VIEW zoo.latest_forecast AS
SELECT DISTINCT ON (event_id, signal_id, forecaster_id, outcome)
       event_id, signal_id, forecaster_id, outcome, value, issued_at, recorded_at, model_version
FROM zoo.forecast
ORDER BY event_id, signal_id, forecaster_id, outcome, issued_at DESC;

-- medie per stagione; ATTENZIONE: previsori diversi possono coprire partite
-- diverse. Il confronto alla pari è in python (scoring.leaderboard, common=True)
CREATE OR REPLACE VIEW zoo.leaderboard AS
SELECT s.signal_id, s.forecaster_id, e.season, s.live, s.metric,
       count(*) AS n, avg(s.value) AS mean
FROM zoo.score s
JOIN zoo.event e USING (event_id)
GROUP BY s.signal_id, s.forecaster_id, e.season, s.live, s.metric;

-- andamento mese per mese (serie temporale dei punteggi)
-- @timescale
CREATE MATERIALIZED VIEW IF NOT EXISTS zoo.score_monthly
WITH (timescaledb.continuous, timescaledb.materialized_only = false) AS
SELECT time_bucket(INTERVAL '1 month', starts_at) AS month,
       signal_id, forecaster_id, metric, live,
       count(*) AS n, avg(value) AS mean
FROM zoo.score
GROUP BY month, signal_id, forecaster_id, metric, live
WITH NO DATA;

-- @timescale
SELECT add_continuous_aggregate_policy('zoo.score_monthly',
         start_offset => NULL, end_offset => INTERVAL '1 hour',
         schedule_interval => INTERVAL '1 day', if_not_exists => TRUE);

-- @fallback
CREATE OR REPLACE VIEW zoo.score_monthly AS
SELECT date_trunc('month', starts_at) AS month,
       signal_id, forecaster_id, metric, live,
       count(*) AS n, avg(value) AS mean
FROM zoo.score
GROUP BY month, signal_id, forecaster_id, metric, live;
