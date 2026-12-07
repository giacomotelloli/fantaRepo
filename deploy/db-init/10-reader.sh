#!/bin/sh
# Primo avvio del database: utente di sola lettura per Grafana. I permessi sulle
# tabelle li assegna `python -m fantarepo.zoo init`, che crea lo schema.
set -e
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<EOSQL
CREATE ROLE zoo_reader LOGIN PASSWORD '${ZOO_READER_PASSWORD}';
GRANT CONNECT ON DATABASE "${POSTGRES_DB}" TO zoo_reader;
EOSQL
