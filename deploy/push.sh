#!/usr/bin/env bash
# Dal portatile (Git Bash): copia il Forecast Zoo sul server e lo (ri)avvia.
#
#   bash deploy/push.sh                # jack@domus, cartella ~/forecast-zoo
#   bash deploy/push.sh utente@host
#
# Copia il codice (fantarepo/ e deploy/, mai deploy/.env) e i dati che il server
# non sa procurarsi da solo:
#   - il calendario di fantacalcio.it (si scarica col login, dal portatile): sempre;
#   - il registro 1/X/2 e l'archivio delle probabili: solo la prima volta, poi
#     vivono sul server e non vengono piu' sovrascritti;
#   - le previsioni rimaste nella coda locale del portatile: passano al server.
# Risultati e quote (football-data) il server li scarica da se'.
set -euo pipefail
TARGET="${1:-jack@domus}"
DIR="${ZOO_REMOTE_DIR:-forecast-zoo}"
cd "$(dirname "$0")/.."

remote() { ssh -o BatchMode=yes "$TARGET" "$@"; }
send() { tar --exclude=__pycache__ --exclude=deploy/.env -czf - "$@" | remote "mkdir -p '$DIR' && tar -xzf - -C '$DIR'"; }

echo "== codice -> $TARGET:~/$DIR"
send fantarepo deploy

echo "== calendario"
send data/fantacalcio/seriea_calendar.xlsx

if ! remote "test -e '$DIR/data/registro_1x2/registro.jsonl'"; then
  if [ -d data/registro_1x2 ]; then
    echo "== registro 1/X/2 e probabili (prima installazione)"
    send --exclude=data/registro_1x2/log data/registro_1x2
  fi
fi

shopt -s nullglob
coda=(data/forecast_zoo/spool/*.parquet)
if [ ${#coda[@]} -gt 0 ]; then
  echo "== ${#coda[@]} file in coda -> server"
  send "${coda[@]}"
  mkdir -p data/forecast_zoo/spool/al-server
  mv "${coda[@]}" data/forecast_zoo/spool/al-server/
fi

echo "== build e avvio"
remote "cd '$DIR/deploy' && bash zoo.sh aggiorna"
