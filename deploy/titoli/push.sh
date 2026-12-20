#!/usr/bin/env bash
# Dal portatile (Git Bash): copia su domus i titoli dal vivo e li (ri)avvia.
#
#   bash deploy/titoli/push.sh               # jack@domus, cartella ~/fantarepo-titoli
#   bash deploy/titoli/push.sh --voti        # solo i file voti della stagione in corso
#   bash deploy/titoli/push.sh utente@host
#
# Ogni volta: il codice (fantarepo/ e deploy/, mai i file .env), calendari e quotazioni.
# Solo la prima volta: i voti dal 2024-25, i risultati di football-data e data/titoli_vivo
# (previsioni, esiti e qualità fin qui), che poi vivono sul server.
# Le credenziali di fantacalcio.it passano dal .env del portatile a deploy/titoli/.env
# del server solo se lì mancano, leggibili solo dall'utente.
# --voti è la riserva se il server riceve 403 da fantacalcio.it: il portatile scarica i
# voti (attività "fantarepo titoli dal vivo") e questo comando li copia sul server.
set -euo pipefail
SOLO_VOTI=0
TARGET="jack@domus"
for a in "$@"; do
  case "$a" in
    --voti) SOLO_VOTI=1 ;;
    *) TARGET="$a" ;;
  esac
done
DIR="${TITOLI_REMOTE_DIR:-fantarepo-titoli}"
cd "$(dirname "$0")/../.."

remote() { ssh -o BatchMode=yes "$TARGET" "$@"; }
send() { tar --exclude=__pycache__ --exclude=.env -czf - "$@" | remote "mkdir -p '$DIR' && tar -xzf - -C '$DIR'"; }

if [ "$SOLO_VOTI" = 1 ]; then
  tag="$(.venv/Scripts/python.exe -c 'from fantarepo import config; print(config.CURRENT_SEASON.replace("-", "_"))')"
  echo "== voti $tag -> $TARGET"
  send data/fantacalcio/voti/Voti_Fantacalcio_Stagione_"$tag"_Giornata_*.xlsx
  exit 0
fi

echo "== codice -> $TARGET:~/$DIR"
send fantarepo deploy
echo "== calendari e quotazioni"
send data/fantacalcio/history

if ! remote "test -d '$DIR/data/titoli_vivo'"; then
  echo "== dati (prima installazione)"
  send --exclude=data/titoli_vivo/log data/fantacalcio/voti data/football_data data/titoli_vivo
  tar -czf - -C 2024-25 . | remote "tar -xzf - -C '$DIR/data/fantacalcio/voti'"
fi

if ! remote "test -s '$DIR/deploy/titoli/.env'"; then
  echo "== credenziali di fantacalcio.it -> deploy/titoli/.env"
  grep -E '^FANTACALCIO_(USER|PASSWORD)=' .env | remote "umask 077 && cat > '$DIR/deploy/titoli/.env'"
fi

echo "== build e avvio"
remote "cd '$DIR/deploy/titoli' && bash titoli.sh aggiorna && docker compose ps"
