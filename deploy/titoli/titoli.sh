#!/usr/bin/env bash
# Sul server, nel clone del repository (~/fantaRepo):
#   bash deploy/titoli/titoli.sh stato      container, ultime righe del log, saldo della simulazione
#   bash deploy/titoli/titoli.sh log        segue il log dei giri
#   bash deploy/titoli/titoli.sh giro       un giro subito (ciclo, paper e foto delle quote), senza aspettare l'orario
#   bash deploy/titoli/titoli.sh aggiorna   git pull, ricostruisce l'immagine e riavvia
# I dati sono in dati_server/ nella radice del clone.
set -euo pipefail
cd "$(dirname "$0")"
export TITOLI_UID="$(id -u)" TITOLI_GID="$(id -g)"
DATI="../../dati_server"
LOG="$DATI/titoli_vivo/log/$(date +%Y-%m).log"
case "${1:-stato}" in
  stato)
    docker compose ps
    tail -n 15 "$LOG" 2>/dev/null || echo "(nessun log questo mese)"
    docker compose exec -T titoli python -m fantarepo.titoli.paper stato ;;
  log) tail -n 40 -f "$LOG" ;;
  giro)
    docker compose exec -T titoli python -m fantarepo.titoli.vivo ciclo --log --voti
    docker compose exec -T titoli python -m fantarepo.titoli.paper esegui --log
    if grep -q '^THE_ODDS_API_KEY=.' .env 2>/dev/null; then
      docker compose exec -T titoli python -m fantarepo.titoli.quote_vere giro --log
    fi ;;
  aggiorna)
    git -C ../.. pull --ff-only
    mkdir -p "$DATI/titoli_vivo/pagina"
    docker compose build -q && docker compose up -d ;;
  *) echo "uso: bash deploy/titoli/titoli.sh stato|log|giro|aggiorna"; exit 1 ;;
esac
