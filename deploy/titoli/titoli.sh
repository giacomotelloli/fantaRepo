#!/usr/bin/env bash
# Sul server, dalla cartella deploy/titoli:
#   bash titoli.sh stato      container, ultime righe del log, saldo della simulazione
#   bash titoli.sh log        segue il log dei giri
#   bash titoli.sh giro       un giro subito (ciclo e paper), senza aspettare l'orario
#   bash titoli.sh aggiorna   ricostruisce l'immagine e riavvia (dopo push.sh)
set -euo pipefail
cd "$(dirname "$0")"
export TITOLI_UID="$(id -u)" TITOLI_GID="$(id -g)"
LOG="../../data/titoli_vivo/log/$(date +%Y-%m).log"
case "${1:-stato}" in
  stato)
    docker compose ps
    tail -n 15 "$LOG" 2>/dev/null || echo "(nessun log questo mese)"
    docker compose exec -T titoli python -m fantarepo.titoli.paper stato ;;
  log) tail -n 40 -f "$LOG" ;;
  giro)
    docker compose exec -T titoli python -m fantarepo.titoli.vivo ciclo --log --voti
    docker compose exec -T titoli python -m fantarepo.titoli.paper esegui --log ;;
  aggiorna)
    mkdir -p ../../data/titoli_vivo/pagina
    docker compose build -q && docker compose up -d ;;
  *) echo "uso: bash titoli.sh stato|log|giro|aggiorna"; exit 1 ;;
esac
