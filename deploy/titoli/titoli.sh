#!/usr/bin/env bash
# Sul server, nel clone del repository (~/fantaRepo):
#   bash deploy/titoli/titoli.sh stato      container, ultime righe del log, saldo della simulazione
#   bash deploy/titoli/titoli.sh log        segue il log dei giri
#   bash deploy/titoli/titoli.sh giro       un giro subito (ciclo, paper e foto delle quote), dopo quello in corso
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
    # gli stessi comandi del pianificatore, con il suo lucchetto: se un giro è in corso
    # (anche quello che parte da solo dopo aggiorna) si aspetta che finisca
    docker compose exec -T titoli python -m fantarepo.titoli.servizio --una-volta ;;
  aggiorna)
    git -C ../.. pull --ff-only
    mkdir -p "$DATI/titoli_vivo/pagina"
    docker compose build -q && docker compose up -d ;;
  *) echo "uso: bash deploy/titoli/titoli.sh stato|log|giro|aggiorna"; exit 1 ;;
esac
