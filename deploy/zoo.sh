#!/usr/bin/env bash
# Pannello di controllo del Forecast Zoo sul server.
#
#   bash zoo.sh stato        container, ultime esecuzioni, classifica
#   bash zoo.sh esegui       esegue subito run + pubblica (senza aspettare l'orario)
#   bash zoo.sh pubblica     rigenera i JSON e li carica sul sito
#   bash zoo.sh log [N]      segue il log della pipeline (ultime N righe, default 100)
#   bash zoo.sh pausa        ferma le esecuzioni pianificate (database e pannello restano su)
#   bash zoo.sh riprendi     le fa ripartire
#   bash zoo.sh storico      ricarica lo storico ricostruito dal 2019-20
#   bash zoo.sh aggiorna     ricostruisce l'immagine e riavvia (dopo push.sh)
#   bash zoo.sh configura    crea .env con password casuali, se manca
#   bash zoo.sh psql         console SQL sul database
#   bash zoo.sh ferma        spegne tutto (i dati restano)
set -euo pipefail
cd "$(dirname "$0")"

dc() { docker compose "$@"; }

# comando della pipeline: dentro il container se gira, altrimenti in uno nuovo
zoo() {
  if [ -n "$(dc ps -q --status running zoo 2>/dev/null)" ]; then
    dc exec -T zoo python -m fantarepo.zoo "$@"
  else
    dc run --rm -T zoo python -m fantarepo.zoo "$@"
  fi
}

configura() {
  if [ -f .env ]; then
    echo ".env c'e' gia': non lo tocco"
  else
    cp .env.example .env
    for k in ZOO_DB_PASSWORD ZOO_READER_PASSWORD GRAFANA_ADMIN_PASSWORD; do
      sed -i "s/^$k=cambiami$/$k=$(openssl rand -hex 16)/" .env
    done
    sed -i "s/^ZOO_UID=.*/ZOO_UID=$(id -u)/; s/^ZOO_GID=.*/ZOO_GID=$(id -g)/" .env
    echo "creato .env con password casuali (password di Grafana: utente admin, vedi GRAFANA_ADMIN_PASSWORD)"
  fi
  chmod 600 .env
  mkdir -p ../data
}

case "${1:-aiuto}" in
  stato)      dc ps; echo; zoo stato ;;
  esegui)     zoo --log run && zoo --log pubblica ;;
  pubblica)   zoo --log pubblica ;;
  log)        dc logs -f --tail "${2:-100}" zoo ;;
  pausa)      dc stop zoo && echo "esecuzioni pianificate in pausa" ;;
  riprendi)   dc start zoo && echo "esecuzioni pianificate riprese" ;;
  storico)    zoo --log backfill ;;
  aggiorna)   configura; dc up -d --build --remove-orphans; dc ps ;;
  configura)  configura ;;
  psql)       dc exec db psql -U zoo forecast_zoo ;;
  ferma)      dc down ;;
  *)          sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//' ;;
esac
