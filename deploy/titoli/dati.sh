#!/usr/bin/env bash
# Dal portatile (Git Bash): copia sul server i dati che non stanno su GitHub.
# Il codice invece arriva sul server con git: ~/fantaRepo è un clone del repository e
# si aggiorna lì con `bash deploy/titoli/titoli.sh aggiorna` (git pull, build, riavvio).
#
#   bash deploy/titoli/dati.sh               # prima installazione: dati e credenziali
#   bash deploy/titoli/dati.sh --voti        # solo i voti della stagione in corso
#   bash deploy/titoli/dati.sh --chiavi      # solo le chiavi del .env che sul server mancano
#   bash deploy/titoli/dati.sh utente@host
#
# I dati vanno in ~/fantaRepo/dati_server, che git ignora. Calendari e quotazioni ogni
# volta; voti dal 2024-25, risultati di football-data e data/titoli_vivo solo se sul
# server non ci sono ancora, perché poi li aggiorna il server. Le chiavi (credenziali di
# fantacalcio.it, The Odds API, PIN della pagina live) passano dal .env del portatile a deploy/titoli/.env del
# server una per una, solo se lì mancano, leggibili solo dall'utente; i valori passano
# per ssh e non si stampano mai.
# --voti è la riserva se il server riceve 403 da fantacalcio.it: il portatile scarica i
# voti e questo comando li copia sul server.
set -euo pipefail
SOLO_VOTI=0
SOLO_CHIAVI=0
TARGET="jack@domus"
CHIAVI="FANTACALCIO_USER FANTACALCIO_PASSWORD THE_ODDS_API_KEY ODDS_API_IO_KEY LIVE_PIN"
for a in "$@"; do
  case "$a" in
    --voti) SOLO_VOTI=1 ;;
    --chiavi) SOLO_CHIAVI=1 ;;
    *) TARGET="$a" ;;
  esac
done
DIR="${TITOLI_REMOTE_DIR:-fantaRepo}"
DATI="$DIR/dati_server"
cd "$(dirname "$0")/../.."

remote() { ssh -o BatchMode=yes "$TARGET" "$@"; }
# copia percorsi relativi a data/ del portatile dentro dati_server/ del server
send() { tar -C data --exclude=__pycache__ --exclude=.env -czf - "$@" | remote "mkdir -p '$DATI' && tar -xzf - -C '$DATI'"; }
# le chiavi del .env del portatile che nel .env del server mancano (il compose le legge da lì)
chiavi() {
  local env="$DIR/deploy/titoli/.env" n
  remote "umask 077 && touch '$env' && chmod 600 '$env'"
  for n in $CHIAVI; do
    grep -qE "^$n=." .env 2>/dev/null || continue
    if remote "grep -q '^$n=' '$env'"; then continue; fi
    echo "== $n -> deploy/titoli/.env"
    # a capo prima, se l'ultima riga del file non ce l'ha
    grep -E "^$n=" .env | tr -d '\r' | remote "[ -s '$env' ] && [ -n \"\$(tail -c1 '$env')\" ] && echo >> '$env'; cat >> '$env'"
  done
}

remote "test -d '$DIR/.git'" || { echo "Sul server manca il clone: git clone -b dev https://github.com/giacomotelloli/fantaRepo.git ~/$DIR"; exit 1; }

if [ "$SOLO_CHIAVI" = 1 ]; then
  chiavi
  echo "Fatto. Sul server: cd ~/$DIR && bash deploy/titoli/titoli.sh aggiorna (il container rilegge il .env)"
  exit 0
fi

if [ "$SOLO_VOTI" = 1 ]; then
  tag="$(.venv/Scripts/python.exe -c 'from fantarepo import config; print(config.CURRENT_SEASON.replace("-", "_"))')"
  echo "== voti $tag -> $TARGET"
  file=(data/fantacalcio/voti/Voti_Fantacalcio_Stagione_"$tag"_Giornata_*.xlsx)
  send "${file[@]#data/}"
  exit 0
fi

echo "== calendari e quotazioni -> $TARGET:~/$DATI"
send fantacalcio/history

if ! remote "test -d '$DATI/titoli_vivo'"; then
  echo "== voti, risultati e titoli dal vivo (prima installazione)"
  send --exclude=titoli_vivo/log fantacalcio/voti football_data titoli_vivo
  tar -czf - -C 2024-25 . | remote "tar -xzf - -C '$DATI/fantacalcio/voti'"
fi

chiavi
echo "Fatto. Sul server: cd ~/$DIR && bash deploy/titoli/titoli.sh aggiorna"
