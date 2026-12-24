"""Pianificatore sul server per i titoli dal vivo e la simulazione in paper.

    python -m fantarepo.titoli.servizio              pianificatore, per sempre
    python -m fantarepo.titoli.servizio --una-volta  un giro subito (titoli.sh giro), poi esce

Gira per sempre: all'avvio e poi agli orari di TITOLI_ORARI (ora italiana, separati
da virgole) esegue, ognuno in un processo separato perché un errore non fermi il
pianificatore:
1. python -m fantarepo.titoli.vivo ciclo --log --voti   risultati, voti, esiti, previsioni
2. python -m fantarepo.titoli.paper esegui --log        regolamento, puntate, pagina
3. python -m fantarepo.titoli.quote_vere giro --log     foto delle quote vere (se c'è la chiave)
Con TITOLI_VOTI=0 il ciclo non cerca i voti: arrivano dal portatile.
Il primo giro dopo i voti di una giornata la regola e decide le puntate della prossima.
Con THE_ODDS_API_KEY nell'ambiente si sveglia anche ANTICIPO_FISCHIO prima di ogni calcio
d'inizio (letto da FISCHI, che scrive quote_vere giro) per la foto di chiusura.

Un giro alla volta: il pianificatore e --una-volta prendono lo stesso lucchetto (LUCCHETTO,
flock), così un giro lanciato a mano mentre ne gira uno a orario aspetta che finisca. Due
giri insieme deciderebbero due volte la stessa giornata e farebbero due volte le stesse foto.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from fantarepo import config

DEFAULT_ORARI = "08:40,12:10,16:10,19:40"
TZ = ZoneInfo("Europe/Rome")
FISCHI = config.DATA_DIR / "titoli_vivo" / "fischi.json"     # i calci d'inizio, da quote_vere giro
ANTICIPO_FISCHIO = timedelta(minutes=20)                     # la foto di chiusura, prima di ogni partita
QUOTE = ["fantarepo.titoli.quote_vere", "giro", "--log"]
LUCCHETTO = config.DATA_DIR / "titoli_vivo" / ".giro.lock"


@contextlib.contextmanager
def in_fila(f: Path | None = None):
    """Un giro alla volta fra processi (flock esclusivo); su Windows non serve e non c'è."""
    try:
        import fcntl
    except ImportError:
        yield
        return
    f = f if f is not None else LUCCHETTO
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def prossimo(ora: datetime, orari: list) -> datetime:
    """Il primo orario della lista dopo ora (oggi o domani)."""
    out = []
    for giorni in (0, 1):
        d = ora + timedelta(days=giorni)
        for o in orari:
            h, m = (int(x) for x in o.split(":"))
            t = d.replace(hour=h, minute=m, second=0, microsecond=0)
            if t > ora:
                out.append(t)
    return min(out)


def fischi(f: Path | None = None) -> list:
    """I calci d'inizio dei prossimi giorni lasciati da quote_vere giro; [] se mancano."""
    try:
        js = json.loads((f if f is not None else FISCHI).read_text(encoding="utf-8"))
        return sorted(datetime.fromisoformat(str(x).replace("Z", "+00:00")) for x in js["fischi"])
    except Exception:                       # file assente o rotto: restano i giri a orario
        return []


def sveglia(ora: datetime, orari: list, calci: list) -> tuple:
    """(quando, solo_quote): il prossimo giro, o prima la foto di chiusura di una partita."""
    t = prossimo(ora, orari)
    prima = [c - ANTICIPO_FISCHIO for c in calci if ora < c - ANTICIPO_FISCHIO < t]
    return (min(prima), True) if prima else (t, False)


def comandi(voti: bool, quote: bool) -> list:
    out = [["fantarepo.titoli.vivo", "ciclo", "--log"] + (["--voti"] if voti else []),
           ["fantarepo.titoli.paper", "esegui", "--log"]]
    return out + [QUOTE] if quote else out


def lancia(args: list) -> None:
    t0 = time.monotonic()
    try:
        esito = subprocess.run([sys.executable, "-m", *args], timeout=1800).returncode
    except subprocess.TimeoutExpired:
        esito = "scaduto dopo 30 minuti"
    print(f"{datetime.now(TZ):%d/%m %H:%M} {args[0].split('.')[-1]} {args[1]}: "
          f"uscita {esito} in {time.monotonic() - t0:.0f} s", flush=True)


def giro(voti: bool, quote: bool = False) -> None:
    with in_fila():
        for args in comandi(voti, quote):
            lancia(args)


def main() -> int:
    orari = [o.strip() for o in os.getenv("TITOLI_ORARI", DEFAULT_ORARI).split(",") if o.strip()]
    voti = os.getenv("TITOLI_VOTI", "1") != "0"
    quote = bool(os.getenv("THE_ODDS_API_KEY"))
    if "--una-volta" in sys.argv[1:]:
        giro(voti, quote)
        return 0
    print(f"pianificatore: giri alle {', '.join(orari)}, voti {'dal server' if voti else 'dal portatile'}, "
          f"quote vere {'anche prima di ogni partita' if quote else 'no (manca THE_ODDS_API_KEY)'}", flush=True)
    giro(voti, quote)
    while True:
        t, solo_quote = sveglia(datetime.now(TZ), orari, fischi() if quote else [])
        while (attesa := (t - datetime.now(TZ)).total_seconds()) > 0:
            time.sleep(min(attesa, 600))      # a piccoli passi: robusto a sospensioni e cambi d'ora
        if solo_quote:
            with in_fila():
                lancia(QUOTE)
        else:
            giro(voti, quote)


if __name__ == "__main__":
    raise SystemExit(main())
