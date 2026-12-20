"""Pianificatore sul server per i titoli dal vivo e la simulazione in paper.

    python -m fantarepo.titoli.servizio

Gira per sempre: all'avvio e poi agli orari di TITOLI_ORARI (ora italiana, separati
da virgole) esegue, ognuno in un processo separato perché un errore non fermi il
pianificatore:
1. python -m fantarepo.titoli.vivo ciclo --log --voti   risultati, voti, esiti, previsioni
2. python -m fantarepo.titoli.paper esegui --log        regolamento, puntate, pagina
Con TITOLI_VOTI=0 il ciclo non cerca i voti: arrivano dal portatile.
Il primo giro del mattino (dopo paper.ORA_DECISIONE) decide le puntate della giornata
il giorno della sua prima partita.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

DEFAULT_ORARI = "08:40,12:10,16:10,19:40"
TZ = ZoneInfo("Europe/Rome")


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


def giro(voti: bool) -> None:
    comandi = (["fantarepo.titoli.vivo", "ciclo", "--log"] + (["--voti"] if voti else []),
               ["fantarepo.titoli.paper", "esegui", "--log"])
    for args in comandi:
        t0 = time.monotonic()
        try:
            esito = subprocess.run([sys.executable, "-m", *args], timeout=1800).returncode
        except subprocess.TimeoutExpired:
            esito = "scaduto dopo 30 minuti"
        print(f"{datetime.now(TZ):%d/%m %H:%M} {args[0].split('.')[-1]} {args[1]}: "
              f"uscita {esito} in {time.monotonic() - t0:.0f} s", flush=True)


def main() -> int:
    orari = [o.strip() for o in os.getenv("TITOLI_ORARI", DEFAULT_ORARI).split(",") if o.strip()]
    voti = os.getenv("TITOLI_VOTI", "1") != "0"
    print(f"pianificatore: giri alle {', '.join(orari)}, voti {'dal server' if voti else 'dal portatile'}",
          flush=True)
    giro(voti)
    while True:
        t = prossimo(datetime.now(TZ), orari)
        while (attesa := (t - datetime.now(TZ)).total_seconds()) > 0:
            time.sleep(min(attesa, 600))      # a piccoli passi: robusto a sospensioni e cambi d'ora
        giro(voti)


if __name__ == "__main__":
    raise SystemExit(main())
