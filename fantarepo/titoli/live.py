"""Le schedine giocate davvero: il servizio che le riceve dalla pagina live.html e le regola.

    python -m fantarepo.titoli.live serve [--host 127.0.0.1] [--porta 8089] [--sito CARTELLA]

La pagina parla con /api/ (sul server nginx passa le richieste qui):
    GET    /api/live               schedine con gli esiti, conto, impostazioni
    POST   /api/schedine           una schedina nuova (JSON)
    DELETE /api/schedine/<id>      toglie una schedina caricata per sbaglio
    PUT    /api/impostazioni       il budget iniziale del conto vero
    POST   /api/ottimizza          le puntate ottime con le quote del tuo bookmaker (ottimo.py)

Le schedine stanno in titoli_vivo/<stagione>/live/schedine.json. L'esito di ogni giocata
viene dai file esiti_gNN.csv che vivo.py scrive quando escono i voti (entrato, segna),
come per la simulazione in paper: se il giocatore non entra in campo la giocata è
annullata e la puntata torna indietro.

Una schedina è di singole (ognuna con la sua puntata) o una multipla (una puntata sola,
le quote si moltiplicano, vince se vincono tutte; le annullate valgono 1).

Con LIVE_PIN nell'ambiente (dal .env, mai nel repository) ogni chiamata /api/ vuole
l'intestazione X-Pin. Dopo MAX_ERRORI_PIN PIN sbagliati in FINESTRA_PIN secondi il
servizio li rifiuta tutti fino a quando la finestra si svuota: sei cifre non si indovinano
provando.

Le puntate ottime partono dal listino della giornata da giocare che paper.py scrive nella
pagina (listino.json) e dalle quote che hai letto sul bookmaker; il saldo è quello del conto
vero. Si calcolano con ottimo.py, che usa pandas e scipy: si importa alla prima richiesta.
Il resto è solo libreria standard: il servizio è piccolo e parte in un attimo.
--sito serve anche i file della pagina, per provarla sul portatile senza nginx.
"""

from __future__ import annotations

import argparse
import csv
import hmac
import json
import math
import os
import secrets
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from fantarepo import config

RADICE = config.DATA_DIR / "titoli_vivo"          # come vivo.RADICE, senza importare pandas
PORTA = 8089
MAX_CORPO = 64 * 1024
BUDGET = 100.0                                   # come paper.BUDGET, finché non lo cambi dalla pagina
TIPI = ("singole", "multipla")
MAX_GIOCATE = 30
MAX_QUOTE = 120                                  # giocatori con la quota in una richiesta di puntate ottime
TZ = ZoneInfo("Europe/Rome")
MAX_ERRORI_PIN = 10
FINESTRA_PIN = 15 * 60                           # secondi
ATTESA_PIN_SBAGLIATO = 1.0                       # secondi di attesa prima di rispondere a un PIN sbagliato
_scrittura = threading.Lock()


class Invalida(ValueError):
    """Una richiesta da rifiutare con 400 e un messaggio per la pagina."""


# --------------------------------------------------------------------------- archivio

def file_schedine(stagione: str) -> Path:
    return RADICE / stagione / "live" / "schedine.json"


def carica(stagione: str) -> dict:
    f = file_schedine(stagione)
    d = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    imp = {"budget_iniziale": BUDGET, **(d.get("impostazioni") or {})}
    return {"impostazioni": imp, "schedine": list(d.get("schedine") or [])}


def salva(stagione: str, stato: dict) -> None:
    f = file_schedine(stagione)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(json.dumps(stato, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, f)                       # chi legge vede il file vecchio o il nuovo, mai a metà


# --------------------------------------------------------------------------- controlli

def _numero(x, nome: str, lo: float, hi: float) -> float:
    try:
        v = float(str(x).strip().replace(",", "."))
    except (TypeError, ValueError):
        raise Invalida(f"{nome}: serve un numero") from None
    if not math.isfinite(v) or not lo <= v <= hi:
        raise Invalida(f"{nome}: dev'essere fra {lo:g} e {hi:g}")
    return round(v, 2)


def _intero(x, nome: str, lo: int, hi: int) -> int:
    v = _numero(x, nome, lo, hi)
    if v != int(v):
        raise Invalida(f"{nome}: serve un numero intero")
    return int(v)


def _testo(x, nome: str, n: int, obbligatorio: bool = False) -> str:
    s = "" if x is None else " ".join(str(x).split())
    if len(s) > n:
        raise Invalida(f"{nome}: al massimo {n} caratteri")
    if obbligatorio and not s:
        raise Invalida(f"{nome}: manca")
    return s


def valida(d, ora: datetime | None = None) -> dict:
    """La schedina come si salva, dai dati della pagina; Invalida se qualcosa non va."""
    if not isinstance(d, dict):
        raise Invalida("serve una schedina (oggetto JSON)")
    tipo = d.get("tipo") or "singole"
    if tipo not in TIPI:
        raise Invalida("tipo: singole o multipla")
    giocate = d.get("giocate")
    if not isinstance(giocate, list) or not giocate:
        raise Invalida("serve almeno una giocata")
    if len(giocate) > MAX_GIOCATE:
        raise Invalida(f"al massimo {MAX_GIOCATE} giocate per schedina")
    if tipo == "multipla" and len(giocate) < 2:
        raise Invalida("una multipla vuole almeno due giocate")
    righe = []
    for i, g in enumerate(giocate, 1):
        if not isinstance(g, dict):
            raise Invalida(f"giocata {i}: non valida")
        r = {"id": _intero(g.get("id"), f"giocata {i}, giocatore", 1, 10**9),
             "nome": _testo(g.get("nome"), f"giocata {i}, nome", 60, obbligatorio=True),
             "squadra": _testo(g.get("squadra"), f"giocata {i}, squadra", 30),
             "quota": _numero(g.get("quota"), f"giocata {i}, quota", 1.01, 1000)}
        if tipo == "singole":
            r["puntata"] = _numero(g.get("puntata"), f"giocata {i}, puntata", 0.01, 10000)
        righe.append(r)
    if tipo == "multipla" and len({r["id"] for r in righe}) < len(righe):
        raise Invalida("lo stesso giocatore compare due volte nella multipla")
    ora = ora or datetime.now(timezone.utc)
    out = {"id": secrets.token_hex(6), "creata": ora.astimezone(TZ).isoformat(timespec="seconds"),
           "giornata": _intero(d.get("giornata"), "giornata", 1, 38), "tipo": tipo,
           "bookmaker": _testo(d.get("bookmaker"), "bookmaker", 40),
           "nota": _testo(d.get("nota"), "nota", 200), "giocate": righe}
    if tipo == "multipla":
        out["puntata"] = _numero(d.get("puntata"), "puntata", 0.01, 10000)
    return out


# --------------------------------------------------------------------------- esiti

def _vero(x) -> bool:
    return str(x).strip().lower() in ("true", "1", "1.0")


def esiti_giornata(stagione: str, giornata: int) -> dict | None:
    """{id: (entrato, segna)} dai voti della giornata; None se i voti non ci sono ancora."""
    f = RADICE / stagione / f"esiti_g{int(giornata):02d}.csv"
    if not f.exists():
        return None
    with open(f, newline="", encoding="utf-8") as fh:
        return {int(float(r["id"])): (_vero(r["entrato"]), _vero(r["entrato"]) and _vero(r["segna"]))
                for r in csv.DictReader(fh)}


def _stato(giocata: dict, es: dict | None) -> tuple:
    """(stato, senza_esito) di una giocata: in attesa, vinta, persa o annullata."""
    if es is None:
        return "in attesa", False
    e = es.get(giocata["id"])
    if e is None:                            # nessun voto per lui: non è sceso in campo
        return "annullata", True
    entrato, segna = e
    return ("vinta" if segna else "persa") if entrato else "annullata", False


def regola(sch: dict, es: dict | None) -> dict:
    """La schedina con lo stato di ogni giocata, la vincita possibile e l'utile."""
    righe = []
    for g in sch["giocate"]:
        st, senza = _stato(g, es)
        righe.append({**g, "stato": st, "senza_esito": senza})
    out = {**sch, "giocate": righe, "stato": "in attesa" if es is None else "regolata"}
    if sch["tipo"] == "singole":
        for r in righe:
            p, q = r["puntata"], r["quota"]
            r["utile"] = {"vinta": round(p * (q - 1), 2), "persa": -p, "annullata": 0.0}.get(r["stato"])
        out["puntata_totale"] = round(sum(r["puntata"] for r in righe), 2)
        out["vincita_potenziale"] = round(sum(r["puntata"] * r["quota"] for r in righe), 2)
        out["utile"] = None if es is None else round(sum(r["utile"] for r in righe), 2)
    else:
        p = sch["puntata"]
        q = math.prod(r["quota"] for r in righe)
        out["quota_totale"] = round(q, 2)
        out["puntata_totale"] = p
        out["vincita_potenziale"] = round(p * q, 2)
        if es is None:
            out["utile"] = None
        elif any(r["stato"] == "persa" for r in righe):
            out["utile"] = -p
        else:                                # le annullate valgono 1
            out["utile"] = round(p * (math.prod(r["quota"] for r in righe if r["stato"] == "vinta") - 1), 2)
    return out


def conto(schedine: list, impostazioni: dict) -> dict:
    """Saldo del conto vero: budget iniziale più l'utile delle schedine regolate."""
    reg = [s for s in schedine if s["stato"] == "regolata"]
    attesa = [s for s in schedine if s["stato"] != "regolata"]
    utile = round(sum(s["utile"] for s in reg), 2)
    budget = float(impostazioni.get("budget_iniziale", BUDGET))
    stati = [g["stato"] for s in reg for g in s["giocate"]]
    return {"budget_iniziale": budget, "utile": utile, "saldo": round(budget + utile, 2),
            "in_gioco": round(sum(s["puntata_totale"] for s in attesa), 2),
            "puntato": round(sum(s["puntata_totale"] for s in reg), 2),
            "schedine": len(schedine), "regolate": len(reg),
            "vinte": stati.count("vinta"), "perse": stati.count("persa"), "annullate": stati.count("annullata")}


def stato_pagina(stagione: str) -> dict:
    """Quello che la pagina mostra: schedine (le ultime prima) con gli esiti e il conto."""
    d = carica(stagione)
    esiti: dict = {}
    sch = []
    for s in d["schedine"]:
        g = int(s["giornata"])
        if g not in esiti:
            esiti[g] = esiti_giornata(stagione, g)
        sch.append(regola(s, esiti[g]))
    sch.sort(key=lambda s: (s["giornata"], s["creata"]), reverse=True)
    return {"stagione": stagione, "impostazioni": d["impostazioni"], "conto": conto(sch, d["impostazioni"]),
            "schedine": sch}


# --------------------------------------------------------------------------- operazioni

def aggiungi(stagione: str, dati, ora: datetime | None = None) -> dict:
    sch = valida(dati, ora)
    with _scrittura:
        st = carica(stagione)
        st["schedine"].append(sch)
        salva(stagione, st)
    tot = sch["puntata"] if sch["tipo"] == "multipla" else sum(g["puntata"] for g in sch["giocate"])
    _scrivi_log(f"schedina {sch['id']} caricata: giornata {sch['giornata']}, {sch['tipo']}, "
                f"{len(sch['giocate'])} giocate, {tot:.2f} €")
    return sch


def togli(stagione: str, ident: str) -> bool:
    with _scrittura:
        st = carica(stagione)
        resto = [s for s in st["schedine"] if s.get("id") != ident]
        if len(resto) == len(st["schedine"]):
            return False
        st["schedine"] = resto
        salva(stagione, st)
    _scrivi_log(f"schedina {ident} tolta")
    return True


def imposta(stagione: str, dati) -> dict:
    if not isinstance(dati, dict):
        raise Invalida("servono le impostazioni (oggetto JSON)")
    budget = _numero(dati.get("budget_iniziale"), "budget iniziale", 0, 1_000_000)
    with _scrittura:
        st = carica(stagione)
        st["impostazioni"]["budget_iniziale"] = budget
        salva(stagione, st)
    _scrivi_log(f"budget iniziale {budget:.2f} €")
    return st["impostazioni"]


def file_listino() -> Path:
    return RADICE / "pagina" / "listino.json"           # scritto da paper.pagina a ogni giro


def leggi_listino() -> dict | None:
    try:
        return json.loads(file_listino().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def ottimizza(stagione: str, dati, ora: datetime | None = None) -> dict:
    """Le puntate ottime sul saldo del conto vero con le quote {id, quota} lette sul bookmaker."""
    if not isinstance(dati, dict):
        raise Invalida("servono giornata e quote (oggetto JSON)")
    giornata = _intero(dati.get("giornata"), "giornata", 1, 38)
    quote = dati.get("quote")
    if not isinstance(quote, list) or not quote:
        raise Invalida("scrivi almeno una quota")
    if len(quote) > MAX_QUOTE:
        raise Invalida(f"al più {MAX_QUOTE} quote")
    q = {}
    for x in quote:
        if not isinstance(x, dict):
            raise Invalida("ogni quota è {id, quota}")
        q[_intero(x.get("id"), "id del giocatore", 1, 10**9)] = _numero(x.get("quota"), "quota", 1.01, 1000)
    lis = leggi_listino()
    if not lis or not lis.get("giocatori"):
        raise Invalida("non c'è il listino della giornata: si scrive quando la giornata è decisa")
    if int(lis["giornata"]) != giornata:
        raise Invalida(f"il listino è della {lis['giornata']}ª, non della {giornata}ª: ricarica la pagina")
    st = stato_pagina(stagione)
    saldo = st["conto"]["saldo"]
    import pandas as pd                                  # qui: solo questa richiesta li usa
    from fantarepo.titoli import ottimo
    ts = pd.Timestamp(ora or datetime.now(timezone.utc))
    out = ottimo.ottimizza(lis, q, saldo, ts.tz_localize("UTC") if ts.tzinfo is None else ts,
                           seme=int(stagione[:4]))
    out["in_gioco"] = round(sum(s["puntata_totale"] for s in st["schedine"]
                                if s["stato"] != "regolata" and int(s["giornata"]) == giornata), 2)
    _scrivi_log(f"puntate ottime per la {giornata}ª: {len(q)} quote, "
                f"{sum(1 for r in out['puntate'] if r['puntata'] > 0)} puntate per {out['puntato']:.2f} €")
    return out


def _scrivi_log(msg: str) -> None:
    print(f"{datetime.now(TZ):%d/%m %H:%M} [live] {msg}", flush=True)


# --------------------------------------------------------------------------- HTTP

class Gestore(SimpleHTTPRequestHandler):
    """Le chiamate /api/; con --sito anche i file della pagina."""

    server_version = "titoli-live"

    def _percorso(self) -> str:
        return urlsplit(self.path).path

    def _json(self, codice: int, corpo) -> None:
        b = json.dumps(corpo, ensure_ascii=False).encode("utf-8")
        self.send_response(codice)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _errore(self, codice: int, msg: str) -> None:
        self._json(codice, {"errore": msg})

    def _autorizzato(self) -> bool:
        """Controlla X-Pin se il servizio ha un PIN; se no risponde 401 o 429 e ritorna False."""
        srv = self.server
        if not srv.pin:
            return True
        with srv.lucchetto_pin:
            adesso = time.monotonic()
            while srv.errori_pin and adesso - srv.errori_pin[0] > FINESTRA_PIN:
                srv.errori_pin.popleft()
            if len(srv.errori_pin) >= MAX_ERRORI_PIN:
                minuti = math.ceil((FINESTRA_PIN - (adesso - srv.errori_pin[0])) / 60)
                self._errore(429, f"troppi PIN sbagliati: riprova fra {minuti} minuti")
                return False
        dato = (self.headers.get("X-Pin") or "").strip()
        if hmac.compare_digest(dato.encode("utf-8"), srv.pin.encode("utf-8")):
            return True
        if dato:                             # un tentativo sbagliato, non la prima visita senza PIN
            with srv.lucchetto_pin:
                srv.errori_pin.append(time.monotonic())
            _scrivi_log("PIN sbagliato")
            time.sleep(ATTESA_PIN_SBAGLIATO)
        self._errore(401, "PIN sbagliato" if dato else "serve il PIN")
        return False

    def _corpo(self):
        # solo JSON: un modulo di un altro sito non può mandarlo senza chiedere il permesso al browser
        if "application/json" not in (self.headers.get("Content-Type") or ""):
            raise Invalida("serve Content-Type: application/json")
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_CORPO:
            raise Invalida("richiesta troppo grande")
        try:
            return json.loads(self.rfile.read(n) or b"null")
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise Invalida("JSON non valido") from None

    def _esegui(self, fn) -> None:
        try:
            fn()
        except Invalida as e:
            self._errore(400, str(e))
        except Exception as e:               # il servizio resta su, la pagina vede l'errore
            _scrivi_log(f"errore su {self.command} {self._percorso()}: {e!r}")
            self._errore(500, "errore del servizio, guarda il log")

    def do_GET(self):
        p = self._percorso()
        if p == "/api/live":
            if self._autorizzato():
                self._esegui(lambda: self._json(200, stato_pagina(self.server.stagione)))
        elif p.startswith("/api/") or not self.server.sito:
            self._errore(404, "non trovato")
        else:
            super().do_GET()

    def do_HEAD(self):
        if self.server.sito and not self._percorso().startswith("/api/"):
            super().do_HEAD()
        else:
            self._errore(404, "non trovato")

    def do_POST(self):
        p = self._percorso()
        if p not in ("/api/schedine", "/api/ottimizza"):
            return self._errore(404, "non trovato")
        if not self._autorizzato():
            return

        def fn():
            if p == "/api/ottimizza":
                return self._json(200, ottimizza(self.server.stagione, self._corpo()))
            sch = aggiungi(self.server.stagione, self._corpo())
            self._json(201, {"aggiunta": sch["id"], **stato_pagina(self.server.stagione)})
        self._esegui(fn)

    def do_PUT(self):
        if self._percorso() != "/api/impostazioni":
            return self._errore(404, "non trovato")
        if not self._autorizzato():
            return

        def fn():
            imposta(self.server.stagione, self._corpo())
            self._json(200, stato_pagina(self.server.stagione))
        self._esegui(fn)

    def do_DELETE(self):
        p = self._percorso()
        if not p.startswith("/api/schedine/"):
            return self._errore(404, "non trovato")
        if not self._autorizzato():
            return

        def fn():
            if togli(self.server.stagione, p.rsplit("/", 1)[1]):
                self._json(200, stato_pagina(self.server.stagione))
            else:
                self._errore(404, "schedina non trovata")
        self._esegui(fn)

    def log_message(self, fmt, *args):      # le scritture le racconta _scrivi_log
        pass


def server(stagione: str, host: str = "127.0.0.1", porta: int = PORTA, sito: Path | None = None,
           pin: str | None = None):
    # senza --sito la cartella non esiste: SimpleHTTPRequestHandler non serve niente
    cartella = str(sito) if sito else str(RADICE / ".nessun-sito")
    srv = ThreadingHTTPServer((host, porta), partial(Gestore, directory=cartella))
    srv.stagione, srv.sito, srv.pin = stagione, sito, (pin or "").strip()
    srv.errori_pin, srv.lucchetto_pin = deque(), threading.Lock()
    srv.daemon_threads = True
    return srv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("comando", choices=["serve"])
    ap.add_argument("--stagione", default=config.CURRENT_SEASON)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 nel container, dietro nginx")
    ap.add_argument("--porta", type=int, default=PORTA)
    ap.add_argument("--sito", type=Path, help="serve anche la pagina da questa cartella (prove sul portatile)")
    a = ap.parse_args(argv)
    srv = server(a.stagione, a.host, a.porta, a.sito, config.LIVE_PIN)
    _scrivi_log(f"in ascolto su {a.host}:{a.porta}, stagione {a.stagione}, schedine in {file_schedine(a.stagione)}, "
                + ("PIN attivo" if srv.pin else "SENZA PIN: chiunque sulla rete può leggere e scrivere"))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
