"""Quote vere del mercato marcatore da odds-api.io.

Prende le quote "segna sì" dei giocatori di Serie A dai bookmaker scelti nel piano,
le salva così come arrivano (per rifarci i conti) e le abbina al listone.

    python -m fantarepo.titoli.quote_vere prova              # verifica: c'è il marcatore?
    python -m fantarepo.titoli.quote_vere storico --da 2025-12-08 --a 2026-06-30

La chiave sta nel .env come ODDS_API_IO_KEY e non compare mai nei messaggi: requests
la metterebbe nell'URL degli errori, qui si toglie prima.

Formato (docs.odds-api.io, dicembre 2026): /v3/odds/multi dà, per ogni partita,
bookmakers = {nome: [{name: mercato, odds: [righe]}]}. Nei mercati giocatore il nome
sta in "label"; per "Anytime Goalscorer incl. Substitute" la quota del sì sta in
"over" con hdp 0,5. Per "Anytime Goalscorer" la documentazione non mostra un esempio:
la lettura accetta "over", "yes", "odds" o "price", e la prima chiamata vera lo dirà.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd
import requests

from fantarepo import config
from fantarepo.titoli import dati, vivo

BASE = "https://api.odds-api.io/v3"
SPORT = "football"
LEGA = "italy-serie-a"                  # da confermare con /v3/leagues alla prima chiamata
MERCATI = ("Anytime Goalscorer", "Anytime Goalscorer incl. Substitute")
CHIAVI_SI = ("over", "yes", "odds", "price")
TIMEOUT = 30

# nomi di squadra dei bookmaker che non contengono quello del listone
ALIAS_SQUADRE = {"internazionale": "Inter", "inter": "Inter", "hellas": "Verona"}   # "Inter Milan" non è il Milan
PAROLE_VUOTE = {"fc", "ac", "as", "ss", "us", "ssc", "acf", "bc", "calcio", "cfc", "1907", "1913", "1909"}


class ErroreQuote(RuntimeError):
    pass


# --------------------------------------------------------------------------- chiamate

def _chiave() -> str:
    if not config.ODDS_API_IO_KEY:
        raise ErroreQuote("Manca ODDS_API_IO_KEY nel file .env")
    return config.ODDS_API_IO_KEY


def _maschera(testo: str) -> str:
    k = config.ODDS_API_IO_KEY
    return testo.replace(k, "***") if k else testo


def chiama(percorso: str, sessione=None, **parametri) -> tuple:
    """GET su odds-api.io: (json, intestazioni). Errori senza la chiave nel testo."""
    parametri = {k: v for k, v in parametri.items() if v is not None}
    parametri["apiKey"] = _chiave()
    s = sessione or requests
    try:
        r = s.get(f"{BASE}{percorso}", params=parametri, timeout=TIMEOUT)
    except requests.RequestException as e:
        raise ErroreQuote(f"{percorso}: {_maschera(str(e))}") from None
    if r.status_code != 200:
        try:
            msg = r.json().get("error", r.text)
        except ValueError:
            msg = r.text
        raise ErroreQuote(f"{percorso}: HTTP {r.status_code} {_maschera(str(msg))[:300]}")
    return r.json(), r.headers


def rimaste(intestazioni) -> str:
    return intestazioni.get("x-ratelimit-remaining", "?")


def leghe_italiane(sessione=None) -> list:
    js, _ = chiama("/leagues", sessione, sport=SPORT, all="true")
    return [x for x in js if "italy" in str(x.get("slug", "")).lower()]


def bookmaker_scelti(sessione=None):
    js, _ = chiama("/bookmakers/selected", sessione)
    return js


def eventi(da: pd.Timestamp, a: pd.Timestamp, sessione=None) -> list:
    js, _ = chiama("/events", sessione, sport=SPORT, league=LEGA, status="pending",
                   **{"from": _rfc(da), "to": _rfc(a)})
    return sorted(js, key=lambda e: e.get("date", ""))


def quote_partite(ids: list, bookmakers: list, sessione=None) -> tuple:
    """Quote marcatore di più partite (10 per chiamata). (lista di eventi, richieste rimaste)."""
    out, resto = [], "?"
    for i in range(0, len(ids), 10):
        js, hd = chiama("/odds/multi", sessione, eventIds=",".join(str(x) for x in ids[i:i + 10]),
                        bookmakers=",".join(bookmakers), markets=",".join(MERCATI))
        out += js if isinstance(js, list) else [js]
        resto = rimaste(hd)
    return out, resto


def chiusure(da: pd.Timestamp, a: pd.Timestamp, bookmakers: list, sessione=None):
    """Quote di chiusura delle partite giocate (solo piani a pagamento), 100 per pagina."""
    skip = 0
    while True:
        js, _ = chiama("/historical/closing-lines", sessione, sport=SPORT, leagues=LEGA,
                       **{"from": _rfc(da), "to": _rfc(a)}, markets=",".join(MERCATI),
                       bookmakers=",".join(bookmakers), limit=100, skip=skip)
        pagina = js if isinstance(js, list) else js.get("data", [])
        yield pagina
        if len(pagina) < 100:
            return
        skip += 100


def _rfc(t: pd.Timestamp) -> str:
    t = pd.Timestamp(t)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------- lettura

def _prezzo(riga: dict):
    for k in CHIAVI_SI:
        v = riga.get(k)
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if v > 1.0:
            return k, v
    return None, None


def righe_marcatore(evento: dict) -> pd.DataFrame:
    """Una riga per partita, bookmaker, mercato e giocatore con la quota del sì."""
    righe = []
    for bk, mercati in (evento.get("bookmakers") or {}).items():
        for m in mercati or []:
            if m.get("name") not in MERCATI:
                continue
            for r in m.get("odds") or []:
                giocatore = r.get("label")
                chiave, quota = _prezzo(r)
                if not giocatore or quota is None:
                    continue
                righe.append({"evento": evento.get("id"), "data": evento.get("date"),
                              "casa": evento.get("home"), "trasferta": evento.get("away"),
                              "bookmaker": bk, "mercato": m["name"], "giocatore": giocatore,
                              "quota": quota, "campo": chiave,
                              "aggiornata": m.get("updatedAt") or r.get("updatedAt")})
    return pd.DataFrame(righe, columns=["evento", "data", "casa", "trasferta", "bookmaker", "mercato",
                                        "giocatore", "quota", "campo", "aggiornata"])


# --------------------------------------------------------------------------- abbinamento al listone

def norm(s) -> str:
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def squadra_listone(nome: str, squadre) -> str | None:
    """Il nome del listone per una squadra scritta dal bookmaker ("Inter Milan" → Inter)."""
    t = [x for x in norm(nome).split() if x not in PAROLE_VUOTE]
    for k, v in ALIAS_SQUADRE.items():
        if k in t:
            return v
    for s in squadre:
        ns = norm(s).split()
        if ns and all(x in t for x in ns):
            return s
    return None


def _parti(nome_listone: str) -> tuple:
    """("Pellegrini Lu.") → (["pellegrini"], ["lu"]): cognome e iniziali."""
    pezzi = str(nome_listone).split()
    iniz = [norm(p) for p in pezzi if p.endswith(".") and len(p) <= 4]
    cogn = norm(" ".join(p for p in pezzi if not (p.endswith(".") and len(p) <= 4))).split()
    return cogn, iniz


def _contiene(token: list, seq: list) -> bool:
    n = len(seq)
    return n > 0 and any(token[i:i + n] == seq for i in range(len(token) - n + 1))


def abbina_giocatore(etichetta: str, candidati: pd.DataFrame):
    """id del listone per il nome del bookmaker, fra i candidati (id, name); None se dubbio."""
    t = norm(etichetta).split()
    buoni = []
    for r in candidati.itertuples():
        cogn, iniz = _parti(r.name)
        if not _contiene(t, cogn):
            continue
        resto = [x for x in t if x not in cogn]
        if iniz and not any(x.startswith(i) for i in iniz for x in resto):
            continue
        buoni.append((len(cogn) + len(iniz), r.id))
    if not buoni:
        return None
    buoni.sort(reverse=True)
    if len(buoni) > 1 and buoni[0][0] == buoni[1][0]:
        return None
    return int(buoni[0][1])


def abbina(righe: pd.DataFrame, listone: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge id, nome e squadra del listone. Cerca fra i giocatori delle due squadre,
    poi (chi ha cambiato squadra) in tutto il listone."""
    righe = righe.copy()
    squadre = sorted(listone["team"].unique())
    cache = {}
    ids, fuori = [], []
    for r in righe.itertuples():
        k = (r.giocatore, r.casa, r.trasferta)
        if k not in cache:
            sq = {squadra_listone(r.casa, squadre), squadra_listone(r.trasferta, squadre)} - {None}
            i = abbina_giocatore(r.giocatore, listone[listone["team"].isin(sq)])
            cache[k] = (i, False) if i is not None else (abbina_giocatore(r.giocatore, listone), True)
        ids.append(cache[k][0])
        fuori.append(cache[k][0] is not None and cache[k][1])
    righe["id"] = pd.array(ids, dtype="Int64")
    righe["fuori_squadra"] = fuori          # abbinato a un giocatore di un'altra squadra del listone: da controllare
    info = listone.set_index("id")[["name", "team", "role"]]
    return righe.join(info, on="id")


# --------------------------------------------------------------------------- archivio

def cartella(stagione: str) -> Path:
    return vivo.RADICE / stagione / "quote_vere"


def salva_grezzo(stagione: str, tipo: str, contenuto, ora: pd.Timestamp) -> Path:
    d = cartella(stagione) / tipo
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{ora:%Y%m%d-%H%M%S}.json.gz"
    with gzip.open(f, "wt", encoding="utf-8") as fh:
        json.dump(contenuto, fh, ensure_ascii=False)
    return f


def accoda(stagione: str, nome: str, tab: pd.DataFrame) -> Path:
    f = cartella(stagione) / nome
    f.parent.mkdir(parents=True, exist_ok=True)
    tab.to_csv(f, mode="a", header=not f.exists(), index=False)
    return f


# --------------------------------------------------------------------------- comandi

def prova(stagione: str, bookmakers: list, giorni: int = 10, log=print) -> pd.DataFrame:
    """La verifica: lega, bookmaker scelti, prossime partite, e se c'è il mercato marcatore."""
    ora = pd.Timestamp.now(tz="UTC")
    with requests.Session() as s:
        leghe = leghe_italiane(s)
        log("Leghe italiane: " + ", ".join(f"{x.get('slug')} ({x.get('eventsCount')})" for x in leghe))
        if LEGA not in {x.get("slug") for x in leghe}:
            raise ErroreQuote(f"La lega {LEGA} non c'è: correggere LEGA con uno degli slug sopra")
        if not bookmakers:
            scelti = bookmaker_scelti(s)
            log(f"Bookmaker scelti nel piano: {json.dumps(scelti, ensure_ascii=False)[:300]}")
            bookmakers = _nomi_scelti(scelti)
        if not bookmakers:
            raise ErroreQuote("Nessun bookmaker: sceglierli nel piano o passarli con --bookmaker")
        ev = eventi(ora, ora + pd.Timedelta(days=giorni), s)
        log(f"Partite di Serie A nei prossimi {giorni} giorni: {len(ev)}")
        if not ev:
            return pd.DataFrame()
        grezzo, resto = quote_partite([e["id"] for e in ev], bookmakers, s)
    f = salva_grezzo(stagione, "prove", grezzo, ora.tz_convert("Europe/Rome"))
    tab = pd.concat([righe_marcatore(e) for e in grezzo], ignore_index=True)
    log(f"Salvato {f.name}; richieste rimaste quest'ora: {resto}")
    for bk in bookmakers:
        for m in MERCATI:
            t = tab[(tab["bookmaker"] == bk) & (tab["mercato"] == m)]
            log(f"  {bk:<20} {m:<38} partite {t['evento'].nunique():>2}/{len(ev)}, giocatori {len(t):>4}"
                + (f", quota letta da '{t['campo'].mode()[0]}'" if len(t) else ""))
    if len(tab):
        tab = abbina(tab, dati.quotazioni(stagione))
        acc = tab["id"].notna().mean()
        log(f"Abbinati al listone: {acc:.0%} dei nomi")
        senza = tab.loc[tab["id"].isna(), "giocatore"].drop_duplicates().head(15).tolist()
        if senza:
            log("  senza abbinamento, per esempio: " + ", ".join(senza))
        es = tab.dropna(subset=["id"]).sort_values("quota").head(8)
        for r in es.itertuples():
            log(f"  {r.giocatore} → {r.name} ({r.team}): {r.quota:.2f}, implicita {1 / r.quota:.0%} [{r.bookmaker}]")
        accoda(stagione, "prove.csv", tab.assign(presa=ora.isoformat()))
    else:
        log("Nessuna quota marcatore: i bookmaker scelti non lo passano per queste partite.")
    return tab


def _nomi_scelti(js) -> list:
    """I nomi dei bookmaker da /bookmakers/selected (formato non documentato)."""
    if isinstance(js, list):
        return [x if isinstance(x, str) else x.get("name") for x in js if x]
    if isinstance(js, dict):
        for k in ("bookmakers", "selected", "data"):
            if k in js:
                return _nomi_scelti(js[k])
    return []


def storico(stagione: str, da: str, a: str, bookmakers: list, log=print) -> pd.DataFrame:
    """Scarica le quote di chiusura (con gli esiti) fra due date, per il backtest."""
    ora = pd.Timestamp.now(tz="Europe/Rome")
    tutte = []
    with requests.Session() as s:
        for k, pagina in enumerate(chiusure(pd.Timestamp(da), pd.Timestamp(a), bookmakers, s)):
            salva_grezzo(stagione, "chiusure", pagina, ora + pd.Timedelta(seconds=k))
            tutte += [righe_marcatore(e) for e in pagina]
    tab = pd.concat(tutte, ignore_index=True) if tutte else righe_marcatore({})
    log(f"Chiusure: {tab['evento'].nunique()} partite, {len(tab)} quote marcatore")
    if len(tab):
        tab = abbina(tab, dati.quotazioni(stagione))
        log(f"Abbinati al listone: {tab['id'].notna().mean():.0%}")
        accoda(stagione, "chiusure.csv", tab)
    return tab


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("comando", choices=["prova", "storico"])
    ap.add_argument("--stagione", default=config.CURRENT_SEASON)
    ap.add_argument("--bookmaker", action="append", default=[],
                    help="nome esatto come in /v3/bookmakers (es. 'Snai IT'); ripetibile")
    ap.add_argument("--giorni", type=int, default=10)
    ap.add_argument("--da")
    ap.add_argument("--a")
    a = ap.parse_args(argv)
    pd.set_option("display.width", 160)
    try:
        if a.comando == "prova":
            prova(a.stagione, a.bookmaker, a.giorni)
        else:
            if not (a.da and a.a and a.bookmaker):
                ap.error("storico vuole --da, --a e almeno un --bookmaker")
            storico(a.stagione, a.da, a.a, a.bookmaker)
    except ErroreQuote as e:
        print(f"[quote_vere] {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
