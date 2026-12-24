"""Quote vere del mercato marcatore ("segna sì") dei giocatori di Serie A.

Due fonti, ognuna con la sua chiave nel .env:

- The Odds API (the-odds-api.com, THE_ODDS_API_KEY). Piano gratuito: 500 crediti al
  mese; elenco delle partite gratis, quote 1 credito per partita (fino a 10
  bookmaker), risposte vuote gratis. Il marcatore arriva da bookmaker USA; lo
  storico (a pagamento) ha il marcatore della Serie A dal 2024-25.
- Odds-API.io (odds-api.io, ODDS_API_IO_KEY), a pagamento: bookmaker italiani.

    python -m fantarepo.titoli.quote_vere foto               # The Odds API: le quote della prossima giornata
    python -m fantarepo.titoli.quote_vere giro [--log]       # The Odds API: le foto automatiche (sotto)
    python -m fantarepo.titoli.quote_vere prova              # Odds-API.io: c'è il marcatore?
    python -m fantarepo.titoli.quote_vere storico --da 2025-12-08 --a 2026-06-30 --bookmaker ...

Le risposte si salvano intere in titoli_vivo/<stagione>/quote_vere/ e si abbinano al
listone.

Foto automatiche (giro, lanciato dal pianificatore del server), due per partita:
- decisione: appena la simulazione in paper ha deciso la giornata, le quote delle sue
  partite non ancora iniziate. Se una partita non ha ancora quote (risposta vuota, che
  è gratis) si riprova al giro dopo.
- chiusura: le partite che iniziano entro FINESTRA_CHIUSURA; il pianificatore si sveglia
  apposta poco prima di ogni calcio d'inizio, letto da titoli_vivo/fischi.json.
Costano circa 20 crediti a giornata. foto.csv tiene il registro di ogni chiamata. Le chiavi non compaiono mai nei messaggi: requests le metterebbe nell'URL
degli errori, qui si tolgono prima.

The Odds API (verificato il 2026-12-20): bookmakers = [{key, markets: [{key, last_update,
outcomes: [{name: "Yes", description: giocatore, price}]}]}].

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
import logging
import re
import sys
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
import requests

from fantarepo import config
from fantarepo.titoli import dati, vivo

FINESTRA_CHIUSURA = pd.Timedelta(minutes=30)   # foto di chiusura: partite che iniziano entro mezz'ora
GIORNI_FISCHI = 14                             # partite passate al pianificatore e alla pagina
COL_FOTO = ["presa", "momento", "giornata", "evento", "casa", "trasferta", "inizio", "crediti", "quote"]
log_ = logging.getLogger("fantarepo.titoli.quote_vere")

BASE = "https://api.odds-api.io/v3"
SPORT = "football"
LEGA = "italy-serie-a"                  # da confermare con /v3/leagues alla prima chiamata
MERCATI = ("Anytime Goalscorer", "Anytime Goalscorer incl. Substitute")
CHIAVI_SI = ("over", "yes", "odds", "price")
TIMEOUT = 30

TOA_BASE = "https://api.the-odds-api.com/v4"
TOA_SPORT = "soccer_italy_serie_a"
TOA_MERCATO = "player_goal_scorer_anytime"
# fino a 10 bookmaker contano come una regione: 1 credito per partita
TOA_BOOKMAKER = ("draftkings", "fanduel", "betmgm", "betrivers", "bovada", "ballybet",
                 "onexbet", "pinnacle", "betfair_ex_uk", "williamhill")

# nomi del bookmaker (normalizzati) che non contengono quello del listone
ALIAS_GIOCATORI = {"jose pedro da silva figueiredo freitas": "ze pedro",
                   "kouadio kone": "kone m"}          # Manu Koné della Roma, non Kouadio del Monza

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
    for k in (config.ODDS_API_IO_KEY, config.THE_ODDS_API_KEY):
        if k:
            testo = testo.replace(k, "***")
    return testo


def _get(base: str, percorso: str, chiave: str, sessione, parametri: dict) -> tuple:
    parametri = {k: v for k, v in parametri.items() if v is not None}
    parametri["apiKey"] = chiave
    s = sessione or requests
    try:
        r = s.get(f"{base}{percorso}", params=parametri, timeout=TIMEOUT)
    except requests.RequestException as e:
        raise ErroreQuote(f"{percorso}: {_maschera(str(e))}") from None
    if r.status_code != 200:
        try:
            js = r.json()
            msg = js.get("error") or js.get("message") or r.text
        except (ValueError, AttributeError):
            msg = r.text
        raise ErroreQuote(f"{percorso}: HTTP {r.status_code} {_maschera(str(msg))[:300]}")
    return r.json(), r.headers


def chiama(percorso: str, sessione=None, **parametri) -> tuple:
    """GET su odds-api.io: (json, intestazioni). Errori senza la chiave nel testo."""
    return _get(BASE, percorso, _chiave(), sessione, parametri)


def chiama_toa(percorso: str, sessione=None, **parametri) -> tuple:
    """GET su The Odds API: (json, intestazioni). Il costo è nell'intestazione x-requests-last."""
    if not config.THE_ODDS_API_KEY:
        raise ErroreQuote("Manca THE_ODDS_API_KEY nel file .env")
    return _get(TOA_BASE, percorso, config.THE_ODDS_API_KEY, sessione, parametri)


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


def righe_toa(evento: dict) -> pd.DataFrame:
    """Come righe_marcatore, per una risposta di The Odds API (quote di una partita)."""
    righe = []
    for b in evento.get("bookmakers") or []:
        for m in b.get("markets") or []:
            if m.get("key") != TOA_MERCATO:
                continue
            for o in m.get("outcomes") or []:
                if str(o.get("name", "")).lower() != "yes" or not o.get("description"):
                    continue
                try:
                    quota = float(o.get("price"))
                except (TypeError, ValueError):
                    continue
                if quota > 1.0:
                    righe.append({"evento": evento.get("id"), "data": evento.get("commence_time"),
                                  "casa": evento.get("home_team"), "trasferta": evento.get("away_team"),
                                  "bookmaker": b.get("key"), "mercato": TOA_MERCATO,
                                  "giocatore": o["description"], "quota": quota, "campo": "price",
                                  "aggiornata": m.get("last_update")})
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


def _finestra_unita(token: list, seq: list):
    """(i, j) se token[i:j] e seq sono lo stesso cognome a meno degli spazi
    (N'Dicka/Ndicka, Delprato/Del Prato); None altrimenti."""
    s = "".join(seq)
    if len(s) < 5:
        return None
    for i in range(len(token)):
        for j in range(i + 1, len(token) + 1):
            u = "".join(token[i:j])
            if u == s:
                return i, j
            if len(u) >= len(s):
                break
    return None


def _finestra_simile(token: list, seq: list, soglia: float = 0.85):
    """Indice della finestra di token più simile a seq (grafie diverse: Vazquez/Vasquez)."""
    n, s = len(seq), " ".join(seq)
    if n == 0 or len(s) < 5:
        return None
    voti = [(SequenceMatcher(None, " ".join(token[i:i + n]), s).ratio(), i) for i in range(len(token) - n + 1)]
    if not voti:
        return None
    v, i = max(voti)
    return i if v >= soglia else None


def _iniziali_ok(iniz: list, resto: list, larghe: bool) -> bool:
    """Le iniziali del listone ("Lu.") devono aprire un nome del bookmaker ("Lucas").
    Larghe: le doppie iniziali senza vocali ("Hj.") bastano con la prima lettera."""
    if not iniz:
        return True
    if any(x.startswith(i) for i in iniz for x in resto):
        return True
    return larghe and any(not re.search(r"[aeiou]", i) and x[:1] == i[:1] for i in iniz for x in resto)


def abbina_giocatore(etichetta: str, candidati: pd.DataFrame, sfumato: bool = False):
    """id del listone per il nome del bookmaker, fra i candidati (id, name); None se dubbio.

    Prima il cognome esatto con le iniziali, poi con le doppie iniziali larghe, poi
    (solo se sfumato, cioè fra i giocatori delle due squadre) il cognome simile."""
    t = norm(etichetta).split()
    alias = ALIAS_GIOCATORI.get(" ".join(t))
    if alias:
        m = candidati[candidati["name"].map(norm) == alias]
        return int(m["id"].iloc[0]) if len(m) == 1 else None
    for livello in (0, 1, 2) if sfumato else (0, 1):
        buoni = []
        for r in candidati.itertuples():
            cogn, iniz = _parti(r.name)
            if livello < 2:
                if _contiene(t, cogn):
                    resto = [x for x in t if x not in cogn]
                else:
                    ij = _finestra_unita(t, cogn)
                    if ij is None:
                        continue
                    resto = t[:ij[0]] + t[ij[1]:]
            else:
                i = _finestra_simile(t, cogn)
                if i is None:
                    continue
                resto = t[:i] + t[i + len(cogn):]
            if not _iniziali_ok(iniz, resto, larghe=livello > 0):
                continue
            buoni.append((len(cogn) + len(iniz), r.id))
        if buoni:
            buoni.sort(reverse=True)
            if len(buoni) > 1 and buoni[0][0] == buoni[1][0]:
                return None
            return int(buoni[0][1])
    return None


def _cognome_fra(t: list, candidati: pd.DataFrame) -> bool:
    """Qualcuno fra i candidati ha per cognome un pezzo del nome del bookmaker."""
    return any(_contiene(t, _parti(n)[0]) for n in candidati["name"])


def abbina(righe: pd.DataFrame, listone: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge id, nome e squadra del listone. Cerca fra i giocatori delle due squadre,
    poi (chi ha cambiato squadra) in tutto il listone, ma non se fra le due squadre
    c'è qualcuno con quel cognome: lì è un dubbio, non un trasferimento."""
    righe = righe.copy()
    squadre = sorted(listone["team"].unique())
    cache = {}
    ids, fuori = [], []
    for r in righe.itertuples():
        k = (r.giocatore, r.casa, r.trasferta)
        if k not in cache:
            sq = {squadra_listone(r.casa, squadre), squadra_listone(r.trasferta, squadre)} - {None}
            in_campo = listone[listone["team"].isin(sq)]
            i = abbina_giocatore(r.giocatore, in_campo, sfumato=True)
            if i is not None:
                cache[k] = (i, False)
            elif _cognome_fra(norm(r.giocatore).split(), in_campo):
                cache[k] = (None, False)    # c'è un omonimo fra le due squadre: nel dubbio niente
            else:
                cache[k] = (abbina_giocatore(r.giocatore, listone), True)
        ids.append(cache[k][0])
        fuori.append(cache[k][0] is not None and cache[k][1])
    righe["id"] = pd.array(ids, dtype="Int64")
    righe["fuori_squadra"] = fuori          # abbinato a un giocatore di un'altra squadra del listone: da controllare
    info = listone.drop_duplicates("id").set_index("id")[["name", "team", "role"]]
    return righe.join(info, on="id")


def universo(stagione: str) -> pd.DataFrame:
    """Listone più chi è sceso in campo senza esserci, con la squadra dell'ultima presenza.
    Colonne: id, name, team, role."""
    q = dati.quotazioni(stagione).set_index("id")[["name", "team", "role"]]
    p = dati.presenze(stagione)
    p = p[p["role"].isin(dati.RUOLI)].sort_values("matchday")
    ult = p.groupby("id")[["name", "team", "role"]].last()
    comuni = q.index.intersection(ult.index)
    q.loc[comuni, "team"] = ult.loc[comuni, "team"]
    u = pd.concat([q, ult.loc[ult.index.difference(q.index)]])
    u.index.name = "id"
    return u.reset_index()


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
    """Aggiunge righe al CSV; se arrivano colonne nuove lo riscrive con tutte."""
    f = cartella(stagione) / nome
    f.parent.mkdir(parents=True, exist_ok=True)
    if f.exists():
        testa = pd.read_csv(f, nrows=0).columns.tolist()
        if set(tab.columns) <= set(testa):
            tab.reindex(columns=testa).to_csv(f, mode="a", header=False, index=False)
        else:
            pd.concat([pd.read_csv(f), tab], ignore_index=True).to_csv(f, index=False)
    else:
        tab.to_csv(f, index=False)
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
        tab = abbina(tab, universo(stagione))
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


def _fotografa(stagione: str, lista: list, giornate: dict, bookmakers, s, ora: pd.Timestamp,
               log=print) -> pd.DataFrame:
    """Le quote marcatore di ogni (partita, momento) della lista: 1 credito per partita con
    quote, gratis se vuota. Salva il grezzo, il registro foto.csv e le quote abbinate."""
    grezzo, tabs, reg, resto = [], [], [], "?"
    for e, momento in lista:
        js, hd = chiama_toa(f"/sports/{TOA_SPORT}/events/{e['id']}/odds", s, bookmakers=",".join(bookmakers),
                            markets=TOA_MERCATO, oddsFormat="decimal", dateFormat="iso")
        t = righe_toa(js)
        resto = hd.get("x-requests-remaining", resto)
        g = giornate.get(e["id"])
        reg.append({"presa": ora.isoformat(), "momento": momento, "giornata": g, "evento": e["id"],
                    "casa": e.get("home_team"), "trasferta": e.get("away_team"), "inizio": e.get("commence_time"),
                    "crediti": int(hd.get("x-requests-last", 0) or 0), "quote": len(t)})
        if len(t):
            grezzo.append(js)
            tabs.append(t.assign(presa=ora.isoformat(), momento=momento, giornata=g))
    reg = pd.DataFrame(reg, columns=COL_FOTO)
    accoda(stagione, "foto.csv", reg)
    salvato = ""
    if grezzo:
        salvato = f"Salvato {salva_grezzo(stagione, 'theoddsapi', grezzo, ora.tz_convert(vivo.TZ)).name}; "
    log(f"{salvato}crediti spesi {int(reg['crediti'].sum())}, rimasti {resto}")
    if not tabs:
        log("Nessuna quota marcatore per queste partite.")
        return righe_toa({})
    tab = abbina(pd.concat(tabs, ignore_index=True), universo(stagione))
    for bk, t in tab.groupby("bookmaker"):
        log(f"  {bk:<14} partite {t['evento'].nunique():>2}/{len(lista)}, giocatori {len(t):>4}")
    u = tab.drop_duplicates(["evento", "giocatore"])
    log(f"Abbinati: {u['id'].notna().sum()} giocatori su {len(u)} ({u['id'].notna().mean():.0%})")
    senza = u.loc[u["id"].isna(), "giocatore"].head(15).tolist()
    if senza:
        log("  senza abbinamento: " + ", ".join(senza))
    accoda(stagione, "theoddsapi.csv", tab)
    return tab


def _eventi_toa(s, ora: pd.Timestamp, giorni: int) -> list:
    """Le partite non ancora iniziate dei prossimi giorni, in ordine (chiamata gratuita)."""
    ev, _ = chiama_toa(f"/sports/{TOA_SPORT}/events", s, dateFormat="iso",
                       commenceTimeFrom=_rfc(ora), commenceTimeTo=_rfc(ora + pd.Timedelta(days=giorni)))
    return sorted((e for e in ev if pd.Timestamp(e["commence_time"]) > ora), key=lambda e: e["commence_time"])


def foto(stagione: str, bookmakers=TOA_BOOKMAKER, giorni: int = 7, log=print) -> pd.DataFrame:
    """The Odds API: le quote marcatore delle partite dei prossimi giorni, salvate e abbinate.
    Costa 1 credito per partita con quote (fino a 10 bookmaker); le altre chiamate sono gratis."""
    ora = pd.Timestamp.now(tz="UTC")
    with requests.Session() as s:
        ev = _eventi_toa(s, ora, giorni)
        log(f"Partite di Serie A nei prossimi {giorni} giorni: {len(ev)}")
        if not ev:
            return righe_toa({})
        cal = calendario(stagione)
        return _fotografa(stagione, [(e, "manuale") for e in ev], {e["id"]: giornata_evento(e, cal) for e in ev},
                          bookmakers, s, ora, log)


# --------------------------------------------------------------------------- foto automatiche

def calendario(stagione: str) -> pd.DataFrame:
    from fantarepo.datasets.calendar import load_calendar
    return load_calendar(dati.HISTORY_DIR / f"seriea_calendar_{dati._tag(stagione)}.xlsx")


def squadre_evento(evento: dict, cal: pd.DataFrame) -> tuple:
    """(casa, trasferta) con i nomi del calendario; None dove non si riconoscono."""
    squadre = sorted(set(cal["team1"]) | set(cal["team2"]))
    return (squadra_listone(evento.get("home_team", ""), squadre),
            squadra_listone(evento.get("away_team", ""), squadre))


def giornata_evento(evento: dict, cal: pd.DataFrame):
    """La giornata del calendario per una partita del bookmaker; None se non si trova."""
    casa, fuori = squadre_evento(evento, cal)
    r = cal[(cal["team1"] == casa) & (cal["team2"] == fuori)]
    return int(r["matchday"].iloc[0]) if len(r) == 1 else None


def decise(stagione: str) -> set:
    """Le giornate che la simulazione in paper ha già deciso."""
    f = vivo.cartella(stagione) / "paper" / "giornate.csv"
    return set(pd.read_csv(f, usecols=["giornata"])["giornata"].astype(int)) if f.exists() else set()


def _fatte(stagione: str) -> set:
    """(partita, momento) già fotografati con almeno una quota."""
    f = cartella(stagione) / "foto.csv"
    if not f.exists():
        return set()
    t = pd.read_csv(f, usecols=["evento", "momento", "quote"], dtype={"evento": str})
    t = t[t["quote"] > 0]
    return set(zip(t["evento"].astype(str), t["momento"]))


def scrivi_fischi(inizi: list, ora: pd.Timestamp, partite: list | None = None) -> Path:
    """I calci d'inizio dei prossimi giorni per il pianificatore (servizio.FISCHI) e, con
    le squadre e la giornata, per la pagina quando football-data non ha ancora gli orari."""
    f = vivo.RADICE / "fischi.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps({"aggiornato": ora.isoformat(), "fischi": [t.isoformat() for t in inizi],
                               "partite": partite or []}, ensure_ascii=False), encoding="utf-8")
    tmp.replace(f)
    return f


def giro(stagione: str, ora: pd.Timestamp | None = None, bookmakers=TOA_BOOKMAKER, log=print) -> pd.DataFrame:
    """Le foto automatiche di decisione e di chiusura che mancano (vedi in cima)."""
    ora = ora if ora is not None else pd.Timestamp.now(tz="UTC")
    with requests.Session() as s:
        ev = _eventi_toa(s, ora, GIORNI_FISCHI)
        inizi = sorted({pd.Timestamp(e["commence_time"]) for e in ev})
        try:
            cal = calendario(stagione)
        except Exception as e:              # le sveglie del pianificatore servono lo stesso
            scrivi_fischi(inizi, ora)
            raise ErroreQuote(f"calendario della stagione non leggibile: {e}") from e
        giornate = {e["id"]: giornata_evento(e, cal) for e in ev}
        partite = []
        for e in ev:
            casa, fuori = squadre_evento(e, cal)
            partite.append({"giornata": giornate[e["id"]], "casa": casa, "trasferta": fuori,
                            "inizio": pd.Timestamp(e["commence_time"]).isoformat()})
        scrivi_fischi(inizi, ora, partite)
        fatte, dec = _fatte(stagione), decise(stagione)
        lista = []
        for e in ev:
            if pd.Timestamp(e["commence_time"]) - ora <= FINESTRA_CHIUSURA:
                if (str(e["id"]), "chiusura") not in fatte:
                    lista.append((e, "chiusura"))
            elif giornate[e["id"]] in dec and (str(e["id"]), "decisione") not in fatte:
                lista.append((e, "decisione"))
        if not lista:
            prima = (f", la prima il {pd.Timestamp(ev[0]['commence_time']).tz_convert(vivo.TZ):%d/%m alle %H:%M}"
                     if ev else "")
            log(f"[quote] nessuna foto da fare: {len(ev)} partite nei prossimi {GIORNI_FISCHI} giorni{prima}")
            return righe_toa({})
        conta = pd.Series([m for _, m in lista]).value_counts()
        log("[quote] foto: " + ", ".join(f"{m} di {n} partite" for m, n in conta.items())
            + f" (giornata {', '.join(str(g) for g in sorted({giornate[e['id']] for e, _ in lista} - {None}))})")
        return _fotografa(stagione, lista, giornate, bookmakers, s, ora, lambda m: log(f"[quote]   {m}"))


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
        tab = abbina(tab, universo(stagione))
        log(f"Abbinati al listone: {tab['id'].notna().mean():.0%}")
        accoda(stagione, "chiusure.csv", tab)
    return tab


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("comando", choices=["foto", "giro", "prova", "storico"])
    ap.add_argument("--stagione", default=config.CURRENT_SEASON)
    ap.add_argument("--bookmaker", action="append", default=[],
                    help="nome esatto come in /v3/bookmakers (es. 'Snai IT'); ripetibile")
    ap.add_argument("--giorni", type=int, default=7)
    ap.add_argument("--da")
    ap.add_argument("--a")
    ap.add_argument("--log", action="store_true", help="scrive anche in data/titoli_vivo/log/")
    a = ap.parse_args(argv)
    pd.set_option("display.width", 160)
    log = _prepara_log(a.log)
    try:
        if a.comando == "foto":
            foto(a.stagione, a.bookmaker or TOA_BOOKMAKER, a.giorni, log)
        elif a.comando == "giro":
            giro(a.stagione, bookmakers=a.bookmaker or TOA_BOOKMAKER, log=log)
        elif a.comando == "prova":
            prova(a.stagione, a.bookmaker, a.giorni, log)
        else:
            if not (a.da and a.a and a.bookmaker):
                ap.error("storico vuole --da, --a e almeno un --bookmaker")
            storico(a.stagione, a.da, a.a, a.bookmaker, log)
    except ErroreQuote as e:
        log_.error(f"[quote] {e}")
        return 1
    except Exception:
        log_.exception(f"[quote] {a.comando} fallito")
        return 1
    return 0


def _prepara_log(su_file: bool):
    """Messaggi a schermo e, con --log, nel log mensile dei titoli (come vivo e paper)."""
    log_.setLevel(logging.INFO)
    log_.propagate = False
    log_.handlers.clear()
    if sys.stderr is not None:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(message)s"))
        log_.addHandler(h)
    if su_file:
        (vivo.RADICE / "log").mkdir(parents=True, exist_ok=True)
        h = logging.FileHandler(vivo.RADICE / "log" / f"{pd.Timestamp.now():%Y-%m}.log", encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log_.addHandler(h)
    return log_.info


if __name__ == "__main__":
    sys.exit(main())
