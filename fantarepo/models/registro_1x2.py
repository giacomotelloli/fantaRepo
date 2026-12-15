"""Registro in avanti delle previsioni 1/X/2: salvate PRIMA, verificate DOPO.

Il backtest dice come sarebbe andato il modello. Il registro dice come va
davvero: ogni previsione si scrive prima del calcio d'inizio, insieme alle
quote di quel momento, e non si tocca più. A partita giocata si aggiunge
l'esito, misurato contro la quota di chiusura.

Ogni esecuzione fa tre cose:
1. aggiorna i risultati della stagione e le quote delle prossime partite
   (football-data.co.uk);
2. archivia le probabili formazioni di fantacalcio.it, con data e ora
   (cambiano fino al fischio e nessuno ne tiene lo storico: è l'archivio che
   servirà a misurare quanto valgono, vedi ROADMAP 1.3);
3. scrive le previsioni della prossima giornata (solo se sono cambiate
   dall'ultima volta) e gli esiti delle partite giocate.

Il registro è un file JSONL in sola aggiunta. Ogni riga contiene l'impronta
della precedente, quindi una modifica successiva si scopre con --verifica.

Uso:
    python -m fantarepo.models.registro_1x2              # esecuzione completa
    python -m fantarepo.models.registro_1x2 --stato      # riepilogo
    python -m fantarepo.models.registro_1x2 --verifica   # controlla la catena
"""

import argparse
import gzip
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from fantarepo import config

DIR = config.DATA_DIR / "registro_1x2"
GENESI = "0" * 64
TZ = "Europe/Rome"
log_ = logging.getLogger("registro_1x2")


# --------------------------------------------------------------------------- catena

class Registro:
    """JSONL in sola aggiunta con catena di hash."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def righe(self) -> list:
        if not self.path.exists():
            return []
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]

    @staticmethod
    def _hash(r: dict) -> str:
        body = {k: v for k, v in r.items() if k != "hash"}
        return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False,
                                         default=str).encode()).hexdigest()

    def aggiungi(self, tipo: str, **campi) -> dict:
        prev = self.righe()
        r = {"n": len(prev) + 1, "tipo": tipo,
             "ts": pd.Timestamp.now(tz="UTC").isoformat(),
             "prev": prev[-1]["hash"] if prev else GENESI, **campi}
        r["hash"] = self._hash(r)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        return r

    def verifica(self) -> tuple:
        prev = GENESI
        for i, r in enumerate(self.righe(), 1):
            if r.get("n") != i or r.get("prev") != prev or self._hash(r) != r.get("hash"):
                return False, f"catena interrotta alla riga {i}"
            prev = r["hash"]
        return True, "catena integra"

    def di_tipo(self, tipo: str) -> list:
        return [r for r in self.righe() if r["tipo"] == tipo]


def registro(root: Path = DIR) -> Registro:
    return Registro(Path(root) / "registro.jsonl")


# --------------------------------------------------------------------------- versione

def versione_modello() -> str:
    """Impronta di codice e parametri del modello: cambia se cambia il modello."""
    from fantarepo.models import dixon_coles as dc
    h = hashlib.sha256()
    for f in ("models/dixon_coles.py", "datasets/football_data.py"):
        p = Path(config.ROOT) / "fantarepo" / f
        h.update(p.read_bytes() if p.exists() else b"")
    h.update(json.dumps(dc.params_dict(), sort_keys=True).encode())
    return h.hexdigest()[:12]


# --------------------------------------------------------------------------- probabili

def archivia_probabili(root: Path = DIR, html: Optional[str] = None,
                       log: Callable = print) -> Optional[pd.DataFrame]:
    """Scarica e salva le probabili formazioni, solo se sono cambiate."""
    from fantarepo.scraping.probabili import fetch_probabili_html, parse_probabili
    out = Path(root) / "probabili"
    out.mkdir(parents=True, exist_ok=True)
    html = html if html is not None else fetch_probabili_html()
    d = parse_probabili(html)
    if d.empty:
        log("probabili: nessuna partita trovata nella pagina (struttura cambiata?)")
        return None
    impronta = hashlib.sha256(d.drop(columns=["aggiornata"]).to_csv(index=False).encode()).hexdigest()
    ultimo = out / "ultima_impronta.txt"
    if ultimo.exists() and ultimo.read_text().strip() == impronta:
        log("probabili: invariate dall'ultima copia")
        return d
    ts = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
    d.assign(scaricata=pd.Timestamp.now(tz="UTC")).to_parquet(out / f"{ts}.parquet", index=False)
    with gzip.open(out / f"{ts}.html.gz", "wt", encoding="utf-8") as f:
        f.write(html)
    ultimo.write_text(impronta)
    log(f"probabili: archiviate {d['match_id'].nunique()} partite, giornata "
        f"{d['giornata'].dropna().max():.0f}")
    return d


def storico_probabili(root: Path = DIR) -> pd.DataFrame:
    files = sorted((Path(root) / "probabili").glob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame()


# --------------------------------------------------------------------------- previsioni

def _kickoffs(prob: Optional[pd.DataFrame]) -> dict:
    if prob is None or prob.empty:
        return {}
    k = prob.drop_duplicates(["casa", "ospite"])
    return {(r.casa, r.ospite): r.calcio_inizio for r in k.itertuples() if pd.notna(r.calcio_inizio)}


def _kickoffs_fixtures(fixtures: Optional[pd.DataFrame]) -> dict:
    """Orari dal file delle prossime partite di football-data (nomi già normalizzati).
    Servono quando le probabili non si scaricano: senza orario non si può
    sapere se una partita è già iniziata."""
    if fixtures is None or fixtures.empty or "kickoff" not in fixtures:
        return {}
    k = fixtures.dropna(subset=["kickoff"]).drop_duplicates(["home", "away"])
    return {(r.home, r.away): pd.Timestamp(r.kickoff) for r in k.itertuples()}


def prossime_giornate(cal_df: pd.DataFrame, played: pd.DataFrame, resolve) -> list:
    """Giornate con partite da giocare, fino alla prima ancora intera.

    Di norma è una sola (la prossima). Con un rinvio sono due: quella con la
    partita recuperata e la successiva, che altrimenti verrebbe saltata.
    """
    fatte = set(zip(played["home"], played["away"]))
    out = []
    for md in sorted(cal_df["matchday"].unique()):
        g = cal_df[cal_df["matchday"] == md]
        da_giocare = [(resolve(r.team1), resolve(r.team2)) not in fatte for r in g.itertuples()]
        if any(da_giocare):
            out.append(int(md))
        if all(da_giocare):
            break
    return out


def registra_previsioni(R: Registro, predictor, cal_df: pd.DataFrame, season: str,
                        prob: Optional[pd.DataFrame] = None, now=None,
                        log: Callable = print) -> int:
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    played = predictor.matches[predictor.matches["season"] == season]
    giornate = prossime_giornate(cal_df, played, predictor._name)
    if not giornate:
        log("previsioni: nessuna partita da giocare nel calendario")
        return 0
    parti = []
    for md in giornate:
        p_md = predictor.predict_matchday(cal_df, md, season=season)
        parti.append(p_md[p_md["Risultato"].isna()].assign(giornata=md))
    pred = pd.concat(parti, ignore_index=True)
    ko = _kickoffs(prob)
    ko_fx = _kickoffs_fixtures(getattr(predictor, "fixtures", None))
    ultime = {}
    for r in R.di_tipo("previsione"):
        ultime[(r["stagione"], r["casa"], r["ospite"])] = r
    versione = versione_modello()
    dati_fino = str(predictor.matches["date"].max().date())
    n = 0
    for r in pred.to_dict("records"):
        casa, ospite = predictor._name(r["Casa"]), predictor._name(r["Trasferta"])
        kick = ko.get((r["Casa"], r["Trasferta"]))
        if kick is None:
            kick = ko_fx.get((casa, ospite))
        if kick is not None and now >= kick.tz_convert("UTC"):
            continue                        # già iniziata: troppo tardi
        p = [round(float(r[c]), 5) for c in ("1", "X", "2")]
        mkt = [None if r.get(c) is None or pd.isna(r.get(c)) else round(float(r[c]), 5)
               for c in ("Mercato 1", "Mercato X", "Mercato 2")]
        prima = ultime.get((season, casa, ospite))
        if prima and prima["p"] == p and prima["mercato"] == mkt and prima["versione"] == versione:
            continue                        # niente di nuovo da scrivere
        R.aggiungi("previsione", stagione=season, giornata=int(r["giornata"]), casa=casa, ospite=ospite,
                   calcio_inizio=None if kick is None else kick.isoformat(),
                   p=p, gol_attesi=[float(r["Gol attesi casa"]), float(r["Gol attesi trasferta"])],
                   mercato=mkt, versione=versione, dati_fino_al=dati_fino)
        n += 1
    log(f"previsioni: giornata {', '.join(map(str, giornate))}, {n} nuove righe")
    return n


def registra_esiti(R: Registro, matches: pd.DataFrame, log: Callable = print) -> int:
    """Aggiunge l'esito delle partite previste e giocate, con la previsione valida:
    l'ultima scritta prima del calcio d'inizio (se l'orario non è noto, l'ultima
    scritta entro il giorno prima della partita)."""
    from fantarepo.models.confronto import scores
    fatti = {(r["stagione"], r["casa"], r["ospite"]) for r in R.di_tipo("esito")}
    prev = {}
    for r in R.di_tipo("previsione"):
        prev.setdefault((r["stagione"], r["casa"], r["ospite"]), []).append(r)
    n = 0
    for key, rs in prev.items():
        if key in fatti:
            continue
        hit = matches[(matches["season"] == key[0]) & (matches["home"] == key[1])
                      & (matches["away"] == key[2])]
        if hit.empty:
            continue
        m = hit.iloc[0]
        giorno = pd.Timestamp(m["date"]).tz_localize(TZ)

        def valida(r):
            ts = pd.Timestamp(r["ts"])
            if r.get("calcio_inizio"):
                return ts < pd.Timestamp(r["calcio_inizio"])
            return ts < giorno.tz_convert("UTC")
        ok = [r for r in rs if valida(r)]
        if not ok:
            log(f"esiti: {key[1]}-{key[2]} senza previsioni valide (tutte dopo l'inizio)")
            continue
        last = ok[-1]
        res = int(0 if m["hg"] > m["ag"] else 1 if m["hg"] == m["ag"] else 2)
        P = np.array([last["p"]])
        mod = scores(P, np.array([res])).iloc[0]
        chiusura = [None if pd.isna(m.get(f"mkt_{o}")) else round(float(m[f"mkt_{o}"]), 5)
                    for o in ("1", "X", "2")]
        mc = (scores(np.array([chiusura]), np.array([res])).iloc[0]
              if None not in chiusura else None)
        R.aggiungi("esito", stagione=key[0], casa=key[1], ospite=key[2],
                   data=str(m["date"].date()), gol=[int(m["hg"]), int(m["ag"])],
                   esito="1X2"[res], previsione_n=last["n"], p=last["p"],
                   mercato_alla_previsione=last.get("mercato"), mercato_chiusura=chiusura,
                   rps_modello=round(float(mod["rps"]), 6),
                   logloss_modello=round(float(mod["logloss"]), 6),
                   rps_chiusura=None if mc is None else round(float(mc["rps"]), 6),
                   logloss_chiusura=None if mc is None else round(float(mc["logloss"]), 6),
                   versione=last["versione"])
        n += 1
    log(f"esiti: {n} nuovi")
    return n


# --------------------------------------------------------------------------- esecuzione

def esegui(root: Path = DIR, scarica: bool = True, log: Callable = print) -> dict:
    """L'esecuzione completa: dati, probabili, previsioni, esiti."""
    from fantarepo.datasets import football_data as fd
    from fantarepo.datasets.calendar import load_calendar
    from fantarepo.models.dixon_coles import MatchdayPredictor

    R = registro(root)
    ok, msg = R.verifica()
    if not ok:
        raise RuntimeError(f"registro alterato: {msg}. Non scrivo nulla.")
    if scarica:
        try:
            fd.download(seasons=[config.CURRENT_SEASON], log=log)
        except Exception as e:
            log(f"football-data non aggiornato ({e}): uso i file su disco")
    prob = None
    try:
        prob = archivia_probabili(root, log=log)
    except Exception as e:
        log(f"probabili non scaricate ({e})")
    matches, fixtures = fd.load(), fd.load_fixtures()
    predictor = MatchdayPredictor(matches, fixtures=fixtures)
    n_esiti = registra_esiti(R, matches, log=log)
    n_prev = registra_previsioni(R, predictor, load_calendar(), config.CURRENT_SEASON,
                                 prob=prob, log=log)
    return {"previsioni": n_prev, "esiti": n_esiti}


def riepilogo(root: Path = DIR) -> dict:
    """Esiti registrati e metriche dal vivo, modello contro quota di chiusura."""
    R = registro(root)
    es = pd.DataFrame(R.di_tipo("esito"))
    prev = R.di_tipo("previsione")
    out = {"righe": len(R.righe()), "previsioni": len(prev),
           "partite_previste": len({(r["stagione"], r["casa"], r["ospite"]) for r in prev}),
           "esiti": len(es), "catena": R.verifica()[1], "dettaglio": es}
    if len(es):
        both = es.dropna(subset=["rps_chiusura"])
        out.update({
            "rps_modello": es["rps_modello"].mean(),
            "logloss_modello": es["logloss_modello"].mean(),
            "rps_chiusura": both["rps_chiusura"].mean() if len(both) else None,
            "rps_modello_stesse": both["rps_modello"].mean() if len(both) else None,
            "n_con_chiusura": len(both),
        })
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Registro in avanti delle previsioni 1/X/2")
    ap.add_argument("--stato", action="store_true")
    ap.add_argument("--verifica", action="store_true")
    ap.add_argument("--senza-download", action="store_true")
    ap.add_argument("--log", action="store_true", help="scrive anche in data/registro_1x2/log/")
    ap.add_argument("--dir", default=str(DIR))
    a = ap.parse_args(argv)
    root = Path(a.dir)

    handlers = []
    if sys.stderr is not None:          # pythonw non ha console
        handlers.append(logging.StreamHandler())
    if a.log:
        (root / "log").mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(
            root / "log" / f"{pd.Timestamp.now():%Y-%m}.log", encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format="%(asctime)s %(levelname)s %(message)s")

    if a.verifica:
        ok, msg = registro(root).verifica()
        log_.info(msg)
        return 0 if ok else 1
    if a.stato:
        s = riepilogo(root)
        log_.info(f"{s['righe']} righe ({s['catena']}): {s['previsioni']} previsioni su "
                  f"{s['partite_previste']} partite, {s['esiti']} esiti")
        if s["esiti"]:
            log_.info(f"RPS dal vivo: modello {s['rps_modello']:.4f}"
                      + (f"; sulle {s['n_con_chiusura']} con quota di chiusura: modello "
                         f"{s['rps_modello_stesse']:.4f}, chiusura {s['rps_chiusura']:.4f}"
                         if s.get("n_con_chiusura") else ""))
        return 0
    try:
        r = esegui(root, scarica=not a.senza_download, log=log_.info)
        log_.info(f"fatto: {r}")
        return 0
    except Exception:
        log_.exception("esecuzione fallita")
        return 1


if __name__ == "__main__":
    sys.exit(main())
