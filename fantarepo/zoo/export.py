"""Pubblicazione: file JSON statici per la sezione Forecast Zoo del sito, e
caricamento via FTP.

Il sito (Altervista) è statico: non interroga il database, legge questi file
dalla sua stessa origine. Così il server di casa non è mai esposto su
internet e, se si spegne, il sito mostra l'ultima versione pubblicata.

File prodotti (in data/forecast_zoo/public/, poi nella cartella FTP):

    meta.json        quando, quale stagione, previsori, segnali, metodo
    prossime.json    partite da giocare: ultima previsione di ogni previsore
                     e come è cambiata nel tempo (1/X/2)
    risultati.json   ultime partite giocate: esito, previsioni valide, RPS
    classifica.json  skill di ogni previsore per segnale, sulle stesse partite,
                     tutte e solo dal vivo
    andamento.json   RPS dell'1/X/2 mese per mese, per previsore

Configurazione FTP (variabili d'ambiente / .env):
    ZOO_FTP_HOST      es. ftp.thescienceofinformation.altervista.org
    ZOO_FTP_USER, ZOO_FTP_PASSWORD
    ZOO_FTP_DIR       cartella sul sito (predefinita: zoo)
    ZOO_FTP_TLS       1 = FTP cifrato (predefinito), 0 = FTP in chiaro
"""

import json
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from fantarepo import config
from fantarepo.zoo import scoring, store
from fantarepo.zoo.forecasters import FORECASTERS
from fantarepo.zoo.signals import SIGNALS

PUBLIC = config.DATA_DIR / "forecast_zoo" / "public"
SCHEMA_VERSION = 1
MAIN_SIGNALS = ("match_1x2", "match_ou25", "match_btts", "match_goals")


def _ts(x) -> Optional[str]:
    if x is None or (not isinstance(x, str) and pd.isna(x)):
        return None
    return pd.Timestamp(x).tz_convert("UTC").isoformat().replace("+00:00", "Z")


def _num(x, nd: int = 4):
    if x is None or pd.isna(x):
        return None
    return round(float(x), nd)


def _event(r) -> dict:
    return {"id": r["event_id"], "stagione": r["season"], "giornata": None if pd.isna(r["round"]) else int(r["round"]),
            "casa": r["home"], "ospite": r["away"], "inizio": _ts(r["starts_at"])}


# --------------------------------------------------------------------------- sezioni

def _prossime(c, now: pd.Timestamp) -> list:
    ev = store.read_df(c, """
        SELECT event_id, season, round, home, away, starts_at FROM zoo.event e
        WHERE entity = 'match'
          AND NOT EXISTS (SELECT 1 FROM zoo.outcome o WHERE o.event_id = e.event_id)
          AND (starts_at IS NULL OR starts_at > %s)
        ORDER BY starts_at NULLS LAST, home""", ((now - pd.Timedelta(days=2)).to_pydatetime(),))
    if ev.empty:
        return []
    fc = store.read_df(c, """
        SELECT f.event_id, f.signal_id, f.forecaster_id, f.outcome, f.value, f.issued_at
        FROM zoo.forecast f JOIN zoo.event e USING (event_id)
        WHERE f.event_id = ANY(%s) AND f.issued_at <= COALESCE(e.starts_at, 'infinity')""",
                       (ev["event_id"].tolist(),))
    out = []
    for r in ev.to_dict("records"):
        f = fc[fc["event_id"] == r["event_id"]]
        prev: Dict[str, dict] = {}
        for (fid, sig), g in f[f["signal_id"].isin(MAIN_SIGNALS + ("match_score",))].groupby(
                ["forecaster_id", "signal_id"]):
            last = g[g["issued_at"] == g["issued_at"].max()]
            vals = dict(zip(last["outcome"], last["value"]))
            if sig == "match_score":       # solo i tre risultati più probabili
                vals = dict(sorted(((k, v) for k, v in vals.items() if k != "altro"),
                                   key=lambda kv: -kv[1])[:3])
            d = prev.setdefault(fid, {"emessa": _ts(last["issued_at"].iloc[0])})
            d[sig] = {k: _num(v) for k, v in vals.items()}
        serie = []
        s = f[f["signal_id"] == "match_1x2"].pivot_table(
            index=["issued_at", "forecaster_id"], columns="outcome", values="value").reset_index()
        for x in s.sort_values("issued_at").to_dict("records"):
            serie.append({"t": _ts(x["issued_at"]), "previsore": x["forecaster_id"],
                          **{k: _num(x.get(k)) for k in ("1", "X", "2")}})
        out.append({**_event(r), "previsioni": prev, "serie_1x2": serie})
    return out


def _risultati(c, n: int = 60) -> list:
    ev = store.read_df(c, """
        SELECT e.event_id, e.season, e.round, e.home, e.away, e.starts_at FROM zoo.event e
        WHERE EXISTS (SELECT 1 FROM zoo.score s WHERE s.event_id = e.event_id)
        ORDER BY e.starts_at DESC LIMIT %s""", (n,))
    if ev.empty:
        return []
    ids = ev["event_id"].tolist()
    outc = store.read_df(c, "SELECT event_id, signal_id, outcome, value FROM zoo.outcome "
                            "WHERE event_id = ANY(%s) AND signal_id IN ('match_1x2', 'match_goals')", (ids,))
    sc = store.read_df(c, """
        SELECT s.event_id, s.forecaster_id, s.value AS rps, s.live, s.issued_at, f.outcome, f.value
        FROM zoo.score s JOIN zoo.forecast f
          ON f.event_id = s.event_id AND f.signal_id = s.signal_id
         AND f.forecaster_id = s.forecaster_id AND f.issued_at = s.issued_at
        WHERE s.signal_id = 'match_1x2' AND s.metric = 'rps' AND s.event_id = ANY(%s)""", (ids,))
    out = []
    for r in ev.to_dict("records"):
        o = outc[outc["event_id"] == r["event_id"]]
        gol = dict(zip(o.loc[o["signal_id"] == "match_goals", "outcome"],
                       o.loc[o["signal_id"] == "match_goals", "value"]))
        esito = o.loc[o["signal_id"] == "match_1x2", "outcome"]
        prev = {}
        for fid, g in sc[sc["event_id"] == r["event_id"]].groupby("forecaster_id"):
            prev[fid] = {"1x2": {k: _num(v) for k, v in zip(g["outcome"], g["value"])},
                         "rps": _num(g["rps"].iloc[0]), "dal_vivo": bool(g["live"].iloc[0]),
                         "emessa": _ts(g["issued_at"].iloc[0])}
        out.append({**_event(r), "gol": [int(gol.get("home", 0)), int(gol.get("away", 0))],
                    "esito": esito.iloc[0] if len(esito) else None, "previsioni": prev})
    return out


def _classifica(scores: pd.DataFrame) -> dict:
    out = {}
    for key, s in (("tutte", scores), ("dal_vivo", scores[scores["live"]])):
        if s.empty:
            out[key] = []
            continue
        lb = scoring.leaderboard(s)
        out[key] = [{"segnale": r["signal_id"], "previsore": r["forecaster_id"], "n": int(r["n"]),
                     "metrica": r["metric"], "punteggio": _num(r["score"], 5), "skill": _num(r["skill"], 4)}
                    for r in lb.to_dict("records")]
    s = scores[scores["signal_id"] == "match_1x2"]
    stag = []
    for season, g in s.groupby("season"):
        lb = scoring.leaderboard(g)
        stag += [{"stagione": season, "previsore": r["forecaster_id"], "n": int(r["n"]),
                  "rps": _num(r["score"], 5), "skill": _num(r["skill"], 4),
                  "dal_vivo": int(g.loc[(g["forecaster_id"] == r["forecaster_id"]) & g["live"], "event_id"].nunique())}
                 for r in lb.to_dict("records")]
    out["stagioni_1x2"] = stag
    return out


def _andamento(c) -> list:
    d = store.read_df(c, """
        SELECT month, forecaster_id, sum(n)::bigint AS n, sum(n * mean) / sum(n) AS rps,
               sum(n) FILTER (WHERE live)::bigint AS n_vivo
        FROM zoo.score_monthly
        WHERE signal_id = 'match_1x2' AND metric = 'rps'
        GROUP BY month, forecaster_id ORDER BY month, forecaster_id""")
    return [{"mese": pd.Timestamp(r["month"]).strftime("%Y-%m"), "previsore": r["forecaster_id"],
             "n": int(r["n"]), "rps": _num(r["rps"], 5), "n_dal_vivo": int(r["n_vivo"] or 0)}
            for r in d.to_dict("records")]


# --------------------------------------------------------------------------- export

def export(out_dir: Path = PUBLIC, log: Callable = print) -> List[Path]:
    """Scrive i file JSON. Ritorna i percorsi."""
    now = pd.Timestamp.now(tz="UTC")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with store.connect() as c:
        scores = store.scores(c)
        docs = {
            "prossime": _prossime(c, now),
            "risultati": _risultati(c),
            "classifica": _classifica(scores) if len(scores) else {"tutte": [], "dal_vivo": [], "stagioni_1x2": []},
            "andamento": _andamento(c),
        }
    docs["meta"] = {
        "schema": SCHEMA_VERSION, "generato": _ts(now), "stagione": config.CURRENT_SEASON,
        "previsori": [{"id": k, **v} for k, v in FORECASTERS.items()],
        "segnali": [{"id": s.id, "tipo": s.kind, "esiti": list(s.outcomes) if s.id != "match_score" else None,
                     "metrica": s.metric, "descrizione": s.description} for s in SIGNALS.values()],
        "metodo": ("Ogni previsione usa solo i dati disponibili prima della partita. 'dal_vivo' = registrata "
                   "prima del fischio d'inizio; le altre sono ricostruite a posteriori con gli stessi dati. "
                   "Skill = 1 - punteggio/punteggio della climatologia (0 = nessun segnale)."),
        "file": ["prossime.json", "risultati.json", "classifica.json", "andamento.json"],
    }
    paths = []
    for name, doc in docs.items():
        p = out_dir / f"{name}.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp.replace(p)
        paths.append(p)
    log(f"export: {len(docs['prossime'])} partite da giocare, {len(docs['risultati'])} risultati "
        f"-> {out_dir}")
    return paths


# --------------------------------------------------------------------------- FTP

def ftp_config() -> Optional[dict]:
    host = os.getenv("ZOO_FTP_HOST", "").strip()
    if not host:
        return None
    return {"host": host, "user": os.getenv("ZOO_FTP_USER", ""), "password": os.getenv("ZOO_FTP_PASSWORD", ""),
            "dir": os.getenv("ZOO_FTP_DIR", "zoo").strip("/"), "tls": os.getenv("ZOO_FTP_TLS", "1") != "0"}


def upload(paths: List[Path], cfg: dict, log: Callable = print) -> int:
    """Carica i file via FTP. Ognuno va prima su un nome temporaneo e poi si
    rinomina: chi legge il sito non vede mai un file a metà."""
    import ftplib
    ftp = ftplib.FTP_TLS(timeout=60) if cfg["tls"] else ftplib.FTP(timeout=60)
    ftp.connect(cfg["host"], 21)
    ftp.login(cfg["user"], cfg["password"])
    if cfg["tls"]:
        ftp.prot_p()
    try:
        for part in [p for p in cfg["dir"].split("/") if p]:
            try:
                ftp.cwd(part)
            except ftplib.error_perm:
                ftp.mkd(part)
                ftp.cwd(part)
        for p in paths:
            with open(p, "rb") as f:
                ftp.storbinary(f"STOR {p.name}.tmp", f)
            try:
                ftp.rename(f"{p.name}.tmp", p.name)
            except ftplib.error_perm:        # server che non sovrascrive col rename
                ftp.delete(p.name)
                ftp.rename(f"{p.name}.tmp", p.name)
    finally:
        try:
            ftp.quit()
        except Exception:
            ftp.close()
    log(f"pubblicati {len(paths)} file su {cfg['host']}/{cfg['dir']}/")
    return len(paths)


def publish(log: Callable = print) -> dict:
    paths = export(log=log)
    cfg = ftp_config()
    if cfg is None:
        log("FTP non configurato (ZOO_FTP_HOST vuoto): file solo in locale")
        return {"file": len(paths), "caricati": 0}
    return {"file": len(paths), "caricati": upload(paths, cfg, log=log)}
