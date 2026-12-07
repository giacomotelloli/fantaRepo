"""Gli abitanti dello zoo: chi prevede, e come si trasformano le previsioni in righe.

Ogni previsore emette, per ogni evento, una distribuzione per ciascun segnale
(vedi `signals.py`). Le righe hanno sempre la stessa forma:

    issued_at, event_id, signal_id, outcome, forecaster_id, value, model_version

`issued_at` è il momento in cui la previsione era disponibile (tempo di
validità). Il momento in cui viene scritta nel database (`recorded_at`) lo
mette il database: la differenza fra i due distingue una previsione fatta
davvero prima del fischio da una ricostruita dopo.

Previsori:
- dixon_coles   il modello in uso (models/dixon_coles.py), stimato con le sole
                partite giocate prima del giorno della previsione;
- climatology   la baseline: frequenze delle ultime tre stagioni, non sa chi
                gioca. Un previsore che non la batte non ha segnale;
- market_pre    quote medie dei bookmaker prima della partita, senza aggio;
- market_close  quote medie di chiusura, al fischio d'inizio, senza aggio.
                È il miglior previsore pubblico: il riferimento da battere.
"""

import hashlib
import re
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from fantarepo import config
from fantarepo.zoo import signals as S

LEAGUE = "seriea"
TZ = "Europe/Rome"
CLIM_VERSION = "clim-3y-v1"
MARKET_VERSION = "football-data-avg-v1"

FORECASTERS: Dict[str, dict] = {
    "dixon_coles": {"family": "model",
                    "description": "Dixon-Coles pesato nel tempo su gol e tiri in porta"},
    "climatology": {"family": "baseline",
                    "description": "Frequenze delle ultime tre stagioni: sa quanto è comune un esito, non chi gioca"},
    "market_pre": {"family": "market",
                   "description": "Quote medie dei bookmaker prima della partita, senza aggio"},
    "market_close": {"family": "market",
                     "description": "Quote medie di chiusura (al fischio d'inizio), senza aggio"},
}

FORECAST_COLUMNS = ["issued_at", "event_id", "signal_id", "outcome", "forecaster_id",
                    "value", "model_version"]
EVENT_COLUMNS = ["event_id", "league", "season", "entity", "round", "home", "away", "starts_at"]
OUTCOME_COLUMNS = ["event_id", "signal_id", "outcome", "value", "resolved_at"]


# --------------------------------------------------------------------------- id e righe

def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def event_id(season: str, home: str, away: str) -> str:
    """Id stabile di una partita: in un girone all'italiana stagione + casa +
    ospite la identificano. Es. 'seriea:2026-27:inter-milan'."""
    return f"{LEAGUE}:{season}:{_slug(home)}-{_slug(away)}"


def forecast_rows(issued_at, eid: str, forecaster_id: str, version: str,
                  sig: Dict[str, Dict[str, float]], only: Optional[Iterable[str]] = None) -> List[dict]:
    keep = set(only) if only is not None else None
    return [{"issued_at": issued_at, "event_id": eid, "signal_id": s, "outcome": o,
             "forecaster_id": forecaster_id, "value": round(float(v), 6), "model_version": version}
            for s, d in sig.items() if keep is None or s in keep
            for o, v in d.items() if v is not None and np.isfinite(v)]


def _frame(rows: list, columns: list) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=columns)


def dc_version() -> str:
    """Impronta di codice e parametri del Dixon-Coles (la stessa del registro 1/X/2)."""
    from fantarepo.models.registro_1x2 import versione_modello
    return versione_modello()


def _local_midnight(date) -> pd.Timestamp:
    """Mezzanotte italiana del giorno della partita, in UTC: il modello ha visto
    tutte le partite fino al giorno prima."""
    return pd.Timestamp(date).normalize().tz_localize(TZ).tz_convert("UTC")


def starts_at(row) -> pd.Timestamp:
    """Calcio d'inizio in UTC; se l'ora non è nota (stagioni vecchie), mezzogiorno
    italiano del giorno della partita."""
    k = row.get("kickoff") if hasattr(row, "get") else None
    if k is not None and not pd.isna(k):
        return pd.Timestamp(k)
    return (pd.Timestamp(row["date"]).normalize() + pd.Timedelta(hours=12)).tz_localize(TZ).tz_convert("UTC")


def market_pre_time(date) -> pd.Timestamp:
    """Quando football-data ha raccolto le quote pre-partita: il venerdì
    pomeriggio per le giornate del fine settimana, il martedì per i turni
    infrasettimanali. Si prende l'ultimo martedì o venerdì prima della partita,
    alle 15 inglesi."""
    d = pd.Timestamp(date).normalize()
    for back in range(1, 8):
        x = d - pd.Timedelta(days=back)
        if x.weekday() in (1, 4):          # martedì, venerdì
            return (x + pd.Timedelta(hours=15)).tz_localize("Europe/London").tz_convert("UTC")
    raise AssertionError("unreachable")


# --------------------------------------------------------------------------- baseline

class Climatology:
    """Frequenze degli esiti nelle partite delle ultime `window_days` prima di una data."""

    def __init__(self, matches: pd.DataFrame, window_days: int = 1095):
        m = matches.sort_values("date")
        self.dates = m["date"].to_numpy(dtype="datetime64[ns]")
        self.hg = m["hg"].to_numpy(int)
        self.ag = m["ag"].to_numpy(int)
        self.window = np.timedelta64(window_days, "D")
        self._cache: dict = {}

    def at(self, date) -> Dict[str, Dict[str, float]]:
        d = np.datetime64(pd.Timestamp(date).tz_localize(None).normalize(), "ns")
        if d in self._cache:
            return self._cache[d]
        lo, hi = np.searchsorted(self.dates, d - self.window), np.searchsorted(self.dates, d)
        hg, ag = self.hg[lo:hi], self.ag[lo:hi]
        if len(hg) < 100:
            raise ValueError(f"climatologia: solo {len(hg)} partite prima di {date}")
        n = len(hg)
        labels = np.where((hg <= S.MAX_SCORE) & (ag <= S.MAX_SCORE),
                          np.char.add(np.char.add(hg.astype(str), "-"), ag.astype(str)), "altro")
        counts = pd.Series(labels).value_counts()
        # Laplace: nessun risultato esatto ha probabilità zero
        sc = {k: (counts.get(k, 0) + 0.5) / (n + 0.5 * len(S.SCORE_LABELS)) for k in S.SCORE_LABELS}
        out = {
            "match_1x2": {"1": float((hg > ag).mean()), "X": float((hg == ag).mean()),
                          "2": float((hg < ag).mean())},
            "match_ou25": {"over": float((hg + ag >= 3).mean())},
            "match_btts": {"yes": float(((hg >= 1) & (ag >= 1)).mean())},
            "match_goals": {"home": float(hg.mean()), "away": float(ag.mean())},
            "match_score": {k: float(v) for k, v in sc.items()},
        }
        self._cache[d] = out
        return out


# --------------------------------------------------------------------------- mercato

def _market(p1, px, p2, over) -> Dict[str, Dict[str, float]]:
    out = {}
    if not any(pd.isna(x) for x in (p1, px, p2)):
        out["match_1x2"] = {"1": float(p1), "X": float(px), "2": float(p2)}
    if over is not None and not pd.isna(over):
        out["match_ou25"] = {"over": float(over)}
    return out


def market_close_signals(r) -> Dict[str, Dict[str, float]]:
    """Quote di chiusura di una partita giocata (solo se sono davvero di chiusura)."""
    # mkt_1/X/2 ripiegano sulle quote pre-partita nelle stagioni senza chiusura:
    # quelle qui non valgono. mkt_over25 è sempre di chiusura.
    fonte = r.get("mkt_fonte")
    closing = isinstance(fonte, str) and "chiusura" in fonte
    p = [r[c] if closing else np.nan for c in ("mkt_1", "mkt_X", "mkt_2")]
    return _market(*p, r.get("mkt_over25"))


# --------------------------------------------------------------------------- esiti

def resolution_frames(matches: pd.DataFrame, events: pd.DataFrame):
    """Per gli eventi già giocati: esiti, quote di chiusura e calcio d'inizio.

    `events` deve avere event_id, season, home, away. Ritorna
    (outcomes, forecasts market_close, events aggiornati con starts_at).
    """
    if events.empty:
        return (_frame([], OUTCOME_COLUMNS), _frame([], FORECAST_COLUMNS), _frame([], EVENT_COLUMNS))
    m = matches.assign(event_id=[event_id(s, h, a) for s, h, a in
                                 zip(matches["season"], matches["home"], matches["away"])])
    m = m[m["event_id"].isin(set(events["event_id"]))].drop_duplicates("event_id", keep="last")
    outs, fcs, evs = [], [], []
    for r in m.to_dict("records"):
        t0 = starts_at(r)
        for sig, d in S.realized(r["hg"], r["ag"]).items():
            outs += [{"event_id": r["event_id"], "signal_id": sig, "outcome": o, "value": v,
                      "resolved_at": t0} for o, v in d.items()]
        fcs += forecast_rows(t0, r["event_id"], "market_close", MARKET_VERSION, market_close_signals(r))
        evs.append({"event_id": r["event_id"], "league": LEAGUE, "season": r["season"],
                    "entity": "match", "round": None, "home": r["home"], "away": r["away"],
                    "starts_at": t0})
    return _frame(outs, OUTCOME_COLUMNS), _frame(fcs, FORECAST_COLUMNS), _frame(evs, EVENT_COLUMNS)


# --------------------------------------------------------------------------- storico

def _walk_forward_cached(matches, start, end, cache_dir: Path, log: Callable) -> pd.DataFrame:
    """Dixon-Coles walk-forward, salvato su disco: ci mette alcuni minuti e
    dipende solo da versione del modello, intervallo e dati."""
    from fantarepo.models import dixon_coles as dc
    sel = matches[(matches["date"] >= pd.Timestamp(start))
                  & ((matches["date"] < pd.Timestamp(end)) if end is not None else True)]
    key = hashlib.sha256(f"{dc_version()}|{start}|{end}|{len(matches)}|{matches['date'].max()}|"
                         f"{len(sel)}".encode()).hexdigest()[:12]
    path = Path(cache_dir) / f"dc_walkforward_{key}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    log(f"Dixon-Coles walk-forward su {len(sel)} partite (alcuni minuti)...")
    wf = dc.walk_forward(matches, start, end, log=log)
    path.parent.mkdir(parents=True, exist_ok=True)
    wf.to_parquet(path)
    return wf


def backfill_frames(matches: pd.DataFrame, start, end=None, cache_dir: Optional[Path] = None,
                    log: Callable = print):
    """Previsioni ricostruite per le partite giocate in [start, end).

    Ognuna usa solo dati disponibili prima della partita, ma è scritta adesso:
    nel database risulterà `recorded_at` > `starts_at`, cioè non dal vivo.
    Ritorna (events, forecasts, outcomes).
    """
    from fantarepo.models import dixon_coles as dc
    cache_dir = cache_dir or (config.DATA_DIR / "forecast_zoo" / "cache")
    wf = _walk_forward_cached(matches, start, end, cache_dir, log)
    rho, ver = dc.DCParams().rho, dc_version()
    clim = Climatology(matches)
    fcs = []
    for r in wf.to_dict("records"):
        eid = event_id(r["season"], r["home"], r["away"])
        t = _local_midnight(r["date"])
        m = dc.score_matrix(r["lambda_home"], r["lambda_away"], rho)
        fcs += forecast_rows(t, eid, "dixon_coles", ver,
                             S.from_score_matrix(m, r["lambda_home"], r["lambda_away"]))
        fcs += forecast_rows(t, eid, "climatology", CLIM_VERSION, clim.at(r["date"]))
        fcs += forecast_rows(market_pre_time(r["date"]), eid, "market_pre", MARKET_VERSION,
                             _market(r.get("pre_1"), r.get("pre_X"), r.get("pre_2"), r.get("pre_over25")))
    events = wf.assign(event_id=[event_id(s, h, a) for s, h, a in zip(wf["season"], wf["home"], wf["away"])])
    outs, close, evs = resolution_frames(matches, events[["event_id", "season", "home", "away"]])
    forecasts = pd.concat([_frame(fcs, FORECAST_COLUMNS), close], ignore_index=True)
    return evs, forecasts, outs


# --------------------------------------------------------------------------- dal vivo

def upcoming_frames(matches: pd.DataFrame, fixtures: pd.DataFrame, cal_df: pd.DataFrame,
                    season: str, prob: Optional[pd.DataFrame] = None, now=None,
                    log: Callable = print):
    """Previsioni delle prossime partite del calendario, fatte adesso.

    Ritorna (events, forecasts). Le partite già iniziate si saltano: una
    previsione scritta dopo il fischio non vale. Si prevedono tutte le giornate
    con partite non ancora iniziate, fino alla prima giornata ancora intera:
    così fra l'ultima partita di un turno e la pubblicazione dei risultati (uno
    o due giorni) il turno successivo è già previsto.
    """
    from fantarepo.models.dixon_coles import MatchdayPredictor
    from fantarepo.models.registro_1x2 import _kickoffs

    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    predictor = MatchdayPredictor(matches, fixtures=fixtures)
    played = matches[matches["season"] == season]
    fatte = set(zip(played["home"], played["away"]))
    ko = _kickoffs(prob)
    fx = fixtures.set_index(["home", "away"]) if len(fixtures) else None

    # stato di ogni partita del calendario: giocata, iniziata o da prevedere
    todo = []
    for md in sorted(cal_df["matchday"].unique()):
        g = cal_df[cal_df["matchday"] == md]
        n_open = 0
        for r in g.itertuples():
            home, away = predictor._name(r.team1), predictor._name(r.team2)
            if (home, away) in fatte:
                continue
            kick = ko.get((r.team1, r.team2))
            f = fx.loc[(home, away)] if fx is not None and (home, away) in fx.index else None
            if isinstance(f, pd.DataFrame):
                f = f.iloc[0]
            if kick is None and f is not None and not pd.isna(f["kickoff"]):
                kick = f["kickoff"]
            kick = None if kick is None else pd.Timestamp(kick).tz_convert("UTC")
            if kick is not None and now >= kick:
                continue                       # già iniziata, risultato non ancora noto
            todo.append((int(md), home, away, kick, f))
            n_open += 1
        if n_open == len(g):                   # prima giornata intera da giocare: basta
            break

    clim = Climatology(matches).at(now.tz_convert(TZ).tz_localize(None))
    ver = dc_version()
    events, fcs = [], []
    for md, home, away, kick, f in todo:
        eid = event_id(season, home, away)
        events.append({"event_id": eid, "league": LEAGUE, "season": season, "entity": "match",
                       "round": md, "home": home, "away": away, "starts_at": kick})
        p = predictor.model_at(None, teams=(home, away)).predict_match(home, away)
        fcs += forecast_rows(now, eid, "dixon_coles", ver,
                             S.from_score_matrix(p["score_matrix"], p["lambda_home"], p["lambda_away"]))
        fcs += forecast_rows(now, eid, "climatology", CLIM_VERSION, clim)
        if f is not None:
            fcs += forecast_rows(now, eid, "market_pre", MARKET_VERSION,
                                 _market(f["mkt_1"], f["mkt_X"], f["mkt_2"], f.get("mkt_over25")))
    giornate = sorted({t[0] for t in todo})
    log(f"zoo: giornata {', '.join(map(str, giornate)) or '-'}, {len(events)} partite da prevedere")
    return _frame(events, EVENT_COLUMNS), _frame(fcs, FORECAST_COLUMNS)
