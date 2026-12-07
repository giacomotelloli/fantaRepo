"""Modello 1/X/2 v2: Dixon-Coles stimato a massima verosimiglianza, pesato nel tempo.

Ogni squadra ha un parametro di attacco e uno di difesa; c'è un vantaggio casa
unico per il campionato:

    log λ_casa   = μ + casa + attacco[casa] − difesa[ospite]
    log λ_ospite = μ        + attacco[ospite] − difesa[casa]

Differenze rispetto al modello a rating (backtest.FormModel):

1. **I parametri si stimano, non si calcolano a mano.** Massima verosimiglianza
   su tutte le partite insieme: battere una squadra forte vale più che battere
   una debole, e i rapporti gol/media non lo vedono.
2. **Le partite vecchie pesano meno, ma non spariscono a fine stagione.** Peso
   0,5^(giorni/HALF_LIFE). Il modello a rating ripartiva da zero ad agosto, e
   nelle giornate 1-5 faceva peggio delle frequenze storiche.
3. **Le neopromosse partono sotto la media,** non dalla media: chi non ha giocato
   in Serie A nell'ultimo anno ha un prior sotto zero in attacco e in difesa.
4. **Il prior gaussiano sui rating** (deviazione standard SIGMA) sostituisce il
   peso n/(n+6): riporta verso la media chi ha poche partite.
5. **I tiri in porta entrano nel bersaglio,** al posto dell'xG che FBref non
   pubblica più: bersaglio = w·gol + (1−w)·κ·tiri_in_porta, dove κ è la
   conversione media del campionato.
6. **Correzione Dixon-Coles (ρ)** sui punteggi 0-0, 1-0, 0-1 e 1-1, che il
   doppio Poisson indipendente sbaglia in modo sistematico.

I parametri predefiniti sono stati scelti sulle stagioni 2012-13 → 2018-19 e
verificati, senza più toccarli, sul 2019-20 → 2026-27. I numeri sono nel
README, sezione "I modelli".
"""

from dataclasses import dataclass, asdict
from typing import Callable, Iterable, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

MAX_GOALS = 10


@dataclass
class DCParams:
    # Valori scelti sulla validazione 2012-13 -> 2018-19 (RPS). La superficie è
    # piatta attorno all'ottimo: sigma da 1 a 3 cambia l'RPS di 0,0001.
    half_life: float = 270.0     # giorni dopo cui una partita pesa la metà
    sigma: float = 1.5           # dev. standard del prior sui rating (scala log)
    w_goals: float = 0.6         # peso dei gol nel bersaglio, il resto ai tiri in porta
    rho: float = -0.08           # correzione Dixon-Coles: P(X) media 25,7% vs 25,3% reale
    promoted: float = -0.2       # prior di attacco e difesa per le neopromosse
    stretch: float = 1.15        # allarga (attacco − difesa) in previsione: senza,
                                 # il modello è troppo prudente sui favoriti
    window_days: int = 1100      # partite più vecchie di così non si usano
    recent_days: int = 400       # "neopromossa" = nessuna partita in questo intervallo


# --------------------------------------------------------------------------- probabilità

def score_matrix(lam_home: float, lam_away: float, rho: float = 0.0) -> np.ndarray:
    """Matrice dei punteggi [gol casa, gol ospite], con la correzione Dixon-Coles."""
    g = np.arange(MAX_GOALS + 1)
    m = np.outer(poisson.pmf(g, lam_home), poisson.pmf(g, lam_away))
    if rho:
        m[0, 0] *= max(1 - lam_home * lam_away * rho, 1e-9)
        m[0, 1] *= max(1 + lam_home * rho, 1e-9)
        m[1, 0] *= max(1 + lam_away * rho, 1e-9)
        m[1, 1] *= max(1 - rho, 1e-9)
    return m / m.sum()


def outcome_probs(lam_home: float, lam_away: float, rho: float = 0.0):
    """(p1, pX, p2, matrice): stessa firma di match_outcome.outcome_probs."""
    m = score_matrix(lam_home, lam_away, rho)
    return float(np.tril(m, -1).sum()), float(np.trace(m)), float(np.triu(m, 1).sum()), m


# --------------------------------------------------------------------------- stima

def _fit(hi, ai, yh, ya, w, n, ca, cd, sigma, theta0=None) -> np.ndarray:
    """Massima verosimiglianza Poisson pesata, con prior gaussiano sui rating.

    Il bersaglio può non essere intero (gol mescolati ai tiri in porta): la
    verosimiglianza di Poisson resta ben definita e dà la stessa stima del
    modello di quasi-Poisson.
    """
    s2 = sigma ** 2

    def f(t):
        mu, home, a, d = t[0], t[1], t[2:2 + n], t[2 + n:]
        lh = mu + home + a[hi] - d[ai]
        la = mu + a[ai] - d[hi]
        eh, ea = np.exp(lh), np.exp(la)
        val = (np.sum(w * (eh - yh * lh)) + np.sum(w * (ea - ya * la))
               + ((a - ca) ** 2).sum() / (2 * s2) + ((d - cd) ** 2).sum() / (2 * s2))
        rh, ra = w * (eh - yh), w * (ea - ya)
        g = np.empty_like(t)
        g[0] = rh.sum() + ra.sum()
        g[1] = rh.sum()
        g[2:2 + n] = np.bincount(hi, rh, n) + np.bincount(ai, ra, n) + (a - ca) / s2
        g[2 + n:] = -np.bincount(ai, rh, n) - np.bincount(hi, ra, n) + (d - cd) / s2
        return val, g

    if theta0 is None:
        theta0 = np.concatenate([[0.2, 0.2], ca, cd])
    return minimize(f, theta0, jac=True, method="L-BFGS-B").x


class DixonColes:
    """Il modello, stimato su tutte le partite giocate prima di `asof`.

    matches: tabella di football_data.load() (date, home, away, hg, ag, hst, ast).
    """

    def __init__(self, params: Optional[DCParams] = None):
        self.p = params or DCParams()
        self._theta = None
        self._teams: list = []
        self._idx: dict = {}
        self.asof = None
        self.n_matches = 0

    def fit(self, matches: pd.DataFrame, asof=None, teams: Iterable[str] = ()) -> "DixonColes":
        p = self.p
        asof = pd.Timestamp(asof) if asof is not None else matches["date"].max() + pd.Timedelta(days=1)
        h = matches[(matches["date"] < asof)
                    & (matches["date"] >= asof - pd.Timedelta(days=p.window_days))]
        age = (asof - h["date"]).dt.days.to_numpy()
        w = 0.5 ** (age / p.half_life)
        recent_mask = age <= p.recent_days
        recent = set(h.loc[recent_mask, "home"]) | set(h.loc[recent_mask, "away"])
        names = sorted(set(h["home"]) | set(h["away"]) | set(teams))
        idx = {t: i for i, t in enumerate(names)}
        n = len(names)

        yh, ya = h["hg"].to_numpy(float), h["ag"].to_numpy(float)
        if p.w_goals < 1 and {"hst", "ast"} <= set(h.columns):
            ok = (h["hst"].notna() & h["ast"].notna()).to_numpy()
            sot = (h["hst"].fillna(0) + h["ast"].fillna(0)).to_numpy()
            kappa = np.sum(w * ok * (yh + ya)) / max(np.sum(w * ok * sot), 1e-9)
            sh = np.where(ok, h["hst"].fillna(0).to_numpy() * kappa, yh)
            sa = np.where(ok, h["ast"].fillna(0).to_numpy() * kappa, ya)
            yh = p.w_goals * yh + (1 - p.w_goals) * sh
            ya = p.w_goals * ya + (1 - p.w_goals) * sa

        ca = np.array([0.0 if t in recent else p.promoted for t in names])
        cd = ca.copy()
        theta0 = self._warm_start(idx, ca, cd)
        # dtype esplicito: senza partite precedenti gli indici vuoti sarebbero float
        self._theta = _fit(h["home"].map(idx).to_numpy(dtype=int),
                           h["away"].map(idx).to_numpy(dtype=int),
                           yh, ya, w, n, ca, cd, p.sigma, theta0)
        self._teams, self._idx, self.asof, self.n_matches = names, idx, asof, len(h)
        self._recent = recent
        return self

    def _warm_start(self, idx, ca, cd):
        """Riparte dalla stima precedente: con decine di stime consecutive
        (una per data) accorcia molto l'ottimizzazione."""
        if self._theta is None:
            return None
        n, no = len(idx), len(self._teams)
        old = {t: i for i, t in enumerate(self._teams)}
        t0 = np.concatenate([self._theta[:2], ca, cd])
        for t, i in idx.items():
            if t in old:
                t0[2 + i] = self._theta[2 + old[t]]
                t0[2 + n + i] = self._theta[2 + no + old[t]]
        return t0

    # -- lettura ---------------------------------------------------------------

    @property
    def teams(self) -> list:
        return list(self._teams)

    def resolve_team(self, name) -> Optional[str]:
        if name in self._idx:
            return name
        low = str(name).strip().lower()
        for t in self._teams:
            if t.lower() == low or t.lower() == low.split(" ")[-1] or low == t.lower().split(" ")[-1]:
                return t
        for t in self._teams:
            if low in t.lower() or t.lower() in low:
                return t
        return None

    def lambdas(self, home: str, away: str) -> tuple:
        h, a = self.resolve_team(home), self.resolve_team(away)
        if h is None or a is None:
            raise KeyError(f"Squadra non trovata: {home if h is None else away}")
        t, n = self._theta, len(self._teams)
        att, dif = t[2:2 + n], t[2 + n:]
        i, j = self._idx[h], self._idx[a]
        # lo stretch allarga le differenze attorno alla media, senza spostare
        # il livello medio dei gol
        s, c = self.p.stretch, float(att.mean() - dif.mean())
        return (float(np.exp(t[0] + t[1] + c + s * (att[i] - dif[j] - c))),
                float(np.exp(t[0] + c + s * (att[j] - dif[i] - c))))

    def predict_match(self, home: str, away: str) -> dict:
        """Stesso formato di MatchOutcomeModel.predict_match."""
        lh, la = self.lambdas(home, away)
        p1, px, p2, m = outcome_probs(lh, la, self.p.rho)
        best = np.unravel_index(np.argmax(m), m.shape)
        return {"home": home, "away": away, "lambda_home": lh, "lambda_away": la,
                "p1": p1, "px": px, "p2": p2, "score_matrix": m,
                "most_likely_score": (int(best[0]), int(best[1])),
                "most_likely_prob": float(m[best])}

    def ratings(self, only: Optional[Iterable[str]] = None) -> pd.DataFrame:
        """Rating leggibili: gol fatti e subiti attesi contro una squadra media,
        in campo neutro."""
        t, n = self._theta, len(self._teams)
        base = np.exp(t[0] + t[1] / 2)
        d = pd.DataFrame({"attacco": t[2:2 + n], "difesa": t[2 + n:]}, index=self._teams)
        d["gol fatti attesi"] = base * np.exp(d["attacco"])
        d["gol subiti attesi"] = base * np.exp(-d["difesa"])
        d["saldo"] = d["gol fatti attesi"] - d["gol subiti attesi"]
        if only is not None:
            d = d[d.index.isin(list(only))]
        return d.sort_values("saldo", ascending=False)

    @property
    def home_advantage(self) -> float:
        """Moltiplicatore dei gol attesi in casa rispetto al campo neutro."""
        return float(np.exp(self._theta[1]))


# --------------------------------------------------------------------------- uso

def walk_forward(matches: pd.DataFrame, start, end=None,
                 params: Optional[DCParams] = None,
                 log: Optional[Callable] = None) -> pd.DataFrame:
    """Previsione onesta di ogni partita in [start, end): il modello è
    ristimato a ogni data e vede solo le partite dei giorni precedenti.

    Ritorna le righe di `matches` con p1, pX, p2, lambda_home, lambda_away.
    """
    params = params or DCParams()
    sel = matches[(matches["date"] >= pd.Timestamp(start))
                  & ((matches["date"] < pd.Timestamp(end)) if end is not None else True)].copy()
    model = DixonColes(params)
    cols = {k: np.zeros(len(sel)) for k in ("p1", "pX", "p2", "lambda_home", "lambda_away")}
    pos = {k: i for i, k in enumerate(sel.index)}
    dates = sorted(sel["date"].unique())
    for n, (d, g) in enumerate(sel.groupby("date")):
        model.fit(matches, d, teams=set(g["home"]) | set(g["away"]))
        for k, r in g.iterrows():
            lh, la = model.lambdas(r["home"], r["away"])
            p1, px, p2, _ = outcome_probs(lh, la, params.rho)
            i = pos[k]
            cols["p1"][i], cols["pX"][i], cols["p2"][i] = p1, px, p2
            cols["lambda_home"][i], cols["lambda_away"][i] = lh, la
        if log and (n + 1) % 50 == 0:
            log(f"{n + 1}/{len(dates)} date")
    for k, v in cols.items():
        sel[k] = v
    return sel


class MatchdayPredictor:
    """Previsioni di una giornata del calendario fantacalcio.

    Per ogni partita il modello si ferma al giorno prima: se è già stata
    giocata, la previsione non la vede (è quella che avresti avuto prima del
    fischio); se è da giocare, usa tutto quello che è successo finora.
    """

    def __init__(self, matches: pd.DataFrame, params: Optional[DCParams] = None,
                 fixtures: Optional[pd.DataFrame] = None):
        self.matches = matches
        self.params = params or DCParams()
        self.fixtures = fixtures if fixtures is not None else pd.DataFrame()
        self._fits: dict = {}

    def model_at(self, asof=None, teams: Iterable[str] = ()) -> DixonColes:
        """Modello stimato con le partite prima di `asof` (None = tutte).
        Le squadre in `teams` ci sono sempre, anche senza partite: una
        neopromossa alla prima giornata prende il prior."""
        key = pd.Timestamp(asof).normalize() if asof is not None else None
        m = self._fits.get(key)
        if m is None or not set(teams) <= set(m.teams):
            need = set(teams) | (set(m.teams) if m is not None else set())
            m = DixonColes(self.params).fit(self.matches, key, teams=need)
            self._fits[key] = m
        return m

    def latest(self) -> DixonColes:
        return self.model_at(None)

    def _name(self, name) -> str:
        """Nome del calendario -> nome football-data (se non lo conosce, resta com'è)."""
        return self.latest().resolve_team(name) or str(name).strip()

    def _played(self, season: Optional[str]) -> pd.DataFrame:
        m = self.matches
        return m[m["season"] == season] if season else m.iloc[0:0]

    def predict_matchday(self, cal_df: pd.DataFrame, matchday: int,
                         season: Optional[str] = None) -> pd.DataFrame:
        played = self._played(season)
        rows = []
        for _, m in cal_df[cal_df["matchday"] == matchday].iterrows():
            home, away = self._name(m["team1"]), self._name(m["team2"])
            hit = played[(played["home"] == home) & (played["away"] == away)]
            if len(hit):
                r = hit.iloc[0]
                model = self.model_at(r["date"], teams=(home, away))
                real = f"{int(r['hg'])}-{int(r['ag'])}"
                mkt = (r.get("mkt_1"), r.get("mkt_X"), r.get("mkt_2"))
                date = r["date"]
            else:
                model, real, date = self.model_at(None, teams=(home, away)), None, None
                mkt = self._fixture_market(home, away)
            p = model.predict_match(home, away)
            rows.append({
                "Casa": m["team1"], "Trasferta": m["team2"],
                "1": p["p1"], "X": p["px"], "2": p["p2"],
                "Gol attesi casa": round(p["lambda_home"], 2),
                "Gol attesi trasferta": round(p["lambda_away"], 2),
                "Risultato più probabile": f"{p['most_likely_score'][0]}-{p['most_likely_score'][1]}",
                "Esito previsto": max((("1", p["p1"]), ("X", p["px"]), ("2", p["p2"])),
                                      key=lambda t: t[1])[0],
                "Mercato 1": mkt[0], "Mercato X": mkt[1], "Mercato 2": mkt[2],
                "Risultato": real, "Data": date,
                "Dati fino al": (model.asof - pd.Timedelta(days=1)).date(),
            })
        return pd.DataFrame(rows)

    def _fixture_market(self, home, away):
        fx = self.fixtures
        if fx is None or len(fx) == 0:
            return (None, None, None)
        hit = fx[(fx["home"] == home) & (fx["away"] == away)]
        if not len(hit):
            return (None, None, None)
        r = hit.iloc[0]
        return (r["mkt_1"], r["mkt_X"], r["mkt_2"])


def params_dict(params: Optional[DCParams] = None) -> dict:
    return asdict(params or DCParams())
