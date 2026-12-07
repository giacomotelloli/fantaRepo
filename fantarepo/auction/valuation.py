"""Dal rendimento atteso al prezzo in crediti.

Il problema dell'asta non è "quanto è forte questo giocatore" ma "quanto posso
pagarlo senza perderci". La risposta dipende dalla lega: con 8 squadre e 500
crediti circolano 4000 crediti per 200 giocatori; con 10 squadre e 300 crediti
è un mercato completamente diverso, e lo stesso giocatore vale un altro prezzo.

Il metodo è il VORP (value over replacement player), lo standard dei fantasy
sport, adattato al fantacalcio:

1. Il confronto giusto non è con l'ultimo giocatore comprato ma con l'ultimo
   **schierato**. In rosa ci sono 3 portieri, ma ogni domenica ne gioca uno:
   il secondo portiere non produce fantapunti, quindi il metro di paragone del
   portiere titolare è il 9° portiere della lega (1 per squadra), non il 25°.
   Il **sostituto** è quindi il primo giocatore fuori dagli undici titolari
   moltiplicati per il numero di squadre.
2. Il valore di un giocatore è quanto rende **in più** del sostituto del suo
   ruolo. Un portiere da 180 fantapunti in un mercato dove il 25° portiere ne
   fa 150 vale 30 punti di surplus, non 180.
3. I crediti della lega si distribuiscono in proporzione a quel surplus, dopo
   aver messo da parte 1 credito per ogni slot da riempire.

Il risultato somma esattamente al budget della lega: se tutti giocassero
secondo il modello, i prezzi sarebbero questi.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd

from fantarepo import config


def expected_surplus(value, replacement, sd) -> np.ndarray:
    """Surplus atteso sopra il sostituto, tenendo conto dell'incertezza.

    Un surplus calcolato come `max(0, valore - sostituto)` crea un gradino:
    chi sta un punto sopra la soglia vale crediti, chi sta un punto sotto vale
    1. Ma la stima ha un margine d'errore di decine di fantapunti, quindi quel
    gradino è finto — e all'asta si traduce in scartare giocatori che erano
    equivalenti a quelli comprati.

    Trattando il rendimento come una distribuzione anziché un numero, il
    surplus atteso è

        E[max(0, V - r)] = (v - r)·Φ(z) + sd·φ(z)      z = (v - r)/sd

    che è la stessa formula del valore di un'opzione call: cresce con continuità
    attorno alla soglia, riconosce che chi le sta appena sotto ha comunque una
    probabilità concreta di superarla, e converge a (v - r) per i giocatori
    nettamente sopra.
    """
    v = np.asarray(value, dtype=float)
    r = np.asarray(replacement, dtype=float)
    s = np.asarray(sd, dtype=float)
    s = np.where(np.isfinite(s) & (s > 1e-6), s, 1e-6)

    from scipy.stats import norm

    d = v - r
    z = d / s
    out = d * norm.cdf(z) + s * norm.pdf(z)
    return np.where(np.isfinite(out), np.clip(out, 0.0, None), np.clip(d, 0.0, None))


# Formazione tipo: quanti giocatori per ruolo scendono in campo ogni giornata.
# Serve a stabilire con chi si confronta davvero un giocatore (vedi sopra).
# I valori non sono interi di proposito: sono la media dei moduli più usati
# (3-4-3, 3-5-2, 4-4-2, 4-3-3), perché nessuno gioca tutta la stagione con lo
# stesso. Chi ha un modulo fisso può passare i propri numeri a LeagueSettings.
DEFAULT_LINEUP = {"P": 1.0, "D": 3.5, "C": 4.3, "A": 2.2}


@dataclass
class LeagueSettings:
    budget: int = 500
    n_teams: int = 8
    slots: Dict[str, int] = field(
        default_factory=lambda: dict(config.ROSTER_SLOTS))
    lineup: Dict[str, int] = field(default_factory=lambda: dict(DEFAULT_LINEUP))

    @property
    def total_credits(self) -> int:
        return self.budget * self.n_teams

    @property
    def roster_size(self) -> int:
        return sum(self.slots.values())

    @property
    def total_slots(self) -> int:
        return self.roster_size * self.n_teams

    def slots_for(self, role: str) -> int:
        """Quanti giocatori di questo ruolo verranno comprati in tutta la lega."""
        return self.slots.get(role, 0) * self.n_teams

    def starters_for(self, role: str) -> int:
        """Quanti giocatori di questo ruolo scendono in campo in tutta la lega."""
        return int(round(self.lineup.get(role, 0) * self.n_teams))


def replacement_levels(proj: pd.DataFrame, league: LeagueSettings,
                       value_col: str = "fantapunti_att") -> Dict[str, float]:
    """Rendimento del primo giocatore fuori dagli undici titolari, per ruolo."""
    levels = {}
    for role, per_team in league.slots.items():
        pool = (proj[proj["ruolo"] == role][value_col]
                .dropna().sort_values(ascending=False).to_numpy())
        k = league.starters_for(role) or league.slots_for(role)
        if len(pool) == 0:
            levels[role] = 0.0
        elif len(pool) > k:
            # media dei tre subito dopo la soglia: meno sensibile al singolo caso
            levels[role] = float(np.mean(pool[k:k + 3]))
        else:
            levels[role] = float(pool[-1])
    return levels


def value_players(proj: pd.DataFrame, league: Optional[LeagueSettings] = None,
                  value_col: str = "fantapunti_att") -> pd.DataFrame:
    """Aggiunge surplus e prezzo consigliato in crediti.

    Colonne aggiunte:
        surplus        fantapunti sopra il sostituto del ruolo
        prezzo         prezzo di equilibrio nella lega configurata
        prezzo_min/max banda che riflette l'incertezza della stima
        vale_la_pena   prezzo consigliato meno quotazione ufficiale
    """
    if league is None:
        league = LeagueSettings(budget=config.DEFAULT_BUDGET,
                                n_teams=config.DEFAULT_N_TEAMS)

    out = proj.copy()
    levels = replacement_levels(out, league, value_col)
    out["replacement"] = out["ruolo"].map(levels).astype(float)
    sd = out["fantapunti_sd"] if "fantapunti_sd" in out.columns else None
    if sd is None or sd.isna().all():
        out["surplus"] = (out[value_col] - out["replacement"]).clip(lower=0.0)
    else:
        med = float(sd.median()) if np.isfinite(sd.median()) else 1.0
        out["surplus"] = expected_surplus(out[value_col], out["replacement"],
                                          sd.fillna(med))

    # solo i giocatori che verranno effettivamente comprati assorbono crediti
    buyable = pd.Series(False, index=out.index)
    for role in league.slots:
        k = league.slots_for(role)
        idx = (out[out["ruolo"] == role]
               .sort_values(value_col, ascending=False).head(k).index)
        buyable.loc[idx] = True
    out["in_rosa_lega"] = buyable

    pot = league.total_credits - league.total_slots  # 1 credito a slot è già speso
    total_surplus = float(out.loc[buyable, "surplus"].sum())

    if total_surplus <= 0:
        out["prezzo"] = 1.0
    else:
        out["prezzo"] = 1.0 + pot * out["surplus"] / total_surplus
        out.loc[~buyable, "prezzo"] = 1.0

    # banda di prezzo dall'incertezza sulla stima dei fantapunti
    if "fantapunti_sd" in out.columns and total_surplus > 0:
        delta = pot * out["fantapunti_sd"].fillna(0.0) / total_surplus
        out["prezzo_min"] = (out["prezzo"] - delta).clip(lower=1.0)
        out["prezzo_max"] = out["prezzo"] + delta
    else:
        out["prezzo_min"] = out["prezzo"]
        out["prezzo_max"] = out["prezzo"]

    for c in ("prezzo", "prezzo_min", "prezzo_max"):
        out[c] = out[c].round(1)

    # --- prezzo di mercato atteso ------------------------------------------
    # La quotazione ufficiale non è un prezzo d'asta: è un indice su scala
    # compressa (1-35) che somma a molto meno dei crediti in circolazione.
    # Confrontarla direttamente col prezzo del modello darebbe "affare" a
    # chiunque stia in alto e "trappola" a tutti gli altri, che è un artefatto
    # di scala, non un segnale. Va quindi riscalata sullo stesso budget, così
    # le due colonne misurano la stessa cosa e la differenza significa
    # qualcosa: dove il mercato prezza diversamente dal rendimento atteso.
    if "quotazione" in out.columns:
        q = out["quotazione"].fillna(0).clip(lower=0)
        q_buy = pd.Series(False, index=out.index)
        for role in league.slots:
            k = league.slots_for(role)
            idx = (out[out["ruolo"] == role]
                   .sort_values("quotazione", ascending=False).head(k).index)
            q_buy.loc[idx] = True
        excess = (q - 1).clip(lower=0)
        tot_q = float(excess[q_buy].sum())
        if tot_q > 0:
            out["prezzo_mercato"] = 1.0 + pot * excess / tot_q
            out.loc[~q_buy, "prezzo_mercato"] = 1.0
        else:
            out["prezzo_mercato"] = 1.0
        out["prezzo_mercato"] = out["prezzo_mercato"].round(1)
        out["vale_la_pena"] = (out["prezzo"] - out["prezzo_mercato"]).round(1)

    return out


def tiers(proj: pd.DataFrame, role: str, value_col: str = "fantapunti_att",
          max_tiers: int = 6) -> pd.DataFrame:
    """Raggruppa i giocatori di un ruolo in fasce di valore equivalente.

    All'asta la domanda utile non è "chi è il settimo miglior difensore" ma
    "dopo quale giocatore c'è un salto vero". Dentro una fascia i giocatori si
    equivalgono: pagarne uno molto più di un altro è denaro buttato, e se
    perdi il primo obiettivo il ripiego giusto è il vicino di fascia.

    Le fasce si trovano raggruppando i rendimenti attesi in cluster
    unidimensionali, non tagliando ai salti più grandi in assoluto: in cima
    alla lista i distacchi sono naturalmente più ampi e un criterio sul salto
    massimo produrrebbe fasce da un solo giocatore in testa e una fascia
    enorme in coda.
    """
    sub = (proj[proj["ruolo"] == role].dropna(subset=[value_col])
           .sort_values(value_col, ascending=False).copy())
    if len(sub) < 3:
        sub["fascia"] = 1
        return sub

    vals = sub[[value_col]].to_numpy(dtype=float)
    k = int(min(max_tiers, max(2, len(sub) // 6)))

    try:
        from sklearn.cluster import KMeans
        labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(vals)
    except Exception:
        labels = pd.qcut(sub[value_col].rank(method="first", ascending=False),
                         k, labels=False, duplicates="drop").to_numpy()

    # rinumera le fasce dalla più forte alla più debole
    order = (pd.Series(vals.ravel()).groupby(labels).mean()
             .sort_values(ascending=False).index.tolist())
    remap = {lab: i + 1 for i, lab in enumerate(order)}
    sub["fascia"] = [remap[l] for l in labels]
    return sub


def max_bid(budget_left: int, open_slots: int, target_price: float,
            aggressiveness: float = 1.0) -> int:
    """Quanto posso spingere su un giocatore adesso.

    Il vincolo duro è tenere 1 credito per ogni altro slot da riempire.
    `aggressiveness` alza o abbassa il prezzo obiettivo (1.0 = prezzo di
    equilibrio, 1.2 = disposto a pagare il 20% in più per averlo).
    """
    hard_cap = max(1, int(budget_left - (open_slots - 1)))
    wanted = int(round(target_price * aggressiveness))
    return max(1, min(hard_cap, wanted))


def budget_plan(proj: pd.DataFrame, league: Optional[LeagueSettings] = None,
                value_col: str = "fantapunti_att") -> pd.DataFrame:
    """Come si distribuiscono naturalmente i crediti tra i reparti.

    Non è un consiglio di stile ("spendi sugli attaccanti"): è la ripartizione
    che emerge dal surplus disponibile in ogni ruolo. Se i portieri si
    somigliano tutti, il modello ci mette pochi crediti perché pagarli non
    compra vantaggio.
    """
    if league is None:
        league = LeagueSettings(budget=config.DEFAULT_BUDGET,
                                n_teams=config.DEFAULT_N_TEAMS)
    valued = value_players(proj, league, value_col)
    mine = valued[valued["in_rosa_lega"]]

    rows = []
    for role, per_team in league.slots.items():
        sub = mine[mine["ruolo"] == role]
        spesa_lega = float(sub["prezzo"].sum())
        rows.append({
            "ruolo": role,
            "slot per squadra": per_team,
            "crediti (lega)": round(spesa_lega),
            "crediti (a squadra)": round(spesa_lega / league.n_teams),
            "% del budget": round(100 * spesa_lega / league.total_credits, 1),
            "surplus medio": round(float(sub["surplus"].mean()), 1) if len(sub) else 0.0,
        })
    return pd.DataFrame(rows)


def live_market(proj: pd.DataFrame, league: LeagueSettings,
                taken: Optional[set] = None,
                credits_left: Optional[int] = None,
                slots_left: Optional[Dict[str, int]] = None,
                value_col: str = "fantapunti_att") -> pd.DataFrame:
    """Riprezza il mercato a metà asta, sui giocatori ancora liberi.

    I prezzi di listino valgono prima del via. Dopo mezz'ora sono sbagliati:
    se i primi tre portieri sono già andati, il quarto non vale più quello che
    valeva, perché il confronto ora è con quelli rimasti; e se la lega ha
    speso poco, gli stessi giocatori costeranno di più perché i crediti in
    circolazione sono gli stessi ma i giocatori sono meno.

    taken: nomi già assegnati. credits_left: crediti ancora in mano a TUTTI i
    partecipanti. slots_left: posti ancora da riempire per ruolo, sommati su
    tutta la lega.
    """
    taken = taken or set()
    free = proj[~proj["nome"].isin(taken)].copy()

    if credits_left is None:
        credits_left = league.total_credits
    if slots_left is None:
        slots_left = {r: league.slots_for(r) for r in league.slots}

    open_total = sum(slots_left.values())
    pot = max(0, credits_left - open_total)

    levels = {}
    for role in league.slots:
        pool = (free[free["ruolo"] == role][value_col]
                .dropna().sort_values(ascending=False).to_numpy())
        # con meno posti liberi si compete solo per i titolari ancora mancanti
        k = max(1, int(round(slots_left.get(role, 0) *
                             league.lineup.get(role, 1) / max(league.slots.get(role, 1), 1))))
        if len(pool) == 0:
            levels[role] = 0.0
        elif len(pool) > k:
            levels[role] = float(np.mean(pool[k:k + 3]))
        else:
            levels[role] = float(pool[-1])

    free["replacement"] = free["ruolo"].map(levels).astype(float)
    sd = free["fantapunti_sd"] if "fantapunti_sd" in free.columns else None
    if sd is None or sd.isna().all():
        free["surplus"] = (free[value_col] - free["replacement"]).clip(lower=0.0)
    else:
        med = float(sd.median()) if np.isfinite(sd.median()) else 1.0
        free["surplus"] = expected_surplus(free[value_col], free["replacement"],
                                           sd.fillna(med))

    buyable = pd.Series(False, index=free.index)
    for role, k in slots_left.items():
        if k <= 0:
            continue
        idx = (free[free["ruolo"] == role]
               .sort_values(value_col, ascending=False).head(k).index)
        buyable.loc[idx] = True
    free["in_gioco"] = buyable

    tot = float(free.loc[buyable, "surplus"].sum())
    free["prezzo_live"] = 1.0 if tot <= 0 else 1.0 + pot * free["surplus"] / tot
    free.loc[~buyable, "prezzo_live"] = 1.0
    free["prezzo_live"] = free["prezzo_live"].round(1)
    return free


def next_best(proj: pd.DataFrame, nome: str, taken: Optional[set] = None,
              n: int = 3, value_col: str = "fantapunti_att") -> pd.DataFrame:
    """Se perdo questo giocatore, chi è il ripiego più vicino ancora libero?

    Restituisce i giocatori dello stesso ruolo con rendimento atteso più
    vicino, esclusi quelli già assegnati. Serve a decidere se vale la pena
    rilanciare: se il ripiego costa metà e rende il 5% in meno, non vale.
    """
    taken = set(taken or set())
    row = proj[proj["nome"] == nome]
    if row.empty:
        return proj.head(0)
    role = row.iloc[0]["ruolo"]
    target = float(row.iloc[0][value_col])

    pool = proj[(proj["ruolo"] == role) & (proj["nome"] != nome)
                & (~proj["nome"].isin(taken))].copy()
    pool["distanza"] = (pool[value_col] - target).abs()
    return pool.nsmallest(n, "distanza")
