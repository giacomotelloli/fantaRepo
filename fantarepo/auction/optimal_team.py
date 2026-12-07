"""Squadra ideale: la rosa che massimizza i fantapunti attesi (rete neurale)
rispettando gli slot per ruolo e una ripartizione del budget per reparto.

Il punteggio massimizzato è `fantapunti_att` del listone = presenze attese ×
fantavoto atteso per presenza. Il fantavoto per presenza viene dalla rete
neurale quando il file `pred_avg_seriea.xlsx` è della stagione in corso
(fonte = "rete neurale"), altrimenti dalla curva calibrata del listino.

Metodo: per ogni ruolo si sceglie *esattamente* il numero di slot previsto
(config.ROSTER_SLOTS), spendendo al più la quota di budget assegnata a quel
reparto (di default 50% attacco, 25% centrocampo, 15% difesa, 10% porta), in
modo da massimizzare i fantapunti totali della rosa. È un knapsack 0/1 con
vincolo di cardinalità esatta, risolto in programmazione dinamica su
(giocatori scelti, crediti spesi).
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd

from fantarepo import config

# Ripartizione del budget per reparto (frazioni, sommano a 1)
DEFAULT_BUDGET_SPLIT = {"A": 0.50, "C": 0.25, "D": 0.15, "P": 0.10}

ROLE_LABELS = {"P": "Portieri", "D": "Difensori", "C": "Centrocampisti", "A": "Attaccanti"}


def _pick_cost_col(listone: pd.DataFrame, preferred: Optional[str] = None) -> str:
    """Colonna da usare come prezzo d'acquisto atteso.

    Di default il prezzo di mercato (quotazione ufficiale riscalata sul budget),
    che è quanto ci si aspetta di pagare davvero all'asta.
    """
    if preferred and preferred in listone.columns:
        return preferred
    for c in ("prezzo_mercato", "prezzo", "quotazione"):
        if c in listone.columns and listone[c].notna().any():
            return c
    raise ValueError("Nessuna colonna di prezzo disponibile nel listone")


def _knapsack_exact(costs: np.ndarray, values: np.ndarray, k: int,
                    budget: int):
    """Sceglie esattamente k elementi con costo totale <= budget, massimizzando
    il valore. Ritorna (indici_scelti, valore, costo) o None se infeasible.
    """
    n = len(costs)
    if k <= 0 or n < k:
        return None

    NEG = -1e18
    # dp[j, b] = miglior valore con esattamente j elementi e costo totale b
    dp = np.full((k + 1, budget + 1), NEG)
    dp[0, 0] = 0.0
    take = np.zeros((n, k + 1, budget + 1), dtype=bool)

    for i in range(n):
        c = int(costs[i])
        v = float(values[i])
        ndp = dp.copy()
        for j in range(k - 1, -1, -1):
            row = dp[j]
            bmax = budget - c
            for b in range(0, bmax + 1):
                base = row[b]
                if base <= NEG / 2:
                    continue
                cand = base + v
                if cand > ndp[j + 1, b + c]:
                    ndp[j + 1, b + c] = cand
                    take[i, j + 1, b + c] = True
        dp = ndp

    jrow = dp[k]
    if jrow.max() <= NEG / 2:
        return None
    best_b = int(np.argmax(jrow))

    chosen = []
    j, b = k, best_b
    for i in range(n - 1, -1, -1):
        if j == 0:
            break
        if take[i, j, b]:
            chosen.append(i)
            b -= int(costs[i])
            j -= 1
    chosen.reverse()
    return chosen, float(jrow[best_b]), int(best_b)


def _best_by_value(sub: pd.DataFrame, k: int, value_col: str) -> pd.DataFrame:
    """Ripiego quando il budget di reparto non basta a comprare k giocatori:
    prende i k con più fantapunti attesi, ignorando il vincolo di budget."""
    return sub.nlargest(k, value_col)


def best_team(listone: pd.DataFrame, budget: int,
              slots: Optional[Dict[str, int]] = None,
              split: Optional[Dict[str, float]] = None,
              cost_col: Optional[str] = None,
              value_col: str = "fantapunti_att") -> dict:
    """Costruisce la rosa ottimale.

    Ritorna un dict con:
        roster       DataFrame dei giocatori scelti (colonna 'prezzo_atteso')
        by_role      DataFrame riepilogo per reparto
        cost_col     colonna prezzo usata
        total_value  fantapunti attesi totali della rosa
        total_cost   crediti spesi
        budget       budget totale
    """
    slots = slots or dict(config.ROSTER_SLOTS)
    split = split or dict(DEFAULT_BUDGET_SPLIT)
    cost_col = _pick_cost_col(listone, cost_col)

    # normalizza le percentuali (sommano a 1)
    tot_pct = sum(split.get(r, 0.0) for r in slots) or 1.0
    split = {r: split.get(r, 0.0) / tot_pct for r in slots}

    picks = []
    role_rows = []
    for role in ("P", "D", "C", "A"):
        k = int(slots.get(role, 0))
        if k <= 0:
            continue
        role_budget = int(round(budget * split.get(role, 0.0)))

        sub = listone[listone["ruolo"] == role].copy()
        sub = sub[sub[value_col].notna()]
        if len(sub) == 0:
            role_rows.append({"reparto": ROLE_LABELS[role], "ruolo": role,
                              "slot": k, "budget": role_budget, "speso": 0,
                              "residuo": role_budget, "fantapunti": 0.0,
                              "nota": "nessun giocatore"})
            continue

        sub["_cost"] = sub[cost_col].fillna(1).clip(lower=1).round().astype(int)
        sub["_val"] = sub[value_col].fillna(0.0).astype(float)

        costs = sub["_cost"].to_numpy()
        values = sub["_val"].to_numpy()

        note = ""
        res = _knapsack_exact(costs, values, k, role_budget)
        if res is None:
            # budget di reparto insufficiente: prendi i k migliori e segnala
            chosen_df = _best_by_value(sub, k, "_val")
            note = "budget reparto insufficiente: presi i migliori disponibili"
        else:
            idx, _, _ = res
            chosen_df = sub.iloc[idx]

        spent = int(chosen_df["_cost"].sum())
        val = float(chosen_df["_val"].sum())
        role_rows.append({
            "reparto": ROLE_LABELS[role], "ruolo": role, "slot": k,
            "budget": role_budget, "speso": spent,
            "residuo": role_budget - spent, "fantapunti": round(val, 1),
            "nota": note,
        })

        out = chosen_df.copy()
        out["prezzo_atteso"] = out["_cost"]
        picks.append(out)

    roster = (pd.concat(picks, ignore_index=True) if picks
              else listone.head(0).copy())
    if len(roster):
        roster = roster.sort_values(
            ["ruolo", value_col],
            key=lambda s: s.map({"P": 0, "D": 1, "C": 2, "A": 3}) if s.name == "ruolo" else s,
            ascending=[True, False])
        roster = roster.drop(columns=[c for c in ("_cost", "_val") if c in roster.columns])

    by_role = pd.DataFrame(role_rows)
    return {
        "roster": roster,
        "by_role": by_role,
        "cost_col": cost_col,
        "total_value": round(float(by_role["fantapunti"].sum()), 1) if len(by_role) else 0.0,
        "total_cost": int(by_role["speso"].sum()) if len(by_role) else 0,
        "budget": int(budget),
    }
