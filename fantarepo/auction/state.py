"""Stato dell'asta live: partecipanti, acquisti, budget, obiettivi.

Persistenza su JSON in data/asta/, così l'asta sopravvive a riavvii dell'app.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from fantarepo import config


class Auction:

    def __init__(self, name: str, participants: list, my_name: str,
                 budget: int = None, slots: dict = None):
        self.name = name
        self.participants = participants
        self.my_name = my_name
        self.budget = budget or config.DEFAULT_BUDGET
        self.slots = slots or dict(config.ROSTER_SLOTS)
        self.purchases = []   # {player_id, nome, ruolo, squadra, prezzo, compratore}
        self.targets = []     # nomi dei giocatori obiettivo
        self.created = datetime.now().isoformat(timespec="seconds")

    # --- persistenza ---

    @property
    def path(self) -> Path:
        return config.AUCTION_DIR / f"{self.name}.json"

    def save(self) -> None:
        config.ensure_dirs()
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.__dict__, f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, name: str) -> "Auction":
        path = config.AUCTION_DIR / f"{name}.json"
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        auction = cls(data["name"], data["participants"], data["my_name"],
                      data["budget"], data["slots"])
        auction.purchases = data.get("purchases", [])
        auction.targets = data.get("targets", [])
        auction.created = data.get("created", auction.created)
        return auction

    @staticmethod
    def list_saved() -> list:
        if not config.AUCTION_DIR.exists():
            return []
        return sorted(p.stem for p in config.AUCTION_DIR.glob("*.json"))

    # --- operazioni d'asta ---

    def add_purchase(self, player_id, nome, ruolo, squadra, prezzo: int, compratore: str):
        if any(p["nome"] == nome and p["ruolo"] == ruolo for p in self.purchases):
            raise ValueError(f"{nome} è già stato acquistato")
        if prezzo > self.remaining_budget(compratore) - (self.open_slots_total(compratore) - 1):
            raise ValueError(f"{compratore} non può pagare {prezzo}: deve tenere almeno "
                             f"1 credito per ogni slot da riempire")
        if self.remaining_slots(compratore).get(ruolo, 0) <= 0:
            raise ValueError(f"{compratore} non ha slot liberi per il ruolo {ruolo}")
        self.purchases.append({"player_id": int(player_id), "nome": nome, "ruolo": ruolo,
                               "squadra": squadra, "prezzo": int(prezzo),
                               "compratore": compratore})
        self.save()

    def undo_last(self) -> Optional[dict]:
        if not self.purchases:
            return None
        last = self.purchases.pop()
        self.save()
        return last

    def remove_purchase(self, nome: str) -> None:
        self.purchases = [p for p in self.purchases if p["nome"] != nome]
        self.save()

    def edit_purchase(self, nome: str, new_buyer: Optional[str] = None,
                      new_prezzo: Optional[int] = None) -> None:
        """Corregge un acquisto già registrato: cambia compratore e/o prezzo,
        con le stesse validazioni di budget e slot di add_purchase (calcolate
        escludendo l'acquisto stesso). Serve quando un giocatore è stato
        assegnato alla squadra sbagliata o a un prezzo sbagliato."""
        target = next((p for p in self.purchases if p["nome"] == nome), None)
        if target is None:
            raise ValueError(f"{nome} non è tra gli acquisti registrati")

        buyer = new_buyer or target["compratore"]
        prezzo = int(new_prezzo) if new_prezzo is not None else int(target["prezzo"])

        others = [p for p in self.purchases if p is not target]
        filled = {}
        for p in others:
            if p["compratore"] == buyer:
                filled[p["ruolo"]] = filled.get(p["ruolo"], 0) + 1
        if self.slots.get(target["ruolo"], 0) - filled.get(target["ruolo"], 0) <= 0:
            raise ValueError(f"{buyer} non ha slot liberi per il ruolo {target['ruolo']}")
        open_total = sum(self.slots[r] - filled.get(r, 0) for r in self.slots)
        spent_other = sum(p["prezzo"] for p in others if p["compratore"] == buyer)
        budget_left = self.budget - spent_other
        if prezzo > budget_left - (open_total - 1):
            raise ValueError(f"{buyer} non può pagare {prezzo}: budget/slot insufficienti")

        target["compratore"] = buyer
        target["prezzo"] = prezzo
        self.save()

    # --- interrogazioni ---

    def spent(self, buyer: str) -> int:
        return sum(p["prezzo"] for p in self.purchases if p["compratore"] == buyer)

    def remaining_budget(self, buyer: str) -> int:
        return self.budget - self.spent(buyer)

    def roster(self, buyer: str) -> list:
        return [p for p in self.purchases if p["compratore"] == buyer]

    def remaining_slots(self, buyer: str) -> dict:
        filled = {}
        for p in self.roster(buyer):
            filled[p["ruolo"]] = filled.get(p["ruolo"], 0) + 1
        return {r: self.slots[r] - filled.get(r, 0) for r in self.slots}

    def open_slots_total(self, buyer: str) -> int:
        return sum(self.remaining_slots(buyer).values())

    def max_bid(self, buyer: str) -> int:
        """Offerta massima: budget residuo meno 1 credito per ogni altro slot."""
        return self.remaining_budget(buyer) - (self.open_slots_total(buyer) - 1)

    def taken_names(self) -> set:
        return {p["nome"] for p in self.purchases}

    def summary(self) -> pd.DataFrame:
        """Tabella riassuntiva per partecipante."""
        rows = []
        for buyer in self.participants:
            slots = self.remaining_slots(buyer)
            rows.append({
                "Partecipante": buyer,
                "Speso": self.spent(buyer),
                "Budget residuo": self.remaining_budget(buyer),
                "Offerta max": self.max_bid(buyer),
                "P": f"{self.slots['P'] - slots['P']}/{self.slots['P']}",
                "D": f"{self.slots['D'] - slots['D']}/{self.slots['D']}",
                "C": f"{self.slots['C'] - slots['C']}/{self.slots['C']}",
                "A": f"{self.slots['A'] - slots['A']}/{self.slots['A']}",
            })
        return pd.DataFrame(rows)


def suggestions(auction: Auction, listone: pd.DataFrame, per_role: int = 8) -> dict:
    """Migliori giocatori ancora liberi per ruolo, con quanto conviene spingere.

    Se il listone porta i prezzi del modello (colonna `prezzo`), il mercato
    viene riprezzato sui soli giocatori rimasti e sui crediti ancora in
    circolazione: a metà asta i prezzi di partenza non valgono più, perché
    cambiano sia i giocatori disponibili sia i soldi che li inseguono.

    Senza quei prezzi si ricade sulla vecchia euristica basata sulle
    quotazioni ufficiali.
    """
    me = auction.my_name
    taken = auction.taken_names()
    slots = auction.remaining_slots(me)
    budget = auction.remaining_budget(me)
    my_max = auction.max_bid(me)

    sort_col = "fantapunti_att" if "fantapunti_att" in listone.columns else "fv_atteso"
    available = listone[~listone["nome"].isin(taken)].copy()
    available = available.sort_values(sort_col, ascending=False)

    live = None
    if "prezzo" in listone.columns and listone["prezzo"].notna().any():
        try:
            from fantarepo.auction import valuation
            league = valuation.LeagueSettings(budget=auction.budget,
                                              n_teams=len(auction.participants),
                                              slots=dict(auction.slots))
            credits_left = sum(auction.remaining_budget(p) for p in auction.participants)
            slots_left = {}
            for role in ("P", "D", "C", "A"):
                slots_left[role] = sum(auction.remaining_slots(p).get(role, 0)
                                       for p in auction.participants)
            live = valuation.live_market(listone, league, taken=taken,
                                         credits_left=credits_left,
                                         slots_left=slots_left)
            live = live[["nome", "prezzo_live", "in_gioco"]]
        except Exception:
            live = None

    out = {}
    for role in ("P", "D", "C", "A"):
        n_slots = slots.get(role, 0)
        pool = available[available["ruolo"] == role].head(per_role).copy()

        if live is not None:
            pool = pool.merge(live, on="nome", how="left")
            pool["prezzo_consigliato"] = (pool["prezzo_live"].fillna(1.0)
                                          .clip(upper=my_max)
                                          .round().astype(int).clip(lower=1))
        elif len(pool) and pool["quotazione"].sum() > 0:
            budget_per_role = budget * (n_slots / max(auction.open_slots_total(me), 1))
            top_q = pool["quotazione"].head(max(n_slots, 1)).sum()
            scale = budget_per_role / max(top_q, 1)
            pool["prezzo_consigliato"] = (pool["quotazione"] * scale).clip(upper=my_max)
            pool["prezzo_consigliato"] = pool["prezzo_consigliato"].round().astype(int).clip(lower=1)
        else:
            pool["prezzo_consigliato"] = 1

        pool["obiettivo"] = pool["nome"].isin(auction.targets)
        out[role] = {"slots_liberi": n_slots, "players": pool}

    return out


def call_list(auction: Auction, listone: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """Chi chiamare quando tocca a te.

    Data la tua rosa e quella degli altri, propone i giocatori che ti servono,
    che puoi permetterti al prezzo attuale, dando priorità ai reparti dove hai
    più bisogno e dove gli avversari competono meno (più facile prenderli a un
    buon prezzo). I panchinari a basso costo si prendono dopo: qui si puntano i
    titolari che valgono davvero.
    """
    me = auction.my_name
    taken = auction.taken_names()
    my_slots = auction.remaining_slots(me)
    my_max = auction.max_bid(me)
    if my_max < 1 or auction.open_slots_total(me) <= 0:
        return listone.head(0)

    free = listone[~listone["nome"].isin(taken)].copy()

    # prezzo di mercato "live" riprezzato sui giocatori e sui crediti rimasti
    price_col = "prezzo_live"
    if "prezzo" in listone.columns and listone["prezzo"].notna().any():
        try:
            from fantarepo.auction import valuation
            league = valuation.LeagueSettings(budget=auction.budget,
                                              n_teams=len(auction.participants),
                                              slots=dict(auction.slots))
            credits_left = sum(auction.remaining_budget(p) for p in auction.participants)
            slots_left = {r: sum(auction.remaining_slots(p).get(r, 0)
                                 for p in auction.participants) for r in ("P", "D", "C", "A")}
            live = valuation.live_market(listone, league, taken=taken,
                                         credits_left=credits_left, slots_left=slots_left)
            free = free.merge(live[["nome", "prezzo_live"]], on="nome", how="left")
        except Exception:
            free[price_col] = free.get("prezzo", free.get("quotazione", 1))
    else:
        free[price_col] = free.get("prezzo", free.get("quotazione", 1))
    free[price_col] = free[price_col].fillna(1).clip(lower=1)

    # solo i ruoli dove ho ancora slot, e prezzo entro la mia offerta massima
    free = free[free["ruolo"].map(lambda r: my_slots.get(r, 0) > 0)]
    free = free[free[price_col] <= my_max]
    if len(free) == 0:
        return free

    # concorrenza: avversari che hanno ancora bisogno del ruolo e possono spendere
    others = [p for p in auction.participants if p != me]
    rivals = {r: sum(1 for o in others
                     if auction.remaining_slots(o).get(r, 0) > 0 and auction.max_bid(o) > 1)
              for r in ("P", "D", "C", "A")}
    free["concorrenti"] = free["ruolo"].map(rivals).fillna(0).astype(int)
    free["obiettivo"] = free["nome"].isin(auction.targets)

    val = "fantapunti_att" if "fantapunti_att" in free.columns else (
        "fv_atteso" if "fv_atteso" in free.columns else price_col)
    free["priorita"] = (free[val].fillna(0)
                        / (1 + free["concorrenti"])
                        * free["obiettivo"].map({True: 1.2, False: 1.0}))
    free = free.sort_values("priorita", ascending=False)

    free = free.rename(columns={price_col: "prezzo_ora"})
    cols = [c for c in ["nome", "ruolo", "squadra", "prezzo_ora", "fantapunti_att",
                        "concorrenti", "obiettivo"] if c in free.columns]
    return free[cols].head(max(n, 3)).reset_index(drop=True)
