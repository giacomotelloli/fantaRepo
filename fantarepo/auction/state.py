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
    """Migliori giocatori ancora disponibili per ruolo, con prezzo consigliato.

    Il prezzo consigliato ripartisce il budget residuo sul valore atteso (fv_atteso)
    dei migliori giocatori liberi, limitato dall'offerta massima.
    """
    me = auction.my_name
    taken = auction.taken_names()
    slots = auction.remaining_slots(me)
    budget = auction.remaining_budget(me)
    max_bid = auction.max_bid(me)

    available = listone[~listone["nome"].isin(taken)].copy()
    available = available.sort_values("fv_atteso", ascending=False)

    out = {}
    for role in ("P", "D", "C", "A"):
        n_slots = slots.get(role, 0)
        pool = available[available["ruolo"] == role].head(per_role).copy()

        if len(pool) and pool["quotazione"].sum() > 0:
            # scala le quotazioni correnti sul budget medio residuo per slot
            budget_per_role = budget * (n_slots / max(auction.open_slots_total(me), 1))
            top_q = pool["quotazione"].head(max(n_slots, 1)).sum()
            scale = budget_per_role / max(top_q, 1)
            pool["prezzo_consigliato"] = (pool["quotazione"] * scale).clip(upper=max_bid)
            pool["prezzo_consigliato"] = pool["prezzo_consigliato"].round().astype(int).clip(lower=1)
        else:
            pool["prezzo_consigliato"] = 1

        pool["obiettivo"] = pool["nome"].isin(auction.targets)
        out[role] = {"slots_liberi": n_slots, "players": pool}

    return out
