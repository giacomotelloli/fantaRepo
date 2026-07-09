"""Scraping delle probabili formazioni da fantacalcio.it.

Porting del notebook 5_scraping_match_probable_players.
Output: data/mid_outputs/match_probable_players.xlsx
(indice player, colonne starter [0..1] e percentage).
"""

from typing import Callable

import pandas as pd
import requests
from bs4 import BeautifulSoup

from fantarepo import config


def scrape_probables(log: Callable = print) -> pd.DataFrame:
    res = requests.get("https://www.fantacalcio.it/probabili-formazioni-serie-a",
                       headers={"User-Agent": "Mozilla/5.0"})
    res.raise_for_status()
    soup = BeautifulSoup(res.text, "lxml")

    groups = soup.findAll("ul", attrs={"class": "player-list"})

    rows = []
    for group in groups:
        players = group.findAll("a", attrs={"class": "player-name"})
        bars = group.findAll("div", attrs={"class": "progress-bar"})

        starter = 1 if group["class"][1] == "starters" else 0

        for j in range(len(players)):
            player = players[j].contents[1].contents[0]
            perc = float(bars[j]["aria-valuenow"])
            rows.append([player, starter, perc])

    probables = pd.DataFrame(rows, columns=["player", "starter", "percentage"])
    probables = probables.set_index("player")

    # Ballottaggi: la percentuale del ballottaggio sostituisce lo starter binario
    groups = soup.findAll("ul", attrs={"class": "ballot-list"})
    for group in groups:
        players = group.findAll("a", attrs={"class": "player-name"})
        percs = group.findAll("strong", attrs={"class": "percentage"})

        player1 = players[0].contents[1].contents[0]
        player2 = players[1].contents[1].contents[0]
        perc = float(percs[0].contents[0].replace("%", ""))

        if player1 in probables.index:
            probables.at[player1, "starter"] = perc / 100
        if player2 in probables.index:
            probables.at[player2, "starter"] = 1 - perc / 100

    config.ensure_dirs()
    probables.to_excel(config.MID_DIR / "match_probable_players.xlsx")
    log(f"Probabili formazioni salvate: {len(probables)} giocatori.")
    return probables


if __name__ == "__main__":
    scrape_probables()
