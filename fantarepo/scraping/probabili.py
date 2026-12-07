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


# --------------------------------------------------------------------------
# Versione completa: una riga per giocatore citato, con squadra e partita.
#
# Serve al registro delle previsioni (models/registro_1x2.py), che ne archivia
# una copia datata a ogni esecuzione. Le probabili cambiano fino al fischio e
# nessuno ne conserva lo storico: senza un archivio fatto in proprio non si
# potrà mai misurare quanto valgono per prevedere le partite.
# --------------------------------------------------------------------------

PROBABILI_URL = "https://www.fantacalcio.it/probabili-formazioni-serie-a"
MESI = {"gennaio": 1, "febbraio": 2, "marzo": 3, "aprile": 4, "maggio": 5, "giugno": 6,
        "luglio": 7, "agosto": 8, "settembre": 9, "ottobre": 10, "novembre": 11, "dicembre": 12}
COLONNE = ["giornata", "match_id", "casa", "ospite", "calcio_inizio", "aggiornata",
           "squadra", "lato", "giocatore", "ruolo", "stato", "percentuale", "nota"]


def fetch_probabili_html() -> str:
    r = requests.get(PROBABILI_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
    r.raise_for_status()
    return r.text


def _txt(el) -> str:
    return " ".join(el.get_text(" ", strip=True).split()) if el is not None else ""


def _kickoff(text: str, season_start: int):
    """'venerdì 06 novembre, 20:45' -> Timestamp con fuso Europe/Rome.
    L'anno si ricava dalla stagione: da luglio a dicembre è l'anno d'inizio."""
    import re
    m = re.search(r"(\d{1,2})\s+([a-zà]+),?\s+(\d{1,2}):(\d{2})", text.lower())
    if not m or m.group(2) not in MESI:
        return pd.NaT
    month = MESI[m.group(2)]
    year = season_start if month >= 7 else season_start + 1
    return pd.Timestamp(year=year, month=month, day=int(m.group(1)),
                        hour=int(m.group(3)), minute=int(m.group(4)), tz="Europe/Rome")


def _names(section, k):
    """Nomi nel k-esimo blocco (0 = casa, 1 = ospite) di una sezione."""
    if section is None:
        return []
    blocks = section.find_all("div", class_="content", recursive=False)
    if k >= len(blocks):
        return []
    out = []
    for li in blocks[k].find_all("li"):
        a = li.find("a", class_="player-name")
        if a is None:
            continue
        nota = li.find("p", class_="description")
        out.append((_txt(a), _txt(nota) or None))
    return out


def parse_probabili(html: str, season: str = None) -> pd.DataFrame:
    """Tutte le partite della pagina: titolari e panchina con la percentuale di
    impiego, squalificati, diffidati, infortunati (con la nota sul rientro)."""
    season = season or config.CURRENT_SEASON
    start = int(season[:4])
    soup = BeautifulSoup(html, "lxml")
    rows = []
    for item in soup.find_all("li", class_="match-item"):
        cards = item.find_all(class_="team-card")
        if len(cards) != 2:
            continue
        mw = item.find(class_="matchweek")
        info = item.find("div", class_="match-info")
        upd = item.find(class_="last-update")
        teams = [_txt(c.find(class_="team-name")) for c in cards]
        base = {
            "giornata": int(_txt(mw)) if _txt(mw).isdigit() else None,
            "match_id": item.get("data-match-id"),
            "casa": teams[0], "ospite": teams[1],
            "calcio_inizio": _kickoff(_txt(info.find(class_="match-date")) if info else "", start),
            "aggiornata": pd.to_datetime(_txt(upd.find(class_="date")) if upd else None,
                                         format="%d/%m/%Y - %H:%M", errors="coerce"),
        }
        for k, (card, lato) in enumerate(zip(cards, ("casa", "ospite"))):
            for lista, stato in (("starters", "titolare"), ("reserves", "panchina")):
                ul = card.find("ul", class_=lista)
                if ul is None:
                    continue
                for li in ul.find_all("li", class_="player-item"):
                    bar = li.find("div", class_="progress-bar")
                    role = li.find("span", class_="role")
                    rows.append({**base, "squadra": teams[k], "lato": lato,
                                 "giocatore": _txt(li.find("a", class_="player-name")),
                                 "ruolo": (role.get("data-value") or "").upper() if role else None,
                                 "stato": stato,
                                 "percentuale": float(bar["aria-valuenow"]) if bar and bar.get("aria-valuenow") else None,
                                 "nota": None})
            for sezione, stato in (("suspendeds", "squalificato"), ("cautioneds", "diffidato"),
                                   ("injureds", "infortunato")):
                for nome, nota in _names(item.find("section", class_=sezione), k):
                    rows.append({**base, "squadra": teams[k], "lato": lato, "giocatore": nome,
                                 "ruolo": None, "stato": stato, "percentuale": None, "nota": nota})
    return pd.DataFrame(rows, columns=COLONNE)


if __name__ == "__main__":
    scrape_probables()
