"""Configurazione centralizzata: percorsi, stagioni, regole di lega.

Le credenziali di Fantacalcio.it vanno nel file .env (vedi .env.example),
che è escluso dal versionamento.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# --- Percorsi -------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"

FANTACALCIO_DIR = DATA_DIR / "fantacalcio"   # quotazioni, calendario, voti stagione corrente
FBREF_DIR = DATA_DIR / "fbref_data"          # statistiche FBref
MID_DIR = DATA_DIR / "mid_outputs"           # dataset intermedi
OUT_DIR = DATA_DIR / "outputs"               # predizioni finali
SAVES_DIR = DATA_DIR / "saves"               # pesi delle reti neurali e scaler
CONFIG_DIR = DATA_DIR / "config"             # name_fix.txt, affine_players.txt
AUCTION_DIR = DATA_DIR / "asta"              # stato dell'asta live
FOOTBALL_DATA_DIR = DATA_DIR / "football_data"  # risultati, tiri e quote (football-data.co.uk)

QUOTAZIONI_FILE = FANTACALCIO_DIR / "Quotazioni_Fantacalcio.xlsx"
CALENDAR_FILE = FANTACALCIO_DIR / "seriea_calendar.xlsx"
RESULTS_FILE = FBREF_DIR / "seriea_results.xlsx"
PRED_AVG_FILE = OUT_DIR / "pred_avg_seriea.xlsx"

# Cartelle dei voti storici (archivio già presente nel repo, una per stagione)
VOTI_ARCHIVE_DIR = ROOT

# --- Stagioni -------------------------------------------------------------

def _auto_current_season() -> str:
    """Stagione in corso nel formato di Fantacalcio.it: 'AAAA-AA' (anno d'inizio
    + anno di fine a 2 cifre, es. 2026-27).

    La stagione calcistica va da agosto a maggio: da luglio in poi (mercato,
    quotazioni, preparazione dell'asta) conta già l'anno nuovo. Viene quindi
    ricavata dalla data corrente, così non va aggiornata a mano ogni anno.
    """
    from datetime import date
    today = date.today()
    start = today.year if today.month >= 7 else today.year - 1
    return f"{start}-{str(start + 1)[2:]}"


# Un valore esplicito in CURRENT_SEASON (ambiente o .env) ha la precedenza:
# comodo per lavorare su una stagione passata. Altrimenti si calcola dalla data.
CURRENT_SEASON = os.getenv("CURRENT_SEASON") or _auto_current_season()

# Stagioni storiche (cartelle nel repo) usate per media/varianza dei fantavoti.
# giornate: quante giornate della stagione considerare (38 = completa).
HISTORY_SEASONS = {
    "2022-23": 38,
    "2023-24": 38,
    "2024-25": 38,
    "2025-26": 2,
}

# --- Scraping ---------------------------------------------------------------

FBREF_COMP_ID = 11  # Serie A
FBREF_BASE = "https://fbref.com/en/comps/11/"
FBREF_STATS_SUFFIX = "/Serie-A-Stats"

FANTACALCIO_USER = os.getenv("FANTACALCIO_USER", "")
FANTACALCIO_PASSWORD = os.getenv("FANTACALCIO_PASSWORD", "")

# Quote vere dei bookmaker (titoli): chiave di odds-api.io, solo nel .env
ODDS_API_IO_KEY = os.getenv("ODDS_API_IO_KEY", "")
# The Odds API (the-odds-api.com, un'altra azienda): piano gratuito da 500 crediti al mese
THE_ODDS_API_KEY = os.getenv("THE_ODDS_API_KEY", "")

# PIN della pagina live (schedine vere): solo nel .env, mai nel repository
LIVE_PIN = os.getenv("LIVE_PIN", "")

# --- Regole di lega (asta) --------------------------------------------------

DEFAULT_BUDGET = int(os.getenv("LEAGUE_BUDGET", "500"))
ROSTER_SLOTS = {"P": 3, "D": 8, "C": 8, "A": 6}
DEFAULT_N_TEAMS = int(os.getenv("LEAGUE_N_TEAMS", "8"))

# Pesi dei bonus/malus per il calcolo del fantavoto dai file voti
FANTAVOTE_WEIGHTS = {
    "Gf": 3,      # gol fatto
    "Gs": -1,     # gol subito (portiere)
    "Rp": 3,      # rigore parato
    "Rs": -3,     # rigore sbagliato
    "Rf": 3,      # rigore segnato
    "Au": -2,     # autogol
    "Amm": -0.5,  # ammonizione
    "Esp": -1,    # espulsione
    "Ass": 1,     # assist
    "Asf": 1,     # assist da fermo
}


def ensure_dirs() -> None:
    """Crea le cartelle dati se non esistono."""
    for d in (DATA_DIR, FANTACALCIO_DIR, FBREF_DIR, MID_DIR, OUT_DIR,
              SAVES_DIR, CONFIG_DIR, AUCTION_DIR, FOOTBALL_DATA_DIR,
              FANTACALCIO_DIR / "voti"):
        d.mkdir(parents=True, exist_ok=True)
