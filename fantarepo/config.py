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

QUOTAZIONI_FILE = FANTACALCIO_DIR / "Quotazioni_Fantacalcio.xlsx"
CALENDAR_FILE = FANTACALCIO_DIR / "seriea_calendar.xlsx"
RESULTS_FILE = FBREF_DIR / "seriea_results.xlsx"
PRED_AVG_FILE = OUT_DIR / "pred_avg_seriea.xlsx"

# Cartelle dei voti storici (archivio già presente nel repo, una per stagione)
VOTI_ARCHIVE_DIR = ROOT

# --- Stagioni -------------------------------------------------------------

# Stagione corrente, nel formato usato dai file voti di Fantacalcio.it
CURRENT_SEASON = os.getenv("CURRENT_SEASON", "2025-26")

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
              SAVES_DIR, CONFIG_DIR, AUCTION_DIR, FANTACALCIO_DIR / "voti"):
        d.mkdir(parents=True, exist_ok=True)
