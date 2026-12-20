"""Download dei file voti da fantacalcio.it.

Il sito espone gli xlsx dei voti su un endpoint diretto:

    https://www.fantacalcio.it/api/v1/Excel/votes/{id_stagione}/{giornata}

raggiungibile solo da utente autenticato. Il download avviene quindi in due
tempi: Selenium serve **solo** per il login (che passa da un banner cookie e da
un form con protezioni), poi i cookie di sessione vengono passati a `requests` e
i file si scaricano via HTTP.

Questo evita il difetto della versione precedente, che cliccava il pulsante di
download nella pagina: gli iframe pubblicitari si sovrappongono al pulsante e
Selenium fallisce con `element click intercepted` — in modo intermittente, di
solito dopo qualche giornata, quando l'annuncio finisce di caricarsi. Senza
click il problema non si pone. In più è molto più veloce, il nome del file lo
decidiamo noi invece di dipendere dalle impostazioni di Chrome, e si può
scaricare qualsiasi stagione dal 2015-16 in poi.
"""

import os
import time
from pathlib import Path
from typing import Callable, List, Optional

import requests

from fantarepo import config

API_URL = "https://www.fantacalcio.it/api/v1/Excel/votes/{season_id}/{matchday}"
PRICES_URL = "https://www.fantacalcio.it/api/v1/Excel/prices/{season_id}/1"
CALENDAR_URL = "https://www.fantacalcio.it/api/v1/Excel/calendar/{season_id}"
VOTES_PAGE = "https://www.fantacalcio.it/voti-fantacalcio-serie-a"
LOGIN_PAGE = "https://www.fantacalcio.it/login"

# L'id di stagione usato dal sito è l'anno d'inizio meno 2005:
# 2015-16 -> 10 (la più vecchia disponibile), 2025-26 -> 20, 2026-27 -> 21.
SEASON_ID_OFFSET = 2005
FIRST_SEASON_YEAR = 2015

# Un xlsx valido comincia con la firma di un archivio ZIP ed è di decine di KB.
# Le giornate non ancora giocate rispondono con una pagina o un file minuscolo.
MIN_FILE_BYTES = 5000

REQUEST_PAUSE_S = 0.4


# --- utilità sulle stagioni --------------------------------------------------

def season_start_year(season: str) -> int:
    """'2025-26' o '2025/26' -> 2025."""
    return int(str(season).replace("/", "-").split("-")[0])


def season_id(season: str) -> int:
    """Id numerico usato dagli URL del sito. '2025-26' -> 20."""
    year = season_start_year(season)
    sid = year - SEASON_ID_OFFSET
    if sid < FIRST_SEASON_YEAR - SEASON_ID_OFFSET:
        raise ValueError(
            f"Stagione {season} non disponibile: l'archivio parte da "
            f"{FIRST_SEASON_YEAR}-{str(FIRST_SEASON_YEAR + 1)[2:]}")
    return sid


def season_tag(season: str) -> str:
    """Formato usato nei nomi dei file. '2025-26' -> '2025_26'."""
    return str(season).replace("/", "-").replace("-", "_")


def season_label(season: str) -> str:
    """Formato canonico con il trattino. '2025/26' -> '2025-26'."""
    return str(season).replace("/", "-")


def votes_filename(season: str, matchday: int) -> str:
    return f"Voti_Fantacalcio_Stagione_{season_tag(season)}_Giornata_{matchday}.xlsx"


def current_season_by_date() -> str:
    """Stagione in corso secondo il calendario: da luglio parte quella nuova."""
    from datetime import date
    today = date.today()
    year = today.year if today.month >= 7 else today.year - 1
    return f"{year}-{str(year + 1)[2:]}"


def available_seasons(up_to: Optional[str] = None) -> List[str]:
    """Stagioni scaricabili, dalla più recente alla più vecchia.

    Il limite superiore è la più avanzata fra quella configurata in `.env` e
    quella suggerita dalla data odierna: a stagione appena cominciata i voti
    nuovi sono già online anche se CURRENT_SEASON non è ancora stato aggiornato,
    e sarebbe scomodo non poterli scaricare.
    """
    if up_to is not None:
        last = season_start_year(up_to)
    else:
        last = max(season_start_year(config.CURRENT_SEASON),
                   season_start_year(current_season_by_date()))
    return [f"{y}-{str(y + 1)[2:]}" for y in range(last, FIRST_SEASON_YEAR - 1, -1)]


def default_dest_dir(season: str) -> Path:
    """Dove vanno i file di una stagione.

    La stagione in corso sta in data/fantacalcio/voti (è quella che la pipeline
    rilegge a ogni giornata); le stagioni concluse nella loro cartella storica
    in radice, dove il resto del codice le cerca.
    """
    label = season_label(season)
    if label == season_label(config.CURRENT_SEASON):
        return config.FANTACALCIO_DIR / "voti"
    return config.VOTI_ARCHIVE_DIR / label


# --- sessione autenticata ----------------------------------------------------

class FantacalcioSession:
    """Login via browser, download via HTTP.

    Usare come context manager: il browser viene chiuso appena ottenuti i
    cookie, così non resta aperto per tutta la durata dei download.
    """

    def __init__(self, headless: bool = False, log: Callable = print):
        self.log = log
        self.headless = headless
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/124.0.0.0 Safari/537.36",
            "Referer": VOTES_PAGE,
        })
        self._logged = False

    # -- login --------------------------------------------------------------

    def login(self) -> None:
        if self._logged:
            return
        if not config.FANTACALCIO_USER or not config.FANTACALCIO_PASSWORD:
            raise RuntimeError(
                "Credenziali mancanti: compila FANTACALCIO_USER e "
                "FANTACALCIO_PASSWORD nel file .env")

        from selenium import webdriver
        from selenium.webdriver.common.by import By

        options = webdriver.ChromeOptions()
        if self.headless:
            options.add_argument("--headless=new")
        options.add_argument("--window-size=1400,1000")
        options.add_argument("--disable-blink-features=AutomationControlled")
        # in un container (deploy/titoli): Chromium di sistema, senza sandbox e senza /dev/shm piccolo
        if os.getenv("CHROME_BIN"):
            options.binary_location = os.environ["CHROME_BIN"]
        if os.getenv("CHROME_NO_SANDBOX"):
            options.add_argument("--no-sandbox")
            options.add_argument("--disable-dev-shm-usage")
        servizio = (webdriver.ChromeService(executable_path=os.environ["CHROMEDRIVER"])
                    if os.getenv("CHROMEDRIVER") else None)

        driver = webdriver.Chrome(options=options, service=servizio)
        try:
            driver.get(LOGIN_PAGE)
            driver.implicitly_wait(30.0)

            # banner cookie: se non c'è si prosegue
            for selector in ("qc-cmp2-close-icon", "qc-cmp2-summary-buttons"):
                try:
                    driver.find_element(By.CLASS_NAME, selector).click()
                    break
                except Exception:
                    continue

            driver.find_element(By.NAME, "username").send_keys(config.FANTACALCIO_USER)
            driver.find_element(By.NAME, "password").send_keys(config.FANTACALCIO_PASSWORD)
            driver.find_element(By.CSS_SELECTOR, "button").click()

            driver.implicitly_wait(10.0)
            time.sleep(2.5)  # attesa dei cookie di sessione

            for c in driver.get_cookies():
                self.session.cookies.set(c["name"], c["value"],
                                         domain=c.get("domain"))
            self.log("Login effettuato su fantacalcio.it")
        finally:
            driver.quit()

        self._logged = True

    # -- download -----------------------------------------------------------

    def fetch_matchday(self, season: str, matchday: int) -> Optional[bytes]:
        """Scarica una giornata. None se non è ancora disponibile."""
        url = API_URL.format(season_id=season_id(season), matchday=matchday)
        res = self.session.get(url, timeout=45, allow_redirects=True)

        if res.status_code == 404:
            return None
        if res.status_code in (401, 403):
            raise PermissionError(
                "Il sito ha rifiutato il download (sessione non valida). "
                "Controlla le credenziali nel file .env.")
        res.raise_for_status()

        body = res.content
        # una giornata non ancora giocata risponde con una pagina, non con un xlsx
        if not body.startswith(b"PK") or len(body) < MIN_FILE_BYTES:
            return None
        return body

    def __enter__(self):
        self.login()
        return self

    def __exit__(self, *args):
        self.session.close()


# --- funzione principale -----------------------------------------------------

def download_votes(season: Optional[str] = None, first_matchday: int = 1,
                   last_matchday: int = 38, dest_dir: Optional[Path] = None,
                   skip_existing: bool = True, headless: bool = False,
                   log: Callable = print) -> Path:
    """Scarica i file voti delle giornate richieste.

    season: '2025-26' (default: la stagione corrente da config). Sono
        disponibili tutte le stagioni dal 2015-16 in poi.
    dest_dir: cartella di destinazione. Se omessa la sceglie
        `default_dest_dir`: data/fantacalcio/voti per la stagione in corso, la
        cartella storica per le altre.
    skip_existing: non riscarica le giornate già presenti su disco.

    Il download si ferma alla prima giornata non ancora disponibile, così si
    può lanciare "dalla 1 alla 38" anche a stagione in corso senza produrre
    file spazzatura.
    """
    config.ensure_dirs()

    season = season_label(season or config.CURRENT_SEASON)
    if dest_dir is None:
        dest_dir = default_dest_dir(season)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    wanted = range(first_matchday, last_matchday + 1)
    if skip_existing:
        todo = [m for m in wanted if not (dest_dir / votes_filename(season, m)).exists()]
        skipped = len(list(wanted)) - len(todo)
        if skipped:
            log(f"{skipped} giornate già presenti, le salto")
    else:
        todo = list(wanted)

    if not todo:
        log(f"Niente da scaricare: {dest_dir} è già completa.")
        return dest_dir

    saved = 0
    with FantacalcioSession(headless=headless, log=log) as fc:
        for matchday in todo:
            try:
                body = fc.fetch_matchday(season, matchday)
            except PermissionError:
                raise
            except requests.RequestException as e:
                log(f"Giornata {matchday}: errore di rete ({e}), continuo")
                continue

            if body is None:
                log(f"Giornata {matchday} non ancora disponibile: mi fermo qui.")
                break

            path = dest_dir / votes_filename(season, matchday)
            path.write_bytes(body)
            saved += 1
            log(f"Scaricata giornata {matchday} ({len(body) // 1024} KB)")
            time.sleep(REQUEST_PAUSE_S)

    log(f"{saved} file salvati in {dest_dir}")
    return dest_dir


def download_quotazioni(season: Optional[str] = None,
                        dest: Optional[Path] = None,
                        headless: bool = False, log: Callable = print) -> Path:
    """Scarica il listone (quotazioni) di una stagione da fantacalcio.it.

    Stesso meccanismo dei voti: login via Selenium, download via HTTP
    dall'endpoint /api/v1/Excel/prices/{id}/1. Il file viene salvato come
    config.QUOTAZIONI_FILE (sovrascrive il precedente).
    """
    config.ensure_dirs()
    season = season_label(season or config.CURRENT_SEASON)
    url = PRICES_URL.format(season_id=season_id(season))
    if dest is None:
        dest = config.QUOTAZIONI_FILE
    dest = Path(dest)

    with FantacalcioSession(headless=headless, log=log) as fc:
        res = fc.session.get(url, timeout=60, allow_redirects=True)
        if res.status_code in (401, 403):
            raise PermissionError(
                "Il sito ha rifiutato il download (sessione non valida). "
                "Controlla le credenziali nel file .env.")
        res.raise_for_status()
        body = res.content
        if not body.startswith(b"PK") or len(body) < MIN_FILE_BYTES:
            raise RuntimeError(
                f"Il listone della stagione {season} non è (ancora) disponibile "
                "su fantacalcio.it.")

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(body)
    log(f"Listone {season} salvato in {dest} ({len(body) // 1024} KB)")
    return dest


def download_calendar(season: Optional[str] = None,
                      dest: Optional[Path] = None,
                      headless: bool = False, log: Callable = print) -> Path:
    """Scarica il calendario di una stagione da fantacalcio.it.

    Endpoint /api/v1/Excel/calendar/{id}. Il file viene salvato come
    config.CALENDAR_FILE ed è leggibile da datasets.calendar.load_calendar.
    """
    config.ensure_dirs()
    season = season_label(season or config.CURRENT_SEASON)
    url = CALENDAR_URL.format(season_id=season_id(season))
    if dest is None:
        dest = config.CALENDAR_FILE
    dest = Path(dest)

    with FantacalcioSession(headless=headless, log=log) as fc:
        res = fc.session.get(url, timeout=60, allow_redirects=True)
        if res.status_code in (401, 403):
            raise PermissionError(
                "Il sito ha rifiutato il download (sessione non valida). "
                "Controlla le credenziali nel file .env.")
        res.raise_for_status()
        body = res.content
        if not body.startswith(b"PK") or len(body) < 2000:
            raise RuntimeError(
                f"Il calendario della stagione {season} non è (ancora) "
                "disponibile su fantacalcio.it.")

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(body)
    log(f"Calendario {season} salvato in {dest} ({len(body) // 1024} KB)")
    return dest


def download_seasons(seasons: List[str], last_matchday: int = 38,
                     skip_existing: bool = True, headless: bool = False,
                     log: Callable = print) -> None:
    """Scarica più stagioni riusando un solo login."""
    config.ensure_dirs()
    with FantacalcioSession(headless=headless, log=log) as fc:
        for season in seasons:
            season = season_label(season)
            dest = default_dest_dir(season)
            dest.mkdir(parents=True, exist_ok=True)
            log(f"--- Stagione {season} -> {dest.name} ---")

            saved = 0
            for matchday in range(1, last_matchday + 1):
                path = dest / votes_filename(season, matchday)
                if skip_existing and path.exists():
                    continue
                try:
                    body = fc.fetch_matchday(season, matchday)
                except requests.RequestException as e:
                    log(f"  giornata {matchday}: errore di rete ({e})")
                    continue
                if body is None:
                    log(f"  giornata {matchday} non disponibile, passo alla stagione dopo")
                    break
                path.write_bytes(body)
                saved += 1
                time.sleep(REQUEST_PAUSE_S)
            log(f"  {saved} nuovi file")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Scarica i voti da fantacalcio.it")
    ap.add_argument("--season", default=None,
                    help="es. 2025-26 (default: stagione corrente)")
    ap.add_argument("--seasons", nargs="+", default=None,
                    help="più stagioni in un colpo solo, es. 2020-21 2019-20")
    ap.add_argument("--from", dest="first", type=int, default=1)
    ap.add_argument("--to", dest="last", type=int, default=38)
    ap.add_argument("--force", action="store_true",
                    help="riscarica anche i file già presenti")
    ap.add_argument("--headless", action="store_true",
                    help="login senza finestra del browser")
    args = ap.parse_args()

    if args.seasons:
        download_seasons(args.seasons, last_matchday=args.last,
                         skip_existing=not args.force, headless=args.headless)
    else:
        download_votes(season=args.season, first_matchday=args.first,
                       last_matchday=args.last, skip_existing=not args.force,
                       headless=args.headless)
