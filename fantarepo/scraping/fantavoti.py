"""Download dei file voti da fantacalcio.it via Selenium.

Porting di downloadMarks_0_selenium.py: le credenziali ora arrivano dal file
.env e la cartella di destinazione è data/fantacalcio/voti (stagione corrente)
o la cartella storica della stagione richiesta.
"""

import time
from pathlib import Path
from typing import Callable, Optional

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.select import Select

from fantarepo import config


def _login(driver, log: Callable = print) -> None:
    if not config.FANTACALCIO_USER or not config.FANTACALCIO_PASSWORD:
        raise RuntimeError("Credenziali mancanti: compila FANTACALCIO_USER e "
                           "FANTACALCIO_PASSWORD nel file .env")

    driver.get("https://www.fantacalcio.it/login")
    driver.implicitly_wait(30.0)

    try:
        driver.find_element(by=By.CLASS_NAME, value="qc-cmp2-close-icon").click()
    except Exception:
        log("Banner cookie non trovato, continuo...")

    driver.find_element(by=By.NAME, value="username").send_keys(config.FANTACALCIO_USER)
    driver.find_element(by=By.NAME, value="password").send_keys(config.FANTACALCIO_PASSWORD)
    driver.find_element(by=By.CSS_SELECTOR, value="button").click()

    driver.implicitly_wait(10.0)
    log("Login effettuato su fantacalcio.it")


def download_votes(season: Optional[str] = None, first_matchday: int = 1,
                   last_matchday: int = 38, dest_dir: Optional[Path] = None,
                   log: Callable = print) -> Path:
    """Scarica i file voti xlsx per le giornate richieste.

    season: formato '2025/26' come nel selettore del sito (None = stagione corrente).
    dest_dir: cartella di destinazione (default: data/fantacalcio/voti).
    """
    config.ensure_dirs()

    if season is None:
        season = config.CURRENT_SEASON.replace("-", "/")
    if dest_dir is None:
        dest_dir = config.FANTACALCIO_DIR / "voti"
    dest_dir.mkdir(parents=True, exist_ok=True)

    options = webdriver.ChromeOptions()
    options.add_experimental_option("prefs", {"download.default_directory": str(dest_dir)})

    driver = webdriver.Chrome(options=options)
    try:
        _login(driver, log)

        driver.get("https://www.fantacalcio.it/voti-fantacalcio-serie-a")

        select_season = Select(driver.find_element(By.ID, "season"))
        select_season.select_by_value(season)

        for i in range(first_matchday, last_matchday + 1):
            select_giornata = Select(driver.find_element(By.ID, "matchweek"))
            select_giornata.select_by_value(str(i))

            driver.find_element(by=By.ID, value="download-control").click()
            driver.implicitly_wait(15.0)
            time.sleep(1.5)  # attesa completamento download
            log(f"Scaricata giornata {i}")

        time.sleep(3.0)  # attesa completamento ultimo download
    finally:
        driver.quit()

    log(f"Voti salvati in {dest_dir}")
    return dest_dir


if __name__ == "__main__":
    import sys
    last = int(sys.argv[1]) if len(sys.argv) > 1 else 38
    first = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    download_votes(first_matchday=first, last_matchday=last)
