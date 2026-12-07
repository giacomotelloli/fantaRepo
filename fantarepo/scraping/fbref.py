"""Scraping delle statistiche Serie A da FBref.

Porting del notebook 1_scraping_fbref (codice originale ispirato a parth1902)
e di 1b_scraping_calendario_fbref (calendario + risultati).

Output (in data/fbref_data):
- outfield_players.csv, keepers_players.csv, teams.csv, teams_vs.csv
- seriea_results.xlsx (calendario con punteggi delle partite giocate)

Le tabelle vengono individuate per **id**, non per posizione. La versione
precedente prendeva `tbody[0]`, `[1]` e `[2]` dando per scontato che fossero
nell'ordine squadre-fatte / squadre-subite / giocatori: basta che FBref
aggiunga una tabella in cima (nella pagina di competizione, per esempio, ci
sono prima la classifica e il rendimento casa/trasferta) perché il parser
legga le tabelle sbagliate, e se la pagina ne contiene meno di tre il codice
si ferma con un `list index out of range` che non dice nulla su cosa sia
andato storto.

Gli id usati da FBref sono stabili e parlanti:

    stats_standard              giocatori, statistiche generali
    stats_squads_standard_for   squadre, statistiche prodotte
    stats_squads_standard_against   squadre, statistiche subite

e analoghi per shooting, passing, gca, defense, possession, misc, keeper,
keeper_adv. Se l'id atteso non c'è, l'errore lo dice esplicitamente e la
pagina ricevuta viene salvata per poterla ispezionare.
"""

import io
import re
import time
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup, Comment

from fantarepo import config

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "it-IT,it;q=0.9,en-US;q=0.8,en;q=0.7",
    "Referer": "https://fbref.com/",
}

# Pausa tra le richieste: FBref blocca chi supera ~10 richieste/minuto
REQUEST_DELAY_S = 6.5

# --- Stagioni ---------------------------------------------------------------
# FBref scrive le stagioni per esteso ("2024-2025"), il resto del progetto le
# abbrevia ("2024-25") e le cartelle dell'archivio usano un tag compatto
# ("season2425"). Le tre forme convivono, quindi conviene convertirle in un
# punto solo.

FIRST_FBREF_SEASON = 2017  # più indietro FBref ha dati molto lacunosi per la Serie A


def season_start_year(season: str) -> int:
    return int(str(season).replace("/", "-").split("-")[0])


def season_short(season: str) -> str:
    """2024-2025 o 2024/25 -> '2024-25'."""
    y = season_start_year(season)
    return f"{y}-{str(y + 1)[2:]}"


def season_fbref(season: str) -> str:
    """'2024-25' -> '2024-2025', la forma usata negli URL di FBref."""
    y = season_start_year(season)
    return f"{y}-{y + 1}"


def season_tag(season: str) -> str:
    """'2024-25' -> '2425', il nome delle cartelle dell'archivio."""
    y = season_start_year(season)
    return f"{str(y)[2:]}{str(y + 1)[2:]}"


def is_current_season(season: Optional[str]) -> bool:
    if season is None:
        return True
    return season_short(season) == season_short(config.CURRENT_SEASON)


def season_urls(season: Optional[str] = None) -> tuple:
    """(prefisso, suffisso) da comporre con la categoria.

    L'anno è **sempre** scritto nell'URL:

        .../comps/11/2025-2026/stats/2025-2026-Serie-A-Stats

    Esiste anche la forma abbreviata `.../comps/11/stats/Serie-A-Stats`, ma
    significa "la stagione che FBref considera in corso adesso", che non è
    affatto detto sia quella configurata in `CURRENT_SEASON`. Ad agosto, con il
    campionato nuovo appena partito, chiedere l'annata precedente per quella
    via restituisce la nuova — e i dati finiscono sul disco con l'etichetta
    sbagliata, senza che niente lo segnali. Meglio essere espliciti sempre.
    """
    fb = season_fbref(season or config.CURRENT_SEASON)
    return f"{config.FBREF_BASE}{fb}/", f"/{fb}-Serie-A-Stats"


def fbref_dir_for(season: Optional[str] = None) -> Path:
    """Dove salvare le statistiche di una stagione."""
    if is_current_season(season):
        return config.FBREF_DIR
    return config.FBREF_DIR / f"season{season_tag(season)}"


def available_seasons(up_to: Optional[str] = None) -> list:
    """Stagioni scaricabili da FBref, dalla più recente."""
    if up_to is not None:
        last = season_start_year(up_to)
    else:
        from datetime import date
        today = date.today()
        by_date = today.year if today.month >= 7 else today.year - 1
        last = max(season_start_year(config.CURRENT_SEASON), by_date)
    return [f"{y}-{str(y + 1)[2:]}" for y in range(last, FIRST_FBREF_SEASON - 1, -1)]


# Id delle tabelle FBref per ogni categoria di statistiche.
# chiave = segmento di URL, valore = (id tabella giocatori, suffisso squadre)
TABLE_IDS = {
    "stats": ("stats_standard", "stats_squads_standard"),
    "keepers": ("stats_keeper", "stats_squads_keeper"),
    "keepersadv": ("stats_keeper_adv", "stats_squads_keeper_adv"),
    "shooting": ("stats_shooting", "stats_squads_shooting"),
    "passing": ("stats_passing", "stats_squads_passing"),
    "passing_types": ("stats_passing_types", "stats_squads_passing_types"),
    "gca": ("stats_gca", "stats_squads_gca"),
    "defense": ("stats_defense", "stats_squads_defense"),
    "possession": ("stats_possession", "stats_squads_possession"),
    "misc": ("stats_misc", "stats_squads_misc"),
}

# Come si riconosce una pagina di verifica invece dei dati.
# Volutamente tecnici e non testuali: Cloudflare serve la challenge nella lingua
# indicata da Accept-Language, e siccome le richieste dichiarano l'italiano il
# titolo è "Ci siamo quasi…", non "Just a moment…". Cercare frasi inglesi
# significa non accorgersi del blocco e ritrovarsi con "0 tabelle" senza
# capire perché.
CHALLENGE_MARKERS = ("challenges.cloudflare.com", "cf-turnstile", "cf_chl_",
                     "__cf_chl", "challenge-platform", "challenge-error-text",
                     "cf-browser-verification")
BLOCK_MARKERS = CHALLENGE_MARKERS + ("too many requests", "rate limited",
                                     "access denied", "attention required")


def looks_like_challenge(html: str) -> bool:
    """La pagina è una verifica anti-bot e non il contenuto richiesto?"""
    if "stats_squads" in html or "stats_standard" in html:
        return False
    low = html.lower()
    return any(m in low for m in CHALLENGE_MARKERS)


class FbrefFetcher:
    """Scarica pagine da FBref superando la protezione Cloudflare.

    FBref è dietro Cloudflare Turnstile, che blocca sia le richieste HTTP nude
    sia Chrome in modalità headless — è proprio ciò che quella modalità serve a
    rilevare. La finestra del browser viene quindi aperta **visibile**: nella
    maggior parte dei casi la verifica si risolve da sola in pochi secondi, e
    quando non lo fa si può completarla a mano, cosa impossibile con una
    finestra che non esiste.

    Superata la verifica una volta, Cloudflare rilascia un cookie
    (`cf_clearance`) che vale per tutto il sito. Quel cookie viene travasato in
    una sessione `requests` insieme allo user-agent del browser — devono
    combaciare, altrimenti il cookie non è valido — e le pagine successive si
    scaricano via HTTP, veloci. Se una risposta torna a essere una challenge,
    si ripassa dal browser.

    In pratica: una verifica all'inizio, poi una ventina di richieste rapide.
    """

    def __init__(self, headless: bool = False, log: Callable = print,
                 challenge_timeout_s: int = 120):
        self.headless = headless
        self.log = log
        self.challenge_timeout_s = challenge_timeout_s
        self._session = requests.Session()
        self._session.headers.update(HEADERS)
        self._driver = None
        self._cleared = False
        # Ogni pagina di categoria contiene sia le statistiche prodotte sia
        # quelle subite: senza cache verrebbe scaricata due volte, e con un
        # sito che limita a ~10 richieste al minuto è uno spreco che si paga.
        self._cache = {}

    # --- browser ------------------------------------------------------------

    def _get_driver(self):
        if self._driver is None:
            from selenium import webdriver
            opts = webdriver.ChromeOptions()
            if self.headless:
                opts.add_argument("--headless=new")
            opts.add_argument("--window-size=1400,1000")
            opts.add_argument("--disable-blink-features=AutomationControlled")
            opts.add_experimental_option("excludeSwitches", ["enable-automation"])
            opts.add_experimental_option("useAutomationExtension", False)
            self._driver = webdriver.Chrome(options=opts)
        return self._driver

    def _fetch_selenium(self, url: str) -> str:
        driver = self._get_driver()
        driver.get(url)

        deadline = time.time() + self.challenge_timeout_s
        warned = False
        while time.time() < deadline:
            page = driver.page_source
            if not looks_like_challenge(page):
                return page
            if not warned:
                self.log("FBref sta chiedendo una verifica anti-bot. Di solito "
                         "si risolve da sola; se resta ferma, completala nella "
                         "finestra di Chrome che si è aperta.")
                warned = True
            time.sleep(2.0)

        return driver.page_source

    def _adopt_browser_session(self) -> None:
        """Copia cookie e user-agent dal browser alla sessione HTTP.

        Il cookie di Cloudflare è legato allo user-agent che ha superato la
        verifica: se `requests` ne dichiara un altro il cookie non vale nulla,
        ed è un errore facile da fare perché tutto sembra a posto.
        """
        if self._driver is None:
            return
        try:
            ua = self._driver.execute_script("return navigator.userAgent")
            if ua:
                self._session.headers["User-Agent"] = ua
            for c in self._driver.get_cookies():
                self._session.cookies.set(c["name"], c["value"],
                                          domain=c.get("domain"))
            self._cleared = True
        except Exception as e:
            self.log(f"Non sono riuscito a riusare la sessione del browser ({e})")

    # --- interfaccia pubblica ------------------------------------------------

    def get(self, url: str) -> str:
        if url in self._cache:
            return self._cache[url]
        html = self._download(url)
        self._cache[url] = html
        return html

    def _download(self, url: str) -> str:
        # 1) se abbiamo già superato la verifica, si prova la via veloce
        if self._cleared:
            html = self._try_http(url)
            if html is not None:
                time.sleep(REQUEST_DELAY_S)
                return html
            self.log("La sessione non è più valida, riapro il browser.")
            self._cleared = False

        # 2) prima richiesta (o sessione scaduta): passa dal browser
        html = self._fetch_selenium(url)
        if not looks_like_challenge(html):
            self._adopt_browser_session()
        time.sleep(REQUEST_DELAY_S)
        return html

    def _try_http(self, url: str) -> Optional[str]:
        """Scarica via HTTP. None se la verifica è tornata o la risposta non va."""
        try:
            res = self._session.get(url, timeout=25)
        except requests.RequestException:
            return None
        if res.status_code != 200:
            return None
        if looks_like_challenge(res.text):
            return None
        return res.text

    def close(self):
        self._cache.clear()
        if self._driver is not None:
            self._driver.quit()
            self._driver = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


# --- Liste di feature per ogni categoria di statistiche (dal notebook 1) ---

stats = ["player", "nationality", "position", "team", "age", "birth_year", "games", "games_starts", "minutes", "goals", "assists", "pens_made", "pens_att", "cards_yellow", "cards_red", "goals_per90", "assists_per90", "goals_assists_per90", "goals_pens_per90", "goals_assists_pens_per90", "xg", "npxg", "xa", "xg_per90", "xa_per90", "xg_xa_per90", "npxg_per90", "npxg_xa_per90"]
stats3 = ["players_used", "possession", "games", "games_starts", "minutes", "goals", "assists", "pens_made", "pens_att", "cards_yellow", "cards_red", "goals_per90", "assists_per90", "goals_assists_per90", "goals_pens_per90", "goals_assists_pens_per90", "xg", "npxg", "xa", "xg_per90", "xa_per90", "xg_xa_per90", "npxg_per90", "npxg_xa_per90"]
keepers = ["player", "nationality", "position", "team", "age", "birth_year", "gk_games", "gk_games_starts", "gk_minutes", "gk_goals_against", "gk_goals_against_per90", "gk_shots_on_target_against", "gk_saves", "gk_save_pct", "gk_wins", "gk_ties", "gk_losses", "gk_clean_sheets", "gk_clean_sheets_pct", "gk_pens_att", "gk_pens_allowed", "gk_pens_saved", "gk_pens_missed"]
keepers3 = ["players_used", "gk_games", "gk_games_starts", "gk_minutes", "gk_goals_against", "gk_goals_against_per90", "gk_shots_on_target_against", "gk_saves", "gk_save_pct", "gk_wins", "gk_ties", "gk_losses", "gk_clean_sheets", "gk_clean_sheets_pct", "gk_pens_att", "gk_pens_allowed", "gk_pens_saved", "gk_pens_missed"]
keepersadv = ["player", "nationality", "position", "team", "age", "birth_year", "minutes_90s", "gk_goals_against", "gk_pens_allowed", "gk_free_kick_goals_against", "gk_corner_kick_goals_against", "gk_own_goals_against", "gk_psxg", "gk_psnpxg_per_shot_on_target_against", "gk_psxg_net", "gk_psxg_net_per90", "gk_passes_completed_launched", "gk_passes_launched", "gk_passes_pct_launched", "gk_passes", "gk_passes_throws", "gk_pct_passes_launched", "gk_passes_length_avg", "gk_goal_kicks", "gk_pct_goal_kicks_launched", "gk_goal_kick_length_avg", "gk_crosses", "gk_crosses_stopped", "gk_crosses_stopped_pct", "gk_def_actions_outside_pen_area", "gk_def_actions_outside_pen_area_per90", "gk_avg_distance_def_actions"]
keepersadv2 = keepersadv[6:]
shooting = ["player", "nationality", "position", "team", "age", "birth_year", "minutes_90s", "goals", "pens_made", "pens_att", "shots_total", "shots_on_target", "shots_free_kicks", "shots_on_target_pct", "shots_total_per90", "shots_on_target_per90", "goals_per_shot", "goals_per_shot_on_target", "xg", "npxg", "npxg_per_shot", "xg_net", "npxg_net"]
shooting2 = shooting[6:]
shooting3 = shooting[7:]
passing = ["player", "nationality", "position", "team", "age", "birth_year", "minutes_90s", "passes_completed", "passes", "passes_pct", "passes_total_distance", "passes_progressive_distance", "passes_completed_short", "passes_short", "passes_pct_short", "passes_completed_medium", "passes_medium", "passes_pct_medium", "passes_completed_long", "passes_long", "passes_pct_long", "assists", "xa", "xa_net", "assisted_shots", "passes_into_final_third", "passes_into_penalty_area", "crosses_into_penalty_area", "progressive_passes"]
passing2 = passing[7:]
passing_types = ["player", "nationality", "position", "team", "age", "birth_year", "minutes_90s", "passes", "passes_live", "passes_dead", "passes_free_kicks", "through_balls", "passes_pressure", "passes_switches", "crosses", "corner_kicks", "corner_kicks_in", "corner_kicks_out", "corner_kicks_straight", "passes_ground", "passes_low", "passes_high", "passes_left_foot", "passes_right_foot", "passes_head", "throw_ins", "passes_other_body", "passes_completed", "passes_offsides", "passes_oob", "passes_intercepted", "passes_blocked"]
passing_types2 = passing_types[7:]
gca = ["player", "nationality", "position", "team", "age", "birth_year", "minutes_90s", "sca", "sca_per90", "sca_passes_live", "sca_passes_dead", "sca_dribbles", "sca_shots", "sca_fouled", "gca", "gca_per90", "gca_passes_live", "gca_passes_dead", "gca_dribbles", "gca_shots", "gca_fouled", "gca_defense"]
gca2 = gca[7:]
defense = ["player", "nationality", "position", "team", "age", "birth_year", "minutes_90s", "tackles", "tackles_won", "tackles_def_3rd", "tackles_mid_3rd", "tackles_att_3rd", "dribble_tackles", "dribbles_vs", "dribble_tackles_pct", "dribbled_past", "pressures", "pressure_regains", "pressure_regain_pct", "pressures_def_3rd", "pressures_mid_3rd", "pressures_att_3rd", "blocks", "blocked_shots", "blocked_shots_saves", "blocked_passes", "interceptions", "clearances", "errors"]
defense2 = defense[7:]
possession = ["player", "nationality", "position", "team", "age", "birth_year", "minutes_90s", "touches", "touches_def_pen_area", "touches_def_3rd", "touches_mid_3rd", "touches_att_3rd", "touches_att_pen_area", "touches_live_ball", "dribbles_completed", "dribbles", "dribbles_completed_pct", "players_dribbled_past", "nutmegs", "carries", "carry_distance", "carry_progressive_distance", "progressive_carries", "carries_into_final_third", "carries_into_penalty_area", "pass_targets", "passes_received", "passes_received_pct", "miscontrols", "dispossessed"]
possession2 = possession[7:]
misc = ["player", "nationality", "position", "team", "age", "birth_year", "minutes_90s", "cards_yellow", "cards_red", "cards_yellow_red", "fouls", "fouled", "offsides", "crosses", "interceptions", "tackles_won", "pens_won", "pens_conceded", "own_goals", "ball_recoveries", "aerials_won", "aerials_lost", "aerials_won_pct"]
misc2 = misc[7:]

NON_NUMERIC = {"player", "nationality", "position", "squad", "age", "birth_year", "team"}


_fetcher_instance: Optional[FbrefFetcher] = None


def _get_fetcher(log: Optional[Callable] = None) -> FbrefFetcher:
    """Fetcher condiviso: una sola verifica Cloudflare per tutta la sessione."""
    global _fetcher_instance
    if _fetcher_instance is None:
        _fetcher_instance = FbrefFetcher(log=log or print)
    elif log is not None:
        _fetcher_instance.log = log
    return _fetcher_instance


def close_fetcher() -> None:
    global _fetcher_instance
    if _fetcher_instance is not None:
        _fetcher_instance.close()
        _fetcher_instance = None


def _save_debug_page(html: str, url: str) -> Path:
    """Salva la pagina ricevuta, per capire cosa ha risposto FBref."""
    config.ensure_dirs()
    path = config.FBREF_DIR / "_last_page.html"
    try:
        path.write_text(html, encoding="utf-8", errors="replace")
    except Exception:
        pass
    return path


def season_in_page(html: str) -> Optional[str]:
    """Che stagione contiene davvero questa pagina, se si riesce a capirlo.

    FBref lascia l'annata in più punti: negli id delle tabelle di classifica
    (`results2025-2026111_overall`), nei link fra le pagine della stessa
    stagione e nel titolo. Ne basta uno per accorgersi di aver ricevuto
    un'annata diversa da quella richiesta.
    """
    for pattern in (r"results(\d{4})-(\d{4})\d",
                    r"/comps/11/(\d{4})-(\d{4})/",
                    r"<title>\s*(\d{4})-(\d{4})\s"):
        m = re.search(pattern, html)
        if m:
            return f"{m.group(1)}-{m.group(2)[2:]}"
    return None


def _check_season(html: str, wanted: Optional[str], url: str,
                  log: Optional[Callable] = None) -> None:
    """Protesta se FBref ha servito una stagione diversa da quella chiesta."""
    if wanted is None:
        return
    got = season_in_page(html)
    if got is None or season_short(got) == season_short(wanted):
        return
    path = _save_debug_page(html, url)
    raise RuntimeError(
        f"Hai chiesto la stagione {season_short(wanted)} ma FBref ha risposto "
        f"con la {season_short(got)}.\n"
        "Di solito vuol dire che quella stagione non esiste (ancora) e il sito "
        "ha reindirizzato all'annata in corso. Salvare comunque quei dati "
        "significherebbe archiviarli sotto l'anno sbagliato, quindi mi fermo.\n"
        f"Pagina ricevuta salvata in {path}")


def _soup_for(url: str, log: Optional[Callable] = None,
              season: Optional[str] = None) -> BeautifulSoup:
    """Scarica una pagina e la prepara per il parsing.

    FBref nasconde quasi tutte le tabelle dentro commenti HTML per non farle
    indicizzare: vanno rimossi i delimitatori prima di dare il documento a
    BeautifulSoup, altrimenti le tabelle non esistono.
    """
    html = _get_fetcher(log).get(url)

    if looks_like_challenge(html):
        path = _save_debug_page(html, url)
        raise RuntimeError(
            "FBref continua a chiedere la verifica anti-bot di Cloudflare e non "
            "restituisce le statistiche.\n"
            "Cosa puoi fare, in ordine:\n"
            "  1. completa la verifica nella finestra di Chrome che si apre "
            "(se non compare, controlla che non sia dietro altre finestre);\n"
            "  2. aspetta qualche minuto: il blocco scatta anche per troppe "
            "richieste ravvicinate;\n"
            "  3. apri fbref.com a mano nel tuo browser, supera la verifica, e "
            "riprova subito dopo.\n"
            f"Pagina ricevuta salvata in {path}")

    _check_season(html, season, url, log)

    comm = re.compile("<!--|-->")
    return BeautifulSoup(comm.sub("", html), "lxml")


def _find_table(soup: BeautifulSoup, table_id: str, url: str,
                fallback_index: Optional[int] = None):
    """Il <tbody> della tabella con quell'id.

    Se manca, con l'indice di ripiego si prova la vecchia selezione per
    posizione; se non c'è nemmeno quella l'errore spiega cosa non è stato
    trovato, invece di lasciar propagare un IndexError.
    """
    table = soup.find("table", {"id": table_id})
    if table is not None:
        body = table.find("tbody")
        if body is not None:
            return body

    bodies = soup.find_all("tbody")
    if fallback_index is not None and len(bodies) > fallback_index:
        return bodies[fallback_index]

    path = _save_debug_page(str(soup), url)
    available = [t.get("id") for t in soup.find_all("table") if t.get("id")]

    # Caso frequente: si è finiti sulla pagina della competizione (quella con
    # la classifica) invece che su quella delle statistiche. Contiene le
    # tabelle delle squadre ma non quelle dei giocatori, e con la vecchia
    # selezione per posizione veniva scambiata per la pagina giusta.
    looks_like_landing = any(str(i).startswith("results") for i in available)
    hint = ""
    if looks_like_landing and table_id and not table_id.startswith("stats_squads"):
        hint = ("\nLa pagina contiene la classifica: è quella di presentazione "
                "della competizione, non quella delle statistiche dei giocatori. "
                "Controlla che l'URL contenga la categoria "
                "(es. .../comps/11/stats/Serie-A-Stats).")
    elif not available:
        hint = ("\nLa pagina non contiene nessuna tabella: quasi certamente "
                "FBref ha risposto con una verifica anti-bot. Aspetta qualche "
                "minuto e riprova.")

    raise RuntimeError(
        f"Tabella '{table_id}' non trovata in {url}.\n"
        f"La pagina contiene {len(bodies)} tabelle"
        + (f" con id: {', '.join(str(a) for a in available[:12])}" if available
           else " senza id")
        + "." + hint
        + f"\nPagina ricevuta salvata in {path} per controllare."
    )


def _get_tables(url: str, text: str):
    """Compatibilità: (tabella giocatori, tabella squadre) per una pagina.

    `text` vale 'for' (statistiche prodotte) o 'vs' (subite).
    """
    category = _category_from_url(url)
    player_id, squad_prefix = TABLE_IDS.get(category, (None, None))
    soup = _soup_for(url)

    suffix = "for" if text == "for" else "against"
    squad_id = f"{squad_prefix}_{suffix}" if squad_prefix else None

    player_table = (_find_table(soup, player_id, url, fallback_index=2)
                    if player_id else soup.findAll("tbody")[2])
    squad_table = (_find_table(soup, squad_id, url,
                               fallback_index=0 if suffix == "for" else 1)
                   if squad_id else soup.findAll("tbody")[0 if suffix == "for" else 1])
    return player_table, squad_table


def _category_from_url(url: str) -> str:
    """Ricava la categoria dal pezzo di URL: .../comps/11/passing/... -> passing."""
    parts = [p for p in str(url).split("/") if p]
    for p in reversed(parts):
        if p in TABLE_IDS:
            return p
    return "stats"


def _get_frame(features, player_table) -> pd.DataFrame:
    pre_df = {}
    for row in player_table.find_all("tr"):
        if row.find("th", {"scope": "row"}) is None:
            continue
        for f in features:
            cell = row.find("td", {"data-stat": f})
            if cell is None:
                continue
            text = cell.text.strip()
            if text == "":
                text = "0"
            if f not in NON_NUMERIC:
                text = float(text.replace(",", ""))
            pre_df.setdefault(f, []).append(text)
    return pd.DataFrame.from_dict(pre_df)


def _get_frame_team(features, team_table) -> pd.DataFrame:
    pre_df = {}
    for row in team_table.find_all("tr"):
        if row.find("th", {"scope": "row"}) is None:
            continue
        name = row.find("th", {"data-stat": "team"}).text.strip()
        pre_df.setdefault("team", []).append(name)
        for f in features:
            cell = row.find("td", {"data-stat": f})
            if cell is None:
                continue
            text = cell.text.strip()
            if text == "":
                text = "0"
            if f not in NON_NUMERIC:
                text = float(text.replace(",", ""))
            pre_df.setdefault(f, []).append(text)
    return pd.DataFrame.from_dict(pre_df)


def _frame_for_category(category, top, end, features, log=None, season=None):
    url = top + category + end
    soup = _soup_for(url, log, season)
    player_id = TABLE_IDS.get(category, (None, None))[0]
    table = _find_table(soup, player_id, url, fallback_index=2)
    return _get_frame(features, table)


def _frame_for_category_team(category, top, end, features, text, log=None,
                             season=None):
    url = top + category + end
    soup = _soup_for(url, log, season)
    prefix = TABLE_IDS.get(category, (None, None))[1]
    suffix = "for" if text == "for" else "against"
    table = _find_table(soup, f"{prefix}_{suffix}", url,
                        fallback_index=0 if suffix == "for" else 1)
    return _get_frame_team(features, table)


def get_outfield_data(top: str, end: str, log: Callable = print,
                      season: Optional[str] = None) -> pd.DataFrame:
    """Statistiche complete dei giocatori di movimento."""
    dfs = []
    for cat, feats in [("stats", stats), ("shooting", shooting2), ("passing", passing2),
                       ("passing_types", passing_types2), ("gca", gca2), ("defense", defense2),
                       ("possession", possession2), ("misc", misc2)]:
        log(f"  - categoria {cat}")
        dfs.append(_frame_for_category(cat, top, end, feats, log, season))
    df = pd.concat(dfs, axis=1)
    return df.loc[:, ~df.columns.duplicated()]


def get_keeper_data(top: str, end: str, log: Callable = print,
                    season: Optional[str] = None) -> pd.DataFrame:
    """Statistiche complete dei portieri."""
    dfs = []
    for cat, feats in [("keepers", keepers), ("keepersadv", keepersadv2)]:
        log(f"  - categoria {cat}")
        dfs.append(_frame_for_category(cat, top, end, feats, log, season))
    df = pd.concat(dfs, axis=1)
    return df.loc[:, ~df.columns.duplicated()]


def get_team_data(top: str, end: str, text: str, log: Callable = print,
                  season: Optional[str] = None) -> pd.DataFrame:
    """Statistiche di squadra ('for' = fatte, 'vs' = subite dagli avversari)."""
    dfs = []
    for cat, feats in [("stats", stats3), ("keepers", keepers3), ("keepersadv", keepersadv2),
                       ("shooting", shooting3), ("passing", passing2), ("passing_types", passing_types2),
                       ("gca", gca2), ("defense", defense2), ("possession", possession2), ("misc", misc2)]:
        log(f"  - categoria {cat} ({text})")
        dfs.append(_frame_for_category_team(cat, top, end, feats, text, log, season))
    df = pd.concat(dfs, axis=1)
    return df.loc[:, ~df.columns.duplicated()]


def scrape_season(season: Optional[str] = None, log: Callable = print,
                  keep_open: bool = False) -> Path:
    """Scarica tutte le statistiche di una stagione.

    season: '2024-25' (default: la stagione corrente da config). Le stagioni
    concluse finiscono in `data/fbref_data/seasonXXXX/`, dove il resto della
    pipeline le cerca per ricostruire i dataset degli anni passati.
    """
    config.ensure_dirs()
    top, end = season_urls(season)
    dest = fbref_dir_for(season)
    dest.mkdir(parents=True, exist_ok=True)

    etichetta = season_short(season) if season else season_short(config.CURRENT_SEASON)
    log(f"Stagione {etichetta} -> {dest}")
    log("Apro Chrome per la verifica Cloudflare di FBref: lascia la finestra "
        "aperta, si chiude da sola alla fine. Dopo la prima verifica le altre "
        "pagine arrivano via HTTP, molto più in fretta.")
    _get_fetcher(log)

    try:
        target = season_short(season or config.CURRENT_SEASON)

        log("Scarico statistiche giocatori di movimento...")
        get_outfield_data(top, end, log, target).to_csv(
            dest / "outfield_players.csv", index=False)

        log("Scarico statistiche portieri...")
        get_keeper_data(top, end, log, target).to_csv(
            dest / "keepers_players.csv", index=False)

        log("Scarico statistiche squadre (fatte)...")
        get_team_data(top, end, "for", log, target).to_csv(
            dest / "teams.csv", index=False)

        log("Scarico statistiche squadre (subite)...")
        get_team_data(top, end, "vs", log, target).to_csv(
            dest / "teams_vs.csv", index=False)
    finally:
        if not keep_open:
            close_fetcher()

    log(f"Statistiche di {etichetta} aggiornate.")
    return dest


def scrape_seasons(seasons: list, log: Callable = print) -> None:
    """Scarica più stagioni di seguito, riusando la stessa verifica Cloudflare."""
    try:
        for season in seasons:
            try:
                scrape_season(season, log=log, keep_open=True)
            except RuntimeError as e:
                log(f"Stagione {season}: {e}")
    finally:
        close_fetcher()


def scrape_current_season(log: Callable = print) -> None:
    """Compatibilità: scarica la stagione indicata in config."""
    scrape_season(None, log=log)


# --- Calendario e risultati -------------------------------------------------

def _read_all_tables_from_html(html: str) -> list:
    """Tutte le tabelle della pagina, comprese quelle dentro i commenti.

    FBref nasconde molte tabelle in commenti HTML, ma ne ha anche parecchi
    vuoti o di sola spaziatura. Darne uno a `pandas.read_html` fa sollevare a
    lxml un `XMLSyntaxError: no text parsed from document` — che non è un
    `ValueError` e quindi sfuggiva al filtro, facendo fallire tutto lo
    scaricamento del calendario per colpa di un commento vuoto. Qui i blocchi
    senza tabelle si scartano prima, e gli errori di parsing di un singolo
    blocco non fermano gli altri.
    """
    soup = BeautifulSoup(html, "lxml")

    blobs = [str(soup)]
    for c in soup.find_all(string=lambda t: isinstance(t, Comment)):
        blobs.append(str(c))

    tables = []
    for blob in blobs:
        if not blob or "<table" not in blob.lower():
            continue
        try:
            tables.extend(pd.read_html(io.StringIO(blob)))
        except Exception:
            continue
    return tables


def scrape_schedule(season: Optional[str] = None, log: Callable = print) -> pd.DataFrame:
    """Scarica calendario e risultati Serie A da FBref.

    season: 'YYYY-YYYY' (es. '2024-2025') oppure None per la stagione corrente.
    Ritorna un DataFrame con [Wk, Date, Home, Score, Away, HomeGoals, AwayGoals,
    HomeXG, AwayXG] e lo salva in data/fbref_data/seriea_results.xlsx (stagione
    corrente) o results_YYYY-YYYY.xlsx (stagioni passate).
    """
    target = season_short(season or config.CURRENT_SEASON)
    fb = season_fbref(target)
    url = f"{config.FBREF_BASE}{fb}/schedule/{fb}-Serie-A-Scores-and-Fixtures"

    log(f"Scarico calendario da {url}")
    html = _get_fetcher(log).get(url)

    if looks_like_challenge(html):
        path = _save_debug_page(html, url)
        raise RuntimeError(
            "FBref ha risposto con la verifica anti-bot di Cloudflare invece "
            "che con il calendario. Completa la verifica nella finestra di "
            "Chrome, oppure aspetta qualche minuto e riprova.\n"
            f"Pagina ricevuta salvata in {path}")

    fixtures = None
    for t in _read_all_tables_from_html(html):
        cols = {str(c).strip().lower() for c in t.columns}
        if {"date", "home", "away"} <= cols and ("wk" in cols or "round" in cols):
            fixtures = t
            break
    if fixtures is None:
        path = _save_debug_page(html, url)
        raise RuntimeError(
            "Tabella del calendario non trovata nella pagina FBref: il sito "
            "potrebbe averne cambiato le colonne, oppure la stagione richiesta "
            "non esiste ancora.\n"
            f"Pagina ricevuta salvata in {path} per controllare.")

    fixtures = fixtures.rename(columns={"Round": "Wk"})
    # le colonne xG di FBref: la prima è dei padroni di casa, la seconda degli ospiti
    xg_cols = [c for c in fixtures.columns if str(c).strip().lower().startswith("xg")]
    if len(xg_cols) >= 2:
        fixtures = fixtures.rename(columns={xg_cols[0]: "HomeXG", xg_cols[1]: "AwayXG"})
    else:
        fixtures["HomeXG"] = None
        fixtures["AwayXG"] = None

    cols = [c for c in ["Wk", "Date", "Home", "HomeXG", "Score", "AwayXG", "Away"]
            if c in fixtures.columns]
    fixtures = fixtures[cols].copy()
    fixtures = fixtures[fixtures["Home"].notna() & fixtures["Away"].notna()]
    fixtures["Wk"] = pd.to_numeric(fixtures["Wk"], errors="coerce")
    fixtures = fixtures.dropna(subset=["Wk"])
    fixtures["Wk"] = fixtures["Wk"].astype(int)

    # Parse del punteggio, es. '2–1' (en dash usato da FBref)
    def parse_score(s):
        if not isinstance(s, str):
            return (None, None)
        m = re.match(r"^\s*(\d+)\s*[–\-]\s*(\d+)\s*$", s)
        if not m:
            return (None, None)
        return (int(m.group(1)), int(m.group(2)))

    if "Score" not in fixtures.columns:
        fixtures["Score"] = None
    goals = fixtures["Score"].apply(parse_score)
    fixtures["HomeGoals"] = [g[0] for g in goals]
    fixtures["AwayGoals"] = [g[1] for g in goals]

    fixtures["HomeXG"] = pd.to_numeric(fixtures["HomeXG"], errors="coerce")
    fixtures["AwayXG"] = pd.to_numeric(fixtures["AwayXG"], errors="coerce")

    fixtures = fixtures.reset_index(drop=True)

    # Controllo di identità: una stagione va da agosto a maggio dell'anno dopo.
    # Se le date non ci stanno dentro, non è il calendario che abbiamo chiesto —
    # e archiviarlo sotto quel nome renderebbe sbagliati tutti i conti fatti
    # dopo, a partire dal backtest.
    if "Date" in fixtures.columns:
        years = pd.to_datetime(fixtures["Date"], errors="coerce").dt.year.dropna()
        if len(years):
            start = season_start_year(target)
            attese = {start, start + 1}
            trovate = set(int(y) for y in years.unique())
            if not trovate & attese:
                path = _save_debug_page(html, url)
                raise RuntimeError(
                    f"Il calendario scaricato copre gli anni {sorted(trovate)}, "
                    f"che non appartengono alla stagione {target}. FBref ha "
                    "probabilmente reindirizzato a un'altra annata: non lo salvo "
                    f"per non archiviarlo sotto l'anno sbagliato.\n"
                    f"Pagina ricevuta salvata in {path}")

    config.ensure_dirs()
    if is_current_season(target):
        out_file = config.RESULTS_FILE
    else:
        out_file = config.FBREF_DIR / f"results_{target}.xlsx"
    fixtures.to_excel(out_file, index=False)
    played = fixtures["HomeGoals"].notna().sum()
    log(f"Calendario {target} salvato in {out_file.name}: "
        f"{len(fixtures)} partite, {played} giocate.")
    return fixtures


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Scarica le statistiche Serie A da FBref")
    ap.add_argument("what", nargs="?", default="all",
                    choices=["all", "stats", "schedule"])
    ap.add_argument("--season", default=None,
                    help="es. 2024-25 (default: stagione corrente)")
    args = ap.parse_args()

    if args.what in ("all", "stats"):
        scrape_season(args.season)
    if args.what in ("all", "schedule"):
        scrape_schedule(args.season)
        close_fetcher()
