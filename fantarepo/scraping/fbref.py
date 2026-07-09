"""Scraping delle statistiche Serie A da FBref.

Porting del notebook 1_scraping_fbref (codice originale ispirato a parth1902)
e di 1b_scraping_calendario_fbref (calendario + risultati).

Output (in data/fbref_data):
- outfield_players.csv, keepers_players.csv, teams.csv, teams_vs.csv
- seriea_results.xlsx (calendario con punteggi delle partite giocate)
"""

import io
import re
import time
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


class FbrefFetcher:
    """Scarica pagine da FBref aggirando la protezione Cloudflare.

    Prova prima con requests; al primo 403 passa a Selenium (Chrome), che
    supera la challenge automaticamente. Il driver viene riusato tra le
    richieste e chiuso con close().
    """

    def __init__(self, headless: bool = True):
        self.headless = headless
        self._session = requests.Session()
        self._session.headers.update(HEADERS)
        self._driver = None
        self._use_selenium = False

    def _get_driver(self):
        if self._driver is None:
            from selenium import webdriver
            opts = webdriver.ChromeOptions()
            if self.headless:
                opts.add_argument("--headless=new")
            opts.add_argument("--window-size=1400,1000")
            opts.add_argument("--disable-blink-features=AutomationControlled")
            self._driver = webdriver.Chrome(options=opts)
        return self._driver

    def _fetch_selenium(self, url: str) -> str:
        driver = self._get_driver()
        driver.get(url)
        # attesa del superamento della challenge Cloudflare ("Just a moment...")
        for _ in range(20):
            if "just a moment" not in driver.title.lower() and len(driver.page_source) > 50000:
                break
            time.sleep(1.5)
        return driver.page_source

    def get(self, url: str) -> str:
        if not self._use_selenium:
            res = self._session.get(url, timeout=25)
            if res.status_code == 200:
                time.sleep(REQUEST_DELAY_S)
                return res.text
            if res.status_code != 403:
                res.raise_for_status()
            self._use_selenium = True  # Cloudflare attivo: passa a Selenium

        html = self._fetch_selenium(url)
        time.sleep(REQUEST_DELAY_S)
        return html

    def close(self):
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


def _get_fetcher() -> FbrefFetcher:
    global _fetcher_instance
    if _fetcher_instance is None:
        _fetcher_instance = FbrefFetcher()
    return _fetcher_instance


def close_fetcher() -> None:
    global _fetcher_instance
    if _fetcher_instance is not None:
        _fetcher_instance.close()
        _fetcher_instance = None


def _get_tables(url: str, text: str):
    html = _get_fetcher().get(url)
    # rimozione dei commenti HTML che spezzano il parsing
    comm = re.compile("<!--|-->")
    soup = BeautifulSoup(comm.sub("", html), "lxml")
    all_tables = soup.findAll("tbody")

    team_table = all_tables[0]
    team_vs_table = all_tables[1]
    player_table = all_tables[2]
    if text == "for":
        return player_table, team_table
    return player_table, team_vs_table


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


def _frame_for_category(category, top, end, features):
    player_table, _ = _get_tables(top + category + end, "for")
    return _get_frame(features, player_table)


def _frame_for_category_team(category, top, end, features, text):
    _, team_table = _get_tables(top + category + end, text)
    return _get_frame_team(features, team_table)


def get_outfield_data(top: str, end: str, log: Callable = print) -> pd.DataFrame:
    """Statistiche complete dei giocatori di movimento."""
    dfs = []
    for cat, feats in [("stats", stats), ("shooting", shooting2), ("passing", passing2),
                       ("passing_types", passing_types2), ("gca", gca2), ("defense", defense2),
                       ("possession", possession2), ("misc", misc2)]:
        log(f"  - categoria {cat}")
        dfs.append(_frame_for_category(cat, top, end, feats))
    df = pd.concat(dfs, axis=1)
    return df.loc[:, ~df.columns.duplicated()]


def get_keeper_data(top: str, end: str, log: Callable = print) -> pd.DataFrame:
    """Statistiche complete dei portieri."""
    dfs = []
    for cat, feats in [("keepers", keepers), ("keepersadv", keepersadv2)]:
        log(f"  - categoria {cat}")
        dfs.append(_frame_for_category(cat, top, end, feats))
    df = pd.concat(dfs, axis=1)
    return df.loc[:, ~df.columns.duplicated()]


def get_team_data(top: str, end: str, text: str, log: Callable = print) -> pd.DataFrame:
    """Statistiche di squadra ('for' = fatte, 'vs' = subite dagli avversari)."""
    dfs = []
    for cat, feats in [("stats", stats3), ("keepers", keepers3), ("keepersadv", keepersadv2),
                       ("shooting", shooting3), ("passing", passing2), ("passing_types", passing_types2),
                       ("gca", gca2), ("defense", defense2), ("possession", possession2), ("misc", misc2)]:
        log(f"  - categoria {cat} ({text})")
        dfs.append(_frame_for_category_team(cat, top, end, feats, text))
    df = pd.concat(dfs, axis=1)
    return df.loc[:, ~df.columns.duplicated()]


def scrape_current_season(log: Callable = print) -> None:
    """Scarica tutte le statistiche della stagione corrente in data/fbref_data."""
    config.ensure_dirs()
    top, end = config.FBREF_BASE, config.FBREF_STATS_SUFFIX

    try:
        log("Scarico statistiche giocatori di movimento...")
        get_outfield_data(top, end, log).to_csv(config.FBREF_DIR / "outfield_players.csv", index=False)

        log("Scarico statistiche portieri...")
        get_keeper_data(top, end, log).to_csv(config.FBREF_DIR / "keepers_players.csv", index=False)

        log("Scarico statistiche squadre (fatte)...")
        get_team_data(top, end, "for", log).to_csv(config.FBREF_DIR / "teams.csv", index=False)

        log("Scarico statistiche squadre (subite)...")
        get_team_data(top, end, "vs", log).to_csv(config.FBREF_DIR / "teams_vs.csv", index=False)
    finally:
        close_fetcher()

    log("Statistiche FBref aggiornate.")


# --- Calendario e risultati -------------------------------------------------

def _read_all_tables_from_html(html: str) -> list:
    soup = BeautifulSoup(html, "lxml")
    blobs = [str(soup)]
    for c in soup.find_all(string=lambda t: isinstance(t, Comment)):
        blobs.append(c)
    tables = []
    for blob in blobs:
        try:
            tables.extend(pd.read_html(io.StringIO(blob)))
        except ValueError:
            pass
    return tables


def scrape_schedule(season: Optional[str] = None, log: Callable = print) -> pd.DataFrame:
    """Scarica calendario e risultati Serie A da FBref.

    season: 'YYYY-YYYY' (es. '2024-2025') oppure None per la stagione corrente.
    Ritorna un DataFrame con [Wk, Date, Home, Score, Away, HomeGoals, AwayGoals,
    HomeXG, AwayXG] e lo salva in data/fbref_data/seriea_results.xlsx (stagione
    corrente) o results_YYYY-YYYY.xlsx (stagioni passate).
    """
    if season:
        url = f"{config.FBREF_BASE}{season}/schedule/{season}-Serie-A-Scores-and-Fixtures"
    else:
        url = f"{config.FBREF_BASE}schedule/Serie-A-Scores-and-Fixtures"

    log(f"Scarico calendario da {url}")
    html = _get_fetcher().get(url)

    fixtures = None
    for t in _read_all_tables_from_html(html):
        cols = {str(c).strip().lower() for c in t.columns}
        if {"date", "home", "away"} <= cols and ("wk" in cols or "round" in cols):
            fixtures = t
            break
    if fixtures is None:
        raise RuntimeError("Tabella calendario non trovata nella pagina FBref")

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

    config.ensure_dirs()
    if season:
        out_file = config.FBREF_DIR / f"results_{season}.xlsx"
    else:
        out_file = config.RESULTS_FILE
    fixtures.to_excel(out_file, index=False)
    played = fixtures["HomeGoals"].notna().sum()
    log(f"Calendario salvato in {out_file.name}: {len(fixtures)} partite, {played} giocate.")
    return fixtures


if __name__ == "__main__":
    import sys
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "stats"):
        scrape_current_season()
    if what in ("all", "schedule"):
        scrape_schedule()
