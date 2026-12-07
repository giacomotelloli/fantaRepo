"""Liste delle feature usate per i dataset giocatore-partita e per le reti.

Copiate dai notebook 4 e 6 di fantabeto. NON modificare l'ordine senza
riallenare: i pesi salvati delle reti dipendono dall'ordine delle colonne.

Aggiornamento 2026: FBref ha progressivamente smesso di fornire le statistiche
avanzate della Serie A. Prima xG, contrasti aerei e azioni progressive
(colonne sparite dalle tabelle); poi interi blocchi sono arrivati con le celle
VUOTE — passing, possession e keeper avanzato — che lo scraper converte in
zeri. Feature sempre a zero non solo non informano: creano un disallineamento,
perche' le stagioni storiche gia' su disco le contengono valorizzate mentre la
stagione nuova no, e la rete finirebbe per allenarsi su valori veri e prevedere
con zeri.

Sono quindi rimaste solo le feature che i dati attuali sanno ancora fornire.
Dopo ogni potatura i dataset vanno rigenerati (player_match.rebuild_all_databases)
e le reti riallenate da zero: cambia il numero di colonne in ingresso.

Restano vive: presenze/minuti, gol, assist, cartellini, tiri in porta, cross,
intercetti, falli, media e deviazione del voto, piu' i dati di squadra di base
(possesso, gol per 90, portiere: gol subiti/parate/clean sheet).
"""

_TEAM_FEATURES = [
    "team_possession",
    "team_goals_assists_per90",
    "team_goals_pens_per90",
    "team_goals_assists_pens_per90",
    "team_gk_goals_against_per90",
    "team_gk_save_pct",
    "team_gk_clean_sheets_pct",
    "vs_team_possession",
    "vs_team_goals_per90",
    "vs_team_assists_per90",
    "vs_team_gk_save_pct",
    "vs_team_gk_clean_sheets_pct",
    "vs_team_shots_on_target_per90",
    "opp_team_possession",
    "opp_team_goals_assists_per90",
    "opp_team_goals_pens_per90",
    "opp_team_goals_assists_pens_per90",
    "opp_team_gk_goals_against_per90",
    "opp_team_gk_save_pct",
    "opp_team_gk_clean_sheets_pct",
    "opp_vs_team_possession",
    "opp_vs_team_goals_per90",
    "opp_vs_team_assists_per90",
    "opp_vs_team_gk_save_pct",
    "opp_vs_team_gk_clean_sheets_pct",
    "opp_vs_team_shots_on_target_per90",
]

# --- Giocatori di movimento -------------------------------------------------

features_abs = ([
    "r",
    "games",
    "games_starts",
    "minutes",
    "shots_on_target_pct",
    "goals_per_shot",
    "goals_per_shot_on_target",
] + _TEAM_FEATURES + [
    "vote_avg",
    "vote_std",
])

features_rel = [
    "goals",
    "assists",
    "cards_yellow",
    "cards_red",
    "shots_on_target",
    "crosses",
    "interceptions",
    "fouls",
    "fouled",
]

features_rel_gamecorr = [
    "goals",
    "assists",
    "cards_yellow",
    "cards_red",
]

# --- Portieri ---------------------------------------------------------------

features_abs_gk = ([
    "gk_games",
    "gk_games_starts",
    "gk_minutes",
    "gk_goals_against_per90",
    "gk_save_pct",
    "gk_clean_sheets_pct",
] + _TEAM_FEATURES + [
    "vote_avg",
    "vote_std",
])

# Lista usata dal notebook 4 per COSTRUIRE il database dei portieri
features_rel_gk_dataset = [
    "gk_games",
    "gk_games_starts",
    "gk_minutes",
    "gk_goals_against",
    "gk_goals_against_per90",
    "gk_shots_on_target_against",
    "gk_saves",
    "gk_save_pct",
    "gk_wins",
    "gk_ties",
    "gk_losses",
    "gk_clean_sheets",
    "gk_clean_sheets_pct",
    "gk_pens_att",
    "gk_pens_allowed",
    "gk_pens_saved",
    "gk_pens_missed",
]

# Lista usata dal notebook 6 per la PREDIZIONE dei portieri
features_rel_gk_predict = [
    "gk_shots_on_target_against",
    "gk_saves",
]
