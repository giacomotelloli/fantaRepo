"""Fanta Football Companion - app Streamlit.

Avvio:  streamlit run app.py
"""

import streamlit as st

from fantarepo import config

st.set_page_config(page_title="Fanta Companion", page_icon="⚽", layout="wide")

st.title("⚽ Fanta Football Companion")

st.markdown("""
Benvenuto! Scegli una sezione dal menu a sinistra:

- **🏆 Asta** — listone con statistiche e predizioni, asta live con budget e suggerimenti
- **📈 Previsioni Serie A** — probabilità 1/X/2 delle partite di Serie A e predizioni voti dei giocatori
- **🔄 Dati e Training** — download dati, costruzione dataset e retraining delle reti neurali
""")

st.divider()
st.subheader("Stato dei dati")

checks = [
    ("Quotazioni Fantacalcio", config.QUOTAZIONI_FILE),
    ("Calendario Serie A", config.CALENDAR_FILE),
    ("Statistiche FBref squadre", config.FBREF_DIR / "teams.csv"),
    ("Statistiche FBref giocatori", config.FBREF_DIR / "outfield_players.csv"),
    ("Risultati, tiri e quote football-data (modello 1/X/2)",
     config.FOOTBALL_DATA_DIR / f"I1_{config.CURRENT_SEASON[2:4]}{config.CURRENT_SEASON[5:7]}.csv"),
    ("Risultati Serie A FBref (modello precedente)", config.RESULTS_FILE),
    ("Dataset team_data", config.MID_DIR / "team_data.xlsx"),
    ("Statistiche giocatori (players_stats)", config.MID_DIR / "players_stats.xlsx"),
    ("Statistiche storiche fantavoto (asta)", config.MID_DIR / "historical_stats.xlsx"),
    ("Predizioni NN media stagionale (asta)", config.PRED_AVG_FILE),
    ("Pesi rete neurale (outfield)", config.SAVES_DIR / "modelb.index"),
    ("Pesi rete neurale (portieri)", config.SAVES_DIR / "modelb_gk.index"),
]

col1, col2 = st.columns(2)
for i, (label, path) in enumerate(checks):
    target = col1 if i % 2 == 0 else col2
    if path.exists():
        import datetime
        mtime = datetime.datetime.fromtimestamp(path.stat().st_mtime).strftime("%d/%m/%Y")
        target.success(f"{label} — aggiornato al {mtime}", icon="✅")
    else:
        target.warning(f"{label} — mancante (genera dalla sezione Dati e Training)", icon="⚠️")
