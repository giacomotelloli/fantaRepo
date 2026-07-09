"""Sezione Dati e Training: pipeline di aggiornamento dati e retraining reti.

Gli step 1-5 vengono eseguiti in-process con log a schermo.
Il training/predizione NN (TensorFlow) gira come sottoprocesso, così
l'app resta utilizzabile anche senza TensorFlow installato.
"""

import subprocess
import sys
from pathlib import Path

import streamlit as st

from fantarepo import config

st.set_page_config(page_title="Dati e Training", page_icon="🔄", layout="wide")
st.title("🔄 Dati e Training")

st.caption("Pipeline di aggiornamento: esegui gli step in ordine. "
           "Gli step 1-2 scaricano i dati, il 3 costruisce i dataset, "
           "il 4 riallena le reti, il 5 genera le predizioni. "
           "Gli step contrassegnati 🧠 richiedono TensorFlow.")


def run_step(fn, *args, **kwargs):
    """Esegue una funzione mostrando i log in un container espandibile."""
    box = st.container(height=260)
    logs = []

    def log(msg):
        logs.append(str(msg))
        box.text(str(msg))

    try:
        result = fn(*args, log=log, **kwargs)
        st.success("Completato ✅")
        return result
    except Exception as e:
        st.error(f"Errore: {e}")
        return None


def run_subprocess(args: list, cwd: Path = config.ROOT):
    """Esegue un modulo python in sottoprocesso con log live."""
    box = st.container(height=320)
    lines = []
    proc = subprocess.Popen([sys.executable, "-u"] + args, cwd=str(cwd),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    for line in proc.stdout:
        lines.append(line.rstrip())
        if len(lines) % 10 == 1:
            box.text("\n".join(lines[-18:]))
    proc.wait()
    box.text("\n".join(lines[-18:]))
    if proc.returncode == 0:
        st.success("Completato ✅")
    else:
        st.error(f"Processo terminato con codice {proc.returncode}")
    return proc.returncode


# ============================ STEP 1: VOTI =================================

st.header("1️⃣ Voti Fantacalcio")
st.markdown("Scarica i file voti da fantacalcio.it (Selenium apre Chrome, serve "
            "il login configurato nel file `.env`). In alternativa puoi copiare "
            f"i file a mano in `{config.FANTACALCIO_DIR / 'voti'}`.")

c1, c2, c3 = st.columns([1, 1, 2])
first_md = c1.number_input("Dalla giornata", 1, 38, 1)
last_md = c2.number_input("Alla giornata", 1, 38, 38)

if st.button("⬇️ Scarica voti", key="dl_voti"):
    from fantarepo.scraping.fantavoti import download_votes
    run_step(download_votes, first_matchday=int(first_md), last_matchday=int(last_md))

st.divider()

# ============================ STEP 2: FBREF ================================

st.header("2️⃣ Statistiche FBref")
st.markdown("Scarica statistiche giocatori/squadre e calendario con risultati. "
            "**Lento** (~3 minuti): FBref limita la frequenza delle richieste.")

c1, c2 = st.columns(2)
with c1:
    if st.button("⬇️ Scarica statistiche (giocatori e squadre)", key="dl_fbref"):
        from fantarepo.scraping.fbref import scrape_current_season
        run_step(scrape_current_season)
with c2:
    if st.button("⬇️ Scarica calendario e risultati", key="dl_sched"):
        from fantarepo.scraping.fbref import scrape_schedule
        run_step(scrape_schedule)

st.markdown("Aggiorna anche il file quotazioni: scaricalo da "
            "[fantacalcio.it/quotazioni](https://www.fantacalcio.it/quotazioni-fantacalcio) "
            f"e salvalo come `{config.QUOTAZIONI_FILE}`.")

st.divider()

# ============================ STEP 3: DATASET ==============================

st.header("3️⃣ Costruzione dataset")

c1, c2, c3, c4 = st.columns(4)

with c1:
    last_match = st.number_input("Ultima giornata giocata", 1, 38, 2)
    if st.button("🧩 3a. Dataset voti", key="ds_voti"):
        from fantarepo.datasets.votes import build_votes_dataset
        run_step(build_votes_dataset, int(last_match))

with c2:
    min_votes = st.number_input("Presenze minime", 1, 20, 3,
                                help="Alza il valore col procedere della stagione")
    if st.button("🧩 3b. Statistiche giocatori", key="ds_players"):
        from fantarepo.datasets.players import build_players_stats
        run_step(build_players_stats, min_votes=int(min_votes),
                 min_gk_games=int(min_votes))

with c3:
    if st.button("🧩 3c. Dataset giocatore-partita", key="ds_pm"):
        from fantarepo.datasets.player_match import build_databases
        run_step(build_databases)

with c4:
    if st.button("🧩 3d. Rework statistiche (stagioni passate)", key="ds_rwk"):
        from fantarepo.datasets.players import rework_players_stats
        run_step(rework_players_stats)

st.markdown("Per l'**asta**: ricalcola anche le statistiche storiche del fantavoto.")
if st.button("🧩 3e. Statistiche storiche fantavoto (asta)", key="ds_hist"):
    from fantarepo.auction.listone import build_historical_cache
    run_step(build_historical_cache)

st.divider()

# ============================ STEP 4: TRAINING =============================

st.header("4️⃣ 🧠 Retraining reti neurali")

try:
    import tensorflow  # noqa: F401
    tf_ok = True
except ImportError:
    tf_ok = False

if not tf_ok:
    st.warning("TensorFlow non installato in questo ambiente. Per il training:\n"
               "```\npip install tensorflow-cpu==2.20.* tensorflow-probability==0.25.* tf-keras\n```\n"
               "Poi riavvia l'app. Le altre sezioni funzionano comunque.")

c1, c2 = st.columns(2)
with c1:
    fine_tune = st.checkbox("Riparti dai pesi salvati (fine tuning)", value=True)
if st.button("🧠 Allena le reti (voti giocatori)", disabled=not tf_ok, key="train"):
    args = ["-m", "fantarepo.models.nn_votes", "train"]
    if not fine_tune:
        args.append("--no-load")
    run_subprocess(args)

st.divider()

# ============================ STEP 5: PREDIZIONI ===========================

st.header("5️⃣ Predizioni")

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("**Probabili formazioni** (veloce, senza TensorFlow)")
    if st.button("⬇️ Scarica probabili formazioni", key="dl_prob"):
        from fantarepo.scraping.probabili import scrape_probables
        run_step(scrape_probables)

with c2:
    st.markdown("**🧠 Predizioni giornata** (per i voti attesi)")
    pred_md = st.number_input("Giornata", 1, 38, 3, key="pred_md")
    if st.button("🔮 Genera pred_matchday", disabled=not tf_ok, key="pred_match"):
        run_subprocess(["-m", "fantarepo.models.nn_votes", "predict",
                        "--matchday", str(int(pred_md))])

with c3:
    st.markdown("**🧠 Predizione media stagionale** (per il listone d'asta)")
    if st.button("🔮 Genera pred_avg_seriea", disabled=not tf_ok, key="pred_avg"):
        run_subprocess(["-m", "fantarepo.models.nn_votes", "predict-avg"])
