"""Sezione Dati e Training: pipeline di aggiornamento dati e retraining reti.

Gli step 1-5 vengono eseguiti in-process con log a schermo.
Il training/predizione NN (TensorFlow) gira come sottoprocesso, così
l'app resta utilizzabile anche senza TensorFlow installato.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import streamlit as st

from fantarepo import config

st.set_page_config(page_title="Dati e Training", page_icon="🔄", layout="wide")
st.title("🔄 Dati e Training")

st.caption("In cima trovi la **pipeline rapida a 3 passi** (scarica dati → "
           "allena → prevedi). Sotto restano i controlli manuali dettagliati, "
           "step per step. Gli step contrassegnati 🧠 richiedono TensorFlow.")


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


def datasets_ready() -> bool:
    """True se esiste almeno un database di training (corrente o storico)."""
    paths = list(config.MID_DIR.glob("season*/database_entries.xlsx"))
    paths.append(config.MID_DIR / "database_entries.xlsx")
    return any(p.exists() for p in paths)


_EP_RE = re.compile(r"Epoch (\d+)/(\d+)")
_LOSS_RE = re.compile(r"[ -]loss: ([0-9.]+)")
_VLOSS_RE = re.compile(r"val_loss: ([0-9.]+)")


def run_training_with_progress(args: list, cwd: Path = config.ROOT):
    """Come run_subprocess, ma mostra l'andamento del training in tempo reale:
    fase (movimento/portieri), epoca, loss e val_loss, e una curva live."""
    import pandas as pd
    import plotly.graph_objects as go

    st.markdown("##### Andamento del training")
    c1, c2, c3, c4 = st.columns(4)
    m_phase, m_epoch, m_loss, m_vloss = c1.empty(), c2.empty(), c3.empty(), c4.empty()
    chart = st.empty()
    with st.expander("Log completo"):
        log_area = st.empty()

    rows = []          # {step, fase, loss, val_loss}
    phase = "Movimento"
    cur_epoch, total_epochs, step = 0, 0, 0
    lines = []

    def redraw():
        if not rows:
            return
        d = pd.DataFrame(rows)
        fig = go.Figure()
        fig.add_scatter(x=d["step"], y=d["loss"], name="loss", mode="lines",
                        line_color="#1f77b4")
        fig.add_scatter(x=d["step"], y=d["val_loss"], name="val_loss", mode="lines",
                        line_color="#ff7f0e")
        fig.update_layout(height=300, xaxis_title="epoca (cumulativa)",
                          yaxis_title="loss (neg. log-verosimiglianza)",
                          margin=dict(l=10, r=10, t=10, b=10),
                          legend=dict(orientation="h", y=1.1))
        chart.plotly_chart(fig, width="stretch")

    env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="3")
    proc = subprocess.Popen([sys.executable, "-u"] + args, cwd=str(cwd),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", env=env)
    for line in proc.stdout:
        line = line.rstrip()
        lines.append(line)

        em = _EP_RE.search(line)
        if em:
            cur_epoch, total_epochs = int(em.group(1)), int(em.group(2))

        lm, vm = _LOSS_RE.search(line), _VLOSS_RE.search(line)
        if lm and vm:
            step += 1
            loss, vloss = float(lm.group(1)), float(vm.group(1))
            rows.append({"step": step, "fase": phase, "loss": loss, "val_loss": vloss})
            m_phase.metric("Fase", phase)
            m_epoch.metric("Epoca", f"{cur_epoch}/{total_epochs}" if total_epochs else str(cur_epoch))
            m_loss.metric("loss", f"{loss:.3f}")
            m_vloss.metric("val_loss", f"{vloss:.3f}")
            if step % 3 == 0:
                redraw()

        # l'outfield viene salvato per primo: da lì in poi si allenano i portieri
        if "e pesi modelb" in line and "modelb_gk" not in line:
            phase = "Portieri"
            cur_epoch = 0

        if len(lines) % 5 == 1:
            log_area.text("\n".join(lines[-16:]))

    proc.wait()
    redraw()
    log_area.text("\n".join(lines[-16:]))
    if proc.returncode == 0:
        st.success("Training completato ✅")
    else:
        st.error(f"Training terminato con codice {proc.returncode}")
    return proc.returncode


# rilevamento TensorFlow (usato dalla pipeline rapida e dallo step 4)
try:
    import tensorflow  # noqa: F401
    tf_ok = True
except ImportError:
    tf_ok = False


# ===================== PIPELINE RAPIDA (3 PASSI) ===========================

st.header("🚀 Pipeline rete neurale — 3 passi")
st.caption(
    f"Preparazione **pre-stagione** ({config.CURRENT_SEASON}). **1)** scarica e "
    "prepara: listone e calendario della stagione corrente + voti storici delle "
    "stagioni concluse (per allenare); i giocatori del listone ereditano le "
    "statistiche dell'ultima stagione conclusa (FBref), i nuovi arrivi si "
    "gestiscono dal riquadro 🌍 più in basso. **2)** allena sulle stagioni "
    "concluse; **3)** prevede i voti sul calendario corrente e li salva.")

pc1, pc2 = st.columns(2)
nn_minp = pc1.number_input("Presenze minime", 1, 20, 3, key="nn_minp",
                           help="Soglia sotto cui le statistiche del giocatore "
                                "vengono ammorbidite verso la media di ruolo")
nn_hist = pc2.checkbox("Scarica anche i voti storici mancanti", value=True,
                       key="nn_hist",
                       help="Verifica le stagioni concluse e scarica le giornate "
                            "mancanti (login fantacalcio.it dal file .env).")


def run_data_pipeline(min_pres: int, dl_historical: bool):
    """Prepara i dati per una stagione non ancora giocata: scarica listone e
    calendario correnti, i voti storici mancanti, e costruisce players_stats
    (listone corrente + statistiche FBref dell'ultima stagione) e i database di
    training dalle stagioni concluse."""
    from fantarepo.scraping.fantavoti import (
        download_quotazioni, download_calendar, download_votes, download_seasons,
        available_seasons, season_label, season_tag)
    from fantarepo.scraping.fbref import close_fetcher
    from fantarepo.datasets.votes import build_votes_dataset
    from fantarepo.datasets.players import build_players_stats, rework_players_stats
    from fantarepo.datasets.player_match import rebuild_all_databases

    box = st.container(height=400)
    logs = []

    def log(msg):
        logs.append(str(msg))
        box.text("\n".join(logs[-26:]))

    current = config.CURRENT_SEASON
    try:
        log(f"Stagione corrente: {current}")

        log(f"▶ Scarico il listone {current}...")
        download_quotazioni(season=current, log=log)
        log(f"▶ Scarico il calendario {current}...")
        download_calendar(season=current, log=log)

        log("▶ Scarico i voti della stagione corrente (le giornate disponibili)...")
        download_votes(season=current, first_matchday=1, last_matchday=38, log=log)

        if dl_historical:
            # ultime stagioni concluse (le rilevanti per allenare); skip_existing
            # scarica solo le giornate mancanti, quindi è veloce se ci sono già.
            past = [s for s in available_seasons()
                    if season_label(s) != season_label(current)][:6]
            log(f"▶ Verifico/scarico i voti storici ({len(past)} stagioni concluse: "
                f"{', '.join(past)})...")
            download_seasons(past, log=log)

        need = ["outfield_players.csv", "keepers_players.csv", "teams.csv", "teams_vs.csv"]
        miss = [f for f in need if not (config.FBREF_DIR / f).exists()]
        if miss:
            log(f"⚠️ Statistiche FBref incomplete ({', '.join(miss)}): scaricale "
                "dallo step 2 (stagione conclusa). Senza, players_stats userà i "
                "valori di ripiego.")
        else:
            log("✓ Statistiche FBref presenti: sono i dati storici dei giocatori.")

        voti_dir = config.FANTACALCIO_DIR / "voti"
        cur_played = len(list(voti_dir.glob(
            f"Voti_Fantacalcio_Stagione_{season_tag(current)}_Giornata_*.xlsx"))) \
            if voti_dir.exists() else 0
        log(f"▶ Costruisco il dataset voti (giornate correnti: {cur_played})...")
        build_votes_dataset(cur_played, log=log)

        log("▶ Costruisco players_stats (listone corrente + FBref ultima stagione)...")
        build_players_stats(min_votes=int(min_pres), min_gk_games=int(min_pres), log=log)

        log("▶ Rework multi-stagione...")
        try:
            rework_players_stats(log=log)
        except Exception as e:
            log(f"  rework saltato ({e}); in predizione si usa players_stats.")

        if datasets_ready():
            log("✓ Database di training (stagioni concluse) già presenti.")
        else:
            log("▶ Rigenero i database di training dalle stagioni concluse...")
            rebuild_all_databases(log=log)

        st.success("Dati pronti ✅ — listone e calendario correnti, statistiche "
                   "giocatori e database di training.")
    except Exception as e:
        st.error(f"Preparazione dati interrotta: {e}")
    finally:
        try:
            close_fetcher()
        except Exception:
            pass

    try:
        from fantarepo.datasets import inventory
        st.markdown("##### Stato dati per stagione")
        cols = [c for c in ["stagione", "stato", "voti", "listino", "calendario",
                            "stat. FBref", "calibrabile"] if c in inventory.scan().columns]
        st.dataframe(inventory.scan()[cols], hide_index=True, width="stretch")
    except Exception:
        pass


b1, b2, b3 = st.columns(3)

with b1:
    st.markdown("**1️⃣ Dati per il training**")
    if st.button("⬇️ Scarica e prepara", key="nn_step1", type="primary"):
        run_data_pipeline(nn_minp, nn_hist)

with b2:
    st.markdown("**2️⃣ Allena la rete**")
    nn_fine = st.checkbox("Fine tuning", value=True, key="nn_fine",
                          help="Riparti dai pesi salvati invece di allenare da zero")
    _ds_ok = datasets_ready()
    if not _ds_ok:
        st.caption("⚠️ Dataset non ancora generato: esegui prima il passo 1.")
    if st.button("🧠 Allena", key="nn_step2", type="primary",
                 disabled=not tf_ok or not _ds_ok):
        args = ["-m", "fantarepo.models.nn_votes", "train"]
        if not nn_fine:
            args.append("--no-load")
        run_training_with_progress(args)

with b3:
    st.markdown("**3️⃣ Previsioni voti (stagione)**")
    r1, r2 = st.columns(2)
    nn_from = r1.number_input("Da", 1, 38, 1, key="nn_from")
    nn_to = r2.number_input("A", 1, 38, 38, key="nn_to")
    if st.button("🔮 Calcola e salva", key="nn_step3", type="primary", disabled=not tf_ok):
        run_subprocess(["-m", "fantarepo.models.nn_votes", "predict-season",
                        "--first", str(int(nn_from)), "--last", str(int(nn_to))])

if not tf_ok:
    st.caption("⚠️ I passi 2 e 3 richiedono TensorFlow (istruzioni nella sezione "
               "«Retraining reti neurali» più in basso).")

st.divider()


# ============================ ARCHIVIO =====================================

with st.expander("📚 Cosa ho in archivio", expanded=True):
    from fantarepo.datasets import inventory

    inv = inventory.scan()
    tot = inventory.summary(inv)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stagioni note", tot["stagioni"])
    c2.metric("Complete", tot["complete"])
    c3.metric("Parziali", tot["parziali"])
    c4.metric("Calibrabili", tot["calibrabili"],
              help="Stagioni con listino di inizio anno E tutte le 38 giornate "
                   "di voti: sono quelle su cui si può calibrare il modello d'asta")

    st.dataframe(
        inv.drop(columns=[c for c in ("cartella voti", "doppione") if c in inv.columns]),
        width="stretch", hide_index=True,
        column_config={
            "stato": st.column_config.TextColumn("Stato"),
            "voti": st.column_config.TextColumn("Voti", help="Giornate scaricate su 38"),
            "giornate mancanti": st.column_config.TextColumn(
                "Buchi", help="Giornate mancanti prima dell'ultima presente"),
            "stat. FBref": st.column_config.TextColumn(
                "FBref", help="File su 4: giocatori, portieri, squadre, squadre subite"),
        })

    doppi = inv[inv["doppione"]] if "doppione" in inv.columns else inv.head(0)
    for _, r in doppi.iterrows():
        d = inventory.duplicate_locations(r["stagione"])
        if d:
            st.warning(
                f"I voti di **{r['stagione']}** stanno in due posti: "
                f"`{d[0][0]}` ({d[0][1]} giornate) e `{d[1][0]}` ({d[1][1]} giornate). "
                "Viene usata la cartella più completa; l'altra puoi cancellarla.",
                icon="⚠️")

    manca_listino = inv[(inv["listino"] == "no") & (inv["voti"] == "38/38")]
    if len(manca_listino):
        st.info(
            "Queste stagioni hanno i voti completi ma non il listino di inizio "
            "anno, quindi non servono a calibrare il modello d'asta: "
            + ", ".join(manca_listino["stagione"]) +
            ". Il listino di una stagione passata non è più scaricabile: si può "
            "solo archiviare quello corrente prima che venga sostituito.",
            icon="ℹ️")

    st.markdown("##### Archivia il listino della stagione conclusa")
    st.caption("Da fare **prima** di scaricare il listino nuovo: quello attuale "
               "verrebbe sovrascritto, e senza di esso quella stagione non potrà "
               "più essere usata per calibrare i prezzi d'asta.")
    ca1, ca2 = st.columns([1, 3])
    stagione_arch = ca1.text_input("Stagione", value=config.CURRENT_SEASON,
                                   key="arch_season")
    with ca2:
        st.write("")
        if st.button("🗄️ Archivia listino corrente", key="arch_quot"):
            from fantarepo.auction import calibration as _cal
            run_step(_cal.archive_current_quotazioni, season=stagione_arch.strip())

st.divider()


# ============================ STEP 1: VOTI =================================

st.header("1️⃣ Voti Fantacalcio")

from fantarepo.scraping import fantavoti

st.markdown(
    "I file voti si scaricano dall'endpoint diretto di fantacalcio.it. Il "
    "browser si apre **solo per il login** (serve la password nel file `.env`) "
    "e si chiude subito dopo: i file arrivano via HTTP, senza cliccare nulla "
    "nella pagina. È la ragione per cui non capita più l'errore "
    "*element click intercepted*, che si verificava quando un banner "
    "pubblicitario si sovrapponeva al pulsante di download."
)

seasons_all = fantavoti.available_seasons()

modo = st.radio("Cosa scarico", ["Stagione singola", "Più stagioni"],
                horizontal=True, key="voti_modo")

if modo == "Stagione singola":
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    season = c1.selectbox("Stagione", seasons_all, index=0, key="voti_season")
    first_md = c2.number_input("Dalla giornata", 1, 38, 1, key="voti_first")
    last_md = c3.number_input("Alla giornata", 1, 38, 38, key="voti_last")
    with c4:
        st.write("")
        st.write("")
        force = st.checkbox("Riscarica", value=False, key="voti_force",
                            help="Riscarica anche le giornate già presenti su disco")

    dest = fantavoti.default_dest_dir(season)
    presenti = len(list(dest.glob(f"Voti_Fantacalcio_Stagione_"
                                  f"{fantavoti.season_tag(season)}_*.xlsx"))) \
        if dest.exists() else 0
    st.caption(f"Destinazione: `{dest}` — {presenti} giornate già presenti. "
               "Il download si ferma da solo alla prima giornata non ancora giocata.")

    if st.button("⬇️ Scarica voti", key="dl_voti", type="primary"):
        run_step(fantavoti.download_votes, season=season,
                 first_matchday=int(first_md), last_matchday=int(last_md),
                 skip_existing=not force)

else:
    st.caption("Utile per riempire l'archivio storico in un colpo solo: un "
               "unico login, poi tutte le stagioni scelte. Più stagioni "
               "complete significano una calibrazione migliore del modello "
               "d'asta e statistiche storiche più solide.")
    c1, c2 = st.columns([3, 1])
    sel = c1.multiselect("Stagioni", seasons_all,
                         default=[], key="voti_seasons")
    with c2:
        st.write("")
        st.write("")
        force_m = st.checkbox("Riscarica", value=False, key="voti_force_m")

    if sel:
        righe = []
        for s_ in sel:
            d = fantavoti.default_dest_dir(s_)
            n = len(list(d.glob(f"Voti_Fantacalcio_Stagione_"
                                f"{fantavoti.season_tag(s_)}_*.xlsx"))) if d.exists() else 0
            righe.append(f"- **{s_}** → `{d.name}` ({n}/38 presenti)")
        st.markdown("\n".join(righe))

    if st.button("⬇️ Scarica stagioni selezionate", key="dl_voti_multi",
                 type="primary", disabled=not sel):
        run_step(fantavoti.download_seasons, sel, skip_existing=not force_m)

st.markdown("In alternativa puoi copiare i file a mano nelle cartelle qui sopra: "
            "il nome deve essere "
            "`Voti_Fantacalcio_Stagione_AAAA_AA_Giornata_N.xlsx`.")

st.divider()

# ============================ STEP 2: FBREF ================================

st.header("2️⃣ Statistiche FBref")
st.markdown(
    "Statistiche di giocatori e squadre più calendario con i risultati. "
    "**Lento** (~2-3 minuti): FBref limita la frequenza delle richieste e "
    "protegge il sito con Cloudflare. Si apre una finestra di Chrome per la "
    "verifica anti-bot: lasciala aperta, si chiude da sola: dopo la prima "
    "verifica le altre pagine arrivano via HTTP."
)

from fantarepo.scraping import fbref as fbref_mod

fb_seasons = fbref_mod.available_seasons()

fb_modo = st.radio("Cosa scarico", ["Stagione singola", "Più stagioni"],
                   horizontal=True, key="fbref_modo")

if fb_modo == "Stagione singola":
    cf1, cf2 = st.columns([1, 3])
    fb_season = cf1.selectbox("Stagione", fb_seasons, index=0, key="fbref_season")
    fb_dest = fbref_mod.fbref_dir_for(fb_season)
    n_presenti = sum(1 for f in ("outfield_players.csv", "keepers_players.csv",
                                 "teams.csv", "teams_vs.csv") if (fb_dest / f).exists())
    cf2.caption(f"Destinazione: `{fb_dest}` — {n_presenti}/4 file già presenti. "
                "Le stagioni concluse finiscono in `seasonXXXX/`, dove la pipeline "
                "le cerca per ricostruire i dataset degli anni passati.")

    c1, c2 = st.columns(2)
    with c1:
        if st.button("⬇️ Scarica statistiche (giocatori e squadre)", key="dl_fbref"):
            run_step(fbref_mod.scrape_season, fb_season)
    with c2:
        if st.button("⬇️ Scarica calendario e risultati", key="dl_sched"):
            run_step(fbref_mod.scrape_schedule, fb_season)

else:
    fb_sel = st.multiselect("Stagioni", fb_seasons, default=[], key="fbref_seasons")
    if fb_sel:
        st.markdown("\n".join(
            f"- **{s_}** → `{fbref_mod.fbref_dir_for(s_).name}`" for s_ in fb_sel))
    c1, c2 = st.columns(2)
    with c1:
        if st.button("⬇️ Statistiche delle stagioni scelte", key="dl_fbref_multi",
                     disabled=not fb_sel):
            run_step(fbref_mod.scrape_seasons, fb_sel)
    with c2:
        if st.button("⬇️ Calendari delle stagioni scelte", key="dl_sched_multi",
                     disabled=not fb_sel):
            def _schedules(seasons, log=print):
                from fantarepo.scraping.fbref import scrape_schedule, close_fetcher
                try:
                    for s_ in seasons:
                        try:
                            scrape_schedule(s_, log=log)
                        except RuntimeError as e:
                            log(f"Stagione {s_}: {e}")
                finally:
                    close_fetcher()
            run_step(_schedules, fb_sel)

st.markdown("##### 📋 Listone (quotazioni)")
_qexists = config.QUOTAZIONI_FILE.exists()
if _qexists:
    import datetime as _dt
    _qm = _dt.datetime.fromtimestamp(config.QUOTAZIONI_FILE.stat().st_mtime).strftime("%d/%m/%Y")
    st.caption(f"Listone attuale su disco: aggiornato al {_qm}. Scaricalo dalla "
               "stagione desiderata (login fantacalcio.it dal file `.env`).")
else:
    st.caption("Nessun listone su disco. Scaricalo qui (login fantacalcio.it dal "
               "file `.env`).")

cq1, cq2 = st.columns([2, 1])
q_season = cq1.selectbox("Stagione del listone", seasons_all, index=0,
                         key="quot_season",
                         help="Le quotazioni della stagione nuova escono in estate, "
                              "prima delle statistiche FBref.")
with cq2:
    st.write("")
    if st.button("⬇️ Scarica listone", key="dl_quot", type="primary"):
        from fantarepo.scraping.fantavoti import download_quotazioni
        run_step(download_quotazioni, season=q_season.strip())
        st.rerun()

st.caption("Se cambi stagione, **prima** archivia il listino vecchio dal pannello "
           "in cima: verrebbe sovrascritto e senza di esso quella stagione non "
           "potrà più calibrare i prezzi d'asta.")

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
    pit = st.checkbox("Voti senza sbirciare avanti", value=True, key="ds_pit",
                      help="Calcola vote_avg e vote_std con i soli voti "
                           "precedenti a ogni giornata. Se lo togli, il modello "
                           "riceve la media di fine stagione, che contiene il "
                           "voto da prevedere")
    if st.button("🧩 3c. Dataset giocatore-partita", key="ds_pm"):
        from fantarepo.datasets.player_match import build_databases
        run_step(build_databases, point_in_time_votes=pit)

with c4:
    if st.button("🧩 3d. Rework statistiche (stagioni passate)", key="ds_rwk"):
        from fantarepo.datasets.players import rework_players_stats
        run_step(rework_players_stats)

st.markdown("##### 🌍 Nuovi arrivi da altri campionati")
st.caption(
    "Chi debutta in Serie A non ha voti italiani. Senza le sue statistiche di "
    "provenienza la pipeline lo tratta come un giocatore con poche presenze e "
    "lo media con un profilo generico, finendo per confondere un attaccante "
    "arrivato dalla Premier con un difensore medio. Qui si scaricano da FBref i "
    "campionati di provenienza e si costruisce il file che il rework usa."
)

from fantarepo.scraping import rookies as rookies_mod

_stato = rookies_mod.current_status()
if not _stato.get("esiste"):
    st.info("Nessun file dei nuovi arrivi presente.", icon="ℹ️")
elif _stato.get("leggibile"):
    st.caption(
        f"File attuale: **{_stato['giocatori']} giocatori**, "
        f"stagioni {', '.join(_stato['stagioni']) or '—'}, "
        f"campionati {', '.join(_stato['campionati']) or '—'}."
    )

rk1, rk2 = st.columns(2)
with rk1:
    rk_leagues = st.multiselect(
        "Campionati", list(rookies_mod.LEAGUES),
        default=["Premier-League", "La-Liga", "Bundesliga", "Ligue-1", "Serie-B"],
        key="rk_leagues")
with rk2:
    rk_seasons = st.multiselect(
        "Stagioni di provenienza", fbref_mod.available_seasons(),
        default=fbref_mod.available_seasons()[1:2], key="rk_seasons",
        help="Di norma la stagione appena conclusa: è dove hanno giocato "
             "i giocatori appena arrivati")

rkc1, rkc2, rkc3 = st.columns(3)
with rkc1:
    if st.button("🔍 Chi sono i nuovi?", key="rk_detect"):
        run_step(rookies_mod.detect_newcomers)
with rkc2:
    if st.button("⬇️ Scarica campionati", key="rk_scrape",
                 disabled=not (rk_leagues and rk_seasons)):
        run_step(rookies_mod.scrape_leagues, rk_leagues, rk_seasons)
with rkc3:
    if st.button("🧩 Costruisci rookies_stats", key="rk_build",
                 disabled=not (rk_leagues and rk_seasons)):
        run_step(rookies_mod.build_rookies_stats, rk_seasons, rk_leagues)

st.divider()

st.markdown("Per l'**asta**: ricalcola anche le statistiche storiche del fantavoto.")
if st.button("🧩 3e. Statistiche storiche fantavoto (asta)", key="ds_hist"):
    from fantarepo.auction.listone import build_historical_cache
    run_step(build_historical_cache)

st.markdown("##### ➕ Aggiungi una stagione conclusa al training")
st.caption(
    "Costruisce gli intermedi (`season<tag>/`) di una stagione **appena "
    "conclusa** dai suoi dati grezzi ancora su disco (listone, 38 voti, FBref), "
    "così entra tra le stagioni di allenamento. Va fatto **mentre il listone di "
    "quella stagione è ancora quello attivo**, prima di scaricare il nuovo: i "
    "listini passati non sono più scaricabili. Il training usa comunque solo le "
    "ultime 3 stagioni.")
csi1, csi2, csi3 = st.columns([1, 1, 2])
_prev_default = f"{int(config.CURRENT_SEASON.split('-')[0]) - 1}-{config.CURRENT_SEASON.split('-')[0][2:]}"
si_season = csi1.text_input("Stagione", value=_prev_default, key="si_season",
                            help="Formato 2025-26")
si_minv = csi2.number_input("Presenze minime", 1, 20, 3, key="si_minv")
with csi3:
    st.write("")
    if st.button("🧩 Costruisci e archivia stagione", key="si_build"):
        from fantarepo.datasets.player_match import build_season_intermediates
        run_step(build_season_intermediates, si_season.strip(),
                 min_votes=int(si_minv))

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
with c2:
    with_current = st.checkbox("Includi la stagione in corso", value=False,
                               key="train_current")

if with_current:
    st.warning(
        "Con la stagione in corso dentro il training, le predizioni su quella "
        "stagione non sono più fuori campione: il modello ha già visto quelle "
        "giornate e ogni verifica fatta su di esse risulterà migliore del vero. "
        "Ha senso solo a stagione finita, per portarsi avanti sull'anno dopo.",
        icon="⚠️")
else:
    st.caption("Il training usa le sole stagioni concluse: la stagione in corso "
               "resta terreno vergine, così le predizioni sulle giornate che "
               "verranno sono davvero fuori campione.")

if not datasets_ready():
    st.warning("Il dataset di training non è ancora stato generato. Esegui prima "
               "il passo 1 (Scarica e prepara) oppure lo step 3c (Dataset "
               "giocatore-partita).", icon="⚠️")

if st.button("🧠 Allena le reti (voti giocatori)",
             disabled=not tf_ok or not datasets_ready(), key="train"):
    args = ["-m", "fantarepo.models.nn_votes", "train"]
    if not fine_tune:
        args.append("--no-load")
    if with_current:
        args.append("--with-current")
    run_training_with_progress(args)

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
