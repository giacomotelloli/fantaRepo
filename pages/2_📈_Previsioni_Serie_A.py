"""Sezione Previsioni Serie A: esiti 1/X/2 delle partite reali + voti attesi."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fantarepo import config
from fantarepo.datasets.calendar import load_calendar
from fantarepo.models import distributions
from fantarepo.models.match_outcome import MatchOutcomeModel

st.set_page_config(page_title="Previsioni Serie A", page_icon="📈", layout="wide")
st.title("📈 Previsioni Serie A")


@st.cache_resource(show_spinner="Costruisco il modello...")
def get_model() -> MatchOutcomeModel:
    return MatchOutcomeModel()


@st.cache_data
def get_calendar() -> pd.DataFrame:
    return load_calendar()


@st.cache_resource(show_spinner="Carico i risultati giocati...")
def get_form_model():
    """Modello con rating aggiornati dalle partite giocate.

    Preferisce i risultati della stagione IN CORSO, letti dal calendario di
    fantacalcio.it (che porta il punteggio accanto a ogni partita e si aggiorna
    a ogni giornata). Se la stagione non e' ancora iniziata ripiega sul file
    risultati FBref dell'annata precedente.

    Ritorna (modello, etichetta_fonte) oppure (None, None).
    """
    from fantarepo.models.backtest import FormModel, load_results
    from fantarepo.datasets.calendar import load_calendar_results
    try:
        cur = load_calendar_results()
    except Exception:
        cur = None
    if cur is not None and len(cur) > 0:
        n_gio = int(cur["Wk"].nunique())
        return FormModel(cur), f"stagione in corso ({n_gio} giornate giocate)"
    if config.RESULTS_FILE.exists():
        return FormModel(load_results(config.RESULTS_FILE)), "stagione precedente"
    return None, None


def _fd_mtime():
    """Data dell'ultimo file football-data su disco: invalida le cache."""
    files = list(config.FOOTBALL_DATA_DIR.glob("*.csv")) if config.FOOTBALL_DATA_DIR.exists() else []
    return max((f.stat().st_mtime for f in files), default=None)


@st.cache_data(show_spinner="Carico risultati, tiri e quote (football-data)...")
def get_fd_data(mtime):
    from fantarepo.datasets import football_data as fd
    return fd.load(), fd.load_fixtures()


@st.cache_resource(show_spinner="Stimo il modello Dixon-Coles...")
def get_dc_predictor(mtime):
    from fantarepo.models.dixon_coles import MatchdayPredictor
    matches, fixtures = get_fd_data(mtime)
    return MatchdayPredictor(matches, fixtures=fixtures)


@st.cache_data(show_spinner="Rifaccio le previsioni partita per partita, senza mai vedere "
                             "il risultato (10-30 secondi)...")
def run_confronto(start, end, mtime):
    from fantarepo.models import confronto as C
    matches, _ = get_fd_data(mtime)
    return C.compare(matches, start, end)


def download_fd_button(label="⬇️ Aggiorna risultati e quote (football-data)", key="fd_dl"):
    if st.button(label, key=key, help="Scarica da football-data.co.uk la stagione in corso, "
                                     "le stagioni mancanti dal 2005-06 e le quote delle "
                                     "prossime partite. Pochi secondi, nessun login."):
        from fantarepo.datasets import football_data as fd
        with st.spinner("Scarico..."):
            fd.download(log=st.write)
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()


FD_MTIME = _fd_mtime()
predictor = None
if FD_MTIME is not None:
    try:
        predictor = get_dc_predictor(FD_MTIME)
    except Exception as e:
        st.warning(f"Dati football-data illeggibili ({e}): uso i modelli precedenti.")

has_team_data = (config.MID_DIR / "team_data.xlsx").exists()
if predictor is None and not has_team_data:
    st.error("Mancano sia i risultati football-data sia team_data.xlsx.")
    download_fd_button()
    st.stop()

model = get_model() if has_team_data else None

if predictor is None:
    st.info("Il modello consigliato (Dixon-Coles) usa i risultati, i tiri e le quote "
            "di football-data.co.uk, che non sono ancora su disco.", icon="ℹ️")
    download_fd_button(key="fd_dl_top")

with st.expander("ℹ️ Come viene calcolata la previsione"):
    st.markdown("""
Il pronostico **1 / X / 2** nasce dai **gol attesi** delle due squadre: da lì una
matrice di tutti i punteggi possibili dà le tre probabilità.

**1 · I dati** — tutte le partite di Serie A dal 2005-06 da
[football-data.co.uk](https://www.football-data.co.uk): gol, **tiri in porta** e
**quote di chiusura** dei bookmaker. Un CSV per stagione, senza login.

**2 · Il modello (Dixon-Coles)** — ogni squadra ha un parametro di attacco e uno di
difesa, più un vantaggio casa per il campionato:
```
log λ_casa   = μ + casa + attacco(casa)   − difesa(ospite)
log λ_ospite = μ        + attacco(ospite) − difesa(casa)
```
I parametri si stimano a **massima verosimiglianza** su tutte le partite insieme: battere
una squadra forte conta più che battere una debole.

**3 · Le partite vecchie pesano meno, ma non spariscono a fine stagione** — una partita di
270 giorni fa pesa la metà di quella di ieri. Il modello precedente ripartiva da zero ad
agosto e nelle prime 5 giornate faceva peggio delle frequenze storiche.

**4 · Tiri in porta al posto dell'xG** — FBref non pubblica più l'xG. Il modello impara
da 60% gol e 40% tiri in porta × la conversione media del campionato: i tiri in porta
sono meno casuali dei gol.

**5 · Neopromosse e punteggi bassi** — chi non ha giocato in Serie A nell'ultimo anno parte
sotto la media. La correzione di Dixon-Coles (ρ) aggiusta 0-0, 1-0, 0-1 e 1-1, che il
Poisson semplice sbaglia in modo sistematico.

**6 · Nessuna sbirciata al risultato** — una partita già giocata si prevede con i dati fino
al giorno prima. Quelle da giocare usano tutto quello che è successo finora.

**Quanto vale (verificato su partite mai viste, 2019-20 → 2026-27, 2.760 partite)**

| | RPS | Log-loss | Accuratezza |
|---|---|---|---|
| Modello precedente (rating) | 0,204 | 1,002 | 51,1% |
| **Dixon-Coles** | **0,195** | **0,975** | **54,4%** |
| Mercato (quota di chiusura) | 0,191 | 0,960 | 55,0% |

Il mercato resta il previsore migliore: mescolare il modello con le quote non migliora le
quote. Il modello serve a **capire** una partita e a prevederla quando le quote non ci
sono ancora, non a battere i bookmaker. I dettagli sono nel tab **🎯 Backtest**.

**Cosa il modello *non* sa** — infortuni, squalifiche, turnover, formazioni, motivazioni di
classifica. Le quote invece sì: è buona parte della differenza che resta.

*Il tab **👤 Voti attesi giocatori** segue una pipeline diversa: una rete neurale bayesiana
che stima la distribuzione del voto e del fantavoto di ogni giocatore.*
""")

tab_giornata, tab_match, tab_confronto, tab_backtest, tab_registro, tab_players = st.tabs(
    ["📅 Giornata", "⚔️ Partita singola", "⚖️ Confronto modelli",
     "🎯 Backtest", "📒 Registro", "👤 Voti attesi giocatori"])

# =========================== TAB GIORNATA ==================================

with tab_giornata:
    try:
        cal_df = get_calendar()
        matchdays = sorted(cal_df["matchday"].unique())

        c_md, c_src = st.columns([1, 2])
        md = c_md.selectbox("Giornata", matchdays, index=0)

        form_model, fonte_dati = get_form_model()
        fonti = []
        if predictor is not None:
            fonti.append("Dixon-Coles (consigliato)")
        if form_model is not None:
            fonti.append("Rating dalle giornate giocate")
        if model is not None:
            fonti.append("Aggregato stagione")
        fonte = c_src.radio(
            "Modello", fonti, horizontal=True, key="giornata_src",
            help="Dixon-Coles: il modello verificato contro il mercato (vedi la "
                 "spiegazione in alto). Gli altri due sono i modelli precedenti, "
                 "lasciati per confronto.")

        sel = cal_df[cal_df["matchday"] == md]

        if fonte.startswith("Dixon"):
            preds = predictor.predict_matchday(cal_df, md, season=config.CURRENT_SEASON)
            resolver = predictor.latest().resolve_team
            n_play = int(preds["Risultato"].notna().sum()) if len(preds) else 0
            ultimo = predictor.matches["date"].max().date()
            msg = (f"Partite già giocate ({n_play}): prevista ognuna con i dati fino al "
                   "giorno prima, come l'avresti vista prima del fischio. "
                   if n_play else "")
            if n_play < len(preds):
                msg += (f"Partite da giocare: dati fino al {ultimo:%d/%m/%Y}. ")
            c_src.caption(msg)
            cc1, cc2 = st.columns([3, 1])
            with cc2:
                download_fd_button(label="⬇️ Aggiorna risultati e quote", key="fd_dl_md")
            has_mkt = len(preds) and preds[["Mercato 1", "Mercato X", "Mercato 2"]].notna().any(axis=None)
            cols = ["Casa", "Trasferta", "1", "X", "2"]
            if has_mkt:
                cols += ["Mercato 1", "Mercato X", "Mercato 2"]
            cols += ["Gol attesi casa", "Gol attesi trasferta", "Risultato più probabile",
                     "Esito previsto"]
            if n_play:
                cols += ["Risultato"]
            if has_mkt:
                cc1.caption("**Mercato**: probabilità implicite nelle quote (senza aggio): di "
                            "chiusura per le partite giocate, correnti per quelle da giocare.")
            preds = preds[cols] if len(preds) else preds
        elif fonte.startswith("Rating") and form_model is not None:
            preds, n_used, mode = form_model.predict_matchday(cal_df, md)
            resolver = form_model.resolve_team
            if mode == "before":
                c_src.caption(f"Rating dalle {n_used} partite giocate PRIMA della "
                              f"giornata {md} ({fonte_dati}): previsione onesta, "
                              "non ha visto questa giornata.")
            else:
                c_src.caption(f"Rating da tutte le {n_used} partite disponibili "
                              f"({fonte_dati}): i risultati sono di un'altra "
                              "stagione rispetto al calendario.")
        else:
            preds = model.predict_matchday(cal_df, md)
            resolver = model.resolve_team

        senza_dati = sorted({t for t in set(sel["team1"]) | set(sel["team2"])
                             if resolver(t) is None})
        if senza_dati:
            st.warning(
                f"{len(sel) - len(preds)} partite su {len(sel)} non sono "
                "previste perche' mancano i dati Serie A di **"
                + "**, **".join(senza_dati) + "**: sono neopromosse, non hanno "
                "giocato la stagione scorsa e FBref non ha statistiche su cui "
                "basarsi.", icon="⚠️")

        if len(preds) == 0:
            st.warning("Nessuna partita trovata per questa giornata (controlla i "
                       "nomi squadra tra calendario e dati FBref).")
        else:
            pct = {c: st.column_config.ProgressColumn(c, format="percent",
                                                      min_value=0, max_value=1)
                   for c in ("1", "X", "2")}
            pct.update({c: st.column_config.NumberColumn(c, format="percent")
                        for c in ("Mercato 1", "Mercato X", "Mercato 2")})
            st.dataframe(preds, width="stretch", hide_index=True, column_config=pct)
    except FileNotFoundError:
        st.error("Calendario mancante (data/fantacalcio/seriea_calendar.xlsx).")

# =========================== TAB PARTITA SINGOLA ===========================

with tab_match:
    if predictor is not None:
        match_model = predictor.latest()
        cur = predictor.matches[predictor.matches["season"] == config.CURRENT_SEASON]
        teams = sorted(set(cur["home"]) | set(cur["away"])) or match_model.teams
        st.caption(f"Dixon-Coles con le partite fino al "
                   f"{predictor.matches['date'].max():%d/%m/%Y}. Vantaggio casa: i gol "
                   f"attesi in casa sono ×{match_model.home_advantage:.2f} rispetto al "
                   "campo neutro.")
    else:
        match_model = model
        teams = model.teams
    c1, c2 = st.columns(2)
    home = c1.selectbox("Squadra di casa", teams, index=0)
    away = c2.selectbox("Squadra in trasferta", teams, index=1 if len(teams) > 1 else 0)

    if home == away:
        st.warning("Scegli due squadre diverse.")
    else:
        p = match_model.predict_match(home, away)

        c1, c2, c3 = st.columns(3)
        c1.metric(f"1 — vince {home}", f"{p['p1']:.1%}")
        c2.metric("X — pareggio", f"{p['px']:.1%}")
        c3.metric(f"2 — vince {away}", f"{p['p2']:.1%}")

        st.caption(f"Gol attesi: {home} {p['lambda_home']:.2f} — "
                   f"{p['lambda_away']:.2f} {away}. Risultato più probabile: "
                   f"{p['most_likely_score'][0]}-{p['most_likely_score'][1]} "
                   f"({p['most_likely_prob']:.1%})")

        # heatmap dei punteggi
        m = p["score_matrix"][:6, :6]
        fig = go.Figure(data=go.Heatmap(
            z=m * 100, x=[str(i) for i in range(6)], y=[str(i) for i in range(6)],
            colorscale="Blues", text=np.round(m * 100, 1),
            texttemplate="%{text}%", colorbar_title="%"))
        fig.update_layout(
            xaxis_title=f"Gol {away}", yaxis_title=f"Gol {home}",
            title="Probabilità dei punteggi", height=450, width=550)
        st.plotly_chart(fig, width="content")

    if predictor is not None:
        with st.expander("📊 Forza delle squadre secondo il modello"):
            st.caption("Gol fatti e subiti attesi contro una squadra media, in campo neutro. "
                       "Il saldo ordina le squadre.")
            r = match_model.ratings(only=teams)
            st.dataframe(r[["gol fatti attesi", "gol subiti attesi", "saldo"]],
                         width="stretch",
                         column_config={c: st.column_config.NumberColumn(c, format="%.2f")
                                        for c in r.columns})

# =========================== TAB BACKTEST ==================================

with tab_backtest:
    from fantarepo.models.backtest import (BacktestParams, available_results_files,
                                           grid_search, load_results, run_backtest)

    st.markdown("#### Dixon-Coles contro modello precedente e mercato")
    st.markdown(
        "Ogni partita si prevede con i soli dati dei giorni precedenti, poi si confronta "
        "con il risultato. Tutti e tre i previsori sono valutati **sulle stesse partite**. "
        "La metrica principale è l'**RPS** (Ranked Probability Score): tiene conto che "
        "sbagliare un '1' quando esce 'X' è meno grave che quando esce '2'. Più basso è "
        "meglio, come per la log-loss.")
    if predictor is None:
        st.info("Servono i dati di football-data.co.uk.", icon="ℹ️")
        download_fd_button(key="fd_dl_bt")
    else:
        from fantarepo.models import confronto as C
        cs = f"{config.CURRENT_SEASON[:4]}-07-01"
        periodi = {
            "Test 2019-20 → oggi (partite mai usate per scegliere i parametri)": ("2019-07-01", None),
            "Validazione 2012-13 → 2018-19 (qui sono stati scelti i parametri)": ("2012-07-01", "2019-07-01"),
            f"Stagione in corso ({config.CURRENT_SEASON})": (cs, None),
        }
        periodo = st.selectbox("Periodo", list(periodi), key="cmp_periodo")
        if st.button("▶️ Esegui il confronto", key="cmp_run"):
            st.session_state["cmp_sel"] = periodo
        if st.session_state.get("cmp_sel") == periodo:
            det = run_confronto(*periodi[periodo], FD_MTIME)
            if len(det) == 0:
                st.warning("Nessuna partita giocata nel periodo scelto.")
            else:
                tab = C.summary(det)
                st.dataframe(tab, hide_index=True, width="stretch", column_config={
                    "rps": st.column_config.NumberColumn("RPS", format="%.4f"),
                    "logloss": st.column_config.NumberColumn("Log-loss", format="%.4f"),
                    "brier": st.column_config.NumberColumn("Brier", format="%.4f"),
                    "acc": st.column_config.NumberColumn("Accuratezza", format="percent")})
                if tab["partite"].iloc[0] < len(det):
                    st.caption(f"{len(det) - tab['partite'].iloc[0]} partite senza quote escluse "
                               "dal confronto, per valutare tutti sulle stesse partite.")
                diffs = pd.DataFrame([C.paired(det, a, b, m)
                                      for a, b in (("dc", "attuale"), ("dc", "mercato"))
                                      for m in ("rps", "logloss")])
                st.markdown("**Differenze partita per partita** (negativa = Dixon-Coles migliore). "
                            "Con |t| sopra 2 la differenza difficilmente è dovuta al caso.")
                st.dataframe(diffs[["confronto", "metrica", "partite", "differenza", "errore_std", "t"]],
                             hide_index=True, width="stretch", column_config={
                                 "differenza": st.column_config.NumberColumn(format="%+.4f"),
                                 "errore_std": st.column_config.NumberColumn("errore standard", format="%.4f"),
                                 "t": st.column_config.NumberColumn(format="%+.1f")})

                g1, g2 = st.columns(2)
                with g1:
                    ps = C.summary(det, by="season")
                    fig = go.Figure()
                    for mod, g in ps.groupby("modello", sort=False):
                        fig.add_scatter(x=g["season"], y=g["rps"], name=mod, mode="lines+markers")
                    fig.update_layout(title="RPS per stagione (più basso è meglio)",
                                      height=360, yaxis_title="RPS", legend_orientation="h")
                    st.plotly_chart(fig, width="stretch")
                with g2:
                    cal = C.calibration(det, "dc")
                    fig = go.Figure()
                    fig.add_scatter(x=[0, 0.85], y=[0, 0.85], mode="lines", name="perfetta",
                                    line=dict(dash="dash", color="grey"))
                    for esito, g in cal.groupby("esito"):
                        fig.add_scatter(x=g["prevista"], y=g["reale"], mode="markers+lines",
                                        name=f"esito {esito}",
                                        marker=dict(size=np.sqrt(g["partite"]) + 3))
                    fig.update_layout(title="Calibrazione Dixon-Coles", height=360,
                                      xaxis_title="Probabilità prevista", yaxis_title="Frequenza reale",
                                      xaxis_tickformat=".0%", yaxis_tickformat=".0%",
                                      legend_orientation="h")
                    st.plotly_chart(fig, width="stretch")

                with st.expander("Dettaglio partita per partita"):
                    show = det[["season", "date", "home", "away", "hg", "ag",
                                "dc_1", "dc_X", "dc_2", "mercato_1", "mercato_X", "mercato_2",
                                "attuale_1", "attuale_X", "attuale_2"]]
                    st.dataframe(show, hide_index=True, width="stretch", height=420,
                                 column_config={c: st.column_config.NumberColumn(format="%.2f")
                                                for c in show.columns if "_" in c})

    st.markdown("---")
    st.markdown("#### Modello precedente: backtest sui file FBref")
    st.markdown("Per ogni giornata il modello a rating viene ricostruito usando solo gol "
                "e xG delle giornate precedenti, poi confrontato con il risultato reale.")

    files = available_results_files()

    with st.expander("📥 Scarica risultati stagioni", expanded=not files):
        st.caption("I file risultati vengono da FBref (gol + xG per partita). "
                   "Scarica la stagione corrente e/o le stagioni passate.")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("⬇️ Stagione corrente", key="bt_dl_curr"):
                from fantarepo.scraping.fbref import scrape_schedule, close_fetcher
                with st.spinner("Scarico (se compare Chrome è per superare "
                                "la protezione del sito)..."):
                    try:
                        scrape_schedule(log=st.write)
                    finally:
                        close_fetcher()
                st.rerun()
        with c2:
            season_in = st.text_input("Stagione passata (es. 2024-2025)",
                                      value="2024-2025", key="bt_season_in")
            if st.button("⬇️ Scarica stagione", key="bt_dl_season"):
                from fantarepo.scraping.fbref import scrape_schedule, close_fetcher
                with st.spinner("Scarico..."):
                    try:
                        scrape_schedule(season=season_in.strip(), log=st.write)
                    finally:
                        close_fetcher()
                st.rerun()

    if not files:
        st.info("Nessun file risultati presente: scaricane almeno uno qui sopra.")
    else:
        seasons_sel = st.multiselect("Stagioni da valutare", list(files.keys()),
                                     default=list(files.keys()))

        c1, c2, c3 = st.columns(3)
        warmup = c1.slider("Giornate di warm-up (non valutate)", 1, 15, 5,
                           help="Le prime giornate servono solo a costruire i rating")
        xg_weight = c2.slider("Peso xG vs gol reali", 0.0, 1.0, 0.6, 0.1)
        shrink = c3.slider("Regolarizzazione (partite)", 0, 20, 6,
                           help="Più alto = rating più conservativi")

        if seasons_sel:
            results = {s: load_results(files[s]) for s in seasons_sel}
            params = BacktestParams(warmup=warmup, xg_weight=xg_weight,
                                    shrink_games=shrink)
            try:
                bt = run_backtest(results, params, log=lambda *a: None)
            except RuntimeError as e:
                st.warning(str(e))
                bt = None

            if bt:
                m = bt["metrics"]
                st.markdown("##### Risultati")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Partite valutate", m["n"])
                c2.metric("Accuratezza", f"{m['accuracy']:.1%}",
                          delta=f"{m['accuracy'] - m['baseline_accuracy']:+.1%} vs baseline",
                          help=f"Baseline: prevedere sempre '{m['baseline_outcome']}' "
                               f"= {m['baseline_accuracy']:.1%}")
                c3.metric("Log-loss", f"{m['logloss']:.3f}",
                          delta=f"{m['logloss'] - m['baseline_logloss']:+.3f} vs baseline",
                          delta_color="inverse",
                          help=f"Baseline (frequenze storiche): {m['baseline_logloss']:.3f}. "
                               "Più basso è meglio.")
                c4.metric("Brier score", f"{m['brier']:.3f}",
                          delta=f"{m['brier'] - m['baseline_brier']:+.3f} vs baseline",
                          delta_color="inverse",
                          help=f"Baseline: {m['baseline_brier']:.3f}. Più basso è meglio.")

                col_g1, col_g2 = st.columns(2)

                with col_g1:
                    by_md = bt["by_matchday"]
                    fig = go.Figure()
                    fig.add_bar(x=by_md["Wk"], y=by_md["accuratezza"],
                                name="Accuratezza", marker_color="#1f77b4")
                    fig.add_hline(y=m["accuracy"], line_dash="dash", line_color="grey",
                                  annotation_text=f"media {m['accuracy']:.1%}")
                    fig.update_layout(title="Accuratezza per giornata",
                                      xaxis_title="Giornata", yaxis_title="Accuratezza",
                                      yaxis_tickformat=".0%", height=350)
                    st.plotly_chart(fig, width="stretch")

                with col_g2:
                    calib = bt["calibration"]
                    fig = go.Figure()
                    fig.add_scatter(x=[0.3, 0.85], y=[0.3, 0.85], mode="lines",
                                    line=dict(dash="dash", color="grey"),
                                    name="calibrazione perfetta")
                    fig.add_scatter(x=calib["confidenza_media"],
                                    y=calib["frequenza_corretti"],
                                    mode="markers+lines", name="modello",
                                    marker=dict(size=calib["n"] / calib["n"].max() * 20 + 5))
                    fig.update_layout(title="Calibrazione (confidenza vs realtà)",
                                      xaxis_title="Probabilità prevista dell'esito scelto",
                                      yaxis_title="Frequenza reale di successo",
                                      xaxis_tickformat=".0%", yaxis_tickformat=".0%",
                                      height=350)
                    st.plotly_chart(fig, width="stretch")

                # ripartizione per stagione
                if len(seasons_sel) > 1:
                    per_season = (bt["detail"].groupby("Stagione")
                                  .agg(partite=("Corretto", "size"),
                                       accuratezza=("Corretto", "mean"))
                                  .reset_index())
                    st.dataframe(per_season, hide_index=True)

                with st.expander("Dettaglio partita per partita"):
                    st.dataframe(bt["detail"], width="stretch", hide_index=True,
                                 height=420,
                                 column_config={
                                     "1": st.column_config.NumberColumn(format="%.2f"),
                                     "X": st.column_config.NumberColumn(format="%.2f"),
                                     "2": st.column_config.NumberColumn(format="%.2f"),
                                     "p_esito": st.column_config.NumberColumn(format="%.2f"),
                                     "p_scelta": st.column_config.NumberColumn(format="%.2f"),
                                 })

                with st.expander("🔬 Ottimizzazione parametri (grid search)"):
                    st.caption("Prova combinazioni di peso xG, regolarizzazione e "
                               "warm-up sulle stagioni selezionate, ordinate per log-loss. "
                               "Tutte sono valutate sulle stesse partite (dopo l'8ª giornata). "
                               "Parametri scelti e misurati sugli stessi dati danno numeri "
                               "ottimistici: il confronto onesto è quello in cima a questo tab.")
                    if st.button("Esegui grid search", key="bt_grid"):
                        with st.spinner("Provo le combinazioni..."):
                            gs = grid_search(results, log=lambda *a: None)
                        st.dataframe(gs, hide_index=True, width="stretch",
                                     column_config={
                                         "accuratezza": st.column_config.NumberColumn(format="%.3f"),
                                         "logloss": st.column_config.NumberColumn(format="%.3f"),
                                         "brier": st.column_config.NumberColumn(format="%.3f"),
                                         "rps": st.column_config.NumberColumn(format="%.4f"),
                                     })

# =========================== TAB REGISTRO ==================================

with tab_registro:
    from fantarepo.models import registro_1x2 as REG

    st.markdown(
        "Il backtest dice come *sarebbe andato* il modello; il registro dice come **va davvero**. "
        "Ogni previsione si scrive prima del calcio d'inizio, con le quote di quel momento, e "
        "non si tocca più. A partita giocata si aggiunge l'esito, confrontato con la quota di "
        "chiusura. Ogni riga porta l'impronta della precedente: una modifica successiva si "
        "scopre subito.")
    st.caption("Insieme alle previsioni si archiviano le **probabili formazioni** di "
               "fantacalcio.it (titolari, panchina, infortunati, squalificati), con data e ora. "
               "Nessuno ne conserva lo storico: è l'archivio che servirà per misurare se le "
               "formazioni migliorano le previsioni.")

    c1, c2 = st.columns([1, 3])
    if c1.button("▶️ Esegui adesso", key="reg_run",
                 help="Aggiorna risultati e quote, archivia le probabili, scrive le previsioni "
                      "della prossima giornata e gli esiti delle partite giocate."):
        msgs = []
        with st.spinner("Eseguo..."):
            try:
                r = REG.esegui(log=msgs.append)
                st.success(f"Fatto: {r['previsioni']} previsioni e {r['esiti']} esiti nuovi.")
            except Exception as e:
                st.error(f"Esecuzione fallita: {e}")
        with st.expander("Dettaglio"):
            st.text("\n".join(msgs))
        st.cache_data.clear()
        st.cache_resource.clear()
    c2.caption("Per averlo in automatico (5 volte al giorno, mezz'ora prima degli orari tipici "
               "di inizio): `powershell -ExecutionPolicy Bypass -File scripts\\pianifica_registro.ps1`")

    s = REG.riepilogo()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Partite previste", s["partite_previste"])
    m2.metric("Righe di previsione", s["previsioni"])
    m3.metric("Esiti verificati", s["esiti"])
    m4.metric("Catena", "integra" if "integra" in s["catena"] else "ALTERATA")
    n_prob = len(list((REG.DIR / "probabili").glob("*.parquet"))) if (REG.DIR / "probabili").exists() else 0
    st.caption(f"Copie delle probabili formazioni archiviate: {n_prob}.")

    if s["esiti"]:
        es = s["dettaglio"].copy()
        st.markdown("##### Come sta andando")
        k1, k2, k3 = st.columns(3)
        k1.metric("RPS del modello", f"{s['rps_modello']:.4f}",
                  help="Più basso è meglio. Sul backtest 2019-20 → 2026-27 era 0,195.")
        if s.get("n_con_chiusura"):
            k2.metric("RPS quota di chiusura", f"{s['rps_chiusura']:.4f}",
                      help=f"Sulle {s['n_con_chiusura']} partite con quota di chiusura.")
            k3.metric("Modello − chiusura", f"{s['rps_modello_stesse'] - s['rps_chiusura']:+.4f}",
                      delta_color="off",
                      help="Nel backtest era +0,0044: il mercato resta avanti.")
        if len(es) < 100:
            st.caption(f"Con {len(es)} partite questi numeri sono ancora rumore: l'errore standard "
                       "di una differenza di RPS è circa 0,05/√n. Servono qualche centinaio di "
                       "partite per dire qualcosa.")
        es = es.sort_values("n")
        es["RPS modello (cumulato)"] = es["rps_modello"].expanding().mean()
        es["RPS chiusura (cumulato)"] = es["rps_chiusura"].astype(float).expanding().mean()
        fig = go.Figure()
        fig.add_scatter(y=es["RPS modello (cumulato)"], name="modello", mode="lines")
        fig.add_scatter(y=es["RPS chiusura (cumulato)"], name="quota di chiusura", mode="lines")
        fig.update_layout(height=320, xaxis_title="partite verificate", yaxis_title="RPS medio",
                          legend_orientation="h", title="RPS cumulato dal vivo")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(es[["data", "casa", "ospite", "gol", "esito", "p", "mercato_chiusura",
                         "rps_modello", "rps_chiusura"]].iloc[::-1],
                     hide_index=True, width="stretch")

    prev = REG.registro().di_tipo("previsione")
    if prev:
        pv = pd.DataFrame(prev)
        fatti = {(r["stagione"], r["casa"], r["ospite"]) for r in REG.registro().di_tipo("esito")}
        pv = pv[[(a, b, c) not in fatti for a, b, c in zip(pv.stagione, pv.casa, pv.ospite)]]
        if len(pv):
            ult = pv.groupby(["stagione", "casa", "ospite"], as_index=False).last()
            ult[["1", "X", "2"]] = pd.DataFrame(ult["p"].tolist(), index=ult.index)
            ult["scritta"] = pd.to_datetime(ult["ts"]).dt.tz_convert("Europe/Rome").dt.strftime("%d/%m %H:%M")
            ult["inizio"] = pd.to_datetime(ult["calcio_inizio"], utc=True).dt.tz_convert(
                "Europe/Rome").dt.strftime("%d/%m %H:%M")
            st.markdown("##### Previsioni in attesa di esito (l'ultima scritta per partita)")
            st.dataframe(ult.sort_values("calcio_inizio")[
                ["giornata", "inizio", "casa", "ospite", "1", "X", "2", "scritta", "versione"]],
                hide_index=True, width="stretch",
                column_config={c: st.column_config.NumberColumn(c, format="percent")
                               for c in ("1", "X", "2")})

# =========================== TAB VOTI GIOCATORI ============================

with tab_players:
    pred_files = sorted(config.OUT_DIR.glob("pred_matchday_*.xlsx"),
                        key=lambda p: p.stat().st_mtime, reverse=True)
    pred_files = [p for p in pred_files if "base" not in p.name]
    if config.PRED_AVG_FILE.exists():
        pred_files.append(config.PRED_AVG_FILE)

    if not pred_files:
        st.info("Nessun file di predizioni trovato: generane uno dalla sezione "
                "Dati e Training (richiede TensorFlow).")
    else:
        sel_file = st.selectbox("File predizioni", pred_files,
                                format_func=lambda p: p.name)
        db = pd.read_excel(sel_file, sheet_name="data", index_col=0)

        c1, c2 = st.columns([1, 2])
        with c1:
            ruoli = st.multiselect("Ruolo", ["P", "D", "C", "A"], default=[],
                                   key="pred_role")
            squadre = st.multiselect("Squadra", sorted(db["team"].unique()),
                                     default=[], key="pred_team")

        view = db.copy()
        if ruoli:
            view = view[view["role"].isin(ruoli)]
        if squadre:
            view = view[view["team"].isin(squadre)]

        st.dataframe(
            view[["role", "team", "oppteam", "starter", "vote%", "MV", "MV std",
                  "FV", "FV std", "Clean Sheet %"]].sort_values("FV", ascending=False),
            width="stretch", height=380)

        st.markdown("##### Distribuzione del fantavoto")
        player = st.selectbox("Giocatore", view.index.to_list())
        if player:
            row = db.loc[player]
            x = np.arange(0, 15, 0.01)
            fv = distributions.pdf(x, row["FV loc"], row["FV scale"],
                                   row["FV skewness"], row["FV tailweight"])
            mv = distributions.pdf(x, row["MV loc"], row["MV scale"],
                                   row["MV skewness"], row["MV tailweight"])
            fig = go.Figure()
            fig.add_scatter(x=x, y=mv, name=f"Voto (MV {row['MV']:.2f})",
                            fill="tozeroy", line_color="#1f77b4")
            fig.add_scatter(x=x, y=fv, name=f"Fantavoto (FV {row['FV']:.2f})",
                            fill="tozeroy", line_color="#2ca02c")
            fig.update_layout(height=380, xaxis_title="Voto",
                              yaxis_title="Densità di probabilità",
                              title=f"{player} ({row['team']} vs {row['oppteam']})")
            st.plotly_chart(fig, width="stretch")

# =========================== TAB CONFRONTO MODELLI =========================

with tab_confronto:
    import re

    st.markdown(
        "Due modi diversi di prevedere la stessa partita, messi uno accanto "
        "all'altro:\n\n"
        "- **Squadra (forma)** — rating di attacco/difesa dai risultati giocati. "
        "Non sa chi scende in campo.\n"
        "- **Aggregazione giocatori** — somma le previsioni della rete sui singoli "
        "giocatori: `FV − MV` contiene i gol, e una calibrazione lo converte in "
        "gol attesi. **Vede la formazione**, quindi risente di assenze e turnover."
    )

    st.caption(
        "Su due stagioni non usate per allenare la rete, l'aggregazione aveva battuto "
        "il modello a rating: 53,0% contro 50,8% (2021-22) e 53,5% contro 50,5% (2020-21). "
        "⚠️ Il numero è probabilmente ottimistico: la rete usa gol, assist e gol di squadra "
        "di **fine stagione**, quindi vede in parte le partite che prevede. È la stessa fuga "
        "che nei mercati giocatore gonfiava l'AUC del marcatore da 0,72 a 0,80. Il termine "
        "di paragone attuale è il Dixon-Coles (54,4% sul test 2019-20 → 2026-27, senza fughe)."
    )

    pred_files = {}
    for f in config.OUT_DIR.glob("pred_matchday_*.xlsx"):
        m = re.search(r"pred_matchday_(\d+)\.xlsx$", f.name)
        if m:
            pred_files[int(m.group(1))] = f

    if not pred_files:
        st.info(
            "Per il confronto servono le previsioni dei singoli giocatori. "
            "Generale dalla sezione **Dati e Training → passo 3** (previsioni "
            "voti per giornata).", icon="ℹ️")
    elif form_model is None:
        st.info("Servono anche i risultati delle partite giocate per il modello "
                "di squadra.", icon="ℹ️")
    else:
        md_cmp = st.selectbox("Giornata", sorted(pred_files), key="cmp_md")

        pred = pd.read_excel(pred_files[md_cmp], sheet_name="data", index_col=0)
        pred = pred.reset_index().rename(columns={"index": "player"})

        # chi scende in campo: i piu' impiegati (proxy della formazione)
        try:
            ps = pd.read_excel(config.MID_DIR / "players_stats.xlsx")
            name_col = "name" if "name" in ps.columns else ps.columns[0]
            pred = pred.merge(ps[[name_col, "minutes"]].rename(
                columns={name_col: "player"}), on="player", how="left")
            pred["minutes"] = pred["minutes"].fillna(0)
            minutes_col = "minutes"
        except Exception:
            minutes_col = None

        from fantarepo.models import player_aggregate as PA

        n_players = st.slider(
            "Giocatori per squadra (formazione ipotizzata)", 11, 16,
            PA.LINEUP_SIZE, key="cmp_n",
            help="Non conoscendo la formazione ufficiale si schierano i più "
                 "impiegati, rispettando i ruoli: 1 portiere, almeno 3 "
                 "difensori, 2 centrocampisti, 1 attaccante. La calibrazione "
                 "gol è tarata su 11: cambiandolo la scala non torna più.")
        if n_players != PA.LINEUP_SIZE:
            st.caption(f"⚠️ La conversione in gol è calibrata su "
                       f"{PA.LINEUP_SIZE} giocatori: con {n_players} i gol "
                       "attesi risultano sovrastimati.")

        cal_df = get_calendar()
        agg = PA.predict_matchday(pred, cal_df, md_cmp,
                                  lineup_size=int(n_players))
        team_pred, n_used, mode = form_model.predict_matchday(cal_df, md_cmp)

        if n_used == 0:
            st.warning(
                f"Per la giornata {md_cmp} il modello di squadra non ha partite "
                "precedenti su cui costruire i rating: prevede solo il vantaggio "
                "casa, quindi il confronto gli e' sfavorevole. L'aggregazione "
                "giocatori parte avvantaggiata perche' porta con se' lo storico "
                "dei singoli.", icon="⚠️")
        elif n_used < 50:
            st.caption(f"Il modello di squadra ha solo {n_used} partite alle "
                       "spalle: i suoi rating sono ancora molto prudenti.")

        if len(agg) == 0 or len(team_pred) == 0:
            st.warning("Uno dei due modelli non ha potuto prevedere questa "
                       "giornata (dati mancanti per le squadre coinvolte).")
        else:
            merged = team_pred[["Casa", "Trasferta", "1", "X", "2",
                                "Esito previsto"]].merge(
                agg[["Casa", "Trasferta", "1", "X", "2", "Esito previsto"]],
                on=["Casa", "Trasferta"], how="inner",
                suffixes=(" squadra", " giocatori"))

            # risultato reale, se la giornata e' stata giocata
            try:
                from fantarepo.datasets.calendar import load_calendar_results
                real = load_calendar_results()
                real = real[real["Wk"] == md_cmp]
            except Exception:
                real = pd.DataFrame()

            if len(real):
                esiti = {}
                for _, r in real.iterrows():
                    e = ("1" if r["HomeGoals"] > r["AwayGoals"]
                         else "2" if r["HomeGoals"] < r["AwayGoals"] else "X")
                    esiti[(r["Home"], r["Away"])] = (
                        f'{int(r["HomeGoals"])}-{int(r["AwayGoals"])}', e)
                merged["Reale"] = [esiti.get((c, t), ("—", None))[0]
                                   for c, t in zip(merged["Casa"], merged["Trasferta"])]
                merged["Esito reale"] = [esiti.get((c, t), ("—", None))[1]
                                         for c, t in zip(merged["Casa"], merged["Trasferta"])]

            merged["Accordo"] = (merged["Esito previsto squadra"]
                                 == merged["Esito previsto giocatori"])

            cols = ["Casa", "Trasferta", "Esito previsto squadra",
                    "Esito previsto giocatori", "Accordo"]
            if "Esito reale" in merged.columns:
                cols += ["Reale", "Esito reale"]
            st.dataframe(merged[cols], width="stretch", hide_index=True,
                         column_config={"Accordo": st.column_config.CheckboxColumn("=")})

            c1, c2, c3 = st.columns(3)
            c1.metric("Partite confrontate", len(merged))
            c2.metric("Accordo", f"{merged['Accordo'].mean():.0%}")
            if "Esito reale" in merged.columns:
                val = merged.dropna(subset=["Esito reale"])
                if len(val):
                    a_ok = (val["Esito previsto giocatori"] == val["Esito reale"]).sum()
                    s_ok = (val["Esito previsto squadra"] == val["Esito reale"]).sum()
                    c3.metric("Giusti: giocatori / squadra", f"{a_ok} / {s_ok}",
                              help=f"su {len(val)} partite già giocate")

            with st.expander("Probabilità a confronto"):
                st.dataframe(
                    merged[["Casa", "Trasferta", "1 squadra", "X squadra", "2 squadra",
                            "1 giocatori", "X giocatori", "2 giocatori"]],
                    width="stretch", hide_index=True,
                    column_config={c: st.column_config.NumberColumn(c, format="%.2f")
                                   for c in ["1 squadra", "X squadra", "2 squadra",
                                             "1 giocatori", "X giocatori", "2 giocatori"]})
