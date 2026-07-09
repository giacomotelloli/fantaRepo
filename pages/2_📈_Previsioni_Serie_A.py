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


if not (config.MID_DIR / "team_data.xlsx").exists():
    st.error("team_data.xlsx mancante: esegui prima la costruzione dataset "
             "dalla sezione Dati e Training.")
    st.stop()

model = get_model()

tab_giornata, tab_match, tab_backtest, tab_players = st.tabs(
    ["📅 Giornata", "⚔️ Partita singola", "🎯 Backtest", "👤 Voti attesi giocatori"])

# =========================== TAB GIORNATA ==================================

with tab_giornata:
    try:
        cal_df = get_calendar()
        matchdays = sorted(cal_df["matchday"].unique())
        md = st.selectbox("Giornata", matchdays, index=0)

        preds = model.predict_matchday(cal_df, md)
        if len(preds) == 0:
            st.warning("Nessuna partita trovata per questa giornata (controlla i "
                       "nomi squadra tra calendario e dati FBref).")
        else:
            st.dataframe(
                preds, width="stretch", hide_index=True,
                column_config={
                    "1": st.column_config.ProgressColumn("1", format="percent",
                                                         min_value=0, max_value=1),
                    "X": st.column_config.ProgressColumn("X", format="percent",
                                                         min_value=0, max_value=1),
                    "2": st.column_config.ProgressColumn("2", format="percent",
                                                         min_value=0, max_value=1),
                })
    except FileNotFoundError:
        st.error("Calendario mancante (data/fantacalcio/seriea_calendar.xlsx).")

# =========================== TAB PARTITA SINGOLA ===========================

with tab_match:
    teams = model.teams
    c1, c2 = st.columns(2)
    home = c1.selectbox("Squadra di casa", teams, index=0)
    away = c2.selectbox("Squadra in trasferta", teams, index=1 if len(teams) > 1 else 0)

    if home == away:
        st.warning("Scegli due squadre diverse.")
    else:
        p = model.predict_match(home, away)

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

# =========================== TAB BACKTEST ==================================

with tab_backtest:
    from fantarepo.models.backtest import (BacktestParams, available_results_files,
                                           grid_search, load_results, run_backtest)

    st.markdown("**Backtest walk-forward**: per ogni giornata il modello viene "
                "ricostruito usando solo gol e xG delle giornate precedenti, "
                "poi confrontato con il risultato reale (1/X/2).")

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
                               "warm-up sulle stagioni selezionate, ordinate per log-loss.")
                    if st.button("Esegui grid search", key="bt_grid"):
                        with st.spinner("Provo le combinazioni..."):
                            gs = grid_search(results, log=lambda *a: None)
                        st.dataframe(gs, hide_index=True, width="stretch",
                                     column_config={
                                         "accuratezza": st.column_config.NumberColumn(format="%.3f"),
                                         "logloss": st.column_config.NumberColumn(format="%.3f"),
                                         "brier": st.column_config.NumberColumn(format="%.3f"),
                                     })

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
