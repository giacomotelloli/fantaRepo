"""Sezione Asta: listone, asta live e suggerimenti d'acquisto."""

import pandas as pd
import streamlit as st

from fantarepo import config
from fantarepo.auction import listone as listone_mod
from fantarepo.auction import optimal_team
from fantarepo.auction import valuation
from fantarepo.auction.state import Auction, call_list, suggestions

st.set_page_config(page_title="Asta", page_icon="🏆", layout="wide")
st.title("🏆 Asta Fantacalcio")


@st.cache_data(show_spinner="Calcolo il listone...")
def get_listone(budget: int, n_teams: int) -> pd.DataFrame:
    """I prezzi dipendono dalle regole della lega, quindi la cache ne tiene conto."""
    league = valuation.LeagueSettings(budget=budget, n_teams=n_teams)
    return listone_mod.build_listone(league=league, log=lambda *a: None)


tab_listone, tab_ideale, tab_live, tab_sugger, tab_rose = st.tabs(
    ["📋 Listone", "⭐ Squadra ideale", "🔨 Asta live", "💡 Suggerimenti", "👥 Rose"])

# =========================== TAB LISTONE ===================================

with tab_listone:
    st.caption(
        "Il **prezzo** è quanto vale il giocatore nella tua lega: i crediti in "
        "circolazione ripartiti in base a quanto ciascuno rende **in più del "
        "sostituto** del suo ruolo — il primo giocatore fuori dagli undici "
        "titolari moltiplicati per il numero di squadre. Il **prezzo di mercato** "
        "è la quotazione ufficiale riportata sulla stessa scala, così le due "
        "colonne sono confrontabili: la differenza è dove il listino e il "
        "rendimento atteso non vanno d'accordo."
    )

    c_top1, c_top2, c_top3 = st.columns([1, 1, 2])
    lega_budget = c_top1.number_input("Budget per squadra", min_value=50, max_value=2000,
                                      value=config.DEFAULT_BUDGET, step=10, key="lst_budget")
    lega_teams = c_top2.number_input("Squadre in lega", min_value=2, max_value=20,
                                     value=config.DEFAULT_N_TEAMS, key="lst_teams")
    with c_top3:
        st.write("")
        if st.button("♻️ Ricalcola storico e calibrazione",
                     help="Rilegge i file voti delle stagioni passate e riallinea "
                          "le curve del modello. Lento."):
            with st.spinner("Ricalcolo..."):
                from fantarepo.auction import calibration
                try:
                    listone_mod.build_historical_cache(log=lambda *a: None)
                except Exception as e:
                    st.warning(f"Storico non ricalcolato: {e}")
                try:
                    calibration.rebuild(log=lambda *a: None)
                except RuntimeError as e:
                    st.warning(str(e))
            get_listone.clear()
            st.rerun()

    df = get_listone(int(lega_budget), int(lega_teams))

    if "fonte" in df.columns:
        n_rete = int((df["fonte"] == "rete neurale").sum())
        if n_rete == 0:
            st.info(
                "Le stime vengono dal listino ufficiale. Per usare anche la rete "
                "neurale sui voti serve un file `pred_avg_seriea.xlsx` della "
                "stagione in corso: generalo dalla sezione **Dati e Training**.",
                icon="ℹ️")

    c1, c2, c3, c4, c5 = st.columns(5)
    ruoli = c1.multiselect("Ruolo", ["P", "D", "C", "A"], default=[])
    squadre = c2.multiselect("Squadra", sorted(df["squadra"].unique()), default=[])
    quot_max = c3.number_input("Quotazione max", min_value=0, value=0,
                               help="0 = nessun limite")
    solo_affari = c4.selectbox("Mostra", ["tutti", "solo affari", "solo trappole"])
    cerca = c5.text_input("Cerca giocatore")

    filtered = df.copy()
    if ruoli:
        filtered = filtered[filtered["ruolo"].isin(ruoli)]
    if squadre:
        filtered = filtered[filtered["squadra"].isin(squadre)]
    if quot_max > 0:
        filtered = filtered[filtered["quotazione"] <= quot_max]
    if cerca:
        filtered = filtered[filtered["nome"].str.contains(cerca, case=False, na=False)]
    if "vale_la_pena" in filtered.columns:
        if solo_affari == "solo affari":
            filtered = filtered[filtered["vale_la_pena"] > 0]
        elif solo_affari == "solo trappole":
            filtered = filtered[filtered["vale_la_pena"] < 0]

    show_cols = [c for c in ["nome", "ruolo", "squadra", "fascia", "quotazione",
                             "prezzo_mercato", "prezzo", "prezzo_min", "prezzo_max",
                             "vale_la_pena", "fantapunti_att", "presenze_att",
                             "fv_medio_att", "rischio", "confidenza", "fonte",
                             "fv_storico", "presenze_storiche"]
                 if c in filtered.columns]
    sort_col = "prezzo" if "prezzo" in filtered.columns else "fv_atteso"

    st.dataframe(
        filtered[show_cols].sort_values(sort_col, ascending=False),
        width="stretch", height=520, hide_index=True,
        column_config={
            "fascia": st.column_config.NumberColumn(
                "Fascia", help="Giocatori della stessa fascia si equivalgono: "
                               "se perdi il primo, il vicino di fascia è il ripiego giusto"),
            "quotazione": st.column_config.NumberColumn("Qt.A"),
            "prezzo_mercato": st.column_config.NumberColumn(
                "Mercato", format="%.0f", help="Quotazione ufficiale sulla scala del budget"),
            "prezzo": st.column_config.NumberColumn(
                "Prezzo", format="%.0f", help="Quanto vale nella tua lega"),
            "prezzo_min": st.column_config.NumberColumn("min", format="%.0f"),
            "prezzo_max": st.column_config.NumberColumn("max", format="%.0f"),
            "vale_la_pena": st.column_config.NumberColumn(
                "Scarto", format="%.0f",
                help="Prezzo meno mercato: positivo = il listino lo sottovaluta"),
            "fantapunti_att": st.column_config.NumberColumn("Fantapunti att.", format="%.0f"),
            "presenze_att": st.column_config.NumberColumn("Pres. att.", format="%.0f"),
            "fv_medio_att": st.column_config.NumberColumn("FV medio att.", format="%.2f"),
            "rischio": st.column_config.NumberColumn(
                "Rischio", format="%.2f",
                help="Deviazione standard del fantavoto: quanto oscilla di giornata in giornata"),
            "fv_storico": st.column_config.NumberColumn("FV storico", format="%.2f"),
        })

    st.markdown("##### Come conviene spalmare il budget")
    st.caption("Non è un consiglio di stile: è la ripartizione che emerge dal "
               "vantaggio realmente acquistabile in ogni reparto. Dove i giocatori "
               "si somigliano, pagare non compra nulla.")
    try:
        st.dataframe(valuation.budget_plan(
            df, valuation.LeagueSettings(budget=int(lega_budget),
                                         n_teams=int(lega_teams))),
            width="stretch", hide_index=True)
    except Exception as e:
        st.caption(f"Ripartizione non disponibile: {e}")

# =========================== TAB SQUADRA IDEALE ============================

with tab_ideale:
    st.caption(
        "La rosa che **massimizza i fantapunti attesi** rispettando gli slot per "
        "ruolo e la ripartizione del budget per reparto. Il punteggio di ogni "
        "giocatore è `fantapunti_att` = presenze attese × fantavoto atteso, con "
        "il fantavoto per presenza preso dalla **rete neurale** quando le "
        "predizioni sono aggiornate. Per ogni reparto sceglie esattamente gli "
        "slot previsti spendendo al massimo la quota di budget assegnata."
    )

    c1, c2, c3 = st.columns(3)
    id_budget = c1.number_input("Budget", min_value=50, max_value=2000,
                                value=config.DEFAULT_BUDGET, step=10, key="id_budget")
    id_teams = c2.number_input("Squadre in lega", min_value=2, max_value=20,
                               value=config.DEFAULT_N_TEAMS, key="id_teams")
    cost_basis = c3.selectbox(
        "Prezzo d'acquisto", ["Mercato (quotazione riscalata)",
                              "Modello (prezzo di equilibrio)"], key="id_cost",
        help="Su quale prezzo vincolare la spesa: quello che ti aspetti di pagare "
             "davvero (mercato) o il prezzo di equilibrio del modello.")

    st.markdown("**Ripartizione del budget per reparto** (%)")
    p1, p2, p3, p4 = st.columns(4)
    pct_a = p1.number_input("Attacco %", 0, 100, 50, key="id_pa")
    pct_c = p2.number_input("Centrocampo %", 0, 100, 25, key="id_pc")
    pct_d = p3.number_input("Difesa %", 0, 100, 15, key="id_pd")
    pct_p = p4.number_input("Porta %", 0, 100, 10, key="id_pp")
    tot_pct = pct_a + pct_c + pct_d + pct_p
    if tot_pct != 100:
        st.caption(f"Le percentuali sommano a {tot_pct}%: verranno normalizzate a 100%.")

    df_id = get_listone(int(id_budget), int(id_teams))

    if "fonte" in df_id.columns and int((df_id["fonte"] == "rete neurale").sum()) == 0:
        st.info(
            "Le stime vengono dal listino, non dalla rete neurale: il file "
            "`pred_avg_seriea.xlsx` non risulta della stagione in corso. "
            "Rigeneralo dalla sezione **Dati e Training** (step 5) per usare gli "
            "output della rete neurale.", icon="ℹ️")

    split = {"A": pct_a, "C": pct_c, "D": pct_d, "P": pct_p}
    cost_col = "prezzo_mercato" if cost_basis.startswith("Mercato") else "prezzo"
    try:
        res = optimal_team.best_team(df_id, budget=int(id_budget), split=split,
                                     cost_col=cost_col)
    except Exception as e:
        st.error(f"Impossibile calcolare la squadra ideale: {e}")
        res = None

    if res is not None:
        m1, m2, m3 = st.columns(3)
        m1.metric("Fantapunti attesi rosa", f"{res['total_value']:.0f}")
        m2.metric("Crediti spesi", f"{res['total_cost']} / {res['budget']}")
        m3.metric("Residuo", res["budget"] - res["total_cost"])

        st.markdown("##### Spesa per reparto")
        st.dataframe(
            res["by_role"], width="stretch", hide_index=True,
            column_config={
                "fantapunti": st.column_config.NumberColumn("Fantapunti", format="%.0f"),
            })

        st.markdown("##### Rosa consigliata")
        roster = res["roster"]
        show = [c for c in ["nome", "ruolo", "squadra", "fascia", "quotazione",
                            "prezzo_atteso", "fantapunti_att", "fv_medio_att",
                            "presenze_att", "rischio", "fonte", "confidenza"]
                if c in roster.columns]
        st.dataframe(
            roster[show], width="stretch", hide_index=True, height=560,
            column_config={
                "quotazione": st.column_config.NumberColumn("Qt.A"),
                "prezzo_atteso": st.column_config.NumberColumn(
                    "Prezzo atteso", format="%d",
                    help="Crediti su cui è stata vincolata la spesa"),
                "fantapunti_att": st.column_config.NumberColumn("Fantapunti att.", format="%.0f"),
                "fv_medio_att": st.column_config.NumberColumn("FV medio att.", format="%.2f"),
                "presenze_att": st.column_config.NumberColumn("Pres. att.", format="%.0f"),
                "rischio": st.column_config.NumberColumn("Rischio", format="%.2f"),
            })

        st.download_button(
            "⬇️ Esporta rosa (CSV)",
            roster[show].to_csv(index=False).encode("utf-8-sig"),
            file_name="squadra_ideale.csv", mime="text/csv", key="id_dl")

# =========================== GESTIONE ASTA =================================

if "auction_name" not in st.session_state:
    st.session_state.auction_name = None


def load_or_create_auction():
    """Sidebar: selezione/creazione dell'asta."""
    st.sidebar.header("Asta")
    saved = Auction.list_saved()

    choice = st.sidebar.selectbox("Asta salvata", ["(nuova asta)"] + saved,
                                  index=(saved.index(st.session_state.auction_name) + 1
                                         if st.session_state.auction_name in saved else 0))

    if choice != "(nuova asta)":
        st.session_state.auction_name = choice
        return Auction.load(choice)

    with st.sidebar.form("nuova_asta"):
        name = st.text_input("Nome asta", value="lega2025")
        my_name = st.text_input("Il tuo nome", value="Io")
        others = st.text_area("Altri partecipanti (uno per riga)",
                              value="\n".join(f"Squadra{i}" for i in range(2, config.DEFAULT_N_TEAMS + 1)))
        budget = st.number_input("Budget", value=config.DEFAULT_BUDGET, min_value=1)
        if st.form_submit_button("Crea asta"):
            participants = [my_name] + [p.strip() for p in others.splitlines() if p.strip()]
            auction = Auction(name, participants, my_name, int(budget))
            auction.save()
            st.session_state.auction_name = name
            st.rerun()
    return None


auction = load_or_create_auction()

# =========================== TAB ASTA LIVE =================================

with tab_live:
    if auction is None:
        st.info("Crea o seleziona un'asta dalla barra laterale.")
    else:
        st.subheader(f"Asta: {auction.name}")

        df = get_listone(auction.budget, len(auction.participants))
        taken = auction.taken_names()
        available = df[~df["nome"].isin(taken)]

        col_form, col_summary = st.columns([2, 3])

        with col_form:
            st.markdown("##### Registra acquisto")
            sel_role = st.selectbox("Ruolo", ["P", "D", "C", "A"], key="live_role")
            pool = available[available["ruolo"] == sel_role]
            labels = pool.apply(
                lambda r: f"{r['nome']} ({r['squadra']}) - Qt {r['quotazione']}", axis=1)
            sel_label = st.selectbox("Giocatore", labels.to_list(), key="live_player")
            prezzo = st.number_input("Prezzo", min_value=1, value=1, key="live_price")
            buyer = st.selectbox("Compratore", auction.participants, key="live_buyer")

            if st.button("✅ Registra", type="primary"):
                row = pool.iloc[labels.to_list().index(sel_label)]
                try:
                    auction.add_purchase(row.get("id", 0), row["nome"], row["ruolo"],
                                         row["squadra"], int(prezzo), buyer)
                    st.success(f"{row['nome']} a {buyer} per {prezzo}")
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))

            if st.button("↩️ Annulla ultimo acquisto"):
                last = auction.undo_last()
                if last:
                    st.warning(f"Annullato: {last['nome']} ({last['compratore']}, "
                               f"{last['prezzo']})")
                    st.rerun()

            st.markdown("##### 🎯 I tuoi obiettivi")
            targets = st.multiselect("Giocatori obiettivo", df["nome"].to_list(),
                                     default=[t for t in auction.targets
                                              if t in df["nome"].to_list()])
            if targets != auction.targets:
                auction.targets = targets
                auction.save()

            gone = [t for t in auction.targets if t in taken]
            if gone:
                st.error("Obiettivi già assegnati: " + ", ".join(gone))

        with col_summary:
            st.markdown("##### Situazione partecipanti")
            st.dataframe(auction.summary(), width="stretch", hide_index=True)

            st.markdown("##### Ultimi acquisti")
            if auction.purchases:
                recent = pd.DataFrame(auction.purchases[::-1])
                recent = recent.rename(columns={"nome": "Giocatore", "ruolo": "R",
                                                "squadra": "Squadra", "prezzo": "Prezzo",
                                                "compratore": "Compratore"})
                st.dataframe(recent[["Giocatore", "R", "Squadra", "Prezzo", "Compratore"]],
                             width="stretch", hide_index=True, height=300)
            else:
                st.caption("Nessun acquisto registrato.")

            st.markdown("##### 🔧 Correggi / rimuovi un acquisto")
            st.caption("Se hai assegnato un giocatore alla squadra o al prezzo "
                       "sbagliato, correggilo qui (non serve che sia l'ultimo).")
            if auction.purchases:
                opts = [f"{p['nome']} → {p['compratore']} ({p['prezzo']})"
                        for p in auction.purchases]
                sel_fix = st.selectbox("Acquisto", opts, key="fix_sel")
                fixed = auction.purchases[opts.index(sel_fix)]
                fc1, fc2 = st.columns(2)
                new_buyer = fc1.selectbox(
                    "Compratore corretto", auction.participants,
                    index=auction.participants.index(fixed["compratore"])
                    if fixed["compratore"] in auction.participants else 0,
                    key="fix_buyer")
                new_price = fc2.number_input("Prezzo corretto", min_value=1,
                                             value=int(fixed["prezzo"]), key="fix_price")
                bc1, bc2 = st.columns(2)
                if bc1.button("💾 Applica", key="fix_apply"):
                    try:
                        auction.edit_purchase(fixed["nome"], new_buyer=new_buyer,
                                              new_prezzo=int(new_price))
                        st.success(f"Aggiornato: {fixed['nome']} → {new_buyer} ({new_price})")
                        st.rerun()
                    except ValueError as e:
                        st.error(str(e))
                if bc2.button("🗑️ Rimuovi", key="fix_remove"):
                    auction.remove_purchase(fixed["nome"])
                    st.warning(f"Rimosso: {fixed['nome']}")
                    st.rerun()
            else:
                st.caption("Nessun acquisto da correggere.")

# =========================== TAB SUGGERIMENTI ==============================

with tab_sugger:
    if auction is None:
        st.info("Crea o seleziona un'asta dalla barra laterale.")
    else:
        me = auction.my_name
        st.subheader(f"Suggerimenti per {me}")

        c1, c2, c3 = st.columns(3)
        c1.metric("Budget residuo", auction.remaining_budget(me))
        c2.metric("Offerta massima", auction.max_bid(me))
        c3.metric("Slot da riempire", auction.open_slots_total(me))

        df = get_listone(auction.budget, len(auction.participants))

        st.markdown("##### 📣 Chi chiamare ora")
        st.caption("Data la tua rosa e quella degli altri: i giocatori che ti "
                   "servono, che puoi permetterti al prezzo attuale, con priorità "
                   "dove hai più bisogno e meno concorrenza. I panchinari a poco "
                   "prezzo si prendono dopo.")
        n_call = st.slider("Quanti nomi", 3, 12, 5, key="call_n")
        calls = call_list(auction, df, n=int(n_call))
        if len(calls) == 0:
            st.caption("Nessuna chiamata utile: slot pieni o budget esaurito.")
        else:
            st.dataframe(
                calls, width="stretch", hide_index=True,
                column_config={
                    "prezzo_ora": st.column_config.NumberColumn(
                        "Prezzo ora", format="%d",
                        help="Prezzo di mercato riprezzato sui giocatori e crediti rimasti"),
                    "fantapunti_att": st.column_config.NumberColumn("Fantapunti att.", format="%.0f"),
                    "concorrenti": st.column_config.NumberColumn(
                        "Rivali", help="Avversari che hanno ancora bisogno di quel ruolo "
                                       "e possono spendere: meno sono, più è facile prenderlo"),
                    "obiettivo": st.column_config.CheckboxColumn("🎯"),
                })

        sugg = suggestions(auction, df)

        for role, label in [("P", "Portieri"), ("D", "Difensori"),
                            ("C", "Centrocampisti"), ("A", "Attaccanti")]:
            data = sugg[role]
            with st.expander(f"{label} — {data['slots_liberi']} slot liberi",
                             expanded=data["slots_liberi"] > 0):
                pool = data["players"]
                if len(pool) == 0:
                    st.caption("Nessun giocatore disponibile.")
                    continue
                cols = [c for c in ["nome", "squadra", "fascia", "quotazione",
                                    "prezzo_consigliato", "prezzo", "fantapunti_att",
                                    "presenze_att", "fv_medio_att", "rischio",
                                    "confidenza", "obiettivo"] if c in pool.columns]
                st.dataframe(pool[cols], width="stretch", hide_index=True,
                             column_config={
                                 "obiettivo": st.column_config.CheckboxColumn("🎯"),
                                 "prezzo_consigliato": st.column_config.NumberColumn(
                                     "Spingi fino a", format="%d",
                                     help="Prezzo ricalcolato sui giocatori ancora liberi "
                                          "e sui crediti ancora in circolazione, limitato "
                                          "dalla tua offerta massima"),
                                 "prezzo": st.column_config.NumberColumn(
                                     "Prezzo di listino", format="%.0f",
                                     help="Quanto valeva prima che l'asta cominciasse"),
                                 "fantapunti_att": st.column_config.NumberColumn(
                                     "Fantapunti att.", format="%.0f"),
                                 "presenze_att": st.column_config.NumberColumn(
                                     "Pres. att.", format="%.0f"),
                                 "fv_medio_att": st.column_config.NumberColumn(
                                     "FV medio", format="%.2f"),
                                 "rischio": st.column_config.NumberColumn(
                                     "Rischio", format="%.2f"),
                             })

        st.divider()
        st.markdown("##### 🔁 Se lo perdo, chi prendo al suo posto?")
        st.caption("Il ripiego giusto non è il prossimo in classifica ma quello con "
                   "rendimento atteso più vicino: se costa molto meno e rende quasi "
                   "uguale, rilanciare non conviene.")
        libero = df[~df["nome"].isin(auction.taken_names())]
        scelto = st.selectbox("Giocatore su cui stai rilanciando",
                              libero["nome"].to_list(), key="sugg_alt")
        if scelto:
            try:
                alt = valuation.next_best(df, scelto, taken=auction.taken_names(), n=4)
                acols = [c for c in ["nome", "ruolo", "squadra", "quotazione", "prezzo",
                                     "fantapunti_att", "confidenza"] if c in alt.columns]
                st.dataframe(alt[acols], width="stretch", hide_index=True)
            except Exception as e:
                st.caption(f"Non disponibile: {e}")

# =========================== TAB ROSE ======================================

with tab_rose:
    if auction is None:
        st.info("Crea o seleziona un'asta dalla barra laterale.")
    else:
        st.subheader("Rose dei partecipanti")
        for buyer in auction.participants:
            roster = auction.roster(buyer)
            with st.expander(f"{buyer} — {len(roster)} giocatori, "
                             f"speso {auction.spent(buyer)}", expanded=buyer == auction.my_name):
                if roster:
                    r_df = pd.DataFrame(roster)
                    r_df = r_df.sort_values("ruolo",
                                            key=lambda s: s.map({"P": 0, "D": 1, "C": 2, "A": 3}))
                    st.dataframe(r_df[["ruolo", "nome", "squadra", "prezzo"]],
                                 width="stretch", hide_index=True)
                else:
                    st.caption("Nessun acquisto.")

        if auction.purchases:
            all_df = pd.DataFrame(auction.purchases)
            st.download_button(
                "⬇️ Esporta acquisti (CSV)",
                all_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"asta_{auction.name}.csv", mime="text/csv")
