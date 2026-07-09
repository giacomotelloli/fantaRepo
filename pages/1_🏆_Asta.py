"""Sezione Asta: listone, asta live e suggerimenti d'acquisto."""

import pandas as pd
import streamlit as st

from fantarepo import config
from fantarepo.auction import listone as listone_mod
from fantarepo.auction.state import Auction, suggestions

st.set_page_config(page_title="Asta", page_icon="🏆", layout="wide")
st.title("🏆 Asta Fantacalcio")


@st.cache_data(show_spinner="Carico il listone...")
def get_listone() -> pd.DataFrame:
    return listone_mod.build_listone(log=lambda *a: None)


tab_listone, tab_live, tab_sugger, tab_rose = st.tabs(
    ["📋 Listone", "🔨 Asta live", "💡 Suggerimenti", "👥 Rose"])

# =========================== TAB LISTONE ===================================

with tab_listone:
    col_a, col_b = st.columns([4, 1])
    with col_b:
        if st.button("♻️ Ricalcola statistiche storiche",
                     help="Rilegge tutti i file voti delle stagioni passate (lento)"):
            with st.spinner("Ricalcolo statistiche storiche..."):
                listone_mod.build_historical_cache(log=lambda *a: None)
            get_listone.clear()
            st.rerun()

    df = get_listone()

    with col_a:
        c1, c2, c3, c4 = st.columns(4)
        ruoli = c1.multiselect("Ruolo", ["P", "D", "C", "A"], default=[])
        squadre = c2.multiselect("Squadra", sorted(df["squadra"].unique()), default=[])
        quot_max = c3.number_input("Quotazione max", min_value=0, value=0,
                                   help="0 = nessun limite")
        cerca = c4.text_input("Cerca giocatore")

    filtered = df.copy()
    if ruoli:
        filtered = filtered[filtered["ruolo"].isin(ruoli)]
    if squadre:
        filtered = filtered[filtered["squadra"].isin(squadre)]
    if quot_max > 0:
        filtered = filtered[filtered["quotazione"] <= quot_max]
    if cerca:
        filtered = filtered[filtered["nome"].str.contains(cerca, case=False, na=False)]

    st.caption(f"{len(filtered)} giocatori — fv = fantavoto. Le colonne *_pred vengono "
               "dalla rete neurale, fv_mean/fv_std dalle stagioni storiche.")

    show_cols = ["nome", "ruolo", "squadra", "quotazione", "fvm",
                 "presenze", "vote_mean", "fv_mean", "fv_std", "fv_mean_last",
                 "mv_pred", "fv_pred", "cs_pred", "fv_atteso",
                 "fv_per_credito", "fv_storico_per_credito"]
    st.dataframe(
        filtered[show_cols].sort_values("fv_atteso", ascending=False),
        width="stretch", height=560, hide_index=True,
        column_config={
            "quotazione": st.column_config.NumberColumn("Qt.A"),
            "fv_per_credito": st.column_config.NumberColumn("FV/credito", format="%.3f"),
            "fv_storico_per_credito": st.column_config.NumberColumn("FVstorico/credito",
                                                                    format="%.3f"),
        })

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

        df = get_listone()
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
                    auction.add_purchase(row["id"], row["nome"], row["ruolo"],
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

        df = get_listone()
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
                show = pool[["nome", "squadra", "quotazione", "fv_atteso", "fv_mean",
                             "fv_std", "fv_per_credito", "prezzo_consigliato", "obiettivo"]]
                st.dataframe(show, width="stretch", hide_index=True,
                             column_config={
                                 "obiettivo": st.column_config.CheckboxColumn("🎯"),
                                 "prezzo_consigliato": st.column_config.NumberColumn("Prezzo cons."),
                             })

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
