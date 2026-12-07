"""Mercati giocatore: probabilità di eventi individuali, confronto con le quote
del bookmaker, e registro delle giocate per misurare il vantaggio reale.
"""

import pandas as pd
import streamlit as st

from fantarepo.models import player_markets as PM
from fantarepo.models import registro

st.set_page_config(page_title="Mercati giocatore", page_icon="🎯", layout="wide")
st.title("🎯 Mercati giocatore")

st.caption(
    "Sull'esito 1/X/2 il mercato è già al tetto teorico e non c'è margine. Sui "
    "singoli giocatori il bookmaker è meno affilato e tu hai informazione "
    "granulare: è l'unica direzione dove un vantaggio è plausibile. Qui vedi le "
    "probabilità, le confronti con le quote e **registri le previsioni per "
    "scoprire nel tempo se il vantaggio esiste davvero**."
)

tab_giocate, tab_registro, tab_guida = st.tabs(
    ["📋 Cosa giocare", "📒 Registro e riscontro", "📖 Come funziona"])

# =========================== COSA GIOCARE ==================================

with tab_giocate:
    if not PM.disponibile():
        st.error("Modelli dei mercati non allenati. Allenali con "
                 "`python -m fantarepo.models.player_markets`.")
        st.stop()

    def _prossima_giornata() -> int:
        """La prima non ancora giocata, dai risultati nel calendario."""
        try:
            from fantarepo.datasets.calendar import load_calendar_results
            g = load_calendar_results()
            return int(g["Wk"].max()) + 1 if len(g) else 1
        except Exception:
            return 1

    prossima = _prossima_giornata()

    c1, c2, c3 = st.columns([1, 2, 1])
    md = c1.number_input("Giornata", 1, 38, min(prossima, 38), key="mg_md",
                         help=f"La prossima da giocare è la {prossima}")
    mercato = c2.selectbox(
        "Mercato", list(PM.MERCATI),
        format_func=lambda k: PM.MERCATI[k]["etichetta"], key="mg_mkt")
    n_mostra = c3.number_input("Quanti giocatori", 5, 60, 20, key="mg_n")

    if st.button("🔮 Calcola probabilità", type="primary", key="mg_calc"):
        with st.spinner("Valuto tutti i giocatori della giornata..."):
            try:
                st.session_state["mg_pred"] = PM.predict_matchday(
                    int(md), log=lambda *a: None)
                st.session_state["mg_pred_md"] = int(md)
            except Exception as e:
                st.error(f"Impossibile calcolare: {e}")

    pred = st.session_state.get("mg_pred")
    if pred is None or len(pred) == 0:
        st.info("Premi **Calcola probabilità** per vedere i candidati della giornata.")
    else:
        if st.session_state.get("mg_pred_md") != int(md):
            st.warning(f"Le previsioni mostrate sono della giornata "
                       f"{st.session_state.get('mg_pred_md')}: ricalcola.", icon="⚠️")

        pcol, qcol = f"prob_{mercato}", f"equa_{mercato}"
        vista = (pred.sort_values(pcol, ascending=False)
                 .head(int(n_mostra)).copy())
        st.caption(f"**{PM.MERCATI[mercato]['etichetta']}** — i {len(vista)} "
                   "giocatori più probabili della giornata.")

        # --- tracciamento virtuale: previsioni senza quote ---
        st.markdown("##### 🧪 Traccia le previsioni (senza scommettere)")
        st.caption(
            "Registra le previsioni così come sono, **senza quote e senza soldi**. "
            "Serve a verificare nel tempo se il modello è calibrato: quando dice "
            "25%, succede il 25%? È il modo più sensato di partire."
        )
        cv1, cv2 = st.columns([1, 3])
        n_virt = cv1.number_input("Quante", 1, 50, 10, key="mg_nvirt")
        with cv2:
            st.write("")
            if st.button(f"🧪 Traccia le prime {int(n_virt)}", key="mg_virt"):
                righe = vista.head(int(n_virt)).rename(
                    columns={pcol: "prob_modello"})[
                    ["giornata", "giocatore", "squadra", "avversario", "prob_modello"]]
                righe["mercato"] = mercato
                registro.aggiungi(righe, puntata=0.0)
                st.success(f"{int(n_virt)} previsioni tracciate su "
                           f"«{PM.MERCATI[mercato]['etichetta']}».")

        st.divider()

        # --- confronto con le quote del bookmaker ---
        st.markdown("##### Inserisci le quote del bookmaker")
        st.caption(
            "Scrivi in **quota book** la quota offerta. Lascia 0 dove non ti "
            "interessa. Il **valore** è il guadagno atteso per euro puntato: "
            "sopra zero la quota paga più di quanto il rischio meriti."
        )
        puntata = st.number_input("Puntata per giocata (€)", 1.0, 500.0, 10.0, 1.0,
                                  key="mg_stake")

        tabella = vista[["giocatore", "ruolo", "squadra", "avversario", "casa",
                         pcol, qcol]].copy()
        tabella.columns = ["giocatore", "ruolo", "squadra", "avversario", "casa",
                           "probabilità", "quota equa"]
        tabella["quota book"] = 0.0

        edit = st.data_editor(
            tabella, hide_index=True, width="stretch", height=430, key="mg_edit",
            disabled=["giocatore", "ruolo", "squadra", "avversario", "casa",
                      "probabilità", "quota equa"],
            column_config={
                "probabilità": st.column_config.NumberColumn(format="percent"),
                "quota equa": st.column_config.NumberColumn(format="%.2f"),
                "quota book": st.column_config.NumberColumn(format="%.2f"),
            })

        scelte = edit[edit["quota book"] > 1.0].copy()
        if len(scelte) == 0:
            st.caption("Inserisci almeno una quota per vedere il valore.")
        else:
            scelte["valore"] = scelte["probabilità"] * scelte["quota book"] - 1
            scelte = scelte.sort_values("valore", ascending=False)
            st.dataframe(
                scelte[["giocatore", "squadra", "avversario", "probabilità",
                        "quota equa", "quota book", "valore"]],
                hide_index=True, width="stretch",
                column_config={
                    "probabilità": st.column_config.NumberColumn(format="percent"),
                    "quota equa": st.column_config.NumberColumn(format="%.2f"),
                    "quota book": st.column_config.NumberColumn(format="%.2f"),
                    "valore": st.column_config.NumberColumn(
                        format="percent", help="Guadagno atteso per euro puntato"),
                })

            buone = scelte[scelte["valore"] > 0]
            c1, c2 = st.columns(2)
            c1.metric("Con valore positivo", f"{len(buone)} su {len(scelte)}")
            if len(buone):
                c2.metric("Valore medio", f"{100*buone['valore'].mean():.1f}%")

            solo_valore = st.checkbox("Registra solo quelle con valore positivo",
                                      value=True, key="mg_only")
            da_reg = buone if solo_valore else scelte
            if st.button(f"📒 Registra {len(da_reg)} giocate", key="mg_save",
                         disabled=len(da_reg) == 0):
                righe = da_reg.rename(columns={"probabilità": "prob_modello",
                                               "quota book": "quota"})[
                    ["giocatore", "squadra", "avversario", "prob_modello", "quota"]]
                righe["giornata"] = int(md)
                righe["mercato"] = mercato
                registro.aggiungi(righe, puntata=float(puntata))
                st.success(f"{len(da_reg)} giocate registrate.")

# =========================== REGISTRO ======================================

with tab_registro:
    st.markdown(
        "Qui si misura se il vantaggio è reale. Le previsioni vengono salvate "
        "con la probabilità del momento; a giornata conclusa si verificano "
        "contro i voti usciti."
    )

    c1, c2 = st.columns([1, 3])
    if c1.button("🔄 Verifica giocate aperte", type="primary", key="mg_ver"):
        with st.spinner("Controllo i voti..."):
            registro.verifica(log=lambda *a: None)
        st.rerun()
    c2.caption("Serve che i voti della giornata siano già stati scaricati e il "
               "dataset ricostruito (sezione Dati e Training).")

    d = registro.carica()
    if d.empty:
        st.info("Nessuna previsione registrata. Vai al tab **Cosa giocare**.")
    else:
        mercati_reg = ["(tutti)"] + sorted(d["mercato"].dropna().unique().tolist())
        filtro = st.selectbox("Mercato", mercati_reg, key="mg_filtro")
        dv = d if filtro == "(tutti)" else d[d["mercato"] == filtro]

        r = registro.riepilogo(dv)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Previsioni", r["giocate"],
                  help=f"{r['aperte']} ancora da verificare")
        if r["verificate"]:
            c2.metric("Azzeccate", f"{r['azzeccate']}/{r['verificate']} "
                                   f"({r['% azzeccate']}%)")
            c3.metric("Prevedevi in media", f"{r['prob_media_prevista']}%",
                      help="Se somiglia alla percentuale azzeccata, sei calibrato")
            if r.get("con_quota"):
                c4.metric("ROI", f"{r['ROI %']:+.2f}%",
                          help=f"su {r['con_quota']} giocate con quota annotata, "
                               f"saldo {r['saldo']:+.2f} €")
            else:
                c4.metric("ROI", "—", help="Nessuna quota annotata: "
                                           "tracciamento solo virtuale")

            st.markdown("##### Il modello dice il vero?")
            st.caption("Se le due colonne si somigliano il modello è calibrato: "
                       "è la condizione per poter confrontare le sue probabilità "
                       "con una quota.")
            cal = registro.calibrazione(dv)
            if len(cal):
                st.dataframe(cal, hide_index=True, width="stretch")
            else:
                st.caption("Servono più giocate verificate per la calibrazione.")
        else:
            st.info("Nessuna previsione ancora verificata: premi **Verifica** "
                    "dopo che la giornata è stata giocata e i voti scaricati.")

        st.markdown("##### Tutte le previsioni")
        st.dataframe(dv.sort_values(["giornata", "giocatore"],
                                    ascending=[False, True]),
                     hide_index=True, width="stretch", height=320)
        st.download_button("⬇️ Esporta registro (CSV)",
                           d.to_csv(index=False).encode("utf-8-sig"),
                           file_name="registro_giocate.csv", mime="text/csv")

# =========================== GUIDA =========================================

with tab_guida:
    st.markdown("""
### Come funzionano le scommesse (le regole)

**Ogni scommessa è indipendente.** Punti 10 € su "Lautaro segna": se segna
incassi 10 × quota, se non segna perdi quei 10 € e basta. Sbagliarne tante non
ti fa perdere *di più* di quanto hai puntato su ciascuna: **non esiste un
meccanismo che ti penalizza oltre le singole puntate**. Puoi giocare su quanti
eventi vuoi.

**Singola e multipla — la differenza che conta.**

| | Come funziona | Il problema |
|---|---|---|
| **Singola** | Una scommessa, un evento | Rischio limitato a quella puntata |
| **Multipla** | Più eventi insieme, quote moltiplicate | **Basta un errore e perdi tutto** |

Nella multipla si moltiplica anche il margine del banco: se su ogni evento
trattiene il 10%, su una multipla da 4 ne trattiene circa il **35%**.
Matematicamente è la strada più veloce per perdere. **Gioca singole.**

**Punta sempre la stessa cifra.** Se raddoppi dopo una perdita, un risultato
negativo diventa un disastro e uno positivo non ti dice nulla sul modello.

### Cosa vuol dire "valore"

Non conta indovinare: conta **indovinare più spesso di quanto la quota implichi**.

Una quota di 4.00 implica che l'evento accada il 25% delle volte (1 ÷ 4.00). Se
il modello dice 33%, il valore è 0.33 × 4.00 − 1 = **+32%**. Al contrario, puoi
azzeccare il 70% delle giocate e perdere: è esattamente quello che è successo
nel backtest sull'1/X/2, dove con il 67% di successi il saldo era negativo.

### I quattro mercati e quanto valgono davvero

Questi numeri **non vengono da un backtest**: vengono dal campo. Sono le prime
5 giornate del 2026-27 (958 giocatore-partita realmente giocate), previste dal
modello e poi confrontate con quello che è successo.

| Mercato | Accade | AUC misurata | Calibrazione |
|---|---|---|---|
| Segna almeno un gol | 9.1% | **0.719** | ottima |
| Segna o serve un assist | 15.4% | **0.695** | ottima, leggermente prudente |
| Prende un cartellino | 9.8% | 0.644 | **sovrastima** |
| Serve almeno un assist | 6.9% | 0.601 | discreta |

L'AUC dice se il modello sa ordinare: 0.5 è il caso, 1.0 la perfezione. La
calibrazione dice se i numeri sono onesti, ed è **quella che conta per
scommettere**: una quota si confronta con una probabilità solo se quella
probabilità è vera.

**Come si comportano in cima alla lista**, che è come li useresti:

| Mercato | Primi 10 | Primi 25 |
|---|---|---|
| Segna | 60% reale (35% annunciato) | 44% reale (30%) |
| Gol o assist | 80% reale (43% annunciato) | 52% reale (37%) |
| Cartellino | 10% reale (30% annunciato) | 24% reale (27%) |

Su gol e gol-o-assist il modello è **prudente**: succede più di quanto dica.
Sul cartellino no, promette più di quanto mantenga: trattalo con diffidenza.

⚠️ Sono 5 giornate, non una stagione. Bastano a dire che il modello ordina i
giocatori meglio del caso, **non** a dire che batte il bookmaker. Per quello
serve il registro.

### Perché questi numeri sono più bassi di prima (e più affidabili)

La prima versione dichiarava AUC 0.802 sul marcatore. Era un'illusione: tra le
feature c'era `goals.1`, i gol *stagionali* del giocatore — che includono il gol
della partita da prevedere. Il modello leggeva la risposta invece di prevederla.
Quella colonna da sola faceva 0.776 di AUC.

Tolte le sei colonne che contenevano il bersaglio, l'AUC dichiarata è scesa ma
quella **reale sul campo è salita**, da 0.606 a 0.719. Un modello onesto vale
più di uno che si autoinganna.

### Perché il registro prima dei soldi

Sui mercati giocatore non esistono archivi gratuiti di quote passate, quindi
**non si può fare un backtest economico**. L'unico modo onesto è registrare in
avanti e verificare. In 200-300 osservazioni si capisce se il vantaggio è reale.

Puoi tenere il registro **senza puntare un euro**: è il modo più intelligente di
scoprirlo.

⚠️ Resta un residuo di *look-ahead*: anche le altre feature sono aggregati di
fine stagione. Il calcio è in larga parte imprevedibile e nessun modello elimina
il rischio di perdere.
""")
