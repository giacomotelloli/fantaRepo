"""Documentazione viva: da dove vengono i dati e quale modello risponde a cosa.

Le parti di stato (file presenti, numero di feature, stagioni di training) sono
calcolate al momento, così la pagina non invecchia insieme al codice.
"""

import datetime

import pandas as pd
import streamlit as st

from fantarepo import config
from fantarepo.models import features as F

st.set_page_config(page_title="Documentazione", page_icon="📚", layout="wide")
st.title("📚 Come funziona: dati e modelli")

st.caption(
    "Da dove arrivano i dati, come vengono trasformati, e quale modello risponde "
    "a quale domanda. Le tabelle di stato in fondo leggono il disco: mostrano la "
    "situazione reale, non quella di progetto."
)

# ============================ 1. IL FLUSSO =================================

st.header("1️⃣ Il flusso dei dati")

st.graphviz_chart(
    r"""
digraph {
    rankdir=LR;
    node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];

    subgraph cluster_fonti {
        label="FONTI ESTERNE"; style=dashed; color=gray;
        FC [label="fantacalcio.it\nlistone - calendario+risultati - voti", fillcolor="#dbeafe"];
        FB [label="FBref\nstatistiche giocatori e squadre", fillcolor="#dbeafe"];
        FD [label="football-data.co.uk\nrisultati, tiri, quote dal 2005", fillcolor="#dbeafe"];
    }

    subgraph cluster_mid {
        label="INTERMEDI (data/mid_outputs)"; style=dashed; color=gray;
        PV [label="players_votes\nvoti per giornata", fillcolor="#fef3c7"];
        PS [label="players_stats\nlistone + stat FBref", fillcolor="#fef3c7"];
        TD [label="team_data\nstat di squadra", fillcolor="#fef3c7"];
        DB [label="database_entries (+gk)\nuna riga per giocatore-partita", fillcolor="#fde68a"];
    }

    subgraph cluster_mod {
        label="MODELLI"; style=dashed; color=gray;
        NN [label="Rete neurale voti\nmovimento + portieri", fillcolor="#dcfce7"];
        FM [label="Esito 1/X/2\nDixon-Coles pesato nel tempo", fillcolor="#dcfce7"];
        AU [label="Valore d'asta\nproiezione + VORP", fillcolor="#dcfce7"];
    }

    subgraph cluster_out {
        label="COSA VEDI"; style=dashed; color=gray;
        P1 [label="Voti attesi\ne distribuzioni", fillcolor="#e9d5ff"];
        P2 [label="Probabilita 1/X/2", fillcolor="#e9d5ff"];
        P3 [label="Listone, prezzi,\nSquadra ideale, Asta live", fillcolor="#e9d5ff"];
    }

    FC -> PV; FC -> PS; FB -> PS; FB -> TD;
    PV -> DB; PS -> DB; TD -> DB;
    DB -> NN [label=" training"];
    PS -> NN [label=" predizione"]; TD -> NN;
    FD -> FM [label=" gol + tiri in porta"]; FD -> P2 [label=" quote (confronto)"];
    NN -> P1; NN -> AU; FC -> AU [label=" listone"];
    FM -> P2; AU -> P3;
}
"""
)

st.markdown(
    "**In una riga:** il *listone* dice **chi** esiste, FBref dice **quanto rende** "
    "ogni giocatore, i *voti* dicono **com'è andata**. Incrociandoli si ottiene una "
    "riga per giocatore-partita: è su quelle righe che la rete impara."
)

# ============================ 2. LE FONTI ==================================

st.header("2️⃣ Le fonti esterne")

st.dataframe(pd.DataFrame([
    {"Fonte": "fantacalcio.it — listone",
     "Cosa dà": "giocatori quotati, ruolo, squadra, quotazione",
     "Serve a": "definire CHI esiste (l'universo dei giocatori) e i prezzi d'asta",
     "Dove si aggiorna": "Dati e Training → 📋 Scarica listone"},
    {"Fonte": "fantacalcio.it — calendario",
     "Cosa dà": "chi gioca contro chi, e il risultato delle partite giocate",
     "Serve a": "prevedere i voti sulle partite giuste e alimentare i rating 1/X/2",
     "Dove si aggiorna": "Dati e Training → 📋 (stesso riquadro)"},
    {"Fonte": "fantacalcio.it — voti",
     "Cosa dà": "voto e bonus/malus di ogni giocatore, giornata per giornata",
     "Serve a": "è la RISPOSTA che la rete impara a prevedere",
     "Dove si aggiorna": "Dati e Training → step 1"},
    {"Fonte": "FBref — giocatori e squadre",
     "Cosa dà": "statistiche di rendimento (presenze, tiri, falli, possesso…)",
     "Serve a": "sono le DOMANDE: le feature in ingresso alla rete",
     "Dove si aggiorna": "Dati e Training → step 2"},
]), width="stretch", hide_index=True)

st.info(
    "**Nota sui dati FBref.** Dalla stagione 2025-26 FBref ha smesso di fornire "
    "buona parte delle statistiche avanzate della Serie A: prima xG, contrasti "
    "aerei e azioni progressive (colonne sparite), poi interi blocchi *passing*, "
    "*possession* e *portiere avanzato* con le celle vuote. Quelle feature sono "
    "state rimosse dai modelli: restavano sempre a zero e — peggio — creavano un "
    "disallineamento, perché le stagioni vecchie le avevano valorizzate mentre la "
    "nuova no. I modelli oggi usano solo ciò che i dati sanno ancora dare.",
    icon="⚠️")

# ============================ 3. GLI INTERMEDI =============================

st.header("3️⃣ Gli intermedi")

st.markdown(
    "Sono i file che il codice costruisce dai dati grezzi. Stanno in "
    "`data/mid_outputs/`, con una cartella `seasonXXXX/` per ogni stagione."
)

st.dataframe(pd.DataFrame([
    {"File": "players_votes.xlsx", "Cos'è": "i voti trasformati in tabella (una riga per giocatore-giornata)"},
    {"File": "players_stats.xlsx", "Cos'è": "il listone con innestate le statistiche FBref di ogni giocatore"},
    {"File": "team_data.xlsx", "Cos'è": "statistiche di squadra, sia prodotte sia subite"},
    {"File": "database_entries.xlsx", "Cos'è": "il dataset di training: voto reale + tutte le feature, per ogni giocatore-partita"},
    {"File": "database_entries_gk.xlsx", "Cos'è": "lo stesso, per i portieri (feature e uscite diverse)"},
]), width="stretch", hide_index=True)

st.caption(
    "Le statistiche entrano **come erano prima della partita**: media e deviazione "
    "del voto sono ricalcolate sui soli voti precedenti a ogni giornata. Senza "
    "questa accortezza il modello leggerebbe la risposta invece di dedurla, e "
    "sembrerebbe bravissimo in laboratorio e mediocre sul campo."
)

# ============================ 4. I MODELLI =================================

st.header("4️⃣ I modelli, per casistica")

st.dataframe(pd.DataFrame([
    {"Domanda": "Quanto prenderà questo giocatore in questa partita?",
     "Modello": "Rete neurale bayesiana (movimento)",
     "Mangia": "stat giocatore + squadra + avversaria + casa/fuori + ruolo",
     "Restituisce": "la DISTRIBUZIONE di voto e fantavoto, non un numero"},
    {"Domanda": "E il portiere? Terrà la porta inviolata?",
     "Modello": "Rete neurale bayesiana (portieri)",
     "Mangia": "stat portiere + squadra + avversaria + casa/fuori",
     "Restituisce": "distribuzioni di voto e fantavoto + probabilità di clean sheet"},
    {"Domanda": "Come finisce la partita (1/X/2)?",
     "Modello": "Dixon-Coles a massima verosimiglianza, pesato nel tempo",
     "Mangia": "gol e tiri in porta delle ultime stagioni (football-data)",
     "Restituisce": "probabilità 1/X/2, gol attesi, risultato più probabile, forza delle squadre"},
    {"Domanda": "Come finisce la partita — modelli precedenti",
     "Modello": "Rating di forma o aggregati + doppio Poisson",
     "Mangia": "risultati della stagione in corso o statistiche di fine periodo",
     "Restituisce": "come sopra; restano per confronto, sono meno accurati"},
    {"Domanda": "Quanto rende in tutta la stagione?",
     "Modello": "Proiezione (rete neurale + curva calibrata sul listino)",
     "Mangia": "listone + predizione media della rete + storico",
     "Restituisce": "presenze attese, fantavoto medio, fantapunti attesi"},
    {"Domanda": "Quanto posso pagarlo all'asta?",
     "Modello": "VORP — valore sopra il sostituto",
     "Mangia": "fantapunti attesi + regole di lega (budget, squadre, slot)",
     "Restituisce": "prezzo di equilibrio, banda min/max, fasce di valore"},
    {"Domanda": "Qual è la rosa migliore che posso comprare?",
     "Modello": "Knapsack per reparto",
     "Mangia": "listone valorizzato + ripartizione budget (50/25/15/10)",
     "Restituisce": "la rosa che massimizza i fantapunti dentro il budget"},
    {"Domanda": "Chi chiamo adesso all'asta?",
     "Modello": "Riprezzo live + priorità",
     "Mangia": "la tua rosa, quelle degli altri, crediti e slot rimasti",
     "Restituisce": "lista di nomi con prezzo attuale e concorrenza"},
]), width="stretch", hide_index=True, height=330)

with st.expander("🧠 Perché la rete prevede una *distribuzione* e non un numero"):
    st.markdown("""
Un modello normale risponde *"prenderà 6.4"*. Ma il fantacalcio non funziona
così: lo stesso giocatore, nella stessa partita, può fare 5 senza infamia o 11
con doppietta. Un numero solo butta via proprio l'informazione che serve.

Per questo la rete non restituisce un valore ma i **quattro parametri di una
distribuzione** (famiglia *SinhArcsinh*):

| Parametro | Cosa governa |
|---|---|
| `loc` | dove sta il centro |
| `scale` | quanto è larga — cioè il rischio |
| `skewness` | l'asimmetria: gli attaccanti hanno una coda lunga verso l'alto |
| `tailweight` | quanto sono spesse le code, cioè gli eventi estremi |

Da qui leggi non solo la media, ma **quanto è probabile un 8+** e quanto è
rischioso un giocatore. È anche ciò che permette di sommare i giocatori per
stimare i gol di squadra.

L'allenamento non minimizza l'errore quadratico ma la **log-verosimiglianza**:
la rete è premiata quando la distribuzione che propone rende plausibile il voto
realmente accaduto.
""")

with st.expander("⚽ Come si passa dai dati alle probabilità 1/X/2"):
    st.markdown("""
1. **Dati**: tutte le partite di Serie A dal 2005-06 (football-data.co.uk), con gol,
   tiri in porta e quote di chiusura.
2. **Stima**: ogni squadra ha un attacco e una difesa, più un vantaggio casa unico,
   stimati a **massima verosimiglianza** sulle partite delle ultime tre stagioni.
   Una partita di 270 giorni fa pesa la metà di una di ieri: i rating non ripartono
   da zero ad agosto.
3. **Tiri in porta al posto dell'xG**: il modello impara da 60% gol e 40% tiri in
   porta (× la conversione media), che sono meno casuali dei gol.
4. **Neopromosse** sotto la media finché non giocano; **correzione Dixon-Coles** sui
   punteggi bassi (0-0, 1-0, 0-1, 1-1).
5. **Gol attesi**: `log λ_casa = μ + casa + attacco(casa) − difesa(ospite)`. Poi la
   matrice dei punteggi: **1** sotto la diagonale, **X** la diagonale, **2** sopra.

Verificato su 2.760 partite mai usate per scegliere i parametri (2019-20 → 2026-27):
RPS 0,195 contro 0,204 del modello precedente e 0,191 delle quote di chiusura. Il tab
🎯 Backtest della pagina Previsioni rifà il confronto.
""")

with st.expander("💰 Come nasce il prezzo d'asta (VORP)"):
    st.markdown("""
Il problema dell'asta non è *"quanto è forte"* ma *"quanto posso pagarlo senza
perderci"*. La risposta dipende dalla lega.

1. Il confronto giusto non è con l'ultimo giocatore comprato ma con l'ultimo
   **schierato**: in rosa ci sono 3 portieri, ma ogni domenica ne gioca uno.
2. Il valore di un giocatore è quanto rende **in più del sostituto** del suo
   ruolo.
3. I crediti della lega si distribuiscono in proporzione a quel surplus.

Il totale somma esattamente al budget della lega: se tutti giocassero secondo il
modello, i prezzi sarebbero quelli. Durante l'asta i prezzi vengono **riprezzati
live** sui giocatori ancora liberi e sui crediti ancora in circolazione.
""")

# ============================ 5. STATO ATTUALE =============================

st.header("5️⃣ Stato attuale (letto dal disco)")

c1, c2, c3 = st.columns(3)
c1.metric("Feature giocatori di movimento",
          len(F.features_abs) + len(F.features_rel))
c2.metric("Feature portieri",
          len(F.features_abs_gk) + len(F.features_rel_gk_predict))
c3.metric("Stagione corrente", config.CURRENT_SEASON)


def _n_cols(path):
    try:
        return pd.read_excel(path, index_col=0, nrows=1).shape[1]
    except Exception:
        return None


st.markdown("##### Stagioni disponibili per il training")
season_dirs = sorted(config.MID_DIR.glob("season*"))
usate = set(season_dirs[-3:])
rows = []
for d in season_dirs:
    f, f_gk = d / "database_entries.xlsx", d / "database_entries_gk.xlsx"
    rows.append({
        "cartella": d.name,
        "colonne movimento": _n_cols(f) if f.exists() else None,
        "colonne portieri": _n_cols(f_gk) if f_gk.exists() else None,
        "usata per allenare": "sì" if d in usate else "no",
    })
if rows:
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption(
        "Si allena sulle **ultime 3** stagioni: i dati recenti descrivono meglio "
        "le rose e il gioco di oggi. Tutte le stagioni usate devono avere lo "
        "stesso numero di colonne — se una differisce viene scartata, perché "
        "significa che è stata costruita con un set di feature diverso."
    )
else:
    st.info("Nessuna stagione costruita: vedi la sezione Dati e Training.")

st.markdown("##### File chiave")
rows = []
for label, path in [
    ("Listone (quotazioni)", config.QUOTAZIONI_FILE),
    ("Calendario + risultati", config.CALENDAR_FILE),
    ("Statistiche giocatori", config.MID_DIR / "players_stats.xlsx"),
    ("Statistiche squadre", config.MID_DIR / "team_data.xlsx"),
    ("Pesi rete movimento", config.SAVES_DIR / "modelb.index"),
    ("Pesi rete portieri", config.SAVES_DIR / "modelb_gk.index"),
    ("Predizioni per l'asta", config.PRED_AVG_FILE),
]:
    ok = path.exists()
    rows.append({
        "file": label,
        "presente": "sì" if ok else "NO",
        "aggiornato": (datetime.datetime.fromtimestamp(path.stat().st_mtime)
                       .strftime("%d/%m/%Y %H:%M") if ok else "—"),
    })
st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

# ============================ 6. LIMITI ====================================

st.header("6️⃣ Cosa i modelli NON sanno")

st.markdown("""
Vale la pena saperlo prima di fidarsi di un numero.

- **Infortuni, squalifiche, turnover.** Nessun modello li vede. Le probabili
  formazioni aiutano, ma vanno scaricate a parte.
- **Il mercato estivo.** A inizio stagione un giocatore porta con sé le
  statistiche dell'anno prima, spesso con un'altra maglia.
- **Le neopromosse.** Per l'esito partita partono sotto la media finché non
  giocano; per i voti servono le statistiche del campionato di provenienza
  (riquadro 🌍 Nuovi arrivi).
- **La singola partita resta imprevedibile.** Un'accuratezza del 54% sull'1/X/2
  batte nettamente il "sempre 1" (~41%) ed è vicina a quella delle quote di
  chiusura (55%), ma il calcio non si lascia
  ridurre a una formula: i modelli spostano le probabilità a tuo favore, non
  danno certezze.
""")
