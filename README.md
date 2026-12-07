# fantaRepo — Fanta Football Companion

Applicativo **Streamlit** per il fantacalcio e per le previsioni sulla Serie A.

Tre cose in un solo progetto:

1. **Asta** — listone arricchito (quotazioni + storico fantavoto + predizioni della rete neurale) e gestione dell'asta live con budget, slot e suggerimenti.
2. **Previsioni Serie A** — probabilità **1 / X / 2** delle partite reali con un modello Dixon-Coles su gol e tiri in porta, verificato su partite mai viste contro le quote di chiusura dei bookmaker.
3. **Dati e Training** — la pipeline che scarica i dati, costruisce i dataset e riallena le reti neurali bayesiane che stimano voto e fantavoto di ogni giocatore.

Il cuore modellistico (reti neurali sui voti) è il porting dei notebook del progetto *fantabeto*; qui è stato impacchettato in moduli riusabili e in una UI.

---

## Indice

- [Avvio rapido](#avvio-rapido)
- [Architettura](#architettura)
- [Le tre sezioni dell'app](#le-tre-sezioni-dellapp)
- [Pipeline dati](#pipeline-dati)
- [I modelli](#i-modelli)
- [Forecast Zoo](#forecast-zoo)
- [Formato dei file](#formato-dei-file)
- [Configurazione](#configurazione)
- [Uso da riga di comando](#uso-da-riga-di-comando)
- [Note operative e limiti noti](#note-operative-e-limiti-noti)

---

## Avvio rapido

Prima installazione (Python **3.10** consigliato, per compatibilità con TensorFlow/TFP):

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
copy .env.example .env           # poi compila le credenziali
```

Avvio:

```bash
.venv\Scripts\activate
streamlit run app.py
```

La home mostra un **pannello di stato dei dati**: per ogni file chiave (quotazioni, calendario, statistiche FBref, dataset intermedi, pesi delle reti) indica se è presente e a quando risale.

> **TensorFlow è opzionale.** Asta e Previsioni Serie A funzionano senza. Serve solo per riallenare le reti e generare i file di predizione dei voti:
> ```bash
> pip install tensorflow-cpu==2.20.* tensorflow-probability==0.25.* tf-keras
> ```
> Le distribuzioni prodotte dalle reti (SinhArcsinh) sono ricostruite in puro NumPy da `fantarepo/models/distributions.py`, quindi la *lettura* delle predizioni non richiede TF.

---

## Architettura

```
app.py                       home Streamlit + stato dei dati
pages/
  1_🏆_Asta.py               listone, asta live, suggerimenti, rose
  2_📈_Previsioni_Serie_A.py giornata, partita singola, backtest, voti attesi
  3_🔄_Dati_e_Training.py    pipeline in 5 step con log a schermo

fantarepo/
  config.py                  percorsi, stagioni, regole di lega, pesi bonus/malus
  scraping/
    fbref.py                 statistiche giocatori/squadre + calendario e risultati
    fantavoti.py             download voti da fantacalcio.it (Selenium)
    probabili.py             probabili formazioni e ballottaggi
  datasets/
    football_data.py         risultati, tiri e quote dal 2005-06 (football-data.co.uk)
    calendar.py              parsing calendario Serie A
    votes.py                 dataset voti per giornata + statistiche storiche fantavoto
    players.py               merge listone Fantacalcio ↔ FBref + rework multi-stagione
    player_match.py          dataset giocatore-partita (input delle reti)
  models/
    features.py              liste ordinate delle feature (NON riordinare)
    nn_votes.py              reti bayesiane su voto/fantavoto: training e predizione
    dixon_coles.py           modello 1/X/2 (Dixon-Coles pesato nel tempo) — quello in uso
    confronto.py             confronto sulle stesse partite: Dixon-Coles, modello precedente, mercato
    registro_1x2.py          registro in avanti: previsioni prima del fischio, esiti dopo, probabili archiviate
    match_outcome.py         modello 1/X/2 precedente, su aggregati di stagione
    backtest.py              modello precedente a rating + backtest walk-forward + grid search
    distributions.py         SinhArcsinh in NumPy (senza TensorFlow)
  auction/
    listone.py               costruzione del listone d'asta
    state.py                 stato asta live (partecipanti, acquisti, budget, obiettivi)
  zoo/                       Forecast Zoo: più previsori, registrati nel tempo e misurati
    signals.py               catalogo dei segnali e regole di punteggio
    forecasters.py           i previsori (Dixon-Coles, mercato, climatologia), dal vivo e ricostruiti
    scoring.py               previsione valida, punteggi, classifiche
    store.py                 TimescaleDB/PostgreSQL + coda locale
    schema.sql               schema del database
    measure.py               misura dei segnali di partita e di giocatore
    export.py                JSON per il sito e caricamento via FTP
    pipeline.py              riga di comando: init, run, pubblica, backfill, stato, segnali, servizio

deploy/                      il Forecast Zoo sul server Ubuntu (Docker)
  docker-compose.yml         TimescaleDB + pipeline pianificata + Grafana
  Dockerfile, requirements.txt   immagine della pipeline (versioni adatte alla CPU del server)
  zoo.sh                     comandi sul server: stato, esegui, log, pausa, pubblica...
  push.sh                    dal portatile: copia codice e dati, ricostruisce, riavvia
  grafana/                   sorgente dati e dashboard del pannello di controllo

data/
  fantacalcio/               quotazioni, calendario, voti stagione corrente
  fbref_data/                CSV statistiche + seriea_results.xlsx / results_YYYY-YYYY.xlsx
  football_data/             I1_AAAA.csv per stagione + quote delle prossime partite (non versionato)
  registro_1x2/              registro.jsonl, probabili/ (copie datate), log/ (non versionato)

scripts/pianifica_registro.ps1   attività pianificata di Windows per il registro
  mid_outputs/               dataset intermedi (+ sottocartelle seasonXXXX per lo storico)
  outputs/                   predizioni finali (pred_matchday_N.xlsx, pred_avg_seriea.xlsx)
  saves/                     pesi delle reti e scaler
  config/                    name_fix.txt, affine_players.txt
  asta/                      stato delle aste salvate (JSON, non versionato)

2021-22/ … 2025-26/          archivio storico dei file voti per giornata
```

Flusso generale:

```
FBref ─┐
       ├─► players_stats ─┐
voti ──┘                  ├─► database_entries(_gk) ─► reti NN ─► pred_*.xlsx ─► Asta / Voti attesi
calendario ───────────────┘

football-data.co.uk ─► gol + tiri in porta ─► Dixon-Coles ─► 1/X/2 (Giornata, Partita singola)
                    └► quote di chiusura ──────────────────► termine di paragone (Backtest)
```

---

## Le tre sezioni dell'app

### 🏆 Asta

Il listone non è un elenco ordinato per media voto: è una stima di **quanti
fantapunti porta ogni giocatore in tutta la stagione** e di **quanto vale in
crediti nella tua lega**.

- **Listone** — per ogni quotato: presenze attese, fantavoto medio atteso,
  fantapunti attesi, rischio (quanto oscilla di giornata in giornata), fascia
  di valore, e due prezzi confrontabili — quello del modello e la quotazione
  ufficiale riportata sulla stessa scala. La differenza fra i due è il segnale:
  dove il listino e il rendimento atteso non vanno d'accordo. Budget e numero
  di squadre si impostano nella pagina: cambiano i prezzi, perché lo stesso
  giocatore vale diversamente in leghe diverse.
- **Asta live** — registra gli acquisti di *tutti* i partecipanti. Budget
  residuo, slot liberi per ruolo, **offerta massima** (budget meno 1 credito
  per ogni altro slot). Lo stato sta in `data/asta/<nome>.json` e sopravvive ai
  riavvii.
- **Suggerimenti** — migliori giocatori liberi per ruolo con il prezzo
  **ricalcolato a mercato aperto**: a metà asta i prezzi di partenza non
  valgono più, perché cambiano sia i giocatori disponibili sia i crediti che li
  inseguono. Include "se lo perdo, chi prendo al suo posto".
- **Rose** — riepilogo per partecipante con export CSV.

### 📈 Previsioni Serie A

Sei tab:

- **Giornata** — tabella 1/X/2 di tutte le partite della giornata scelta, con gol attesi, risultato più probabile e, quando ci sono, le **probabilità del mercato** accanto a quelle del modello. Una partita già giocata è prevista con i dati fino al giorno prima. I due modelli precedenti restano selezionabili per confronto.
- **Partita singola** — le tre probabilità, i λ attesi, la **heatmap dei punteggi** 0-5 × 0-5 e la tabella della forza delle squadre.
- **Confronto modelli** — modello di squadra contro aggregazione delle previsioni dei singoli giocatori.
- **Backtest** — in cima il confronto onesto fra Dixon-Coles, modello precedente e quote di chiusura sulle stesse partite (RPS, log-loss, Brier, accuratezza, differenze appaiate con errore standard, RPS per stagione, calibrazione). Sotto, il backtest del modello precedente sui file FBref.
- **Registro** — le previsioni scritte prima del fischio e, a partita giocata, come sono andate rispetto alla quota di chiusura. Pulsante per eseguirlo a mano.
- **Voti attesi giocatori** — legge i file di predizione delle reti, filtra per ruolo/squadra e disegna la **densità di probabilità** di voto e fantavoto del singolo giocatore.

### 🔄 Dati e Training

Pipeline in 5 step, ognuno con log a schermo. Gli step 1-3 girano in-process; il 4 e il 5 (TensorFlow) girano in **sottoprocesso**, così l'app resta usabile anche senza TF installato.

---

## Pipeline dati

Frequenza tipica: gli step 1-2 e 5 a ogni giornata, il 3-4 un paio di volte l'anno (o quando cambia il formato dei dati).

| # | Step | Cosa fa | Output |
|---|------|---------|--------|
| 1 | Voti Fantacalcio | Login via Selenium, poi download HTTP diretto degli xlsx. Qualsiasi stagione dal 2015-16 | `data/fantacalcio/voti/` (stagione in corso) o `AAAA-AA/` (storiche) |
| 2a | Statistiche FBref | 8 categorie per i giocatori di movimento, 2 per i portieri, 10 per le squadre (fatte e subite). Qualsiasi stagione dal 2017-18 | `outfield_players.csv`, `keepers_players.csv`, `teams.csv`, `teams_vs.csv` (in `seasonXXXX/` per le stagioni passate) |
| 2b | Calendario e risultati | Calendario Serie A con gol e xG di ogni partita giocata | `seriea_results.xlsx` / `results_AAAA-AA.xlsx` |
| 2c | Risultati, tiri e quote | CSV di football-data.co.uk dal 2005-06, senza login: alimenta il modello 1/X/2. Pulsante "Aggiorna risultati e quote" nella pagina Previsioni | `data/football_data/I1_AAAA.csv`, `fixtures_I1.csv` |
| 3a | Dataset voti | Dai file voti + calendario: riga per (giocatore, giornata) con voto, fantavoto, squadra, avversario, casa/trasferta | `players_votes.xlsx` |
| 3b | Statistiche giocatori | Merge listone Fantacalcio ↔ FBref (matching per cognome + iniziale + squadra, con eccezioni e `name_fix.txt`) | `players_stats.xlsx` |
| 3c | Dataset giocatore-partita | Per ogni voto: statistiche giocatore + squadra + avversaria, normalizzate sui minuti | `team_data.xlsx`, `database_entries.xlsx` (122 col.), `database_entries_gk.xlsx` (102 col.) |
| 3d | Rework statistiche | Media pesata con le stagioni precedenti, per chi ha poche presenze | `players_stats_rwk.xlsx` |
| 3d-bis | Nuovi arrivi | Statistiche dai campionati di provenienza per chi debutta in Serie A | `rookies_stats/out_data/rookies_stats.xlsx` |
| 3e | Storico fantavoto (asta) | Media/std del fantavoto su tutte le stagioni archiviate | `historical_stats.xlsx` |
| 3f | Calibrazione asta | Curve FVM → rendimento dai listini storici (una volta a stagione) | `auction_calibration.json` |
| 4 | 🧠 Training reti | Riallena (o fine-tuna) le due reti bayesiane | `data/saves/modelb*`, `scaler*.pkl` |
| 5a | Probabili formazioni | Titolari e ballottaggi da fantacalcio.it | `match_probable_players.xlsx` |
| 5b | 🧠 Predizione giornata | Voto/fantavoto attesi per la giornata N | `pred_matchday_N.xlsx` |
| 5c | 🧠 Predizione media | Media stagionale, usata dal listone d'asta | `pred_avg_seriea.xlsx` |

**Voti (step 1).** Il sito espone gli xlsx su `api/v1/Excel/votes/{id}/{giornata}`,
dove l'id della stagione è l'anno d'inizio meno 2005 (2025-26 → 20). Il browser
serve solo per il login: ottenuti i cookie, i file si scaricano via HTTP. La
versione precedente cliccava il pulsante nella pagina e si rompeva in modo
intermittente con `element click intercepted`, perché gli iframe pubblicitari
finiscono di caricarsi sopra il pulsante dopo qualche giornata. Il download si
interrompe da solo alla prima giornata non ancora giocata (riconosciuta perché
la risposta non è un file xlsx valido), e per impostazione predefinita salta i
file già presenti.

**Statistiche FBref (step 2).** Le tabelle si individuano per **id**
(`stats_standard` per i giocatori, `stats_squads_standard_for`/`_against` per le
squadre, e gli analoghi delle altre categorie), non per posizione. Prenderle per
posizione — `tbody[0]`, `[1]`, `[2]` — funziona solo finché nella pagina non
compare nient'altro prima: nella pagina di competizione, per dire, le prime due
tabelle sono la classifica e il rendimento casa/trasferta, e il parser finiva
per leggere le statistiche di squadra credendole quelle dei giocatori, oppure
si fermava con un `list index out of range` che non spiegava niente. Ora, se la
tabella attesa non c'è, l'errore dice quali tabelle sono state trovate, ipotizza
la causa (pagina sbagliata o verifica anti-bot) e salva la pagina ricevuta in
`data/fbref_data/_last_page.html`. Le pagine sono inoltre tenute in cache: ogni
categoria contiene sia le statistiche prodotte sia quelle subite, e prima veniva
scaricata due volte.

**L'anno va sempre scritto nell'URL.** FBref accetta due forme:
`.../comps/11/2025-2026/stats/2025-2026-Serie-A-Stats` e l'abbreviata
`.../comps/11/stats/Serie-A-Stats`. La seconda non significa "la stagione
configurata", significa "quella che FBref considera in corso adesso": ad agosto,
con il campionato nuovo appena partito, chiedere l'annata precedente per quella
via restituisce la nuova, e i dati finiscono su disco etichettati con l'anno
sbagliato senza che niente lo segnali. Lo scraper usa quindi sempre la forma
esplicita, e verifica che la pagina ricevuta sia davvero di quell'annata
(l'anno compare negli id delle tabelle e nei link interni); per il calendario
controlla anche che le date cadano nella stagione richiesta. In caso di
discordanza si ferma invece di salvare.

**Cloudflare.** FBref è protetto da Turnstile, che blocca sia le richieste HTTP
nude sia Chrome headless — rilevare quella modalità è precisamente il suo
mestiere. La finestra del browser si apre quindi **visibile**: di norma la
verifica si risolve da sola in pochi secondi, altrimenti la si completa a mano.
Superata una volta, Cloudflare rilascia il cookie `cf_clearance` che vale per
tutto il sito: quel cookie passa a `requests` insieme allo user-agent del
browser (devono combaciare, o il cookie non vale) e le pagine successive si
scaricano via HTTP. Una verifica all'inizio, poi una ventina di richieste
rapide, con 6,5 s di pausa l'una dall'altra perché il sito limita a ~10 al
minuto.

Il riconoscimento della challenge usa marcatori tecnici (`cf-turnstile`,
`challenges.cloudflare.com`) e non frasi: le richieste dichiarano
`Accept-Language: it-IT`, quindi Cloudflare risponde in italiano — "Ci siamo
quasi…", non "Just a moment…" — e cercare l'inglese vuol dire non accorgersi
del blocco.

---

## I modelli

### 1. Esiti partita — Dixon-Coles (`models/dixon_coles.py`)

È il modello in uso nella pagina Previsioni.

**Il modello.** Ogni squadra ha un attacco e una difesa, e c'è un vantaggio casa unico:

```
log λ_casa   = μ + casa + attacco(casa)   − difesa(ospite)
log λ_ospite = μ        + attacco(ospite) − difesa(casa)
```

**Come si stimano i parametri.**
- Massima verosimiglianza su tutte le partite delle ultime tre stagioni.
- Peso `0,5^(giorni/270)`: una partita di 270 giorni fa conta la metà di una di ieri.
- Bersaglio: 60% gol e 40% tiri in porta × la conversione media del campionato. Prende il posto dell'xG, che FBref non pubblica più.
- Le neopromosse partono da −0,2 in attacco e in difesa.

**Dai gol attesi alle probabilità.** Una griglia dei punteggi con la correzione di Dixon-Coles (ρ = −0,08) su 0-0, 1-0, 0-1 e 1-1. In previsione le differenze tra squadre vengono allargate del 15%: senza, il modello risultava troppo prudente sui favoriti, sia in validazione sia nel test.

**Come è stato scelto e verificato.** Dati football-data.co.uk.
- Parametri scelti per RPS sulle stagioni **2012-13 → 2018-19**.
- Poi misurati sulle **2019-20 → 2026-27** (2.760 partite) senza più cambiarli. L'unica eccezione è lo stretch: aggiunto dopo aver visto la calibrazione sul test, ma scelto sulla validazione (in cui lo stesso difetto c'era).
- Ogni partita è prevista con i soli dati dei giorni precedenti (`confronto.py`).

| Test 2019-20 → 2026-27 | RPS | Log-loss | Brier | Accuratezza |
|---|---|---|---|---|
| Modello precedente (rating, da zero a ogni stagione) | 0,2038 | 1,002 | 0,598 | 51,1% |
| **Dixon-Coles** | **0,1951** | **0,975** | **0,580** | **54,4%** |
| Mercato (quota media di chiusura, senza aggio) | 0,1907 | 0,960 | 0,570 | 55,0% |

- **Rispetto al modello precedente:** RPS −0,0086 ± 0,0014 (t = −6,3). È migliore in tutte le 8 stagioni.
- **Inizio stagione:** il guadagno più grande è nelle giornate 1-5, con RPS da 0,225 a 0,196, perché i rating non ripartono più da zero ad agosto.
- **Rispetto al mercato:** resta un divario di +0,0044 ± 0,0009 (t = +4,9). È un terzo di quello di prima.
- **Miscela modello + quote:** in validazione il peso ottimale del modello è zero. Il modello non contiene informazione che le quote non abbiano già.

Le quote di chiusura incorporano formazioni, infortuni e notizie che il modello non vede. Il modello serve a capire una partita e a prevederla quando le quote non ci sono ancora; per scommettere contro i bookmaker non basta.

Per rifare il confronto: `python -m fantarepo.models.confronto`, oppure il tab **Backtest**.

### 1-ter. Registro in avanti (`models/registro_1x2.py`)

Il backtest dice come sarebbe andato il modello; il registro dice come va davvero. A ogni esecuzione:

1. **Dati.** Aggiorna risultati e quote della stagione in corso da football-data.
2. **Probabili formazioni.** Archivia le probabili di fantacalcio.it in `data/registro_1x2/probabili/`, con data e ora, solo se sono cambiate. Contengono titolari e panchina con la percentuale di impiego, squalificati, diffidati e infortunati con la nota sul rientro.
3. **Previsioni.** Scrive le previsioni delle partite da giocare, solo se sono cambiate dall'ultima volta: probabilità, gol attesi, quote correnti, versione del modello (impronta di codice e parametri) e data dell'ultimo dato usato.
4. **Esiti.** Per le partite giocate scrive l'esito. Conta solo l'ultima previsione scritta **prima del calcio d'inizio**; se l'orario non è noto, quella del giorno prima. Il confronto è con la quota di chiusura.

`registro.jsonl` è in sola aggiunta e ogni riga contiene l'impronta della precedente: `--verifica` scopre qualunque modifica successiva.

Per eseguirlo in automatico, 5 volte al giorno, mezz'ora prima degli orari tipici di inizio:

```
powershell -ExecutionPolicy Bypass -File scripts\pianifica_registro.ps1            # installa
powershell -ExecutionPolicy Bypass -File scripts\pianifica_registro.ps1 -Rimuovi   # rimuove
```

**Perché archiviare le probabili.** Ho provato a misurare quanto valgono le formazioni con lo storico disponibile, cioè chi è sceso in campo secondo i file voti dal 2020-21.

- **Come:** per ogni partita, quota del contributo offensivo (gol + assist per presenza) e della qualità (voto medio) dei giocatori abituali che non hanno giocato, come correzione dei gol attesi del Dixon-Coles.
- **Validazione 2020-21 → 2022-23:** RPS −0,0019 ± 0,0010. I coefficienti però hanno segni implausibili: senza i giocatori di qualità dell'avversario si segnerebbe *meno*.
- **Test 2023-24 → 2026-27:** −0,0011 ± 0,0008 (t = −1,3), non significativo. Nelle partite con assenze insolite peggiora.
- **Variante "solo titolari fissi assenti":** −0,0004 già in validazione, non portata sul test.

Chi non gioca spesso è stato fatto riposare contro avversari deboli: è turnover, non infortunio, e il Dixon-Coles conosce già la forza dell'avversario. Per questo il modello **non** usa le formazioni. L'informazione giusta è quella disponibile *prima* della partita (probabili, infortunati, squalificati), e l'archivio serve a misurarla fra qualche mese. Con una differenza attesa di qualche millesimo di RPS servono alcune centinaia di partite.

### 1-bis. Modello precedente — doppio Poisson a rating (`models/match_outcome.py`, `backtest.FormModel`)

Resta selezionabile nella pagina per confronto. Rating di attacco e difesa costruiti da un mix di gol reali e xG:

```
attack_score  = 0.6 · xG/90        + 0.4 · gol_fatti/90
defense_score = 0.6 · xG_subiti/90 + 0.4 · gol_subiti/90
```

normalizzati sulla media di lega e **regolarizzati** verso 1 con peso `partite / (partite + 8)`, così a inizio stagione i rating non esplodono. I gol attesi:

```
λ_casa      = media_gol_casa       · attacco_casa  · difesa_trasferta
λ_trasferta = media_gol_trasferta  · attacco_fuori · difesa_casa
```

Le medie casa/trasferta sono **calibrate sui risultati reali** quando ci sono almeno 30 partite giocate, altrimenti si usano i valori tipici di Serie A (1,45 e 1,15). Da λ si costruisce la griglia Poisson 13 × 13 dei punteggi: triangolo inferiore → **1**, diagonale → **X**, triangolo superiore → **2**.

La normalizzazione dei nomi squadra (`resolve_team`) tenta prima il match esatto, poi l'ultima parola del nome (*Hellas Verona* → *Verona*), poi il match parziale case-insensitive.

### 2. Backtest walk-forward (`models/backtest.py`)

Il backtest interno a `MatchOutcomeModel` è **in-sample** (usa le statistiche aggregate di fine periodo) e quindi ottimistico. Quello dedicato ricostruisce i rating **giornata per giornata usando solo le partite precedenti**: per prevedere la giornata *k* vede solo 1…*k*−1.

Parametri (`BacktestParams`): `warmup` (giornate saltate), `xg_weight`, `shrink_games`, `prior_matches` (peso del prior sul vantaggio casa).

Metriche prodotte: accuratezza, log-loss, **Brier multiclasse**, confronto con due baseline (esito più frequente e frequenze storiche 42/28/30), accuratezza per giornata, tabella di **calibrazione** (confidenza dichiarata vs frequenza reale). `grid_search()` prova 36 combinazioni di parametri e le ordina per log-loss.

### 3. Valore d'asta (`auction/calibration.py`, `projection.py`, `valuation.py`)

Misurato sulla Serie A 2024-25, il miglior predittore pubblico del rendimento
stagionale è il **Fanta Valore di Mercato** del listino ufficiale — non la
quotazione in crediti, che ne è una versione compressa, e non la media
fantavoto delle stagioni precedenti:

| Predittore | Correlazione con i fantapunti totali |
|---|---|
| FVM del listino | **0,71** (veterani) · **0,85** (nuovi in Serie A) |
| Quotazione iniziale | 0,44 · 0,57 |
| Fantapunti stagione precedente | 0,37 |

Condizionatamente all'FVM, la media storica non aggiunge segnale (rho dei
residui −0,08, p = 0,20): per questo entra nella stima del *rischio* ma non del
*livello*. E l'FVM funziona ancora meglio sui giocatori appena arrivati in
Serie A, che sono esattamente quelli su cui l'asta si decide.

La pipeline in tre passi:

1. **Calibrazione** — dai listini delle stagioni concluse (`data/fantacalcio/history/`)
   impara due curve monotone per ruolo: percentile FVM → presenze attese, e →
   fantavoto medio atteso. Si usa il percentile perché la scala dell'FVM cambia
   ogni anno. Verifica out-of-sample su una stagione mai vista: errore medio di
   **33 fantapunti** e **5,6 presenze**, correlazione 0,80.
2. **Proiezione** — applica le curve al listino corrente e produce presenze,
   fantavoto e fantapunti attesi per **tutti** i quotati, con fonte e confidenza
   dichiarate. Se esiste un `pred_avg_seriea.xlsx` della stagione in corso, la
   rete neurale sostituisce la curva sul fantavoto; un file di un'altra stagione
   viene riconosciuto (confrontando le coppie giocatore-squadra) e ignorato.
3. **Valutazione** — converte in crediti col **VORP**: ogni giocatore vale
   quanto rende *in più* del sostituto del suo ruolo, dove il sostituto è il
   primo escluso dagli **undici titolari** moltiplicati per il numero di squadre
   — non dalla rosa, perché il secondo portiere non produce fantapunti. Il
   surplus usa la formula del valore di un'opzione call, `E[max(0, V − r)]`, così
   l'incertezza della stima smussa la soglia invece di creare un gradino fra chi
   le sta appena sopra e chi appena sotto. I prezzi sommano al budget della lega.

In simulazione sull'asta 2024-25, con calibrazione cieca sulle sole stagioni
precedenti, la rosa scelta dal modello rende il **7,6% di fantapunti in più**
di quella comprata seguendo le quotazioni. Il confronto assume però che si
paghi il prezzo di listino: in un'asta vera il prezzo lo fa la competizione,
quindi quel margine è un limite superiore.

### 4. Reti neurali sui voti (`models/nn_votes.py`)

**Separazione temporale.** Due accorgimenti tengono onesta la valutazione, e
sono meno ovvi di quanto sembrino.

Il primo: `vote_avg` e `vote_std` sono fra le feature delle reti. Se si prendono
dalle statistiche di fine stagione contengono il voto che il modello deve
prevedere — la media di 38 giornate include la giornata da indovinare — e il
modello impara a leggere la risposta invece che a dedurla. `build_databases` le
ricalcola quindi riga per riga sui soli voti **precedenti** a quella giornata,
partendo da un prior per ruolo del peso di 5 presenze che si dissolve man mano
che i voti veri si accumulano.

Il secondo: il training usa per impostazione predefinita le **sole stagioni
concluse**, e lascia fuori quella in corso. Includerla (`--with-current`) dà più
dati, ma il modello avrebbe già visto le giornate su cui lo si vuole giudicare,
e ogni misura fatta lì risulterebbe migliore del vero.

Resta una fuga minore e voluta: le statistiche FBref di giocatori e squadre
restano quelle aggregate di fine periodo. Correggerla richiederebbe di
ricostruire le statistiche giornata per giornata dai match report, cosa che
FBref espone solo una partita alla volta (~380 richieste a stagione). Vedi
`ROADMAP.md`.

Due reti Keras + TensorFlow Probability, una per i giocatori di movimento e una per i portieri. Non predicono un numero ma i **parametri di una distribuzione SinhArcsinh** (loc, scale, skewness, tailweight) — cioè l'incertezza sul voto, non solo il valore atteso.

- **Movimento** — input: feature giocatore normalizzate sui minuti + statistiche squadra e avversaria + casa/trasferta + one-hot del ruolo (D/C/A). Due teste: voto (MV) e fantavoto (FV). Dropout 0.2, due Dense(16) ReLU.
- **Portieri** — stessa struttura più una terza testa **Bernoulli** per la probabilità di clean sheet.

I file di predizione esportano i quattro parametri di ogni distribuzione, così `distributions.py` può ricostruire densità, campioni e medie **senza TensorFlow**.

> ⚠️ L'ordine delle colonne in `models/features.py` è vincolato dai pesi salvati in `data/saves/`. I dataset devono avere **122 colonne** (movimento) e **102** (portieri); `load_training_data()` scarta i file che non rispettano il formato.

---

## Forecast Zoo

Più previsori sugli stessi eventi, registrati nel tempo in un database di serie
temporali e misurati sugli esiti. È la base della sezione *Forecast Zoo* del sito.

### Quali segnali si prevedono, e quanto

Tutto si misura con lo **skill score**: di quanto un previsore riduce l'errore
rispetto a una baseline che non sa niente dell'evento specifico (0 = come la
baseline, 1 = perfetto). Per le partite la baseline è la **climatologia** (le
frequenze delle ultime tre stagioni), per i giocatori la **media del ruolo**.
Per rifare la misura: `python -m fantarepo.zoo segnali`.

**Partite.** 2.790 partite dal 2019-20 al 30/11/2026. Ogni previsione usa solo le
partite dei giorni precedenti.

| Segnale | Metrica | Dixon-Coles | Mercato pre-partita | Mercato chiusura |
|---|---|---|---|---|
| Esito 1/X/2 | RPS | **16,1%** | 17,9% | 18,1% |
| Gol attesi per squadra | log-loss Poisson | 4,3% | — | — |
| Risultato esatto | log-loss | 4,5% | — | — |
| Over 2,5 | Brier | 0,5% (non significativo) | 2,3% | 2,7% |
| Segnano entrambe | Brier | −0,2% (nessun segnale) | — | — |

**Giocatori.** 49.121 voti dal 2022-23. La previsione è la media del giocatore
nella stagione fino alla giornata prima, ristretta verso quella della stagione
precedente e del ruolo (20 presenze fittizie). Vale solo per chi scende in campo.

| Segnale | Metrica | Skill sulla media del ruolo | R² |
|---|---|---|---|
| Voto | errore quadratico | 2,9% | 0,041 |
| Fantavoto | errore quadratico | 3,2% | 0,097 |
| Segna almeno un gol | Brier | 1,7% (AUC 0,70 contro 0,655 del ruolo) | 0,041 |

Cosa se ne ricava:

- **L'esito 1/X/2 è il segnale più prevedibile di tutti**, e di molto. Il mercato
  però resta davanti, di 0,0045 di RPS (t = 5). Quindi lo zoo serve a mostrare
  i previsori fianco a fianco, non a battere i bookmaker.
- **Over 2,5 e Gol/NoGol per il Dixon-Coles sono quasi rumore.** Il modello
  stima bene chi è più forte, non quanti gol fa la partita. Un modello dedicato
  ai gol totali è un candidato naturale come nuovo previsore dello zoo.
- **Voti e fantavoti si prevedono poco.** Il riferimento onesto è R² 0,04 sul
  voto e 0,10 sul fantavoto. Una rete che non lo supera, misurata senza le
  colonne con la fuga di dati, non aggiunge niente.
- I segnali sui giocatori sono rimasti **fuori dalla pipeline automatica**.
  Hanno bisogno di dati che oggi non si scaricano senza intervento: i voti
  richiedono il login con Selenium, le statistiche FBref la verifica di
  Cloudflare. Il catalogo e lo schema li prevedono già (`entity = player_match`).

### I previsori

| id | famiglia | cosa vede |
|---|---|---|
| `dixon_coles` | modello | il modello in uso, stimato con le partite fino al giorno prima |
| `market_pre` | mercato | quote medie pre-partita senza aggio (dal vivo: quelle di `fixtures.csv`) |
| `market_close` | mercato | quote medie di chiusura senza aggio, scritte quando arriva il risultato |
| `climatology` | baseline | frequenze delle ultime tre stagioni. Chi non la batte non ha segnale |

### Il database

**TimescaleDB**, cioè PostgreSQL con l'estensione per le serie temporali.
Le previsioni stanno in una *hypertable* partizionata nel tempo, i punteggi
mese per mese in un *aggregato continuo*. È SQL normale, quindi il sito può
interrogarlo con qualsiasi libreria PostgreSQL.

Lo schema (`zoo/schema.sql`) funziona anche su un **PostgreSQL senza
estensione**: le istruzioni specifiche di Timescale si saltano e
`score_monthly` diventa una vista normale. Così si può ospitare il database
dove capita, per esempio un PostgreSQL gestito.

Tabelle (schema `zoo`):

- `event` — le partite: id stabile (`seriea:2026-27:inter-milan`), giornata, squadre, calcio d'inizio.
- `forecast` — una riga per (evento, segnale, previsore, esito, istante). Ha **due tempi**: `issued_at`, quando la previsione era disponibile, e `recorded_at`, quando è stata registrata. Si scrive una riga nuova solo quando la previsione cambia.
- `outcome` — l'esito osservato, nello stesso formato delle previsioni.
- `score` — la previsione valida (l'ultima emessa entro il fischio) contro l'esito, con `live = recorded_at < calcio d'inizio`.
- Viste: `latest_forecast`, `leaderboard`, `score_monthly`.

**Dal vivo o ricostruita.** Lo storico (`backfill`) usa solo dati precedenti a
ogni partita, ma è registrato oggi: nel database ha `live = false`. Solo le
previsioni registrate prima del fischio contano come prova. Le due classifiche
si leggono separate con `python -m fantarepo.zoo stato`.

**Coda locale.** `run` scrive prima le previsioni in `data/forecast_zoo/spool/`
e poi le manda al database. Se il database è spento restano in coda e
partono alla prossima esecuzione, con la loro ora di registrazione originale.

### Sul server

Lo zoo gira sul server di casa (`domus`, Ubuntu) in tre container Docker
(`deploy/docker-compose.yml`):

- **db** — TimescaleDB, raggiungibile solo dal server.
- **zoo** — la pipeline. All'avvio e agli orari di `ZOO_ORARI` esegue `run` e
  poi `pubblica`, ognuno in un processo a parte: un errore non ferma il
  pianificatore. Si riavvia da solo col server.
- **grafana** — il pannello di controllo, sulla rete di casa: `http://domus:3000`
  (utente `admin`, password in `deploy/.env`). Mostra l'ultima esecuzione
  riuscita, gli errori, le prossime partite con DC e quote, come cambia una
  previsione nel tempo, la classifica, l'RPS mese per mese e il registro delle
  esecuzioni.

Installazione e aggiornamenti, dal portatile (Git Bash):

```bash
bash deploy/push.sh                       # copia codice e dati, ricostruisce, riavvia
ssh jack@domus "cd forecast-zoo/deploy && bash zoo.sh storico"   # una volta: storico dal 2019-20
```

Sul server, da `~/forecast-zoo/deploy`:

```bash
bash zoo.sh stato       # container, ultime esecuzioni, classifica
bash zoo.sh esegui      # run + pubblica subito, senza aspettare l'orario
bash zoo.sh log         # log della pipeline in diretta
bash zoo.sh pausa       # sospende le esecuzioni pianificate (riprendi per ripartire)
bash zoo.sh psql        # console SQL
```

Ogni `run`, `pubblica` e `backfill` finisce nella tabella `zoo.run` con inizio,
fine, esito, conteggi ed eventuale errore.

**La CPU del server conta.** È un Core 2 Duo senza SSE4.2: numpy ≥ 2.4 non si
importa e pyarrow va in crash scrivendo i parquet (`Illegal instruction`, che
uccide il processo senza eccezione). L'immagine usa quindi numpy 2.1 e
fastparquet al posto di pyarrow (`deploy/requirements.txt`). Prima di
aggiornare una dipendenza, va provata sul server.

### Pubblicazione sul sito

`pubblica` scrive cinque file JSON in `data/forecast_zoo/public/` e, se in
`deploy/.env` c'è `ZOO_FTP_HOST`, li carica via FTP nella cartella `zoo/` del
sito (Altervista). Il sito li legge dalla sua stessa origine. Così il server di
casa non è esposto su internet e, se si spegne, il sito mostra l'ultima
versione pubblicata.

| File | Contenuto |
|---|---|
| `meta.json` | data di generazione, stagione, previsori, segnali, nota sul metodo |
| `prossime.json` | partite da giocare: ultima previsione di ogni previsore (1X2, Over 2,5, Gol/NoGol, gol attesi, 3 risultati più probabili) e la serie nel tempo dell'1X2 |
| `risultati.json` | ultime 60 partite giocate: gol, esito, previsione valida di ogni previsore, RPS, se era dal vivo |
| `classifica.json` | skill per segnale e previsore sulle stesse partite, tutte e solo dal vivo; 1X2 stagione per stagione |
| `andamento.json` | RPS 1X2 mese per mese per previsore |

Ogni file si carica con un nome temporaneo e poi si rinomina, così il sito non
legge mai un file a metà.

In locale si può usare qualunque PostgreSQL, anche senza TimescaleDB: basta
mettere `ZOO_DB_URL` nel file `.env`.

---

## Stato dell'archivio

La pagina **Dati e Training** si apre con un pannello che elenca, stagione per
stagione, che cosa c'è su disco: giornate di voti (e quali mancano), listino,
calendario, statistiche FBref, risultati. La colonna che conta davvero è
**calibrabile**: una stagione serve al modello d'asta solo se ha *sia* il
listino di inizio anno *sia* tutte le 38 giornate. Lo stesso pannello segnala i
doppioni — la stessa stagione presente in due cartelle — e permette di
archiviare il listino corrente prima che venga sostituito da quello nuovo.

Quell'ultimo punto è meno banale di quanto sembri: il listino di una stagione
passata non è più scaricabile da nessuna parte. Se si sovrascrive
`Quotazioni_Fantacalcio.xlsx` senza archiviarlo, quella stagione non potrà mai
più essere usata per calibrare i prezzi, anche avendone tutti i voti.

Da riga di comando: `python -m fantarepo.datasets.inventory`.

## Giocatori che arrivano da altri campionati

Chi debutta in Serie A non ha voti italiani, e senza statistiche di provenienza
la pipeline lo tratta come un giocatore con poche presenze: lo media con un
profilo generico costruito sui difensori, che è il modo più rapido per
trasformare un attaccante appena arrivato dalla Premier in un dato senza senso.

`scraping/rookies.py` scarica da FBref i campionati di provenienza — Premier
League, Liga, Bundesliga, Ligue 1, Eredivisie, Primeira Liga, Serie B,
Championship — per le stagioni scelte, e costruisce
`data/rookies_stats/out_data/rookies_stats.xlsx`, che `rework_players_stats`
sa già leggere. Chi sono i nuovi non va più deciso a mano: `detect_newcomers()`
prende dal listino chi non ha mai preso un voto in Serie A.

```
python -m fantarepo.scraping.rookies detect
python -m fantarepo.scraping.rookies scrape --seasons 2025-26 --leagues Premier-League La-Liga
python -m fantarepo.scraping.rookies build  --seasons 2025-26
```

Per l'**asta** questo conta meno di quanto sembri: il Fanta Valore di Mercato
descrive i nuovi arrivi meglio di qualsiasi statistica estera (correlazione
0,85 contro 0,71 sui veterani, vedi sopra). Serve invece alle **reti sui voti**,
che ragionano su feature di gioco e senza quei numeri non hanno nulla da
guardare.

## Formato dei file

**File voti di fantacalcio.it** — blocchi per squadra: una riga con il nome squadra, poi l'intestazione `Cod.`, poi i giocatori. Colonne: `0=Cod. 1=Ruolo 2=Nome 3=Voto 4=Gf 5=Gs 6=Rp 7=Rs 8=Rf 9=Au 10=Amm 11=Esp 12=Ass 13=Asf`. I voti d'ufficio arrivano come stringa `"6*"` e vengono parsati. Le stagioni più vecchie non hanno la colonna `Asf`.

**Fantavoto** — calcolato con i pesi di `config.FANTAVOTE_WEIGHTS`: gol +3, rigore segnato +3, rigore parato +3, assist +1, assist da fermo +1, gol subito −1, rigore sbagliato −3, autogol −2, ammonizione −0,5, espulsione −1.

**Calendario** — righe alternate: intestazione giornata (`"1a giornata…"`, riconosciuta perché inizia con una cifra) e righe partita `Squadra1-Squadra2`, con la prima squadra in casa.

**Risultati FBref** — `[Wk, Date, Home, HomeXG, Score, AwayXG, Away, HomeGoals, AwayGoals]`. Il punteggio arriva come `2–1` con **en dash**.

**Predizioni** — foglio `data`, indice giocatore, colonne `role, team, oppteam, starter, vote%, MV, MV std, FV, FV std, Clean Sheet %` più i parametri distributivi `MV/FV loc|scale|skewness|tailweight`.

---

## Configurazione

Tutto in `.env` (copiato da `.env.example`, **mai committato**):

| Variabile | Default | Uso |
|---|---|---|
| `FANTACALCIO_USER` / `FANTACALCIO_PASSWORD` | — | login per il download dei voti |
| `CURRENT_SEASON` | `2025-26` | nome delle cartelle e dei file voti |
| `LEAGUE_BUDGET` | `500` | crediti per squadra |
| `LEAGUE_N_TEAMS` | `8` | partecipanti alla lega |

In `config.py`: `HISTORY_SEASONS` (quali stagioni e quante giornate contare per lo storico fantavoto), `ROSTER_SLOTS`, `FANTAVOTE_WEIGHTS`, tutti i percorsi.

---

## Uso da riga di comando

Ogni modulo è eseguibile da solo:

```bash
python -m fantarepo.scraping.fbref all                          # statistiche + calendario
python -m fantarepo.scraping.fbref stats --season 2021-22      # una stagione passata
python -m fantarepo.scraping.fbref schedule --season 2021-22
python -m fantarepo.datasets.inventory                         # stato dell'archivio
python -m fantarepo.scraping.fantavoti --to 12                 # stagione corrente, fino alla 12
python -m fantarepo.scraping.fantavoti --season 2020-21        # una stagione passata
python -m fantarepo.scraping.fantavoti --seasons 2020-21 2019-20 --headless
python -m fantarepo.scraping.probabili

python -m fantarepo.datasets.football_data     # risultati, tiri e quote (stagione in corso + mancanti)
python -m fantarepo.models.confronto            # Dixon-Coles vs modello precedente vs mercato, 2019-20 -> oggi
python -m fantarepo.models.confronto --da 2012-07-01 --a 2019-07-01   # sulla validazione
python -m fantarepo.models.registro_1x2         # registro: probabili, previsioni, esiti
python -m fantarepo.models.registro_1x2 --stato # come sta andando dal vivo
python -m fantarepo.models.registro_1x2 --verifica
python -m fantarepo.zoo segnali                 # quali segnali si prevedono, e quanto (senza database)
python -m fantarepo.zoo init | run | pubblica | backfill | stato   # Forecast Zoo, vedi la sezione dedicata
python -m pytest tests                          # test del modello 1/X/2, del registro, dello zoo e dei dati

python -m fantarepo.models.match_outcome        # modello precedente: chiede la giornata e stampa 1/X/2
python -m fantarepo.models.backtest             # modello precedente: backtest sui file risultati FBref

python -m fantarepo.auction.calibration      # ricalibra il modello d'asta

python -m fantarepo.models.nn_votes train [--no-load]
python -m fantarepo.models.nn_votes predict --matchday 8
python -m fantarepo.models.nn_votes predict-avg
```

---

## Note operative e limiti noti

**Sicurezza — da sistemare subito.** `.env.example` contiene credenziali reali di fantacalcio.it invece dei segnaposto, ed è un file versionato. Vanno sostituite con placeholder e **la password va cambiata sul sito**, perché è già finita nella storia di git.

**Nomi dei giocatori.** Il matching Fantacalcio ↔ FBref avviene per cognome normalizzato + iniziale + squadra. Gli omonimi noti sono in `SURNAME_EXCEPTIONS` (`pellegrini`, `bastoni`, `kristensen`) e le correzioni manuali in `data/config/name_fix.txt`. A ogni mercato la lista va rivista: un mismatch non genera errori, semplicemente il giocatore sparisce dal dataset.

**Nomi delle squadre.** Convivono tre convenzioni (Fantacalcio, FBref, calendario). Il ripiego è l'ultima parola del nome, che funziona per *Hellas Verona* ma è fragile in generale.

**Scraping fragile per costruzione.** FBref e fantacalcio.it possono cambiare markup, ID dei selettori o protezioni antibot in qualsiasi momento. Se uno step 1-2 fallisce, il primo sospetto è sempre quello.

**Backtest onesto vs backtest comodo.** Usa quello walk-forward per giudicare il modello. Quello di `MatchOutcomeModel.backtest()` serve solo come sanity check rapido.

**Provenienza dei dati storici.** Listini, calendari e statistiche FBref delle
stagioni passate (`data/fantacalcio/history/`, `data/fbref_data/seasonXXXX/`,
`data/rookies_stats/`) vengono dal progetto *fantabeto* e sono stati consolidati
qui: il repository è autosufficiente e non dipende più da quella cartella. I
pesi delle reti in `data/saves/` sono gli stessi dei due progetti, byte per byte.

**Script storici.** `downloadMarks_0_selenium.py`, `series_comp_1.py`, `prob_comp_2.py`, `listSorting_3.py` sono la versione originale pre-refactor: restano come riferimento ma sono **superati** dai moduli in `fantarepo/`. Stessa cosa per `voti_time_series/` e per gli xlsx di statistiche in radice.

**Cosa il modello 1/X/2 ancora non sa.** Non usa infortuni, squalifiche, formazioni, rotazioni per le coppe né il riposo tra le partite. La forma recente invece la vede, con il peso nel tempo. È probabilmente buona parte della distanza che resta dalle quote di chiusura. Vedi `ROADMAP.md`.

**Il "53,0% contro 50,8%" dell'aggregazione giocatori è probabilmente ottimistico.** La rete sui voti usa gol, assist e gol di squadra aggregati a fine stagione, quindi vede in parte le partite che prevede: è la stessa fuga misurata sui mercati giocatore. Va rifatto con statistiche ricostruite giornata per giornata prima di fidarsene.
