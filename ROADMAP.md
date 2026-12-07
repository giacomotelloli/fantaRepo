# ROADMAP — da script personale ad applicativo di previsione

Obiettivo dichiarato: fare di fantaRepo un **applicativo che prevede gli esiti delle partite**, non solo un supporto all'asta.

Priorità concordate: **accuratezza del modello**, **simulazioni nel backtest**, **prodotto/UX** — e come vincolo trasversale il problema che tu stesso hai sollevato:

> "dobbiamo vedere se posso fare scraping di tutte le info per la previsione pre-partita, per esempio le formazioni si sanno all'ultimo"

Quella frase non è un dettaglio implementativo: è **il vincolo che decide l'architettura**. Per questo la roadmap parte da lì.

## Stato al 5 novembre 2026

Fatto, con risultati misurati sul test 2019-20 → 2026-27 (dettagli nel README, "I modelli"):

- **1.1** Dixon-Coles + decadimento temporale ✅: ρ = −0,08, mezza vita 270 giorni, rating che passano da una stagione all'altra.
- **1.2** Stima a massima verosimiglianza ✅. Manca ancora il vantaggio casa per singola squadra.
- **1.8** Benchmark sulle quote di chiusura ✅, da football-data.co.uk.
- **2.1** RPS come metrica principale ✅.
- **2.6** Divisione temporale ✅: parametri scelti sul 2012-13 → 2018-19 e misurati sul 2019-20 → 2026-27.

Risultato: RPS da 0,2038 a **0,1951**; il mercato è a 0,1907. Il divario con le quote si è ridotto di due terzi. Quello che resta è soprattutto informazione che il modello non ha: formazioni, infortuni, notizie. Il prossimo salto quindi passa dalla **1.3** (probabili formazioni) e dalla **0.2** (dati con data di osservazione), non da altre tarature.

Poi, sempre il 5 novembre:

- **0.4** Log delle predizioni ✅: `models/registro_1x2.py`, catena di hash, esiti contro la quota di chiusura, tab Registro.
- **0.2** Archivio datato ✅, per ora limitato alle probabili formazioni (titolari, panchina, infortunati, squalificati) e alle quote.
- **1.3** Formazioni nel modello: provato sullo storico "chi ha giocato" (file voti), **non regge**. Il guadagno non è significativo sul test e i coefficienti non hanno senso, perché il segnale è sporcato dal turnover. Si rifà con le probabili archiviate, cioè l'informazione davvero disponibile prima della partita, quando ce ne saranno alcune centinaia di partite (fine stagione 2026-27).

Legenda: **P0** = prerequisito, **P1** = alto valore, **P2** = successivo, **P3** = idee.
Effort: **S** ≈ mezza giornata · **M** ≈ 1-3 giorni · **L** ≈ una settimana o più.

---

## Il problema centrale: cosa sai, e quando lo sai

Oggi il modello 1/X/2 usa **statistiche aggregate di fine periodo**. Va bene per una vista "chi è più forte", ma per prevedere *una partita specifica* conta l'informazione disponibile in un preciso istante — e quell'informazione cambia radicalmente nelle ultime ore.

| Istante | Cosa è disponibile | Affidabilità |
|---|---|---|
| **T−7g** | Statistiche squadra e giocatori, classifica, calendario, riposo tra partite | alta ma "cieca" sulla formazione |
| **T−3g** | Infortuni e squalifiche pubblicati, prime probabili formazioni | media |
| **T−1g** | Probabili formazioni consolidate, ballottaggi con percentuali, conferenze stampa | buona (~75-85% degli 11) |
| **T−1h** | **Formazioni ufficiali** | certa |
| **T+0** | — | — |

Tre conseguenze concrete:

1. **Servono modelli diversi per orizzonti diversi.** Un modello "T−1g" che usa le probabili e un modello "T−1h" che usa le formazioni ufficiali non sono lo stesso modello con dati migliori: hanno feature diverse e vanno valutati separatamente.
2. **Il backtest deve essere onesto sull'orizzonte.** Se alleni con le formazioni ufficiali e poi prevedi il venerdì con le probabili, il backtest ti mente. Serve uno **snapshot temporale** dei dati.
3. **Le probabili formazioni sono già la feature più preziosa che stai buttando via.** `scraping/probabili.py` le scarica già (con le percentuali dei ballottaggi!) ma le usa solo per i voti dei giocatori, **non** per il modello 1/X/2.

Il punto 3 è il primo lavoro da fare, ed è anche quello con il miglior rapporto sforzo/risultato.

---

## Fase 0 — Prerequisiti (P0)

Roba noiosa che sblocca tutto il resto.

### 0.1 Ruotare le credenziali e ripulire `.env.example` — **S**
`.env.example` contiene la password vera di fantacalcio.it ed è versionato. Cambiala sul sito, metti dei placeholder, valuta `git filter-repo` sulla storia.

### 0.2 Data layer con timestamp (feature store minimo) — **M**
Ogni riga di dato deve sapere **quando è stata osservata**. Concretamente: una tabella `observations(entity, key, valid_from, payload)` in SQLite/DuckDB, e ogni scraper che scrive lì oltre che nel file Excel.

Senza questo, nessun backtest su dati pre-partita è possibile. Con questo, il backtest diventa: *"ricostruiscimi lo stato del mondo alle 18:00 di sabato"*.

### 0.3 Parquet al posto di xlsx per i dataset intermedi — **S**
`database_entries.xlsx` pesa 8,7 MB per stagione e apre lentissimo. Stessi dati in Parquet: ~10× più piccolo, ~50× più veloce da leggere. Excel resta solo per gli output che vuoi aprire a mano.

### 0.4 Log delle predizioni — **S**
Ogni volta che l'app genera una previsione, salvala con `(timestamp, partita, orizzonte, p1, px, p2, versione_modello)`. Costa mezz'ora e in tre mesi hai un track record reale invece che solo backtest. **Fallo prima di tutto il resto**: i dati che non registri oggi non li recuperi.

### 0.5 Test di regressione sui parser — **S**
Tre file voti campione + un HTML FBref salvato + le asserzioni su cosa devono produrre. Quando i siti cambiano markup — e cambieranno — lo scopri da un test rosso, non da previsioni assurde a metà stagione.

---

## Fase 1 — Accuratezza del modello 1/X/2 (P1)

Il doppio Poisson attuale è un buon punto di partenza. Ecco cosa lo migliora, in ordine di rapporto valore/sforzo.

### 1.1 Correzione Dixon-Coles + decadimento temporale — **M** · impatto alto
Due modifiche classiche, entrambe ben documentate in letteratura:

- **τ (tau)**: il Poisson indipendente sbaglia sistematicamente sui punteggi bassi (0-0, 1-0, 0-1, 1-1), che in Serie A sono tantissimi. La correzione Dixon-Coles aggiusta quelle quattro celle della griglia.
- **Decadimento esponenziale** con parametro ξ: una partita di due mesi fa pesa meno di una di domenica scorsa. Oggi tutte le giornate pesano uguale.

Da soli valgono tipicamente 1-3 punti di accuratezza e un miglioramento netto sulla log-loss.

### 1.2 Stima a massima verosimiglianza invece dei rating euristici — **M** · impatto alto
Oggi attacco e difesa sono rapporti calcolati a mano (`score / media_lega`). La versione corretta stima i parametri **massimizzando la verosimiglianza** su tutte le partite osservate, con vincolo di normalizzazione. È lo stesso modello, ma i parametri smettono di essere una buona approssimazione e diventano quelli giusti.

Bonus: separare **attacco casa / attacco trasferta** e **difesa casa / difesa trasferta**. Alcune squadre hanno un vantaggio casalingo molto sopra la media, e con un solo parametro globale li stai livellando tutti.

### 1.3 Integrare le probabili formazioni nel modello 1/X/2 — **M** · impatto alto
Il pezzo mancante. L'idea:

1. Ogni giocatore ha già un **fantavoto atteso** dalle reti neurali.
2. Da `probabili.py` conosci chi gioca e con che probabilità (ballottaggi inclusi).
3. Costruisci una **forza di formazione** = somma pesata dei contributi attesi degli 11 previsti, separata per reparto.
4. Correggi λ della squadra con lo scarto tra formazione prevista e formazione "media stagionale".

Effetto pratico: quando la Juve gioca senza il centravanti titolare, il modello lo sa. Oggi no.

### 1.4 Modello a due orizzonti — **M**
Due modelli addestrati e valutati separatamente:

- `pre_lineup` (venerdì / T−1g): usa le probabili con le loro percentuali.
- `post_lineup` (T−1h): usa le formazioni ufficiali.

L'app mostra il primo, e si aggiorna al secondo quando escono gli undici. Serve a) per l'onestà del backtest, b) perché è esattamente il momento in cui l'utente vuole guardare l'app.

### 1.5 Rating dinamico (Elo / state-space) come secondo modello — **M**
Un Elo calibrato sulla Serie A (o un modello a spazio degli stati con filtro di Kalman sulla forza latente) cattura la **forma recente** meglio delle medie stagionali, e vale come modello indipendente da mettere in ensemble.

### 1.6 Ensemble + calibrazione — **M** · impatto alto
Combinare doppio Poisson, Elo e (se lo aggiungi) un classificatore su feature tabellari, con una **regressione logistica multinomiale di stacking**. Poi calibrare le probabilità (isotonic o Platt) sui dati di validazione.

La calibrazione è sottovalutata: puoi avere la stessa accuratezza e una log-loss molto migliore semplicemente perché il modello smette di essere troppo sicuro di sé. Hai già la curva di calibrazione nel backtest — usala come funzione obiettivo.

### 1.7 Feature contestuali — **S** ciascuna, in blocco **M**
Poco sforzo, effetto cumulativo:

- giorni di riposo dall'ultima partita (e chi ha giocato in coppa infrasettimanale)
- viaggio / distanza trasferta
- posta in palio a fine stagione (squadre già salve o già retrocesse)
- derby
- neopromosse: prior dedicato invece della sola regolarizzazione verso la media
- xG "pulito" (senza rigori) e conversione rigori separata

### 1.8 Benchmark contro le quote di chiusura — **S** · impatto alto come *misura*
Non per scommettere: per **sapere quanto vali**. Le quote di chiusura sono il miglior previsore pubblico disponibile. I CSV storici di football-data.co.uk contengono anni di quote Serie A, gratis e senza scraping. Se il tuo log-loss si avvicina a quello del mercato, il modello è serio; se è lontanissimo, sai che c'è ancora molto da prendere.

---

## Fase 2 — Backtest e simulazioni (P1)

### 2.1 RPS come metrica principale — **S**
Accuratezza, log-loss e Brier ci sono già. Manca il **Ranked Probability Score**, che è lo standard per l'1X2 perché tiene conto dell'**ordinamento** degli esiti: prevedere "1" quando esce "X" è un errore minore che prevedere "1" quando esce "2". Con Brier e log-loss questa differenza si perde.

### 2.2 Backtest point-in-time (no leakage) — **M** · dipende da 0.2
Il backtest walk-forward attuale è già molto meglio della media, ma ricostruisce i rating da gol e xG delle giornate precedenti — cioè da dati *aggregati oggi*. Con il feature store della Fase 0 puoi replicare **lo stato esatto del mondo** al momento della previsione, formazioni incluse.

### 2.3 Simulazione Monte Carlo della stagione — **M** · impatto alto sul "prodotto"
Simula N volte (10.000) tutte le partite rimanenti campionando dai λ del modello, e ottieni:

- probabilità scudetto / top 4 / Europa / retrocessione per ogni squadra
- distribuzione dei punti finali
- classifica attesa con intervalli di credibilità
- "quanto pesa questa partita": quanto cambiano le probabilità stagionali a seconda dell'esito

È la funzionalità che trasforma un backtest in una cosa che vuoi *guardare*.

### 2.4 Backtest della strategia, non solo del modello — **M**
Simulare regole decisionali sull'output: *"gioco solo quando la mia probabilità supera del 10% quella implicita nelle quote"*, *"gioco solo le partite dove il modello è sopra il 55% di confidenza"*. Con equity curve e drawdown. Vale anche se non scommetti un euro: ti dice **dove** il modello è affidabile.

### 2.5 Backtest fantacalcio: simulazione di lega — **L**
Chiudere il cerchio con la parte asta: dati i fantavoti attesi con la loro incertezza, simulare la stagione della tua lega — schieramenti ottimali, probabilità di vincere lo scontro diretto della giornata, valore atteso di uno scambio. È il ponte naturale tra i due lati del progetto.

### 2.6 Validazione incrociata temporale + tuning serio — **M**
La grid search attuale ottimizza sugli stessi dati su cui riporta le metriche. Servono split train / validation / test rispettosi del tempo, e un tuning (Optuna) su validation con test tenuto da parte.

---

## Fase 3 — Prodotto e UX (P1)

### 3.1 Match Center — **M** · la pagina che dà senso a tutto
Una pagina per partita che raccoglie: probabilità 1/X/2 con la loro evoluzione nel tempo, heatmap dei punteggi, formazioni previste con i ballottaggi, giocatori chiave con fantavoto atteso, indisponibili, forma recente delle due squadre, precedenti, e — se disponibile — il confronto con la quota di mercato.

Oggi queste informazioni esistono ma sono sparse su tre tab diversi.

### 3.2 Dashboard giornata — **S**
Una vista sola con tutte le partite del turno: probabilità, gol attesi, "partita più incerta", "sorpresa più probabile", stato dei dati (probabili uscite? formazioni ufficiali?).

### 3.3 Storico predizioni e verifica pubblica — **S** · dipende da 0.4
Una pagina che mostra: cosa avevi previsto, cosa è successo, come sta andando il modello questa stagione. Con il grafico dell'accuratezza cumulativa e il confronto con la baseline. È la funzione che ti fa fidare (o diffidare) del tuo stesso modello.

### 3.4 Aggiornamento automatico — **M**
Uno scheduler (o GitHub Actions) che ogni giorno aggiorna statistiche e probabili, rigenera le predizioni e le salva. L'app smette di essere "una cosa che devo ricordarmi di aggiornare".

Con un trigger extra nell'ora prima del calcio d'inizio, quando escono le formazioni ufficiali.

### 3.5 Notifiche — **S**
"Sono uscite le formazioni della partita X, la previsione è cambiata da 45% a 61%." Telegram bot o email: entrambi mezz'ora di lavoro sopra la 3.4.

### 3.6 Indicatori di fiducia espliciti — **S**
Ogni previsione accompagnata da: quanti dati la sostengono, quale orizzonte, quanto è affidabile il modello storicamente in quella fascia di confidenza. Un 55% dopo 3 giornate e un 55% dopo 25 giornate non sono la stessa cosa e l'interfaccia dovrebbe dirlo.

### 3.7 Deploy — **M**
Dockerfile + deploy (Streamlit Community Cloud, Fly.io o una VPS). Con autenticazione, perché ci sono credenziali dentro. Rende l'app usabile dal telefono la domenica mattina, che è quando serve davvero.

---

## Fase 4 — Dati: cosa si può realmente scrapare (P2)

Risposta diretta alla tua domanda, sorgente per sorgente.

| Sorgente | Cosa dà | Pre-partita? | Difficoltà | Note |
|---|---|---|---|---|
| **fantacalcio.it — probabili** | 11 previsti, ballottaggi con %, indisponibili | ✅ da ~3 giorni prima, aggiornato fino al fischio | già fatto | è la sorgente migliore che hai già |
| **fantacalcio.it — indisponibili** | infortuni, squalifiche, rientri | ✅ | S | pagina dedicata, stesso pattern di scraping |
| **FBref** | statistiche aggregate, match report con formazioni effettive | ❌ solo post-partita | già fatto | serve per costruire lo **storico** delle formazioni |
| **Understat** | xG a livello di tiro, per partita | ❌ post | S | xG più granulare di FBref, JSON dentro la pagina |
| **football-data.co.uk** | CSV storici con quote di chiusura, anni di Serie A | ✅ come benchmark | S | download diretto, niente scraping, gratis |
| **Transfermarkt** | valori di mercato, infortuni con data di rientro stimata | ✅ | M | antibot aggressivo, serve prudenza |
| **API-Football / football-data.org** | formazioni ufficiali via API ~1h prima, infortuni, quote | ✅ | S | **la strada pulita**: piano gratuito limitato ma sufficiente per la Serie A |
| **Sofascore** | formazioni, rating, statistiche live | ✅ | M | API interna non documentata, può cambiare |
| **Meteo (Open-Meteo)** | pioggia/vento allo stadio | ✅ | S | API gratuita, effetto piccolo ma reale sui gol |

**Raccomandazione**: per le formazioni ufficiali dell'ultima ora, un'**API** è nettamente preferibile allo scraping. È l'unico dato che devi prendere in una finestra di minuti, ed è esattamente lo scenario in cui uno scraper che si rompe ti lascia a piedi nel momento peggiore. Per tutto il resto, lo scraping che hai già funziona.

**Insidia da tenere a mente**: per addestrare un modello che usa le formazioni ti serve lo **storico** delle formazioni, non solo quelle di domenica prossima. I match report FBref le contengono partita per partita — recuperarle è un lavoro di scraping paziente (una richiesta per partita, ~380 a stagione, a 6,5 s l'una fa circa 40 minuti per stagione) ma va fatto **una volta sola**.

---

## Fase 5 — Estensioni (P3)

- **Altri campionati** — FBref usa lo stesso schema con un `comp_id` diverso; Premier League e Liga sono quasi gratis in termini di lavoro. Il modello 1/X/2 è agnostico; solo i voti fantacalcio sono specifici della Serie A.
- **Mercati aggiuntivi** — Over/Under, Gol/NoGol, handicap, risultato esatto: escono tutti dalla stessa griglia Poisson che già calcoli, praticamente gratis.
- **Marcatori** — probabilità di gol per giocatore, combinando xG individuale e λ di squadra. Interessa sia il fantacalcio sia le scommesse.
- **Live / in-play** — aggiornare le probabilità durante la partita in base a punteggio e minuto. Divertente e non banale.
- **Spiegazione delle previsioni** — SHAP o simili sul modello: *perché* il modello dà il 61% a questa squadra.
- **Sostituire la rete sui voti con un modello gradient boosting** — LightGBM con loss quantile o distribuzionale spesso batte una rete piccola su dati tabellari, si allena in secondi e ti libera dal vincolo TensorFlow/Keras 2 che oggi ti costringe a Python 3.10.

---

## Ordine consigliato

Se dovessi fare una cosa alla volta:

1. **0.4** log delle predizioni — mezz'ora, e i dati iniziano ad accumularsi da subito
2. **0.1** credenziali — mezz'ora, è un rischio aperto
3. **1.1** Dixon-Coles + decadimento temporale — il guadagno di accuratezza più facile
4. **1.8** benchmark sulle quote — per sapere se il punto 3 ha funzionato davvero
5. **2.1** RPS — la metrica giusta con cui misurare tutto il resto
6. **0.2** feature store con timestamp — sblocca tutto il lavoro sulle formazioni
7. **1.3** probabili formazioni dentro il modello 1/X/2 — il salto qualitativo
8. **3.1 + 3.2** Match Center e dashboard — il momento in cui diventa un applicativo
9. **2.3** simulazione Monte Carlo della stagione — la funzionalità che si mostra agli amici
10. **3.4** aggiornamento automatico — quando smette di essere un progetto e diventa uno strumento

I punti 1-5 valgono forse due weekend e migliorano il modello in modo misurabile. I punti 6-10 sono il lavoro vero, ma dopo il 5 sai già se vale la pena farlo.
