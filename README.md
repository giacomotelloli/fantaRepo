# fantaRepo — Fanta Football Companion

Applicativo Streamlit per la gestione del fantacalcio e le previsioni sulla Serie A.
Integra la pipeline dati e le reti neurali del progetto *fantabeto*.

## Avvio

```
.venv\Scripts\activate
streamlit run app.py
```

Alla prima installazione: `pip install -r requirements.txt` e copia `.env.example`
in `.env` compilando le credenziali di fantacalcio.it.

## Sezioni

### 🏆 Asta
- **Listone**: quotazioni + media/std del fantavoto sulle stagioni storiche
  (cartelle `2022-23/`, `2023-24/`, ...) + predizioni delle reti neurali
  (`data/outputs/pred_avg_seriea.xlsx`), con indici di convenienza (FV per credito).
- **Asta live**: registra gli acquisti di tutti i partecipanti; budget residuo,
  offerta massima, slot per ruolo (3P/8D/8C/6A), lista obiettivi. Lo stato è
  salvato in `data/asta/*.json` e sopravvive ai riavvii.
- **Suggerimenti**: migliori giocatori liberi per ruolo con prezzo consigliato.
- **Rose**: riepilogo per partecipante ed export CSV.

### 📈 Previsioni Serie A
Previsione degli esiti (1/X/2) delle partite reali di Serie A con un modello a
doppio Poisson basato su gol e xG (fatti/subiti) delle statistiche FBref, con
vantaggio casa calibrato sui risultati reali e regolarizzazione a inizio stagione.
Include vista per giornata, partita singola con heatmap dei punteggi, backtest
sulle giornate giocate e consultazione dei voti attesi per giocatore
(distribuzioni SinhArcsinh riprodotte in NumPy, senza TensorFlow).

### 🔄 Dati e Training (da eseguire ~2 volte l'anno, o a ogni giornata per le predizioni)
1. Download voti da fantacalcio.it (Selenium, credenziali in `.env`)
2. Scraping statistiche FBref + calendario/risultati
3. Costruzione dataset (voti → statistiche giocatori → dataset giocatore-partita → rework)
4. Retraining reti neurali (richiede TensorFlow, vedi sotto)
5. Predizioni: probabili formazioni, predizioni giornata, predizione media (per l'asta)

## Struttura

```
app.py, pages/          app Streamlit
fantarepo/
  scraping/             fbref, voti fantacalcio, probabili formazioni
  datasets/             calendario, voti, statistiche giocatori, dataset NN
  models/               features, reti neurali (nn_votes), esiti Serie A, distribuzioni numpy
  auction/              listone e stato asta
data/                   dati (fantacalcio, fbref, dataset intermedi, pesi NN, output)
2021-22/ ... 2025-26/   archivio storico dei file voti
```

## TensorFlow (solo per training e predizioni voti)

Le sezioni Asta e Previsioni Serie A funzionano senza TensorFlow. Per il
retraining delle reti e la generazione dei file di predizione:

```
pip install tensorflow-cpu==2.20.* tensorflow-probability==0.25.* tf-keras
```

oppure da riga di comando:

```
python -m fantarepo.models.nn_votes train
python -m fantarepo.models.nn_votes predict --matchday 8
python -m fantarepo.models.nn_votes predict-avg
```

## Note

- Gli script storici (`downloadMarks_0_selenium.py`, `series_comp_1.py`, ...) sono
  superati dai moduli in `fantarepo/` ma restano come riferimento.
- I pesi delle reti in `data/saves/` provengono dal progetto fantabeto; il formato
  dei dataset (122 colonne outfield, 102 portieri) va mantenuto per compatibilità.
