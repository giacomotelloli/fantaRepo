"""Giocatori come titoli: previsione dei gol dei giocatori e portafoglio di scommesse.

Implementa i moduli descritti in doc/giocatori_come_titoli.tex (sezione 9):

- dati:        presenze per giocatore e giornata, contesto squadra (Dixon-Coles), listone
- tasso:       priori gerarchica Gamma con covariate, stimata con Bayes empirico
- previsore:   probabilità di segnare, partecipazione, posizione nella distribuzione
- mercato:     quote sintetiche, calibrazione e combinazione modello-mercato
- portafoglio: Kelly vincolato sugli scenari congiunti, pool, regola a recupero
- backtest:    una stagione giornata per giornata

Uso:  python -m fantarepo.titoli --stagione 2023-24
"""
