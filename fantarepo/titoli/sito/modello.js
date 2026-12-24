// Parti comuni alle pagine del modello e della pipeline: formati, componenti e scheda.
// Ogni pagina definisce seleziona(id, scorri), chiamata dai bottoni dei componenti.
"use strict";
const NS = "http://www.w3.org/2000/svg";
const $ = s => document.querySelector(s);
const eur = new Intl.NumberFormat("it-IT", { style: "currency", currency: "EUR" });
const eurS = new Intl.NumberFormat("it-IT", { style: "currency", currency: "EUR", signDisplay: "exceptZero" });
const pct = new Intl.NumberFormat("it-IT", { style: "percent", maximumFractionDigits: 0 });
const pct1 = new Intl.NumberFormat("it-IT", { style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1 });
const pctS = new Intl.NumberFormat("it-IT", { style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1, signDisplay: "exceptZero" });
const num = (x, d = 2) => Number(x).toLocaleString("it-IT", { minimumFractionDigits: d, maximumFractionDigits: d });
const quando = iso => iso ? new Date(iso).toLocaleString("it-IT", { weekday: "short", day: "2-digit", month: "2-digit",
  hour: "2-digit", minute: "2-digit", timeZone: "Europe/Rome" }) : "–";
const nG = n => `${n}ª giornata`;

function h(tag, attrs, ...figli) {
  const e = document.createElement(tag);
  if (attrs) for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const f of figli.flat()) if (f != null && f !== false) e.append(f instanceof Node ? f : document.createTextNode(String(f)));
  return e;
}
function s(tag, attrs, padre) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v != null) e.setAttribute(k, v);
  if (padre) padre.appendChild(e);
  return e;
}
function testo(padre, x, y, t, cls, anchor) {
  const e = s("text", { x, y, class: cls, "text-anchor": anchor || "start" }, padre);
  e.textContent = t;
  return e;
}

let D = null, M = {};

// ------------------------------------------------------------------ lo stato di oggi, dai dati del server
function stato() {
  const g = [...D.giornate].sort((a, b) => a.giornata - b.giornata);
  const reg = g.filter(x => x.regolata === 1), ultimaReg = reg[reg.length - 1] || null;
  const decisa = g[g.length - 1] || null, aperta = g.find(x => x.regolata !== 1) || null;
  const saldo = ultimaReg ? ultimaReg.saldo_dopo : D.budget;
  const tot = (D.qualita || []).find(q => q.giornata === "totale");
  return { g, reg, ultimaReg, decisa, aperta, saldo, tot };
}

// ------------------------------------------------------------------ i componenti
function moduli() {
  const md = D.modello || {}, k = D.kelly, st = stato();
  const pr = md.priori, dc = md.dixon_coles || {}, mk = md.mercato || {}, pv = md.previsore || {}, or = md.orari || {};
  const ruoli = { D: "difensori", C: "centrocampisti", A: "attaccanti" };
  const margine = p => (1 + mk.aggio) * Math.pow(p, mk.esponente - 1) - 1;
  const w = st.g.filter(x => x.w_modello != null);
  const oggi = (...righe) => righe.filter(Boolean);
  const tex = (x, d) => num(x, d).replace(",", "{,}"), L = num(mk.lento || 3, 0);
  const R = String.raw;               // il LaTeX tiene le barre rovesciate
  return {
    listone: {
      titolo: "Listone", sub: "quotazioni fantacalcio.it", fase: 0, col: 0,
      quando: "una volta, a inizio stagione",
      sintesi: "Chi può essere scommesso: tutti i giocatori di movimento della Serie A, con ruolo, squadra e quotazione.",
      entra: [["il file delle quotazioni della stagione di fantacalcio.it", null]],
      fa: ["Legge ruolo, squadra e quotazione iniziale di ogni giocatore.",
           "Tiene difensori, centrocampisti e attaccanti; i portieri restano fuori.",
           "Chi entra in campo senza essere nel listone si aggiunge con la quotazione mediana del suo ruolo."],
      calibra: ["Niente da tarare: sono dati."],
      esce: [["ruolo, squadra e quotazione di ogni giocatore", "priori"]],
      oggi: oggi(md.listone && ["Giocatori", String(md.listone.giocatori)],
        ...(md.listone ? ["D", "C", "A"].filter(r => r in md.listone.per_ruolo)
          .map(r => [ruoli[r], String(md.listone.per_ruolo[r])]) : [])),
      codice: "titoli/dati.py, titoli/tasso.py · caratteri()",
    },
    voti: {
      titolo: "Voti", sub: "fantacalcio.it, dopo la giornata", fase: 0, col: 1,
      quando: `dopo ogni giornata: domus li cerca dal primo giro ${or.ore_voti || 14} ore dopo l'inizio dell'ultima partita`,
      sintesi: "Chi è entrato in campo e chi ha segnato. Servono per aggiornare il modello e per regolare le puntate.",
      entra: [["il file dei voti della giornata, scaricato da domus con l'account fantacalcio.it", null]],
      fa: ["Per ogni giocatore della giornata: se è entrato in campo, i gol, i rigori.",
           "Chi compare nel file è entrato in campo, anche senza voto: è questo che decide se una puntata vale o è annullata.",
           "Gol = gol su azione + rigori segnati.",
           `Una partita giocata più di ${or.giorni_recupero || 4} giorni dopo la prima della giornata è un recupero: non si aspetta, la giornata si chiude senza.`],
      calibra: ["Niente da tarare: sono dati. Se domus non riesce a scaricarli, li può mandare il PC."],
      esce: [["presenze e gol della giornata", "previsore"], ["chi è entrato e chi ha segnato", "regolamento"],
             ["la stagione intera, per la priori dell'anno dopo", "priori"]],
      oggi: oggi(st.ultimaReg && ["Voti scaricati fino alla", nG(st.ultimaReg.giornata)],
        st.aperta && st.aperta.voti_dal && [`Voti della ${nG(st.aperta.giornata)} cercati dal`, quando(st.aperta.voti_dal)]),
      codice: "scraping/fantavoti.py, titoli/vivo.py · aggiorna()",
    },
    risultati: {
      titolo: "Risultati e orari", sub: "football-data.co.uk", fase: 0, col: 2,
      quando: "a ogni giro di domus",
      sintesi: "I risultati delle partite giocate e gli orari di quelle in programma. Dicono anche quando fare ogni cosa.",
      entra: [["risultati e tiri in porta di football-data.co.uk, anche delle stagioni passate", null],
              ["le prossime partite con gli orari", null], ["il calendario della stagione di fantacalcio.it", null]],
      fa: ["Raccoglie i risultati di tutte le partite giocate.",
           "Il calendario dice a quale giornata appartiene ogni partita e chi gioca in casa.",
           "Gli orari dicono quali partite sono già iniziate quando si decide e quando cercare i voti; finché football-data non li ha, valgono quelli del bookmaker."],
      calibra: ["Niente da tarare: sono dati. Se football-data non risponde, il giro va avanti con i dati del giro prima."],
      esce: [["partite e gol fino a ieri", "dixon"], ["gli orari: partite già iniziate", "selezione"],
             ["gli orari: quando si decide", "schedina"], ["gli orari: quando cercare i voti", "regolamento"]],
      oggi: oggi(st.aperta && st.aperta.ultima_partita && [`Ultima partita della ${nG(st.aperta.giornata)}`, quando(st.aperta.ultima_partita)],
        or.giri && ["Giri di domus", or.giri.split(",").join(", ")]),
      codice: "datasets/football_data.py, datasets/calendar.py, titoli/vivo.py · orari()",
    },
    priori: {
      titolo: "Priori", sub: "Bayes empirico", fase: 1, col: 0,
      quando: "una volta, a inizio stagione",
      sintesi: "Il punto di partenza di ogni giocatore: quanto segna prima di vederlo giocare quest'anno, e quanto se ne è sicuri.",
      entra: [["ruolo e quotazione", "listone"], ["presenze, gol e rigori della stagione prima", "voti"]],
      fa: ["Calcola per ogni giocatore la storia dei gol (gol per presenza della stagione prima, ristretti verso la media del ruolo con 10 presenze fittizie), se tira i rigori, se è nuovo in Serie A.",
           "Ne ricava il tasso atteso θ̄: i gol a presenza in una partita in cui la squadra ha un attacco nella media.",
           "Dà a ogni giocatore una Gamma di partenza per il tasso, (a₀, b₀): media θ̄, incertezza che dipende dal ruolo."],
      calibra: [`Bayes empirico sulla stagione ${pr ? pr.stagione_stima : "prima"}: i coefficienti γ e la forma a di ogni ruolo sono quelli che rendono più probabili i gol stagionali osservati quell'anno, date le esposizioni.`,
                "Mediando la Poisson sulla Gamma, i gol di una stagione seguono una binomiale negativa: è la verosimiglianza che si massimizza. Si stima una volta e vale per tutta la stagione."],
      teoria: {
        idea: R`Ogni giocatore ha un tasso $\theta$: i gol che segna in media a presenza, in una partita in cui la sua squadra ha un attacco nella media. Il tasso non si vede, si vedono solo i gol. Prima della stagione si dà a $\theta$ una distribuzione, la priori: il centro dipende da quello che si sa in estate (ruolo, quotazione, gol dell'anno prima, rigori), la larghezza dal ruolo.`,
        passi: [
          ["La storia del giocatore",
           R`h = \ln\frac{S_{\text{prima}} + 10\, m_{\text{ruolo}}}{N_{\text{prima}} + 10} - \ln m_{\text{ruolo}}`,
           R`$S_{\text{prima}}$ e $N_{\text{prima}}$ sono gol e presenze della stagione prima, $m_{\text{ruolo}}$ i gol a presenza medi del ruolo. Le 10 presenze fittizie alla media del ruolo evitano che 1 gol in 2 presenze sembri un fenomeno. $h = 0$: nella media del ruolo; $h = \ln 2 \approx 0{,}69$: il doppio.`],
          ["Il tasso atteso",
           R`\ln\bar\theta = \gamma_{\text{ruolo}} + \gamma_q \ln\frac{Qt}{10} + \gamma_h\, h + \gamma_k\,\text{rigorista} + \gamma_n\,\text{nuovo}`,
           R`Un modello log-lineare: ogni termine moltiplica il tasso per un fattore $e^{\gamma \cdot x}$. $Qt$ è la quotazione iniziale del listone; rigorista vale 1 per chi ha calciato almeno un rigore l'anno prima; nuovo vale 1 per chi l'anno prima non ha giocato in Serie A.` + (pr ? ` Quest'anno ${pr.coef.lq != null ? R`$\gamma_q = ${tex(pr.coef.lq, 2)}$: raddoppiare la quotazione moltiplica il tasso per $2^{${tex(pr.coef.lq, 2)}} \approx ${tex(Math.pow(2, pr.coef.lq), 2)}$.` : ""}` : "")],
          ["La priori",
           R`\theta \sim \mathrm{Gamma}(a_0,\ b_0), \qquad a_0 = a_{\text{ruolo}}, \quad b_0 = \frac{a_{\text{ruolo}}}{\bar\theta} \qquad\Longrightarrow\qquad \mathbb{E}[\theta] = \bar\theta, \quad \frac{\text{dev. std.}}{\text{media}} = \frac{1}{\sqrt{a_{\text{ruolo}}}}`,
           R`La media è il tasso atteso; la forma $a$ dice quanto ci si fida. $a_0$ e $b_0$ si leggono come gol e partite già visti: la priori vale quanto aver visto il giocatore segnare $a_0$ gol in $b_0$ partite medie.` + (pr ? ` Quest'anno l'incertezza è ${Object.entries(pr.forma).map(([r, v]) => `del ${pct.format(1 / Math.sqrt(v))} per i ${ruoli[r] || r}`).join(", ")}.` : "")],
          [R`Come si stimano i $\gamma$ e le forme $a$`,
           R`P(S \mid E) = \int_0^\infty \mathrm{Pois}(S;\ \theta E)\ \mathrm{Gamma}(\theta;\ a, b)\, d\theta = \frac{\Gamma(a + S)}{\Gamma(a)\, S!} \Big(\frac{b}{b + E}\Big)^{a} \Big(\frac{E}{b + E}\Big)^{S}`,
           R`Per ogni giocatore della stagione ${pr ? pr.stagione_stima : "prima"}: $S$ gol con esposizione $E$, la somma delle esposizioni $w$ delle sue presenze (vedi il previsore). Non conoscendo il suo $\theta$ si fa la media su tutti i valori possibili: viene una binomiale negativa. Si scelgono i $\gamma$ e le forme $a$ che rendono massima la somma dei logaritmi di queste probabilità su tutti i giocatori.`],
        ],
        strumenti: ["loglineare", "gamma", "poisson", "binneg", "bayes_empirico", "verosimiglianza"],
      },
      esce: [["a₀, b₀: tasso di partenza e sua incertezza", "previsore"]],
      oggi: pr ? [
        ...Object.entries(pr.tasso_ruolo).map(([r, v]) => [`Tasso di partenza, ${ruoli[r] || r}`, `${num(v, 3)} gol a presenza`]),
        ["Coefficienti γ", Object.entries(pr.coef).map(([c, v]) => `${c} ${v >= 0 ? "+" : "−"}${num(Math.abs(v), 2)}`).join(" · ")],
        ["Forma a per ruolo", Object.entries(pr.forma).map(([r, v]) => `${r} ${num(v, 1)}`).join(" · ")],
      ] : [],
      codice: "titoli/tasso.py · stima_priori()",
    },
    previsore: {
      titolo: "Previsore", sub: "Gamma-Poisson", fase: 1, col: 1,
      quando: "ogni giornata: si aggiorna con i voti e prevede la giornata dopo",
      sintesi: "La probabilità che ogni giocatore segni se entra in campo, e quella che entri.",
      entra: [["a₀, b₀", "priori"], ["presenze e gol delle giornate giocate", "voti"], ["gol attesi μ della squadra in questa partita", "dixon"]],
      fa: ["Esposizione w: i gol attesi della squadra in questa partita divisi per la media della lega.",
           "p: probabilità di segnare almeno un gol se entra in campo, dalla Gamma aggiornata del giocatore.",
           `p prudente: lo stesso calcolo con il tasso al quantile ${pct.format(pv.quantile_prudente || 0.3)} invece che alla media.`,
           `p gioca: media mobile delle presenze; chi non ha storia parte dal ${pct.format(pv.p_gioca_nuovo || 0.3)}.`,
           "Dopo la giornata aggiorna il tasso con i gol fatti e l'esposizione avuta."],
      calibra: ["Qui non si stima niente di nuovo: il tasso di ogni giocatore si aggiorna con i voti con la regola di Bayes (a + gol, b + w), partendo dalla priori.",
                `Due numeri sono fissati a priori, non ottimizzati: il peso del passato nella probabilità di giocare (${num(pv.lambda_presenze || 0.6, 1)}) e il quantile della stima prudente (${pct.format(pv.quantile_prudente || 0.3)}).`],
      teoria: {
        idea: R`Per ogni giornata la probabilità che un giocatore segni, se entra in campo, mette insieme tre cose: il suo tasso, incerto e descritto da una Gamma; quanto la sua squadra dovrebbe segnare in quella partita, l'esposizione; e il caso della partita, una Poisson. Dopo la giornata i gol fatti aggiornano la Gamma con la regola di Bayes.`,
        passi: [
          ["L'esposizione della partita",
           R`w = \frac{\mu_{\text{squadra}}}{\bar\mu_{\text{lega}}}`,
           R`$\mu_{\text{squadra}}$ sono i gol attesi della squadra in questa partita, dal Dixon-Coles; $\bar\mu_{\text{lega}}$ è la media dei gol attesi di tutte le squadre nella stagione, fino a questa giornata. $w = 1{,}3$: una partita in cui la squadra dovrebbe segnare il 30% più del solito.`],
          ["I gol del giocatore, se il tasso fosse noto",
           R`X \mid \theta \sim \mathrm{Pois}(\theta\, w) \qquad\Longrightarrow\qquad P(X \ge 1 \mid \theta) = 1 - e^{-\theta w}`,
           R`I gol in partita sono una Poisson con media tasso per esposizione.`],
          ["La probabilità di segnare",
           R`p = \int_0^\infty \big(1 - e^{-\theta w}\big)\ \mathrm{Gamma}(\theta;\ a, b)\, d\theta = 1 - \Big(\frac{b}{b + w}\Big)^{a}`,
           R`Il tasso non è noto: si fa la media su tutti i valori, pesati dalla Gamma, e l'integrale ha una forma chiusa. Viene un po' meno di $1 - e^{-\bar\theta w}$ con $\bar\theta = a/b$: a parità di media, l'incertezza abbassa la probabilità di segnare.`],
          ["La probabilità prudente",
           R`p_{\text{prud}} = 1 - e^{-\theta_{${tex(pv.quantile_prudente || 0.3, 1)}}\, w}, \qquad P\big(\theta \le \theta_{${tex(pv.quantile_prudente || 0.3, 1)}}\big) = ${tex(pv.quantile_prudente || 0.3, 1)}`,
           R`Lo stesso calcolo con un tasso basso ma plausibile: il quantile al ${pct.format(pv.quantile_prudente || 0.3)} della Gamma del giocatore. Serve al vantaggio prudente.`],
          ["Dopo la giornata: la regola di Bayes",
           R`f(\theta \mid X) \;\propto\; \underbrace{(\theta w)^{X} e^{-\theta w}}_{\text{Poisson}}\ \underbrace{\theta^{a - 1} e^{-b\theta}}_{\text{Gamma}} \;\propto\; \theta^{(a + X) - 1}\, e^{-(b + w)\theta} \qquad\Longrightarrow\qquad a \leftarrow a + X, \quad b \leftarrow b + w`,
           R`Solo per chi è entrato in campo: chi resta in panchina non dice niente sul suo tasso. Partita dopo partita $a$ e $b$ sono fatti sempre più di dati veri, e la priori conta sempre meno.`],
          ["La probabilità di giocare",
           R`p_{\text{gioca}} \leftarrow ${tex(pv.lambda_presenze || 0.6, 1)}\; p_{\text{gioca}} + ${tex(1 - (pv.lambda_presenze || 0.6), 1)}\; \mathbf{1}[\text{entrato in campo}]`,
           R`Una media mobile delle presenze. Parte dalla quota di presenze della stagione prima, fra il 5% e il 90%; chi l'anno prima non ha giocato in Serie A ma è nel listone parte dal ${pct.format(pv.p_gioca_nuovo || 0.3)}.`],
        ],
        strumenti: ["poisson", "gamma", "bayes", "quantile", "media_mobile", "brier"],
      },
      esce: [["p, p prudente, p gioca", "combinatore"], ["p gioca", "selezione"], ["gol ed esposizioni di ognuno", "quote"]],
      oggi: oggi(st.tot && ["Qualità, tutte le giornate", `skill ${pctS.format(st.tot.skill)} su ${st.tot.n} presenze`],
        st.tot && ["Brier modello / ruolo", `${num(st.tot.brier_modello, 4)} / ${num(st.tot.brier_ruolo, 4)}`]),
      nota: "La skill dice di quanto il Brier del modello è più basso di quello della sola frequenza di gol del ruolo: positivo vuol dire che il modello distingue chi segna di più.",
      codice: "titoli/previsore.py · tabella(), titoli/tasso.py · psi()",
    },
    dixon: {
      titolo: "Dixon-Coles", sub: "gol attesi delle squadre", fase: 1, col: 2,
      quando: "ogni giornata, prima delle partite",
      sintesi: "Quanti gol si aspetta da ogni squadra in ogni partita, e la probabilità di ogni punteggio.",
      entra: [["partite e gol fino a ieri", "risultati"]],
      fa: ["Stima un attacco e una difesa per ogni squadra e il vantaggio del campo.",
           "Per ogni partita della giornata dà i gol attesi delle due squadre e la matrice delle probabilità di ogni punteggio.",
           "Per la giornata da giocare usa solo le partite giocate prima, senza gli anticipi della stessa giornata."],
      calibra: [`Ristimato a ogni giornata sulle partite degli ultimi ${Math.round((dc.window_days || 1100) / 365)} anni, pesate per età: una partita pesa la metà dopo ${dc.half_life || 270} giorni. Il bersaglio mescola gol (${pct.format(dc.w_goals || 0.6)}) e tiri in porta.`,
                `Un prior (σ ${num(dc.sigma || 1.5, 1)}) tiene vicino alla media chi ha pochi dati; le neopromosse partono più deboli (${num(dc.promoted || -0.2, 1)}). ρ = ${num(dc.rho || -0.08, 2)} corregge i punteggi bassi e un fattore ${num(dc.stretch || 1.15, 2)} allarga la distanza fra le squadre in previsione.`,
                "Questi iperparametri sono stati scelti una volta, sulle stagioni dal 2012-13 al 2018-19, minimizzando l'errore delle probabilità dei risultati (RPS)."],
      teoria: {
        idea: R`Ogni squadra ha due numeri, attacco e difesa. I gol di una squadra in una partita sono una Poisson, con una media che cresce con il suo attacco e cala con la difesa avversaria, più il vantaggio di giocare in casa. Attacchi e difese si stimano tutti insieme sulle partite passate, e le più recenti pesano di più: battere una squadra forte vale più che battere una debole.`,
        passi: [
          ["I gol attesi",
           R`\ln\lambda_{\text{casa}} = \mu_0 + \text{campo} + \text{att}_{\text{casa}} - \text{dif}_{\text{trasf}}, \qquad \ln\lambda_{\text{trasf}} = \mu_0 + \text{att}_{\text{trasf}} - \text{dif}_{\text{casa}}`,
           R`$\mu_0$ è il livello dei gol del campionato, campo il vantaggio di giocare in casa, uguale per tutte. Un attacco di $+0{,}2$ vuol dire $e^{0{,}2} \approx 1{,}22$: il 22% di gol in più di una squadra media contro la stessa difesa.`],
          ["Cosa si cerca di spiegare",
           R`y = ${tex(dc.w_goals || 0.6, 1)}\ \text{gol} + ${tex(1 - (dc.w_goals || 0.6), 1)}\ \kappa \cdot \text{tiri in porta}, \qquad \kappa = \frac{\text{gol del campionato}}{\text{tiri in porta del campionato}}`,
           R`I tiri in porta sono meno casuali dei gol: mescolarli rende i rating più stabili. $\kappa$ li converte in gol, così $y$ resta sulla scala dei gol.`],
          ["La stima",
           R`\max\ \sum_{m} \omega_m \big(y_m \ln\lambda_m - \lambda_m\big) \;-\; \sum_{s} \frac{(\text{att}_s - c_s)^2 + (\text{dif}_s - c_s)^2}{2 \cdot ${tex(dc.sigma || 1.5, 1)}^2}, \qquad \omega_m = 2^{-\text{età}_m / ${dc.half_life || 270}}`,
           R`La prima somma è la log-verosimiglianza di Poisson (senza i termini che non dipendono dai parametri), su ogni squadra di ogni partita degli ultimi ${Math.round((dc.window_days || 1100) / 365)} anni, pesata con un'emivita di ${dc.half_life || 270} giorni. La seconda è il prior: tiene attacco e difesa vicino a $c_s$, che è 0 per tutte e $${tex(dc.promoted || -0.2, 1)}$ per le neopromosse, cioè chi non ha partite di Serie A negli ultimi 400 giorni.`],
          ["La previsione",
           R`\ln\lambda_{\text{casa}} = \mu_0 + \text{campo} + \bar c + ${tex(dc.stretch || 1.15, 2)}\,\big(\text{att}_{\text{casa}} - \text{dif}_{\text{trasf}} - \bar c\big), \qquad \bar c = \overline{\text{att}} - \overline{\text{dif}}`,
           R`In previsione le differenze fra le squadre si allargano del ${pct.format((dc.stretch || 1.15) - 1)}, senza cambiare il numero medio di gol: senza questo fattore il modello era troppo prudente sui favoriti. Lo stesso per la squadra in trasferta, senza il campo.`],
          ["I punteggi",
           R`P(x, y) \;\propto\; \tau(x, y)\ \mathrm{Pois}(x;\ \lambda_{\text{casa}})\ \mathrm{Pois}(y;\ \lambda_{\text{trasf}}), \qquad \tau(x, y) = \begin{cases} 1 - \lambda_{\text{casa}} \lambda_{\text{trasf}}\, \rho & 0\text{-}0 \\ 1 + \lambda_{\text{casa}}\, \rho & 0\text{-}1 \\ 1 + \lambda_{\text{trasf}}\, \rho & 1\text{-}0 \\ 1 - \rho & 1\text{-}1 \\ 1 & \text{altrimenti} \end{cases}`,
           R`Due Poisson indipendenti sbagliano i punteggi bassi. Con $\rho = ${tex(dc.rho || -0.08, 2)}$ lo 0-0 e l'1-1 diventano un po' più probabili, l'1-0 e lo 0-1 un po' meno. La correzione serve solo a prevedere, non entra nella stima. La matrice va fino a 10 gol per squadra e si normalizza perché sommi a 1.`],
        ],
        strumenti: ["poisson", "loglineare", "verosimiglianza", "prior_gauss", "emivita"],
      },
      esce: [["gol attesi μ di ogni squadra", "previsore"], ["probabilità dei punteggi", "scenari"]],
      oggi: [],
      codice: "models/dixon_coles.py, titoli/vivo.py · contesto_giornata()",
    },
    quote: {
      titolo: "Quote simulate", sub: "bookmaker simulato", fase: 2, col: 0,
      quando: "ogni giornata, prima delle partite",
      sintesi: "Il bookmaker contro cui si gioca. È simulato: segue la stagione, ma reagisce alla forma più piano del modello, e tiene un margine.",
      entra: [["la tabella del previsore: priori, gol ed esposizioni fino alla giornata prima, p gioca", "previsore"]],
      fa: [`La probabilità del bookmaker è quella del modello con la priori che pesa ${num(mk.lento || 3, 0)} volte di più: cambia idea più lentamente quando un giocatore segna o non segna.`,
           `Si aggiunge un rumore fisso per giocatore (σ ${num(mk.sigma_giocatore || 0.05, 2)} in logit) e uno per giocatore e giornata (σ ${num(mk.sigma_partita || 0.08, 2)}): è sempre lo stesso, così le quote non cambiano fra un giro e l'altro.`,
           `Il margine: quota = 1 / (${num(1 + (mk.aggio || 0.03), 2)} · p^${num(mk.esponente || 0.95, 2)}), arrotondata per difetto al centesimo. Cresce sulle quote lunghe: ${pct.format(margine(0.3))} a p = 30%, ${pct.format(margine(0.1))} a p = 10%.`,
           `Si quotano solo i giocatori che giocano con probabilità almeno del ${pct.format(mk.p_gioca_quotato || 0.3)}.`],
      calibra: ["Non è tarato su quote vere: i parametri sono scelti per avere un mercato credibile ma più lento del modello. Per questo il saldo misura il modello contro questo mercato, non contro un bookmaker vero.",
                "Con quote vere (per esempio da StrikerAPI) cambierebbe solo questo componente; il resto resta uguale."],
      teoria: {
        idea: R`Un bookmaker simulato. Sa quello che sa il modello, ma dà più peso alla priori: cambia idea più piano quando un giocatore si mette a segnare o smette. In più sbaglia un po' a caso, e si tiene un margine.`,
        passi: [
          ["La probabilità del bookmaker",
           R`\tilde p = 1 - \Big(\frac{${L}\, b_0 + E}{${L}\, b_0 + E + w}\Big)^{${L}\, a_0 + S}`,
           R`La stessa formula del previsore, con la priori moltiplicata per ${L}. $S$ ed $E$ sono gol ed esposizione del giocatore fino alla giornata prima. Moltiplicare $a_0$ e $b_0$ per ${L} lascia uguale la media della priori, $a_0 / b_0$, ma per spostarla servono ${L} volte più gol.`],
          ["Il rumore",
           R`\operatorname{logit} p_{\text{book}} = \operatorname{logit} \tilde p + u_i + \varepsilon_{i,t}, \qquad u_i \sim N\big(0,\ ${tex(mk.sigma_giocatore || 0.05, 2)}^2\big), \quad \varepsilon_{i,t} \sim N\big(0,\ ${tex(mk.sigma_partita || 0.08, 2)}^2\big)`,
           R`$u_i$ resta uguale per tutta la stagione: il bookmaker sopravvaluta o sottovaluta sempre quel giocatore. $\varepsilon_{i,t}$ cambia a ogni giornata. Il rumore si somma in logit, così la probabilità resta fra 0 e 1; uno scarto di $0{,}05$ in logit sposta le odds di circa il 5%. I semi sono fissi: a ogni giro escono le stesse quote.`],
          ["Il margine",
           R`o = \frac{1}{100} \Big\lfloor \frac{100}{${tex(1 + (mk.aggio || 0.03), 2)}\ p_{\text{book}}^{\,${tex(mk.esponente || 0.95, 2)}}} \Big\rfloor, \qquad \text{margine} = \frac{1/o}{p_{\text{book}}} - 1 \approx ${tex(1 + (mk.aggio || 0.03), 2)}\ p_{\text{book}}^{-${tex(1 - (mk.esponente || 0.95), 2)}} - 1`,
           R`Senza margine la quota equa sarebbe $1/p_{\text{book}}$. Il bookmaker mette al posto di $p$ un numero più grande, e la quota scende. Con l'esponente sotto 1 il margine cresce sulle quote lunghe: ${pct.format(margine(0.3))} a $p = 30\%$, ${pct.format(margine(0.1))} a $p = 10\%$. $\lfloor \cdot \rfloor$ arrotonda per difetto, qui al centesimo.`],
          ["Chi viene quotato",
           R`\text{quotato} \iff p_{\text{gioca}} \ge ${tex(mk.p_gioca_quotato || 0.3, 1)}`,
           R`Il bookmaker non quota chi gioca poco.`],
        ],
        strumenti: ["logit", "sigmoide", "normale", "quota"],
      },
      esce: [["la quota o del \"segna: sì\" di ogni giocatore", "combinatore"]],
      oggi: oggi(st.decisa && st.decisa.n_quote != null && [`Giocatori quotati nella ${nG(st.decisa.giornata)}`, String(st.decisa.n_quote)]),
      codice: "titoli/mercato.py · p_lento(), prezzo(); titoli/paper.py · quote_fisse()",
    },
    combinatore: {
      titolo: "Combinatore", sub: "modello + mercato", fase: 2, col: 1,
      quando: "ogni giornata, ristimato sulle partite giocate",
      sintesi: "Mette insieme modello e mercato in una sola probabilità, e calcola quanto rende ogni scommessa.",
      entra: [["p e p prudente", "previsore"], ["quota o", "quote"], ["gli esiti delle partite già giocate, stagione prima compresa", null]],
      fa: ["Calibra il mercato: dalla quota a una probabilità di mercato, con una regressione logistica che toglie il margine e corregge le distorsioni.",
           "Mescola modello e mercato sulla scala logit, con peso w al modello: è la p combinata.",
           "Vantaggio = p combinata × quota − 1: quanto rende in media un euro puntato.",
           `Vantaggio prudente: lo stesso con la p prudente e con la calibrazione del mercato abbassata di ${num(mk.z_prudente || 0.52, 2)} deviazioni standard.`],
      calibra: [`k₀, k₁ e w si stimano a ogni giornata per massima verosimiglianza sugli esiti già noti: la stagione prima, con le sue quote simulate, più le giornate già giocate di quest'anno.`,
                "w misura quanto il modello aggiunge al mercato: 0 vuol dire niente, 1 vuol dire che il mercato non serve.",
                "Il margine prudente tiene conto dell'incertezza su k₀ e k₁: con poche partite il mercato calibrato è meno sicuro."],
      teoria: {
        idea: R`Il modello non è l'unica fonte: anche la quota contiene informazione. Il combinatore prima traduce la quota in una probabilità corretta, togliendo il margine; poi fa una media pesata fra modello e mercato. Quanto pesa ciascuno lo dicono gli esiti già visti: se il modello aggiunge qualcosa al mercato, il suo peso cresce.`,
        passi: [
          ["Dalla quota alla probabilità di mercato",
           R`p_{\text{mercato}} = \sigma\big(k_0 + k_1\, x\big), \qquad x = \operatorname{logit}\frac{1}{o}`,
           R`Una regressione logistica degli esiti (segna sì o no) sulla probabilità implicita, in logit. Con $k_0 = 0$ e $k_1 = 1$ la probabilità implicita sarebbe già giusta; $k_0 < 0$ toglie il margine, $k_1 \neq 1$ corregge in modo diverso quote corte e lunghe.`],
          ["La media in logit",
           R`\operatorname{logit} p_c = w \operatorname{logit} p + (1 - w)\,\big(k_0 + k_1 x\big) \qquad\Longleftrightarrow\qquad \frac{p_c}{1 - p_c} = \Big(\frac{p}{1 - p}\Big)^{w} \Big(\frac{p_{\text{mercato}}}{1 - p_{\text{mercato}}}\Big)^{1 - w}`,
           R`Una media pesata sulla scala logit, cioè una media geometrica delle odds del modello e del mercato. $w = 1$: conta solo il modello; $w = 0$: solo il mercato.`],
          ["La stima di $k_0$, $k_1$ e $w$",
           R`\begin{aligned} (\hat k_0, \hat k_1) &= \arg\max_{k}\ \textstyle\sum_j \ell\big(y_j,\ p_{\text{mercato}, j}\big) \\ \hat w &= \arg\max_{0 \le w \le 1}\ \textstyle\sum_j \ell\big(y_j,\ p_{c, j}\big) \end{aligned} \qquad \ell(y, p) = y \ln p + (1 - y) \ln(1 - p)`,
           R`Le $j$ sono le presenze con una quota della stagione prima e delle giornate già giocate di questa; $y_j = 1$ se il giocatore ha segnato. Prima si stimano $k_0$ e $k_1$, poi, tenendoli fissi, $w$. Si ristima a ogni giornata.`],
          ["Il vantaggio",
           R`e = p_c\,(o - 1) - (1 - p_c) = p_c\, o - 1`,
           R`Quanto rende in media un euro se il giocatore entra in campo; se non entra la puntata è annullata e rende 0.`],
          ["Il vantaggio prudente",
           R`e_{\text{prud}} = \sigma\Big(w \operatorname{logit} p_{\text{prud}} + (1 - w)\,\big(k_0 + k_1 x - ${tex(mk.z_prudente || 0.52, 2)}\, s_x\big)\Big)\, o - 1, \qquad s_x^2 = \mathrm{Var}(\hat k_0) + 2x\, \mathrm{Cov}(\hat k_0, \hat k_1) + x^2\, \mathrm{Var}(\hat k_1)`,
           R`Due prudenze insieme: il modello con il tasso al quantile basso, e il mercato calibrato abbassato di ${num(mk.z_prudente || 0.52, 2)} errori standard, cioè preso al suo quantile del 30%. $s_x$ è l'errore standard della calibrazione per quella quota: è grande con pochi dati o con quote lontane da quelle già viste.`],
        ],
        strumenti: ["quota", "logit", "sigmoide", "regressione_logistica", "verosimiglianza", "fisher", "valore_atteso"],
      },
      esce: [["p combinata, vantaggio, vantaggio prudente", "selezione"]],
      oggi: w.length ? [[`Peso del modello, ${nG(w[w.length - 1].giornata)}`, pct.format(w[w.length - 1].w_modello)],
        ["Nelle giornate finora", `da ${pct.format(Math.min(...w.map(x => x.w_modello)))} a ${pct.format(Math.max(...w.map(x => x.w_modello)))}`]] : [],
      codice: "titoli/mercato.py · Combinatore",
    },
    selezione: {
      titolo: "Selezione", sub: "chi ha vantaggio", fase: 3, col: 0,
      quando: "ogni giornata, all'ora della decisione",
      sintesi: "Dal listone ai candidati: i giocatori su cui vale la pena pensare di puntare.",
      entra: [["p combinata, vantaggio prudente", "combinatore"], ["p gioca", "previsore"], ["gli orari delle partite", "risultati"]],
      fa: ["Toglie i giocatori delle partite già iniziate all'ora della decisione.",
           `Tiene chi gioca con probabilità almeno del ${pct.format(k.p_gioca_min)} e ha vantaggio prudente positivo.`,
           `Se sono più di ${(md.kelly || {}).max_scommesse || 60}, tiene quelli con il vantaggio prudente più alto.`],
      calibra: ["Soglie fissate a priori, non ottimizzate sul passato."],
      formula: [String.raw`\text{candidato} \iff p_{\text{gioca}} \ge ${tex(k.p_gioca_min, 1)} \ \wedge\ e_{\text{prud}} > 0 \ \wedge\ \text{partita non ancora iniziata}`],
      esce: [["i candidati", "scenari"]],
      oggi: st.decisa && st.decisa.n_quote != null ? [[`Imbuto della ${nG(st.decisa.giornata)}`, ""],
        ["quotati", String(st.decisa.n_quote)],
        st.decisa.escluse_iniziate ? ["in partite già iniziate", String(st.decisa.escluse_iniziate)] : null,
        [`giocano almeno al ${pct.format(k.p_gioca_min)}`, String(st.decisa.n_titolari)],
        ["con vantaggio positivo", String(st.decisa.n_vantaggio)],
        ["con vantaggio prudente positivo: candidati", String(st.decisa.candidati)]].filter(Boolean) : [],
      codice: "titoli/paper.py · decidi_giornata()",
    },
    scenari: {
      titolo: "Scenari", sub: `${(k.n_scenari || 2000).toLocaleString("it-IT")} giornate simulate`, fase: 3, col: 1,
      quando: "ogni giornata, all'ora della decisione",
      sintesi: "Le puntate di una giornata non sono indipendenti: se una squadra fa quattro gol vincono insieme. Qui si simulano giornate intere.",
      entra: [["i candidati con p combinata, p gioca, quota", "selezione"], ["la probabilità di ogni punteggio", "dixon"]],
      fa: [`Simula ${(k.n_scenari || 2000).toLocaleString("it-IT")} giornate possibili.`,
           "In ognuna: il risultato di ogni partita dalla matrice del Dixon-Coles, chi dei candidati entra in campo, e i gol di ogni squadra divisi fra i suoi giocatori in campo.",
           "Per ogni puntata e ogni giornata simulata: quanto rende un euro (quota − 1, −1, oppure 0 se annullata)."],
      calibra: ["La quota di gol di ogni giocatore, ω, si sceglie perché la sua probabilità di segnare negli scenari sia proprio la p combinata. Al massimo il 95% dei gol di una squadra va ai candidati; il resto ad autogol e altri giocatori.",
                "Il generatore usa un seme fisso per stagione e giornata: rifare la decisione dà le stesse puntate."],
      teoria: {
        idea: R`Le puntate di una giornata non sono indipendenti: due attaccanti della stessa squadra segnano più facilmente insieme se la squadra fa tanti gol, ma si contendono gli stessi gol. Invece di scrivere a mano queste dipendenze si simulano tante giornate complete, partita per partita, e si guarda come vanno le puntate in ognuna.`,
        passi: [
          ["Il risultato di ogni partita",
           R`(G_{\text{casa}},\ G_{\text{trasf}}) \sim P(x, y)`,
           R`Si estrae un punteggio dalla matrice del Dixon-Coles, con la correzione $\rho$.`],
          ["Chi entra in campo",
           R`J_i \sim \mathrm{Bernoulli}\big(p_{\text{gioca}, i}\big)`,
           R`Ogni candidato entra in campo o no, indipendentemente dagli altri.`],
          ["Di chi sono i gol",
           R`(X_1, \dots, X_n,\ X_{\text{altri}}) \mid G \;\sim\; \mathrm{Multinomiale}\Big(G;\ \omega_1 J_1, \dots, \omega_n J_n,\ 1 - \textstyle\sum_i \omega_i J_i\Big)`,
           R`Ogni gol della squadra va al candidato $i$ con probabilità $\omega_i$, se è in campo; il resto va ad altri giocatori o è un autogol. Così i gol di due compagni sono legati dallo stesso $G$: se la squadra ne fa tanti, è più facile che segnino tutti e due.`],
          [R`Come si sceglie $\omega_i$`,
           R`P(X_i \ge 1 \mid J_i = 1) = 1 - \sum_{g \ge 0} P(G = g)\,(1 - \omega_i)^{g} = p_{c, i}`,
           R`$\omega_i$ si trova numericamente, perché la probabilità di segnare negli scenari sia proprio la p combinata. Se $G$ fosse una Poisson di media $\mu$, i gol del giocatore sarebbero una Poisson di media $\mu\,\omega_i$. Se gli $\omega$ dei candidati di una squadra sommano a più del 95% si riducono in proporzione.`],
          ["Il rendimento di un euro",
           R`r_i^{(k)} = \begin{cases} o_i - 1 & J_i = 1,\ X_i \ge 1 \\ -1 & J_i = 1,\ X_i = 0 \\ 0 & J_i = 0 \end{cases} \qquad k = 1, \dots, ${k.n_scenari || 2000}`,
           R`Una riga per giornata simulata, una colonna per candidato: è tutto quello che serve a Kelly. Il seme è fisso per stagione e giornata, quindi rifare la decisione dà gli stessi scenari.`],
        ],
        strumenti: ["montecarlo", "binomiale", "poisson", "valore_atteso"],
      },
      esce: [["rendimenti: una riga per giornata simulata, una colonna per candidato", "kelly"]],
      oggi: oggi(st.decisa && [`Candidati simulati nella ${nG(st.decisa.giornata)}`, String(st.decisa.candidati)]),
      codice: "titoli/portafoglio.py · scenari()",
    },
    kelly: {
      titolo: "Kelly", sub: "quanto puntare", fase: 3, col: 2,
      quando: "ogni giornata, all'ora della decisione",
      sintesi: "Quanto puntare su ogni candidato per far crescere il saldo più in fretta a lungo andare, senza rischiare troppo.",
      entra: [["rendimenti sugli scenari", "scenari"], ["il saldo", "conto"]],
      fa: ["Cerca le frazioni del saldo che massimizzano la crescita media del logaritmo del saldo sulle giornate simulate.",
           `Rispetta i tetti: ${pct.format(k.cap_giocatore)} del saldo per giocatore, ${pct.format(k.cap_squadra)} per squadra, ${pct.format(k.cap_giornata)} per giornata.`,
           `Punta ${k.c === 0.5 ? "metà" : pct.format(k.c)} della frazione trovata (Kelly frazionario).`],
      calibra: [`La frazione (${num(k.c, 2)}) e i tetti sono fissati a priori, non ottimizzati sul passato. Con metà Kelly si tiene circa il ${pct.format(k.c * (2 - k.c))} della crescita con il ${pct.format(k.c * k.c)} della varianza, e ci si protegge da probabilità troppo ottimistiche.`,
                "Con una sola scommessa la frazione ottima è vantaggio / (quota − 1); con tante, correlate, si risolve un problema di ottimizzazione sugli scenari."],
      teoria: {
        idea: R`Se si punta sempre una frazione del saldo, dopo tante giornate il saldo è il prodotto dei fattori di ogni giornata. Farlo crescere il più in fretta possibile vuol dire rendere massima la media del logaritmo di quel fattore: è il criterio di Kelly. Puntare troppo è peggio che puntare poco, perché le perdite pesano più delle vincite.`,
        passi: [
          ["Perché il logaritmo",
           R`W_{t+1} = W_t\,\Big(1 + \sum_i f_i R_i\Big) \qquad\Longrightarrow\qquad g(f) = \mathbb{E}\Big[\ln\Big(1 + \sum_i f_i R_i\Big)\Big]`,
           R`$g(f)$ è la crescita per giornata. $W_t$ è il saldo, $f_i$ la frazione puntata sul giocatore $i$, $R_i$ quanto rende un euro: $o_i - 1$, $-1$ oppure $0$. A lungo andare il saldo cresce come $e^{T\, g(f)}$ dopo $T$ giornate.`],
          ["Una scommessa sola",
           R`g(f) = p \ln\big(1 + f\,(o - 1)\big) + (1 - p) \ln(1 - f), \qquad g'(f^*) = 0 \;\Longrightarrow\; f^* = \frac{p\, o - 1}{o - 1} = \frac{e}{o - 1}`,
           R`Il vantaggio diviso per la vincita netta. Con $p = 30\%$ e quota $4$: $f^* = 0{,}2 / 3 \approx 6{,}7\%$ del saldo. Se il giocatore può non entrare in campo, $g$ si moltiplica per $p_{\text{gioca}}$ ma il massimo resta lo stesso.`],
          ["Tante scommesse insieme",
           R`f^* = \arg\max_{f}\ \frac{1}{K} \sum_{k=1}^{K} \ln\Big(1 + \sum_i f_i\, r_i^{(k)}\Big)`,
           R`Con scommesse legate fra loro non c'è una formula: il valore atteso si approssima con la media sulle ${(k.n_scenari || 2000).toLocaleString("it-IT")} giornate simulate, e il massimo si cerca numericamente.`],
          ["I tetti",
           R`f_i \le ${Math.round(k.cap_giocatore * 100)}\%, \qquad \sum_{i \in \text{squadra}} f_i \le ${Math.round(k.cap_squadra * 100)}\%, \qquad \sum_i f_i \le ${Math.round(k.cap_giornata * 100)}\%`,
           R`Valgono sulle frazioni puntate davvero, quelle già moltiplicate per $c$: limitano quanto si può perdere con un solo giocatore, una sola squadra, una sola giornata.`],
          ["Kelly frazionario",
           R`f = c\, f^*, \qquad g(c\, f^*) \approx c\,(2 - c)\ g(f^*), \qquad \mathrm{Var} \propto c^2, \qquad c = ${tex(k.c, 2)}`,
           R`Con $c = ${tex(k.c, 2)}$ si tiene circa il ${pct.format(k.c * (2 - k.c))} della crescita con il ${pct.format(k.c * k.c)} della varianza. Protegge anche dagli errori del modello: se le probabilità sono troppo ottimiste Kelly pieno punta troppo, e puntando il doppio di $f^*$ la crescita è già circa zero.`],
        ],
        strumenti: ["kelly_log", "valore_atteso", "montecarlo", "ottimizzazione"],
      },
      esce: [["frazioni f del saldo", "schedina"]],
      oggi: [["Saldo attuale", eur.format(st.saldo)],
        ["Tetto per giocatore", eur.format(k.cap_giocatore * st.saldo)],
        ["Tetto per squadra", eur.format(k.cap_squadra * st.saldo)],
        ["Tetto per giornata", eur.format(k.cap_giornata * st.saldo)]],
      codice: "titoli/portafoglio.py · kelly()",
    },
    schedina: {
      titolo: "Schedina", sub: "le puntate", fase: 4, col: 2,
      quando: "una volta per giornata, al primo giro di domus dopo i voti della giornata prima",
      sintesi: "Le frazioni diventano euro: è la schedina che trovi nella pagina del portafoglio.",
      entra: [["frazioni f", "kelly"], ["il saldo", "conto"], ["gli orari: quando si decide", "risultati"]],
      fa: ["Puntata = frazione × saldo, arrotondata al centesimo.",
           `Sotto ${eur.format(D.puntata_minima)} il bookmaker non accetta la puntata: si lascia perdere, senza arrotondare per eccesso.`,
           "Si decide una volta per giornata e non si cambia più. È una simulazione: nessun soldo vero."],
      calibra: ["Niente da tarare."],
      formula: [String.raw`s_i = \operatorname{arrotonda}(f_i\, W,\ 2) \quad \text{se } s_i \ge ${D.puntata_minima}\ \text{euro, altrimenti } 0`],
      esce: [["le puntate in euro", "regolamento"]],
      oggi: oggi(st.decisa && ["Ultima schedina", `${nG(st.decisa.giornata)}: ${st.decisa.puntate} puntate per ${eur.format(st.decisa.puntato)}`]),
      link: st.decisa ? [`Apri la schedina della ${nG(st.decisa.giornata)}`, `./#g${st.decisa.giornata}`] : null,
      codice: "titoli/paper.py · decidi()",
    },
    regolamento: {
      titolo: "Regolamento", sub: "con i voti", fase: 4, col: 1,
      quando: `quando escono i voti: dal primo giro ${or.ore_voti || 14} ore dopo l'inizio dell'ultima partita della giornata`,
      sintesi: "Paga o incassa ogni puntata con gli esiti veri, e mette l'atteso accanto al realizzato.",
      entra: [["le puntate", "schedina"], ["chi è entrato e chi ha segnato", "voti"], ["gli orari: quando cercare i voti", "risultati"]],
      fa: ["Entra e segna: vince puntata × (quota − 1).", "Entra e non segna: perde la puntata.",
           "Non entra in campo: puntata annullata, i soldi tornano indietro.",
           "Tiene accanto l'atteso (vinte attese, utile atteso) per vedere se le probabilità sono giuste."],
      calibra: ["Niente da tarare."],
      formula: [String.raw`\text{utile}_i = s_i\, R_i, \qquad R_i = \begin{cases} o_i - 1 & \text{entra e segna} \\ -1 & \text{entra e non segna} \\ 0 & \text{non entra (annullata)} \end{cases}`,
                String.raw`\text{utile atteso}_i = s_i\; p_{\text{gioca}}\, (p_c\, o_i - 1)`],
      esce: [["l'utile della giornata", "conto"]],
      oggi: oggi(st.ultimaReg && ["Ultima giornata regolata", nG(st.ultimaReg.giornata)],
        st.ultimaReg && ["Com'è andata", st.ultimaReg.giocate ? `${st.ultimaReg.vinte} vinte su ${st.ultimaReg.giocate} in campo, ${eurS.format(st.ultimaReg.utile)}` : "nessuna puntata in campo"],
        st.aperta && st.aperta.voti_dal && [`Prossima: ${nG(st.aperta.giornata)}`, `voti dal ${quando(st.aperta.voti_dal)}`]),
      codice: "titoli/paper.py · regola()",
    },
    conto: {
      titolo: "Conto", sub: "il saldo", fase: 4, col: 0,
      quando: "dopo ogni giornata regolata",
      sintesi: "Il saldo passa da una giornata all'altra e decide quanto si punta la volta dopo.",
      entra: [["l'utile della giornata", "regolamento"]],
      fa: [`Parte da ${eur.format(D.budget)} alla 1ª giornata.`, "Somma al saldo l'utile di ogni giornata.",
           "Il saldo nuovo fissa le puntate della giornata dopo: dopo una perdita si punta meno, dopo una vincita di più."],
      calibra: ["Niente da tarare."],
      formula: [String.raw`W_{t+1} = W_t + \sum_i s_i\, R_i, \qquad W_1 = ${D.budget}\ \text{euro}`],
      esce: [["il saldo", "kelly"], ["il saldo", "schedina"]],
      oggi: [["Saldo", eur.format(st.saldo)], ["Dall'inizio", `${eurS.format(st.saldo - D.budget)} (${pctS.format(st.saldo / D.budget - 1)})`]],
      link: ["Vai al portafoglio", "./"],
      codice: "titoli/paper.py · giornate.csv",
    },
  };
}

// ------------------------------------------------------------------ la scheda
function chip(id, testoChip) {
  if (!id) return h("span", { class: "chip-mod esterno" }, testoChip || "dall'esterno");
  return h("button", { class: "chip-mod", onclick: () => seleziona(id, true) }, testoChip || M[id].titolo);
}

// I pezzi di una formula separati da \qquad fuori da graffe e ambienti: sullo schermo
// stretto vanno a capo uno sotto l'altro invece di uscire dal riquadro.
function pezzi(tex) {
  const out = [];
  let graffe = 0, ambienti = 0, da = 0;
  for (let i = 0; i < tex.length; i++) {
    if (tex[i] === "\\" && (tex[i + 1] === "{" || tex[i + 1] === "}")) { i++; continue; }
    if (tex[i] === "{") graffe++;
    else if (tex[i] === "}") graffe--;
    else if (tex.startsWith("\\begin", i)) ambienti++;
    else if (tex.startsWith("\\end", i)) ambienti--;
    else if (!graffe && !ambienti && tex.startsWith("\\qquad", i)) { out.push(tex.slice(da, i)); i += 5; da = i + 1; }
  }
  out.push(tex.slice(da));
  return out.map(x => x.trim()).filter(Boolean);
}

// Una formula LaTeX disegnata da KaTeX; senza KaTeX resta il testo.
function formula(tex) {
  const el = h("div", { class: "f-riga" });
  for (const p of pezzi(tex)) {
    const pz = h("div", { class: "f-pezzo" });
    try {
      if (!window.katex) throw new Error("senza KaTeX");
      katex.render(p, pz, { displayMode: true, throwOnError: false, strict: "ignore", output: "htmlAndMathml" });
    } catch (e) { pz.textContent = p; }
    el.append(pz);
  }
  return el;
}

// Un testo con formule fra $...$, disegnate in riga da KaTeX.
function mat(s) {
  return String(s).split(/\$([^$]+)\$/).map((p, i) => {
    if (i % 2 === 0) return p;
    const el = h("span", { class: "f-in" });
    if (window.katex) {
      try { katex.render(p, el, { throwOnError: false, strict: "ignore" }); return el; }
      catch (e) { /* sotto: il testo */ }
    }
    el.textContent = p;
    return el;
  }).filter(x => x !== "");
}

// ------------------------------------------------------------------ gli strumenti matematici, spiegati una volta
let STR = null;
function strumenti() {
  const R = String.raw;
  return {
    logit: { nome: "Logit",
      tex: R`\operatorname{logit} p = \ln\frac{p}{1 - p}`,
      testo: R`Il logaritmo del rapporto fra la probabilità che una cosa succeda e quella che non succeda (le odds delle scommesse). Porta le probabilità, che stanno fra 0 e 1, su tutta la retta: $p = 0{,}5$ diventa $0$, $p = 0{,}1$ diventa $-2{,}2$, $p = 0{,}9$ diventa $+2{,}2$. Sulla scala logit si può sommare e fare medie senza mai uscire da 0–1, e uno spostamento pesa allo stesso modo su probabilità piccole e grandi: $+0{,}1$ in logit moltiplica le odds per $e^{0{,}1} \approx 1{,}105$.` },
    sigmoide: { nome: "Sigmoide (funzione logistica)",
      tex: R`\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \sigma(\operatorname{logit} p) = p`,
      testo: R`L'inversa del logit: riporta un numero qualsiasi a una probabilità fra 0 e 1. $\sigma(0) = 0{,}5$; per $z$ molto negativo tende a 0, per $z$ molto positivo a 1. Si fanno i conti in logit e si torna alle probabilità con $\sigma$.` },
    quota: { nome: "Quota e probabilità implicita",
      tex: R`o = 4{,}00 \;\Longrightarrow\; \frac{1}{o} = 25\%`,
      testo: R`La quota decimale $o$ è quanto torna per ogni euro puntato se la scommessa vince, puntata compresa. $1/o$ è la probabilità con cui la scommessa sarebbe in pari: la probabilità implicita. Le quote del bookmaker sono più basse di quelle eque, quindi $1/o$ è più alta della probabilità vera: la differenza è il margine.` },
    poisson: { nome: "Distribuzione di Poisson",
      tex: R`P(X = k) = \frac{\lambda^k e^{-\lambda}}{k!}, \qquad P(X \ge 1) = 1 - e^{-\lambda}`,
      testo: R`Il modello classico per contare eventi rari e indipendenti, come i gol in una partita. Ha un solo parametro, la media $\lambda$, che è anche la varianza. Con $\lambda = 0{,}3$ gol attesi la probabilità di segnare almeno un gol è $1 - e^{-0{,}3} \approx 26\%$.` },
    gamma: { nome: "Distribuzione Gamma",
      tex: R`f(\theta) = \frac{b^a}{\Gamma(a)}\, \theta^{a - 1} e^{-b\theta}, \qquad \mathbb{E}[\theta] = \frac{a}{b}, \qquad \frac{\text{dev. std.}}{\text{media}} = \frac{1}{\sqrt{a}}`,
      testo: R`Una distribuzione per numeri positivi: qui dice quanto è plausibile ogni valore del tasso di un giocatore. La forma $a$ e l'intensità $b$ si leggono come gol e partite già visti: $a = 4$, $b = 20$ è come aver visto 4 gol in 20 partite medie, tasso medio $0{,}2$ con un'incertezza del 50%. $\Gamma(a)$ è la funzione gamma, che estende il fattoriale: $\Gamma(n) = (n - 1)!$.` },
    bayes: { nome: "Regola di Bayes e priori coniugata",
      tex: R`\underbrace{f(\theta \mid \text{dati})}_{\text{dopo}} \;\propto\; \underbrace{P(\text{dati} \mid \theta)}_{\text{verosimiglianza}} \; \underbrace{f(\theta)}_{\text{prima}}`,
      testo: R`Come si aggiorna quello che si crede dopo aver visto dei dati: si moltiplica la distribuzione di prima per la probabilità dei dati, e si rinormalizza ($\propto$ vuol dire "proporzionale a"). Gamma e Poisson sono coniugate: il risultato è ancora una Gamma, con $a$ più i gol visti e $b$ più l'esposizione. Per questo l'aggiornamento è una somma.` },
    binneg: { nome: "Binomiale negativa",
      tex: R`S \mid \theta \sim \mathrm{Pois}(\theta E), \ \ \theta \sim \mathrm{Gamma}(a, b) \;\Longrightarrow\; \mathrm{Var}(S) = \mathbb{E}[S]\Big(1 + \frac{\mathbb{E}[S]}{a}\Big)`,
      testo: R`Quello che si ottiene facendo la media di una Poisson su un tasso incerto. Somiglia alla Poisson ma è più dispersa: oltre al caso delle partite c'è la differenza fra giocatori. Più $a$ è piccolo, più i giocatori con lo stesso profilo sono diversi fra loro.` },
    verosimiglianza: { nome: "Verosimiglianza e massima verosimiglianza",
      tex: R`\hat\beta = \arg\max_{\beta}\ \sum_j \ln P(\text{dato}_j \mid \beta)`,
      testo: R`La verosimiglianza è la probabilità che il modello, con parametri $\beta$, dà ai dati osservati. Si scelgono i parametri che la rendono più alta: quelli con cui quello che è successo era il meno sorprendente possibile. Si somma il logaritmo invece di moltiplicare le probabilità: è più comodo e ha lo stesso massimo. $\arg\max$ vuol dire "il valore che rende massimo".` },
    bayes_empirico: { nome: "Bayes empirico",
      tex: R`P(S \mid E;\ \gamma, a) = \int_0^\infty \mathrm{Pois}(S;\ \theta E)\ \mathrm{Gamma}\Big(\theta;\ a,\ \frac{a}{\bar\theta(\gamma)}\Big)\, d\theta`,
      testo: R`La priori non si sceglie a mano: si stima dai dati di tanti giocatori. Sulla stagione prima si cercano i parametri della priori che rendono più probabili i gol di tutti, facendo la media su tutti i tassi possibili di ognuno: è la verosimiglianza marginale.` },
    loglineare: { nome: "Modello log-lineare",
      tex: R`\ln \bar\theta = \beta_0 + \beta_1 x_1 + \beta_2 x_2 \;\Longleftrightarrow\; \bar\theta = e^{\beta_0}\, e^{\beta_1 x_1}\, e^{\beta_2 x_2}`,
      testo: R`Si scrive lineare il logaritmo invece della quantità: così ogni fattore moltiplica invece di sommare, e il risultato resta positivo. Un coefficiente $\beta = 0{,}3$ su una variabile che vale 0 o 1 vuol dire $e^{0{,}3} \approx 1{,}35$: il 35% in più.` },
    quantile: { nome: "Quantile",
      tex: R`P(\theta \le \theta_\alpha) = \alpha`,
      testo: R`Il valore sotto cui cade una frazione $\alpha$ della distribuzione. Il quantile al 50% è la mediana; quello al 30% è un valore prudente: c'è il 70% di probabilità che il valore vero sia più alto.` },
    media_mobile: { nome: "Media mobile esponenziale",
      tex: R`x_t = \lambda\, x_{t-1} + (1 - \lambda)\, y_t = (1 - \lambda) \sum_{k=0}^{t-1} \lambda^k\, y_{t-k} + \lambda^t x_0`,
      testo: R`Una media in cui il passato pesa sempre meno: l'osservazione di $k$ giornate fa pesa $\lambda^k$ volte quella di oggi. Con $\lambda = 0{,}6$ una presenza di tre giornate fa pesa $0{,}6^3 \approx 0{,}22$ volte quella di oggi. $\mathbf{1}[\cdot]$, l'indicatrice, vale 1 se la condizione è vera e 0 se no.` },
    brier: { nome: "Punteggio di Brier",
      tex: R`B = \frac{1}{N} \sum_j (p_j - y_j)^2, \qquad \text{skill} = 1 - \frac{B_{\text{modello}}}{B_{\text{ruolo}}}`,
      testo: R`Misura quanto sono buone delle probabilità: l'errore quadratico medio fra la probabilità data e l'esito ($y = 1$ se ha segnato, 0 se no). Più basso è meglio. La skill confronta il modello con una previsione banale, la frequenza di gol del ruolo: positiva vuol dire che il modello fa meglio.` },
    prior_gauss: { nome: "Prior gaussiano (penalità)",
      tex: R`-\ln L(\beta) + \sum_s \frac{(\beta_s - c_s)^2}{2\sigma^2}`,
      testo: R`Aggiungere questo termine a quello che si minimizza equivale a dire che, prima dei dati, ogni parametro $\beta_s$ è una normale centrata in $c_s$ con deviazione standard $\sigma$. Con molte partite conta poco; con poche tiene il parametro vicino a $c_s$ invece di credere a pochi risultati.` },
    emivita: { nome: "Decadimento con emivita",
      tex: R`\omega = 2^{-\text{età}/T} = 0{,}5^{\,\text{età}/T}`,
      testo: R`Un peso che si dimezza ogni $T$ giorni: una partita di $T$ giorni fa pesa la metà di una di ieri, una di $2T$ giorni un quarto. Così le squadre possono cambiare nel tempo senza buttare via il passato.` },
    normale: { nome: "Distribuzione normale",
      tex: R`\varepsilon \sim N(0, \sigma^2): \qquad P(|\varepsilon| \le \sigma) \approx 68\%, \qquad P(|\varepsilon| \le 2\sigma) \approx 95\%`,
      testo: R`La curva a campana. Qui serve per il rumore delle quote: $N(0, \sigma^2)$ è un errore che in media vale zero e di solito sta entro $\pm\sigma$.` },
    regressione_logistica: { nome: "Regressione logistica",
      tex: R`P(y = 1 \mid x) = \sigma(k_0 + k_1 x)`,
      testo: R`Il modello per un esito sì o no ($y = 1$ se il giocatore segna) in funzione di una variabile $x$: una retta sulla scala logit. $k_0$ sposta tutte le probabilità, $k_1$ cambia la pendenza. Si stima con la massima verosimiglianza, cioè rendendo minima la log-loss $-\sum_j \big[y_j \ln p_j + (1 - y_j)\ln(1 - p_j)\big]$.` },
    fisher: { nome: "Errore standard dall'informazione di Fisher",
      tex: R`\mathrm{Cov}(\hat k) \approx \big(-\nabla^2 \ln L(\hat k)\big)^{-1}`,
      testo: R`Quanto sono incerte le stime di massima verosimiglianza. Se la verosimiglianza ha un picco stretto la stima è precisa, se è piatta no: l'inversa della curvatura nel massimo ($\nabla^2$, la matrice delle derivate seconde) dà varianze e covarianze dei parametri. Con più dati il picco si stringe.` },
    valore_atteso: { nome: "Valore atteso di una scommessa",
      tex: R`\mathbb{E}[R] = p\,(o - 1) + (1 - p)\,(-1) = p\,o - 1`,
      testo: R`Quanto rende in media un euro: si vince $o - 1$ con probabilità $p$ e si perde l'euro con probabilità $1 - p$. Positivo vuol dire scommessa favorevole. Con $p = 30\%$ e quota $4$: $0{,}3 \cdot 4 - 1 = +0{,}20$, cioè 20 centesimi per euro.` },
    montecarlo: { nome: "Metodo Monte Carlo",
      tex: R`\mathbb{E}[g(X)] \approx \frac{1}{K} \sum_{k=1}^{K} g\big(X^{(k)}\big), \qquad \text{errore} \propto \frac{1}{\sqrt{K}}`,
      testo: R`Quando un valore atteso è troppo complicato da calcolare con le formule, si simulano tante volte gli esiti e si fa la media. Con $K = 2000$ simulazioni l'errore è circa il 2% della deviazione standard di quello che si misura.` },
    binomiale: { nome: "Bernoulli, binomiale e multinomiale",
      tex: R`J \sim \mathrm{Bernoulli}(p): \ P(J = 1) = p, \qquad X \sim \mathrm{Bin}(n, \omega): \ P(X = k) = \binom{n}{k} \omega^k (1 - \omega)^{n - k}`,
      testo: R`La Bernoulli è un lancio di moneta truccata: entra in campo sì o no. La binomiale conta i successi su $n$ lanci: se la squadra fa $n$ gol e ognuno è del giocatore con probabilità $\omega$, i suoi gol sono $\mathrm{Bin}(n, \omega)$. La multinomiale fa lo stesso con più giocatori insieme: ogni gol va a uno solo.` },
    kelly_log: { nome: "Crescita logaritmica",
      tex: R`W_T = W_1 \prod_{t=1}^{T} (1 + R_t) \;\Longrightarrow\; \frac{1}{T} \ln\frac{W_T}{W_1} = \frac{1}{T} \sum_{t=1}^{T} \ln(1 + R_t) \;\longrightarrow\; \mathbb{E}\big[\ln(1 + R)\big]`,
      testo: R`Se ogni volta si punta una frazione del saldo, il saldo si moltiplica di giornata in giornata. Il logaritmo trasforma il prodotto in una somma, e per la legge dei grandi numeri la media dei logaritmi tende al valore atteso: chi rende massimo $\mathbb{E}[\ln(1 + R)]$ fa crescere il saldo più in fretta a lungo andare. Siccome $\ln 0 = -\infty$, non si rischia mai tutto il saldo.` },
    ottimizzazione: { nome: "Ottimizzazione con vincoli",
      tex: R`\max_{f}\ g(f) \quad \text{con} \quad 0 \le f_i \le \bar f_i, \quad A f \le c`,
      testo: R`Cercare il massimo di una funzione rispettando dei vincoli. La crescita logaritmica è concava, cioè ha un solo massimo: un metodo numerico (qui SLSQP) lo trova in pochi passi partendo da zero e seguendo la pendenza.` },
  };
}

// La sezione del modello matematico: l'idea, la struttura passo per passo, gli strumenti.
function teoria(t) {
  STR = STR || strumenti();
  const usati = (t.strumenti || []).filter(k => STR[k]);
  return h("div", { class: "blocco teoria" },
    h("h3", null, "IL MODELLO MATEMATICO"),
    h("p", { class: "idea" }, mat(t.idea)),
    h("h4", { class: "t-sez" }, "La struttura, passo per passo"),
    h("ol", { class: "passi-mat" }, t.passi.map(([titolo, f, testo]) =>
      h("li", null, h("h5", null, mat(titolo)), formula(f), h("p", null, mat(testo))))),
    usati.length ? h("h4", { class: "t-sez" }, "Gli strumenti matematici") : null,
    usati.length ? h("div", { class: "strumenti" }, usati.map(k =>
      h("div", { class: "strumento" }, h("h5", null, STR[k].nome), formula(STR[k].tex), h("p", null, mat(STR[k].testo))))) : null);
}

// La scheda del componente id nel contenitore box; extra: nodi da mettere dopo la sintesi.
function scheda(box, id, extra, vuoto) {
  if (!id || !M[id]) {
    box.replaceChildren(h("p", { class: "vuota" }, vuoto || "Clicca un componente per aprirne la scheda."));
    return;
  }
  const m = M[id];
  const elenco = (righe, verso) => h("ul", null, righe.map(([t, da]) =>
    h("li", null, t, h("span", { class: "da" }, verso === "da" ? (da ? "da " : "") : "a ", chip(da)))));
  const flusso = h("div", { class: "flusso" },
    h("div", { class: "blocco" }, h("h3", null, "COSA ENTRA"), elenco(m.entra, "da")),
    h("div", { class: "passa", "aria-hidden": "true" }, "→"),
    h("div", { class: "blocco" }, h("h3", null, "COSA SUCCEDE"), h("ol", null, m.fa.map(t => h("li", null, t)))),
    h("div", { class: "passa", "aria-hidden": "true" }, "→"),
    h("div", { class: "blocco" }, h("h3", null, "COSA ESCE"), elenco(m.esce, "a")));
  const formule = m.teoria ? teoria(m.teoria) : m.formula && m.formula.length
    ? h("div", { class: "blocco formule" }, h("h3", null, "IN FORMULE"), m.formula.map(formula)) : null;
  const oggi = m.oggi && m.oggi.length ? h("table", { class: "kv" }, h("tbody", null,
    m.oggi.map(([k, v]) => h("tr", null, h("td", null, k), h("td", null, v))))) : h("p", null, "Niente di specifico da mostrare per oggi.");
  const sotto = h("div", { class: "sotto" },
    h("div", { class: "blocco" }, h("h3", null, "COME È CALIBRATO"), m.calibra.map(t => h("p", null, t))),
    h("div", { class: "blocco" }, h("h3", null, "OGGI"), oggi, m.nota ? h("p", { class: "nota", style: "margin-top:8px" }, m.nota) : null,
      m.link ? h("p", { style: "margin-top:10px;font-size:14px" }, h("a", { href: m.link[1] }, m.link[0] + " →")) : null));
  // replaceChildren scriverebbe "null": i pezzi assenti si tolgono prima
  box.replaceChildren(...[
    h("div", { class: "scheda-testa" }, h("h2", null, m.titolo), h("span", { class: "badge" }, m.quando)),
    h("p", { class: "sintesi" }, m.sintesi), extra, flusso, formule, sotto,
    h("p", { class: "codice" }, "Nel codice: ", h("code", null, "fantarepo/" + m.codice.split(", ").join(", fantarepo/")))].filter(Boolean));
  segnaLarghe(box);
}

// Le formule più larghe del riquadro scorrono: una sfumatura a destra lo dice, finché non si arriva in fondo.
function segnaLarghe(radice) {
  for (const pz of (radice || document).querySelectorAll(".f-pezzo")) {
    const aggiorna = () => pz.classList.toggle("scorre", pz.scrollLeft + pz.clientWidth < pz.scrollWidth - 2);
    aggiorna();
    if (!pz.dataset.ascolta) { pz.dataset.ascolta = "1"; pz.addEventListener("scroll", aggiorna, { passive: true }); }
  }
}
let attesaLarghe;
addEventListener("resize", () => { clearTimeout(attesaLarghe); attesaLarghe = setTimeout(() => segnaLarghe(), 200); });
