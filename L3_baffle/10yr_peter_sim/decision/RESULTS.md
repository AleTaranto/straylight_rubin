# Horseshoe avoidance: costo di coverage, beneficio, e configurazione consigliata

Analisi di decisione costruita sopra `comp_near_bright.ipynb`, aggiungendo il
pezzo che mancava: il **lato beneficio**, misurato sulle immagini reali e
disponibile in `zemax_geometry/horseshoe_summary.txt`.

Tutti i numeri sono riproducibili con gli script in questa directory
(`setup_sitcom && python <script>`). Tempo totale di calcolo: ~2 minuti.

| file | cosa fa |
|---|---|
| `empirical.py` | dati empirici del horseshoe + modello di beneficio |
| `fig_concepts.py` | fig. 1 (geometria), fig. 8 (horseshoe misurato) |
| `cost_scan.py` | costo di coverage per 10 anelli, bande r e u |
| `fig_decision.py` | fig. 2 (Pareto), 3 (misurabilita'), 4 (due lati), 6 (sensibilita') |
| `ddf_check.py` | stelle brillanti negli anelli dei campi DDF |

---

## Il quadro in tre numeri

1. Il horseshoe compare in **0.144 %** delle esposizioni (105 su 72 946), ed e'
   prodotto da **9 stelle**, di cui una (30 Alp Hya) da sola fa il 47 %.
2. Solo una frazione delle etichette ha una stella brillante nell'anello:
   **33 %** per stelle V < 2, **57 %** estendendo a V < 4.5. Il resto non ha
   nessuna stella in anello, quindi **nessun detailer puo' toccarlo**. Il
   beneficio e' strutturalmente limitato.
3. Il costo di coverage del detailer, nella configurazione migliore, e' un
   deficit di picco di **~8 mmag** su un anello largo 0.12 deg, su lo
   **0.27 %** del cielo sopra l'1 % in conteggi.

---

## Domanda 1 — esistono artifact misurabili di coverage e profondita'?

**Si', misurabili e piccoli.** Il notebook lo stabiliva gia' (`A = 0.380 ±
0.123` a 3.1 sigma per `r0 m6`, ampiezza ~0.5 di quella geometrica). Qui si
aggiungono quattro cose.

### La firma e' a due lati, e si vede (fig. 4)

Tutte le visite spostate finiscono a **esattamente** `outer + escape_margin`
(la spinta e' `outer - sep + margin`). Quindi i bordi di copertura passano da
un intervallo a un valore singolo, e deficit ed eccesso hanno la **stessa
larghezza**, `(outer - inner) + margin`:

| anello | deficit | eccesso | larghezza |
|---|---|---|---|
| nominale 1.995-2.025 | 0.245-0.290 | 3.745-3.790 | 0.045 |
| r0 1.95-2.05 | 0.200-0.315 | 3.700-3.815 | 0.115 |
| emp 1.99-2.11 | 0.240-0.375 | 3.740-3.875 | 0.135 |
| r1 1.90-2.10 | 0.150-0.365 | 3.650-3.865 | 0.215 |

Il modello diretto trova entrambi, ai raggi previsti e con segno giusto: per
`r0`, deficit **-2.23 %** e eccesso **+0.49 %** (geometrici, banda r). La
coppia correlata a 3.6 deg di distanza e' una firma che il caos di scheduling
non produce, ed e' un'evidenza molto piu' forte del solo deficit.

> **Da correggere nel notebook.** `ring_windows()` definisce la finestra di
> eccesso come `(outer + FOV - 0.02, outer + FOV + width + 0.05)`, cioe'
> [3.78, 3.92] per il preset 0, mentre l'eccesso dell'ensemble sta in
> [3.70, 3.815]: **spostata di ~0.1 deg verso l'esterno**. La finestra e'
> comunque calcolata e mai usata nelle celle 31/41/43.

### La banda u non e' 3 volte peggiore (risultato controintuitivo)

L'aspettativa era che la banda u, con un quarto delle visite di r, mostrasse
un deficit relativo ~3x maggiore. **Falso**: l'ampiezza e' un rapporto
geometrico e il numero di visite si semplifica.

| banda | picco deficit geom. (r0) | area >0.5 % per stella |
|---|---|---|
| r | -2.23 % | 0.311 deg² |
| u | -2.28 % | 0.514 deg² |

Cio' che peggiora in u e' l'**area** (~1.65x, perche' meno visite = copertura
piu' granulosa = piu' pixel oltre soglia) e il rumore statistico, non il
deficit. Le sei bande restano la priorita', ma per **sensibilita'**, non
perche' u nasconda un artifact piu' grande.

### Cosa serve per decidere su `r0 m4` e `r0 m5` (fig. 6)

`errA` scala come `5.2 / sqrt(N)`, calibrato sui tre punti misurati:

| run | errA ora | errA a 6 bande | sigma da 0 |
|---|---|---|---|
| `r0 m5` | 0.220 | 0.089 | 1.6 -> **3.8** |
| `r0 m4` | 0.406 | 0.164 | 0.8 -> 1.9 |

Le sei bande **bastano per `m5`, non per `m4`**: con 171 stelle isolate
esistenti entro V<4 nel cielo osservabile, `m4` resta inconcludente anche a
sei bande. Per chiuderlo servono piu' run, non piu' bande.

### Resta aperto

Injection-recovery dello stimatore (il test nullo ha residui a ~2 sigma),
e il test anno-per-anno della retroazione dello scheduler, che e' l'unica
spiegazione proposta per `A ≈ 0.5` e che regge tutto il riferimento `A_r1`.

---

## Domanda 2 — quale (r, mag) minimizza l'artifact senza lasciar passare il horseshoe?

### Il dato empirico sposta le premesse

Il meccanismo, misurato sulle immagini, vive in **2.00-2.10 deg** con bordo
netto a 2.00 (zero etichette sotto), e si spegne fra **V = 3 e V = 4.5** (il
tasso crolla da 41 % a 1.9 %, Cochran-Armitage z = -10.8). Ne segue (fig. 8):

* il preset 0 (**1.95-2.05**) spreca meta' della sua larghezza sotto 2.00,
  dove il tasso misurato e' **0 %**, e manca 2.05-2.10, dove e' ancora 4.3 %;
* i `mag_limit` simulati **4, 5, 6** sono 1-2 magnitudini piu' profondi del
  necessario. Il limite non e' un'incognita: il dato indica ~4.

### Il piano costo-beneficio (fig. 2)

Costo dal modello diretto, scalato all'ampiezza realistica `A = 0.536`;
beneficio dal modello empirico. Banda r, limite in V:

| anello | V< | residuo horseshoe | cielo >0.5 % | cielo >1 % | picco m5 |
|---|---|---|---|---|---|
| nominale 1.995-2.025 | 4.5 | 71.4 % | 0.000 % | 0.000 % | -1.2 mmag |
| **r0 1.95-2.05** | **4.0** | **47.3 %** | **0.39 %** | **0.076 %** | **-6.4 mmag** |
| r0 1.95-2.05 | 6.0 | 42.9 % | 3.76 % | 0.744 % | -6.4 mmag |
| **emp 1.99-2.11** | **4.5** | **33.1 %** | **1.45 %** | **0.267 %** | **-8.2 mmag** |
| emp 1.99-2.11 | 6.0 | 33.1 % | 7.89 % | 1.490 % | -8.2 mmag |
| r1 1.90-2.10 | 4.5 | 33.1 % | 14.12 % | 2.032 % | -17.5 mmag |
| r1 1.90-2.10 | 6.0 | 33.1 % | 57.49 % | 10.896 % | -17.5 mmag |

Tre conclusioni dirette:

1. **`r1` (1.90-2.10) e' strettamente dominata.** A pari beneficio (33.1 %
   residuo), `emp 1.99-2.11` costa **7.6x meno** in area di cielo sopra l'1 %
   e meta' in profondita'. Non c'e' ragione di usare il preset 1 se non come
   controllo positivo dello stimatore, che e' il ruolo che ha nel notebook.
2. **Oltre V < 4.5 si paga senza comprare nulla.** Il beneficio satura (il
   residuo resta 33.1 %), mentre l'area sopra 0.5 % va da 1.45 % a 7.89 %:
   **5.4x di costo per zero beneficio**. E' il motivo per cui `mag 6` e' la
   scelta sbagliata, pur essendo l'unica run in cui l'artifact e' rilevato.
3. **Il costo e' guidato dalla larghezza, il beneficio dall'allineamento.**
   La magnitudine moltiplica solo *quante* stelle hanno l'anello.

### Il minimo strutturale

Nessuna configurazione scende sotto **33 % di residuo**: sono le ~70 etichette
su 105 che hanno una stella in anello. Le altre 35 non ce l'hanno, e vanno
affrontate diversamente (masking in pipeline), non con il detailer.

---

## Domanda 3 — cosa suggerire operativamente

### La raccomandazione

**Anello 1.99-2.11, `mag_limit = 4.5` in V** (fig. 2, punto verde).

* copre il meccanismo misurato (2.00-2.10) con 0.01 deg di margine per lato;
* raggiunge il beneficio massimo ottenibile (33.1 % di residuo, il minimo
  strutturale);
* costa 0.27 % di cielo sopra l'1 % e ~8 mmag di picco, cioe' **7.6x meno di
  `r1`** a pari beneficio e **5.4x meno di qualunque scelta a V < 6**;
* sposta ~22 visite per stella protetta.

**Se il requisito e' piu' stretto**: `1.95-2.05` con `V < 4` costa 3.5x meno
(0.076 % del cielo sopra l'1 %) lasciando un residuo del 47 % invece del 33 %.
E' il trade da discutere, e la fig. 2 lo rende esplicito.

**Da evitare**: qualunque `mag_limit` 6, e il preset 1.

### Il rischio concentrato: i DDF (`ddf_check.csv`)

L'area di cielo alterata e' una media; i DDF sono il caso in cui la media non
serve. Risultato:

| campo | visite | sep. stella piu' vicina V<4.5 |
|---|---|---|
| **DD:XMM_LSS** | **13 451** | **1.999 deg** |
| **DD:ELAISS1** | **10 867** | **2.055 deg** |
| DD:EDFS_a / _b | ~27 000 | 3.6-4.1 deg (fuori) |
| DD: RGES | ~2 100 | 2.78 deg (fuori) |

I **due campi DDF piu' osservati hanno una stella brillante dentro l'anello**,
a 1.999 e 2.055 deg. Con l'anello 1.99-2.11 entrambi vengono toccati; con
1.95-2.05 solo XMM_LSS. Sono i campi in cui la profondita' *e'* il prodotto
scientifico, quindi va deciso esplicitamente: **esentare le visite DDF dal
detailer**, o accettare il nudge e quantificarne l'effetto sulla profondita'
finale del campo. Oggi il detailer non distingue i DDF.

### Le alternative che vanno sul tavolo

| opzione | costo coverage | beneficio |
|---|---|---|
| non fare nulla + masking in pipeline | 0 | dipende dalla pipeline |
| **lista di esclusione sulle ~9 stelle** | **minimo** | **la parte dominante del 33 %** |
| detailer 1.99-2.11, V<4.5 | 0.27 % cielo >1 % | 33 % residuo (il minimo) |
| detailer 1.95-2.05, V<4 | 0.076 % | 47 % residuo |
| detailer preset 1, qualunque mag | 2-11 % | dominato |

La seconda riga merita attenzione: **9 stelle** producono le etichette in
anello e **una sola ne fa il 47 %**. Un trattamento mirato su una decina di
stelle ottiene gran parte del beneficio senza spostare 280 000 visite.

### Cosa manca ancora per una decisione definitiva

1. **Un requisito numerico.** Nessuno ha scritto quanti mmag di deficit locale
   sono accettabili. Senza, `-8 mmag` non e' ne' buono ne' cattivo. Il
   confronto con i 72 mmag di rms fra due ri-simulazioni e' suggestivo ma non
   omogeneo: quello e' caos a grande scala, questo e' una struttura
   deterministica, sempre nello stesso posto rispetto alla stessa stella.
2. **Il frame del meccanismo.** Il summary empirico trova l'eccesso di
   concentrazione maggiore nel frame del **cielo** (0.060) che della **camera**
   (0.048) e conclude che la ripetizione dei puntamenti e' la spiegazione piu'
   economica. Il legame stella-artifact e' solido (bordo netto, dose-response,
   leave-one-star-out), ma **l'origine ottica non e' confermata**. Va detto in
   apertura, non in fondo.
3. **Una run FBS con l'anello consigliato.** Qui il costo di 1.99-2.11 viene
   dal modello geometrico scalato ad `A = 0.536`. La scala e' calibrata su
   `r1`, non verificata su un anello stretto.
4. **La soglia in V vs la banda.** Il dato empirico e' in V, il detailer
   applica il limite nella banda di osservazione. `mag_limit` accetta gia' un
   dizionario per banda ed e' un grado di liberta' mai usato.

---

## Limiti di questa analisi

* **Modello di beneficio fattorizzato.** Le due tabelle empiriche (profilo
  radiale per V<2, dose-response sull'anello vincente) sono marginali, non una
  distribuzione congiunta. Si assume la distribuzione in magnitudine uguale a
  tutti i raggi. L'ancoraggio e' esatto nel punto misurato -- `benefit(2.000,
  2.050, V=2) = 35/105` -- ed e' extrapolazione fuori da li'.
* **Statistica empirica sottile.** 105 etichette, 48 notti, 9 stelle, bin
  radiali di 0.05 deg. I bordi dell'anello non sono vincolati meglio di
  ~0.02 deg, da cui il margine di 0.01 per lato nella raccomandazione.
* **Costo dal modello geometrico**, che riproduce solo lo spostamento dominante
  del detailer (non il fallback ad anello quando piu' stelle accerchiano il
  campo), con FOV approssimato a un disco di 1.75 deg (niente gap fra chip,
  vignettatura, rotazione) e 30 stelle per banda.
* **`A = 0.536`** viene dal controllo positivo `r1` del notebook, e' usato come
  costante ignorando il suo errore, e la retroazione che lo spiegherebbe non e'
  stata verificata.
* Il picco del deficit qui e' misurato sul profilo radiale mediato; la cella 22
  del notebook lo misura sul picco della mappa 2D, che e' sistematicamente piu'
  alto (0.996 % vs 0.412 % per l'anello nominale). I due non sono confrontabili
  direttamente.
