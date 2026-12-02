# bridge

Bridge tra day-trader-skill e il broker. Broker scelto: **Saxo** (OpenAPI REST + streaming,
ambiente SIM). Architettura completa nel documento di progetto "Architettura del bridge Saxo".

Stato: **validatore deterministico** per due classi di strumenti: azioni di Euronext Milan e
**CFD su indice** (Germany 40, EU Stocks 50, Italy 40) a frazioni di contratto, long e short.
Client Saxo (OAuth PKCE, REST, streaming), router, supervisore, mock e server MCP arrivano negli
step successivi. Il validatore non dipende dal broker: riceve tick, lotto, valore del punto e
margine dello strumento come dati (in produzione dall'anagrafica Saxo).

## Cosa c'e'

| modulo | cosa fa |
| --- | --- |
| `market/ticksize.py` | Tick size MiFID II (Reg. UE 2017/588), fascia di liquidita' da ADNT, arrotondamento |
| `market/calendar.py` | Festivita' e fasi di seduta di Borsa Italiana (Euronext Milan, ETFplus), ora di Roma |
| `risk/limits.py` | Limiti immutabili da `config/limits.json`, modello commissioni (default Saxo, 2 EUR a ordine) |
| `risk/validator.py` | `check(order, context, limits)`: PASS/BLOCK con motivi, funzione pura |
| `risk/token.py` | Impronta SHA-256 dell'ordine e token HMAC monouso che il router richiede |
| `saxo/frames.py` | Codifica e decodifica dei frame binari dello streaming Saxo (messaggi di controllo inclusi) |
| `saxo/mock.py` | Gateway Saxo finto e offline: anagrafica, prezzi, precheck, bracket con OCO, revoche, posizioni, errori 401/409/429/400; server HTTP locale con la sola libreria standard |

## Le regole

Entrate (ogni violazione blocca): formato e lotto, strumento ammesso (default solo azioni di
Euronext Milan: gli ETF sono esclusi per motivi fiscali), kill switch, stato della connessione,
solo negoziazione continua e mai in asta di volatilita', finestra 09:15-17:00, almeno 20 minuti
al flat-by delle 17:20, quotazione fresca (10 s), spread massimo, prezzi sul tick (schema
`TickSizeScheme` di Saxo se noto, tabella ESMA altrimenti), distanza massima dall'ultimo prezzo,
niente ordini a mercato, size minima e massima in EUR, quota massima per titolo, stop e target
obbligatori (bracket nativo), perdita allo stop commissioni incluse, peso delle commissioni,
reward:risk netto, cassa con cuscinetto, perdita giornaliera realizzata e caso peggiore, entrate
e ordini al giorno, duplicati (anche ordine identico entro 15 s, che Saxo respinge), niente short,
e per le modifiche l'antifrequenza (tassa HFT).

CFD su indice, in aggiunta o al posto delle regole sopra: quantita' frazionaria (minimo e passo
dall'anagrafica, es. 0,1), nozionale = quantita' x prezzo x valore del punto, nessun minimo in EUR,
esposizione massima per strumento (`max_cfd_exposure_pct`), margine ESMA (5% indici principali,
10% Italy 40) contro al massimo `margin_buffer_pct` della cassa invece del controvalore pieno,
costo = spread x quantita' + costi fissi per lato (Tobin su Italy 40) + `cfd_fees`, short ammessi
(`allow_short_cfd`) con stop sopra e target sotto, niente inversioni in un solo ordine, tick
obbligatorio da Saxo, entrate solo 09:00-17:30 (fuori, fase `extended`: solo uscite), stop se Saxo
chiede di accettare un disclaimer.

Uscite e revoche: solo formato, tick, quantita' e strumento. Il resto diventa un avviso: uscire
deve essere sempre possibile. Una revoca troppo ravvicinata non viene bloccata ma ritardata.

Il limite Saxo di un ordine al secondo per sessione e' applicato dal router (coda), non qui.

## Configurazione

```bash
cp bridge/config/limits.example.json bridge/config/limits.json   # poi modificalo a mano
```

`limits.json` e' ignorato da git. Chiavi sconosciute o valori incoerenti fermano l'avvio.
Verifica le commissioni (`fees`) sul tuo profilo.

Credenziali Saxo: `cp bridge/config/saxo.example.json bridge/config/saxo.local.json` e inserisci
l'AppKey dell'app PKCE. Sul portale Saxo la redirect si registra senza porta
(`http://localhost/redirect`): con PKCE Saxo accetta qualsiasi porta, e il bridge ascolta
su `redirect_port` (default 12321). Il file e' ignorato da git e resta solo sul tuo PC; i token OAuth sono
salvati accanto, mai nel repository e mai in chat.

## Test

```bash
python3 -m pytest -q tests/trading_bridge     # richiede pytest
```
