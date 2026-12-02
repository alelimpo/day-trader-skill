# bridge

Bridge tra day-trader-skill e il broker. Broker scelto: **Saxo** (OpenAPI REST + streaming,
ambiente SIM). Architettura completa nel documento di progetto "Architettura del bridge Saxo".

Stato: **validatore deterministico**. Client Saxo (OAuth, REST, streaming), router,
supervisore, mock e server MCP arrivano negli step successivi. Il validatore non dipende dal
broker: conosce il mercato (Borsa Italiana) e riceve commissioni e tick dello strumento come dati.

## Cosa c'e'

| modulo | cosa fa |
| --- | --- |
| `market/ticksize.py` | Tick size MiFID II (Reg. UE 2017/588), fascia di liquidita' da ADNT, arrotondamento |
| `market/calendar.py` | Festivita' e fasi di seduta di Borsa Italiana (Euronext Milan, ETFplus), ora di Roma |
| `risk/limits.py` | Limiti immutabili da `config/limits.json`, modello commissioni (default Saxo, 2 EUR a ordine) |
| `risk/validator.py` | `check(order, context, limits)`: PASS/BLOCK con motivi, funzione pura |
| `risk/token.py` | Impronta SHA-256 dell'ordine e token HMAC monouso che il router richiede |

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

Uscite e revoche: solo formato, tick, quantita' e strumento. Il resto diventa un avviso: uscire
deve essere sempre possibile. Una revoca troppo ravvicinata non viene bloccata ma ritardata.

Il limite Saxo di un ordine al secondo per sessione e' applicato dal router (coda), non qui.

## Configurazione

```bash
cp bridge/config/limits.example.json bridge/config/limits.json   # poi modificalo a mano
```

`limits.json` e' ignorato da git. Chiavi sconosciute o valori incoerenti fermano l'avvio.
Verifica le commissioni (`fees`) sul tuo profilo.

## Test

```bash
python3 -m pytest -q tests/trading_bridge     # richiede pytest
```
