# directa-bridge

Bridge tra day-trader-skill e Directa SIM (piattaforma Darwin, dAPI su socket locali
10001/10002/10003). Architettura completa nel documento di progetto "Architettura del
bridge Directa".

Stato: **step 3, validatore deterministico**. Trasporto, router, OCO, mock server e server
MCP arrivano negli step successivi.

## Cosa c'e'

| modulo | cosa fa |
| --- | --- |
| `market/ticksize.py` | Tick size MiFID II (Reg. UE 2017/588), fascia di liquidita' da ADNT, arrotondamento |
| `market/calendar.py` | Festivita' e fasi di seduta di Borsa Italiana (Euronext Milan, ETFplus), ora di Roma |
| `risk/limits.py` | Limiti immutabili da `config/limits.json`, modello commissioni |
| `risk/validator.py` | `check(order, context, limits)`: PASS/BLOCK con motivi, funzione pura |
| `risk/token.py` | Impronta SHA-256 dell'ordine e token HMAC monouso che il router richiede |

## Le regole

Entrate (ogni violazione blocca): formato e lotto, strumento ammesso, kill switch, stato
Darwin, solo negoziazione continua e mai in asta di volatilita', finestra 09:15-17:00,
almeno 20 minuti al flat-by delle 17:20, quotazione fresca (10 s), spread massimo, prezzi sul
tick, distanza massima dall'ultimo prezzo, niente ordini a mercato, size minima e massima in
EUR, quota massima per titolo, stop obbligatorio, perdita allo stop commissioni incluse,
peso delle commissioni, reward:risk netto, cassa con cuscinetto, perdita giornaliera
realizzata e caso peggiore, entrate e ordini al giorno, duplicati, niente short, e per le
modifiche l'antifrequenza (tassa HFT).

Uscite e revoche: solo formato, tick, quantita' e strumento. Il resto diventa un avviso: uscire
deve essere sempre possibile. Una revoca troppo ravvicinata non viene bloccata ma ritardata.

## Configurazione

```bash
cp bridge/config/limits.example.json bridge/config/limits.json   # poi modificalo a mano
```

`limits.json` e' ignorato da git. Chiavi sconosciute o valori incoerenti fermano l'avvio.
Verifica le commissioni (`fees`) sul tuo profilo Directa.

## Test

```bash
python3 -m pytest -q tests/directa_bridge     # richiede pytest
```
