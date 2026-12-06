# Backtest del momentum intraday (Germany 40, EU Stocks 50, Italy 40)

Ipotesi (Gao, Han, Li, Zhou, JFE 2018, e repliche sugli indici): il rendimento dalla chiusura
precedente alla fine della prima mezz'ora predice il segno dell'ultima mezz'ora. Qui la si prova sui
CFD indice Saxo che il bridge puo' negoziare, con i costi Saxo e senza posizioni overnight.

## Dati

| fonte | strumento | barre | storia | limiti |
| --- | --- | --- | --- | --- |
| Dukascopy | `DEUIDXEUR`, `EUSIDXEUR` | 1 minuto, bid e ask | dal 2013 circa | CFD di un altro broker: segue il future, non e' il prezzo Saxo |
| Yahoo Finance | `^GDAXI`, `^STOXX50E`, `FTSEMIB.MI` | 5 e 30 min / 60 min | 60 giorni / 730 giorni | indice a contanti, nessuno spread; il FTSE MIB c'e' solo qui |
| CSV | qualsiasi | qualsiasi | | colonne `time,open,high,low,close[,spread]` |

Con le barre orarie il segnale diventa la prima ora (09:00 -> 10:00) e il trade resta 17:00 -> 17:30.
I file scaricati finiscono in `data_cache/` (ignorata da git).

## Costi

`costs.py` usa la formula del validatore: spread Saxo x quantita' x valore del punto + costo fisso per
lato (Tobin sull'Italy 40). Base: Germany 40 1 punto, EU Stocks 50 1,5, Italy 40 8 piu' 1 EUR per lato.
Stress: spread doppio piu' un quarto di spread di slittamento per lato. Gli spread vanno confermati
nella scheda strumento di SaxoTraderGO.

## Uso

```bash
pip install pandas numpy
python3 -m research.momentum.run --market GER40 --source dukascopy --start 2016-01-01 --end 2026-11-30 --stop-k 1.5
python3 -m research.momentum.run --market EU50  --source dukascopy --start 2016-01-01 --end 2026-11-30 --stop-k 1.5
python3 -m research.momentum.run --market IT40  --source yahoo --ticker FTSEMIB.MI --interval 60m --range 730d
python3 -m research.momentum.run --market GER40 --source yahoo --ticker ^GDAXI     --interval 60m --range 730d
```

Per ogni mercato `research/momentum/results/<mercato>_<fonte>_<minuti>m/` contiene
`summary.json`, la tabella delle varianti (`variants_base.csv`, `variants_stress.csv`), i trade e
i rendimenti per anno della variante primaria.

## Protocollo contro l'overfitting

1. Una sola ipotesi primaria, fissata prima dei risultati: `on_first30`, nessun filtro, 17:00 -> 17:30.
2. Le altre 23 varianti (segnale dalle 09:00, filtro di segnale forte a 0,5 e 1 deviazione
   standard, conferma della penultima mezz'ora, uscita alle 17:20 come vuole il validatore) sono
   prove in piu': il Deflated Sharpe Ratio (`dsr`) le conta.
3. La variante "migliore" si sceglie sul primo 60% delle sedute e si giudica sul 40% restante.
4. `perm_p`: p-value di permutazione, segni casuali sugli stessi giorni con gli stessi costi.

## Test

```bash
python3 -m pytest -q tests/backtest     # dati sintetici, nessuna rete
```
