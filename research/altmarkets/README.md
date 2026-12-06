# Backtest esplorativo: crypto e Forex

Domanda: la logica di momentum intraday che perde su FTSE MIB e DAX funziona meglio su crypto o Forex?
E un trend following giornaliero, con pochi trade, regge i costi?

```
python -m pip install pandas numpy
python -m research.altmarkets.run --part all
```

Dati gratuiti, senza conto: Binance public data (30 minuti, BTC/ETH dal 2018, SOL dal 2021) e Dukascopy
(candele orarie BID/ASK dal 2016 per EURUSD, GBPUSD, AUDUSD, USDJPY). Prima esecuzione: circa 5-15 minuti di download.

Strategie (fissate prima di vedere i dati):
- crypto intraday: prima mezz'ora UTC -> ultima mezz'ora (Shen, Urquhart, Wang 2022), con e senza filtro; giornata -> ultima mezz'ora
- FX intraday: prima ora di Londra o notte asiatica -> 15-16 UTC; prima ora di Londra o giornata -> 19-20 UTC
- trend giornaliero: segno(prezzo - media mobile 20/50/100 giorni), long-only o long/short

Costi per lato: crypto spot 0,27%, perpetual 0,07% + funding 0,03%/giorno (stress 0,12% + 0,05%);
FX spread retail (EURUSD 0,8 pip, GBPUSD 1,2, AUDUSD e USDJPY 1,0) + 0,1 pip, stress x2, swap ~1%/anno sulle posizioni overnight.
Orari in UTC senza correzione per l'ora legale. Le varianti intraday spot mostrano anche il lato short, che sullo spot non si può fare.

Solo ricerca: nessun broker, nessun ordine.
