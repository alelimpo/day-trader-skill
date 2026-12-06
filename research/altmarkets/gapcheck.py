"""Verifica del 'gap follow' con prezzi davvero negoziabili (CFD Dukascopy al minuto, BID/ASK).

Il test giornaliero su Yahoo mostra un gap follow enorme su Euro Stoxx 50 e S&P 500. Il sospetto
e' che l'apertura ufficiale dell'indice sia 'vecchia' (calcolata con titoli non ancora scambiati),
mentre il CFD alle 09:00 ha gia' incorporato tutto il gap. Qui si rifa' il test sui minuti del CFD
gia' scaricati in data_cache/dukascopy/<SIMBOLO>/<anno>/<YYYYMMDD>_<BID|ASK>.bi5 (nessun download).

Entrata a 09:00, 09:05 o 09:15 (ora di Berlino) nel verso del gap rispetto alla chiusura 17:29
del giorno prima, uscita alle 17:29; costo = spread reale all'entrata e all'uscita + 0,5 punti.

  python -m research.altmarkets.gapcheck
"""
from __future__ import annotations

import glob
import math
import os

import numpy as np
import pandas as pd

from .data import decode_bi5


def load_cached(symbol, cache="data_cache"):
    files = sorted(glob.glob(os.path.join(cache, "dukascopy", symbol, "*", "*_BID.bi5")))
    rows = []
    for fb in files:
        fa = fb.replace("_BID.bi5", "_ASK.bi5")
        if not os.path.exists(fa):
            continue
        day = pd.Timestamp(os.path.basename(fb)[:8], tz="UTC")
        b = decode_bi5(open(fb, "rb").read(), day, 1000)
        a = decode_bi5(open(fa, "rb").read(), day, 1000)
        if b.empty or a.empty:
            continue
        b, a = b.align(a, join="inner")
        rows.append(pd.DataFrame({"mid": (b.close + a.close) / 2, "midopen": (b.open + a.open) / 2,
                                  "spr": a.close - b.close}, index=b.index))
    if not rows:
        return None
    df = pd.concat(rows).sort_index()
    df.index = df.index.tz_convert("Europe/Berlin")
    print(f"{symbol}: {df.index.normalize().nunique()} giorni in cache, "
          f"{df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}", flush=True)
    return df


def daily(df, entry):
    t = df.index.strftime("%H:%M")
    day = df.index.tz_localize(None).normalize()
    def at(hhmm, col):
        s = df[col][t == hhmm]
        s.index = day[t == hhmm]
        return s[~s.index.duplicated()]
    d = pd.concat({"e": at(entry, "midopen"), "se": at(entry, "spr"),
                   "x": at("17:29", "mid"), "sx": at("17:29", "spr")}, axis=1).dropna()
    d["prev"] = d.x.shift(1)
    return d.dropna()


def test(d, extra_pts=0.5, k=1.0, side=1):
    gap = d.e / d.prev - 1
    sd = gap.rolling(60, min_periods=40).std().shift(1)
    pos = side * np.sign(gap).where(gap.abs() > k * sd, 0)
    gross = pos * (d.x / d.e - 1)
    cost = ((d.se + d.sx) / 2 + extra_pts) / d.e
    net = (gross - cost)[pos != 0]
    g = gross[pos != 0]
    if len(net) < 10:
        return {"trades": len(net)}
    tt = lambda x: round(x.mean() / (x.std() / math.sqrt(len(x))), 2)
    yearly = net.groupby(net.index.year).sum()
    return {"trades": len(net), "gross_bp": round(g.mean() * 1e4, 2), "net_bp": round(net.mean() * 1e4, 2),
            "t_net": tt(net), "hit_%": round((net > 0).mean() * 100, 1),
            "pos_years": f"{(yearly > 0).sum()}/{len(yearly)}",
            "avg_cost_bp": round(cost[pos != 0].mean() * 1e4, 2)}


def main():
    rows = []
    for sym in ("EUSIDXEUR", "DEUIDXEUR"):
        df = load_cached(sym)
        if df is None:
            print(f"{sym}: nessun file in cache")
            continue
        for entry in ("09:00", "09:05", "09:15"):
            for side in (1, -1):
                r = test(daily(df, entry), side=side)
                r.update(symbol=sym, entry=entry, rule="gap_follow" if side == 1 else "gap_fade")
                rows.append(r)
    tab = pd.DataFrame(rows)
    os.makedirs(os.path.join("research", "altmarkets", "results"), exist_ok=True)
    tab.to_csv(os.path.join("research", "altmarkets", "results", "summary_gapcheck.csv"), index=False)
    pd.set_option("display.width", 200)
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
