"""Terza tornata: vantaggi di tipo diverso, trade dall'apertura alla chiusura della stessa seduta.

Non si cerca piu' un segnale di prezzo intraday ma un vantaggio legato a calendario, eventi e
meccanica di apertura, documentato in letteratura. Dati giornalieri Yahoo (apertura e chiusura
ufficiali) dal 2005: 20 anni bastano per vedere se un effetto da pochi trade l'anno e' robusto.

Regole fissate prima di vedere i dati, tutte open -> close (niente posizioni overnight), salvo B2:
  R1 gap_fade      gap di apertura oltre 1 dev. std. (60 sedute) -> contro il gap
  R2 gap_follow    stesso filtro -> nel verso del gap
  R3 reversal      ieri oltre 1,5 dev. std. -> oggi nel verso opposto
  R4 turn_month    long l'ultima seduta del mese e le prime 3 del mese successivo
  R5 pre_holiday   long nella seduta prima di una chiusura infrasettimanale
  R6 opex          long il terzo venerdi' del mese (scadenza opzioni)
  R7 weekday_oos   ogni anno il giorno della settimana migliore dei 5 anni prima, nel suo verso
  R8 first_hour?   (non testabile con dati giornalieri, escluso)
  B1 every_day     long ogni giorno open -> close (riferimento)
  B2 overnight     long close -> open (riferimento, paga il finanziamento di una notte)

  python -m research.altmarkets.calendar
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import pandas as pd

from . import data

# costo andata e ritorno in punti base per CFD indice (spread Saxo + slittamento), base e stress
MARKETS = {"^GDAXI": ("Germany 40", 2.0), "^GSPC": ("US 500", 2.0), "^NDX": ("US Tech 100", 2.5),
           "^STOXX50E": ("EU Stocks 50", 5.0)}
OVERNIGHT_FIN_BP = 1.2   # finanziamento CFD per notte (circa 3% annuo + markup)


def load_daily(ticker, cache):
    path = os.path.join(cache, "yahoo_daily", ticker.replace("^", "_") + ".json")
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
           f"?period1=1104537600&period2=9999999999&interval=1d")
    if os.path.exists(path) and (pd.Timestamp.now().timestamp() - os.path.getmtime(path)) < 86400:
        raw = open(path, "rb").read()
    else:
        raw = data._get(url)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "wb").write(raw)
    js = json.loads(raw)["chart"]["result"][0]
    q = js["indicators"]["quote"][0]
    df = pd.DataFrame({"open": q["open"], "close": q["close"]},
                      index=pd.to_datetime(js["timestamp"], unit="s").normalize()).dropna()
    df = df[~df.index.duplicated(keep="last")]
    df["prev"] = df.close.shift(1)
    bad = (df.open == df.prev) | (df.open <= 0)
    print(f"{ticker}: {len(df)} sedute {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}, "
          f"aperture sospette (= chiusura precedente) {bad.mean() * 100:.1f}% scartate", flush=True)
    return df[~bad].iloc[1:]


def rules(df):
    oc = df.close / df.open - 1
    gap = df.open / df.prev - 1
    cc = df.close / df.prev - 1
    gsd = gap.rolling(60, min_periods=40).std().shift(1)
    csd = cc.rolling(60, min_periods=40).std().shift(1)
    idx = df.index
    pos = {}
    big = gap.abs() > gsd
    pos["R1_gap_fade"] = -np.sign(gap).where(big, 0)
    pos["R2_gap_follow"] = np.sign(gap).where(big, 0)
    prev_cc, prev_sd = cc.shift(1), csd.shift(1)
    pos["R3_reversal"] = -np.sign(prev_cc).where(prev_cc.abs() > 1.5 * prev_sd, 0)
    month = idx.to_period("M")
    s = pd.Series(month, index=idx)
    rank_fwd = s.groupby(s).cumcount()                    # 0 = prima seduta del mese
    rank_back = s[::-1].groupby(s[::-1]).cumcount()[::-1]  # 0 = ultima
    pos["R4_turn_month"] = ((rank_fwd <= 2) | (rank_back == 0)).astype(float)
    nxt = pd.Series(idx, index=idx).shift(-1)
    gapdays = (nxt - pd.Series(idx, index=idx)).dt.days
    wd = idx.dayofweek
    pre_h = ((gapdays > 1) & ~((wd == 4) & (gapdays == 3))).astype(float)
    pos["R5_pre_holiday"] = pre_h
    third_fri = (wd == 4) & (idx.day >= 15) & (idx.day <= 21)
    pos["R6_opex"] = pd.Series(third_fri.astype(float), index=idx)
    w = pd.Series(0.0, index=idx)
    for y in range(idx[0].year + 5, idx[-1].year + 1):
        past = (idx.year >= y - 5) & (idx.year < y)
        m = oc[past].groupby(wd[past]).mean()
        best = m.abs().idxmax()
        w[(idx.year == y) & (wd == best)] = np.sign(m[best])
    pos["R7_weekday_oos"] = w
    pos["B1_every_day"] = pd.Series(1.0, index=idx)
    out = {k: pd.DataFrame({"pos": v.fillna(0), "ret": oc}) for k, v in pos.items()}
    on = (df.open / df.prev - 1).shift(-1)                 # stasera close -> domani open
    out["B2_overnight"] = pd.DataFrame({"pos": 1.0, "ret": on}).dropna()
    return out


def summarize(name, d, rt_bp, fin_bp=0.0, split=0.6):
    d = d[d.pos != 0]
    if d.empty:
        return {"strategy": name, "trades": 0}
    net = d.pos * d.ret - rt_bp / 1e4 - fin_bp / 1e4
    yrs = (d.index[-1] - d.index[0]).days / 365.25
    cut = d.index[int(len(d) * split)]
    t = lambda x: x.mean() / (x.std() / math.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else float("nan")
    yearly = net.groupby(net.index.year).sum()
    eq = (1 + net).cumprod()
    return {"strategy": name, "trades": len(d), "per_year": round(len(d) / yrs, 1),
            "gross_bp": round((d.pos * d.ret).mean() * 1e4, 2), "net_bp": round(net.mean() * 1e4, 2),
            "net_ann_%": round(net.sum() / yrs * 100, 2), "t_stat": round(t(net), 2),
            "t_IS": round(t(net[net.index < cut]), 2), "t_OOS": round(t(net[net.index >= cut]), 2),
            "net_bp_last5y": round(net[net.index >= net.index[-1] - pd.DateOffset(years=5)].mean() * 1e4, 2),
            "maxDD_%": round(((eq / eq.cummax()) - 1).min() * 100, 1),
            "pos_years": f"{(yearly > 0).sum()}/{len(yearly)}", "hit_%": round((net > 0).mean() * 100, 1)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="data_cache")
    ap.add_argument("--out", default=os.path.join("research", "altmarkets", "results"))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for tk, (name, cost) in MARKETS.items():
        df = load_daily(tk, a.cache)
        for k, d in rules(df).items():
            for mult, cname in ((1, "base"), (2, "stress")):
                fin = OVERNIGHT_FIN_BP if k == "B2_overnight" else 0.0
                r = summarize(f"{name}|{k}", d, cost * mult, fin)
                r["costs"] = cname
                rows.append(r)
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(a.out, "summary_calendar.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 500)
    print(f"\n===== CALENDARIO ED EVENTI ({len(tab) // 2} prove; con tante prove serve |t| > 3) =====")
    print(tab.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
