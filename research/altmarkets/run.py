"""Backtest esplorativo su crypto e Forex, al netto dei costi realistici per un residente italiano.

Uso:
  python -m research.altmarkets.run --part crypto
  python -m research.altmarkets.run --part fx
  python -m research.altmarkets.run --part all

Risultati: research/altmarkets/results/summary_<part>.csv e stampa a video.
Ricerca soltanto: non tocca alcun broker e non invia ordini.
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np
import pandas as pd

from . import data, strategies as S

# ---- costi per lato, frazione del nozionale (vedi README per le fonti)
CRYPTO_COSTS = {
    # Bitvavo/Kraken spot, taker ~0.25% + slittamento 0.02%
    "spot": {"side": 0.0027, "carry_day": 0.0},
    # perpetual EU (es. Kraken Futures): taker 0.05% + slittamento 0.02%; funding ~0.03%/giorno
    "perp": {"side": 0.0007, "carry_day": 0.0003},
    "perp_stress": {"side": 0.0012, "carry_day": 0.0005},
}
# spread retail tipico (pip) su un broker come Saxo, piu' 0.1 pip di slittamento per lato
FX_SPREAD_PIPS = {"EURUSD": 0.8, "GBPUSD": 1.2, "AUDUSD": 1.0, "USDJPY": 1.0}
FX_CARRY_DAY = 0.00004    # ~1% annuo di costo swap/markup sulle posizioni overnight (stima prudente)


def pip(sym):
    return 0.01 if sym.endswith("JPY") else 0.0001


def metrics(name: str, d: pd.DataFrame, side: float, carry: float, split: float = 0.6) -> dict:
    net = d.gross - d.turn * side - d.held * carry
    trades = d.turn.sum() / 2
    active = d[d.turn > 0]
    n_days = len(d)
    yrs = (d.index[-1] - d.index[0]).days / 365.25 if n_days > 1 else float("nan")
    ann = 365 if name.startswith("crypto") else 252
    sd = net.std()
    sharpe = net.mean() / sd * math.sqrt(ann) if sd > 0 else float("nan")
    eq = (1 + net).cumprod()
    dd = (eq / eq.cummax() - 1).min()
    cut = d.index[int(len(d) * split)]
    def sh(x):
        return x.mean() / x.std() * math.sqrt(ann) if x.std() > 0 else float("nan")
    t_stat = net.mean() / (sd / math.sqrt(n_days)) if sd > 0 else float("nan")
    per_trade = net.sum() / trades * 1e4 if trades else float("nan")
    gross_pt = d.gross.sum() / trades * 1e4 if trades else float("nan")
    yearly = net.groupby(net.index.year).sum()
    return {
        "strategy": name, "from": f"{d.index[0]:%Y-%m}", "to": f"{d.index[-1]:%Y-%m}",
        "trades": int(round(trades)), "trades_per_year": round(trades / yrs, 1) if yrs else None,
        "gross_bp_trade": round(gross_pt, 2), "net_bp_trade": round(per_trade, 2),
        "net_ann_return_%": round(net.mean() * ann * 100, 2),
        "CAGR_%": round((eq.iloc[-1] ** (1 / yrs) - 1) * 100, 2) if yrs and eq.iloc[-1] > 0 else -100.0,
        "sharpe": round(sharpe, 2), "t_stat": round(t_stat, 2),
        "sharpe_IS": round(sh(net[net.index < cut]), 2), "sharpe_OOS": round(sh(net[net.index >= cut]), 2),
        "maxDD_%": round(dd * 100, 1),
        "pos_years": f"{(yearly > 0).sum()}/{len(yearly)}",
        "hit_%": round((net[active.index] > 0).mean() * 100, 1) if len(active) else None,
    }


def run_crypto(args) -> list[dict]:
    rows = []
    for sym, start in (("BTCUSDT", "2018-01"), ("ETHUSDT", "2018-01"), ("SOLUSDT", "2021-01")):
        df = data.load_binance(sym, start, args.end, cache=args.cache, workers=args.workers)
        intr = {
            # Shen, Urquhart, Wang (2022): prima mezz'ora UTC -> ultima mezz'ora
            "first30->last30": S.intraday_momentum(df, "00:00", "00:30", "23:30", "23:30"),
            "first30->last30|k1": S.intraday_momentum(df, "00:00", "00:30", "23:30", "23:30", filter_k=1.0),
            "day->last30": S.intraday_momentum(df, "00:00", "23:30", "23:30", "23:30"),
        }
        close = S.daily_close(df, "00:00")
        trend = {f"sma{n}{'_long' if lo else '_ls'}": S.daily_trend(close, n, lo)
                 for n in (20, 50, 100) for lo in (True, False)}
        ret = close.pct_change().fillna(0).iloc[101:]
        trend["buy&hold"] = pd.DataFrame({"gross": ret, "turn": 0.0, "held": 1.0})
        trend["buy&hold"].iloc[0, 1] = 1.0
        for cost_name, c in CRYPTO_COSTS.items():
            for k, d in {**intr, **trend}.items():
                if k == "buy&hold" and cost_name != "spot":
                    continue
                if cost_name == "spot" and k.endswith("_ls"):
                    continue   # niente short sullo spot
                r = metrics(f"crypto|{sym}|{k}", d, c["side"], c["carry_day"])
                r["costs"] = cost_name
                rows.append(r)
    return rows


def run_fx(args) -> list[dict]:
    rows = []
    for sym in FX_SPREAD_PIPS:
        if args.fx_source == "yahoo":
            df = data.load_yahoo_fx(sym)
        else:
            df = data.load_dukascopy_hourly(sym, "2016-01", args.end, cache=args.cache, workers=args.workers)
        df = df[df.index.dayofweek < 5]
        med_px = df.close.median()
        side = (FX_SPREAD_PIPS[sym] / 2 + 0.1) * pip(sym) / med_px
        intr = {
            # apertura di Londra (07-08 UTC) -> ora del fix/chiusura Londra (15-16 UTC)
            "london1h->15-16": S.intraday_momentum(df, "07:00", "08:00", "15:00", "15:00"),
            # notte asiatica (21 UTC del giorno prima -> 07 UTC) -> 15-16 UTC
            "asia->15-16": S.intraday_momentum(df, "21:00", "07:00", "15:00", "15:00", prev_day_from=True),
            "london1h->19-20": S.intraday_momentum(df, "07:00", "08:00", "19:00", "19:00"),
            "day->19-20": S.intraday_momentum(df, "07:00", "19:00", "19:00", "19:00"),
        }
        close = S.daily_close(df, "20:00")
        trend = {f"sma{n}_ls": S.daily_trend(close, n) for n in (20, 50, 100)}
        for mult, cname in ((1.0, "base"), (2.0, "stress")):
            for k, d in intr.items():
                r = metrics(f"fx|{sym}|{k}", d, side * mult, 0.0)
                r["costs"] = cname
                rows.append(r)
            for k, d in trend.items():
                r = metrics(f"fx|{sym}|{k}", d, side * mult, FX_CARRY_DAY * mult)
                r["costs"] = cname
                rows.append(r)
        print(f"{sym}: spread fonte mediano {df.spread.median() / pip(sym):.2f} pip, "
              f"costo per lato usato {side * 1e4:.2f} bp", flush=True)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=("crypto", "fx", "all"), default="all")
    ap.add_argument("--end", default=(pd.Timestamp.today() - pd.offsets.MonthBegin(1)).strftime("%Y-%m"),
                    help="ultimo mese (i file mensili Binance escono a mese chiuso)")
    ap.add_argument("--cache", default="data_cache")
    ap.add_argument("--fx-source", choices=("dukascopy", "yahoo"), default="dukascopy")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=os.path.join("research", "altmarkets", "results"))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 500)
    parts = ("crypto", "fx") if a.part == "all" else (a.part,)
    for p in parts:
        rows = run_crypto(a) if p == "crypto" else run_fx(a)
        tab = pd.DataFrame(rows)
        tag = f"{p}_yahoo" if p == "fx" and a.fx_source == "yahoo" else p
        tab.to_csv(os.path.join(a.out, f"summary_{tag}.csv"), index=False)
        print(f"\n===== {p.upper()} ({len(tab)} righe; prove totali = {len(tab)}, attenzione al data mining) =====")
        print(tab.drop(columns=["from"]).to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
