"""Riga di comando del backtest.

Esempi (dalla radice del repository)::

    # Germany 40 ed Euro Stoxx 50 al minuto da Dukascopy (CFD, bid/ask), dal 2016
    python3 -m research.momentum.run --market GER40 --source dukascopy --start 2016-01-01 --end 2026-11-30
    python3 -m research.momentum.run --market EU50  --source dukascopy --start 2016-01-01 --end 2026-11-30

    # FTSE MIB (indice a contanti) da Yahoo: 60 minuti per 2 anni, 5 minuti per 60 giorni
    python3 -m research.momentum.run --market IT40 --source yahoo --ticker FTSEMIB.MI --interval 60m --range 730d
    python3 -m research.momentum.run --market IT40 --source yahoo --ticker FTSEMIB.MI --interval 5m --range 60d

Protocollo, fissato prima di guardare i risultati:

1. ipotesi primaria (una sola prova): segnale dalla chiusura precedente alla fine della prima
   mezz'ora (``on_first30``; ``on_first60`` con le barre orarie), nessun filtro, trade 17:00 -> 17:30;
2. griglia di varianti (segnale, filtro k = 0 / 0,5 / 1, conferma r12, uscita 17:30 o 17:20):
   ogni variante e' una prova in piu' e il Deflated Sharpe Ratio ne tiene conto;
3. la variante "migliore" si sceglie solo sul primo 60% delle sedute e si giudica sul restante 40%;
4. tutto con i costi base Saxo e con lo scenario stress (spread doppio + slittamento).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

from . import data, metrics
from .costs import SAXO
from .strategy import Variant, daily_table, grid, simulate_eur, trades

DUKA_SYMBOL = {"GER40": "DEUIDXEUR", "EU50": "EUSIDXEUR"}


def load(args) -> pd.DataFrame:
    if args.source == "dukascopy":
        return data.load_dukascopy(DUKA_SYMBOL[args.market], args.start, args.end, cache=args.cache,
                                   workers=args.workers)
    if args.source == "yahoo":
        return data.load_yahoo(args.ticker, args.interval, args.range, cache=args.cache)
    return data.load_csv(args.csv, args.freq)


def variants_for(freq: int):
    if freq >= 60:
        # con le barre orarie non c'e' il prezzo delle 16:30: niente conferma r12
        return grid(signals=("first60", "on_first60"), r12=(False,), windows=(("17:00", "17:30"),)), \
            Variant("on_first60", 0.0, False, "17:00", "17:30")
    if freq > 10:
        return grid(windows=(("17:00", "17:30"),)), Variant("on_first30", 0.0, False, "17:00", "17:30")
    return grid(), Variant("on_first30", 0.0, False, "17:00", "17:30")


def evaluate(bars, tab, variants, cost, capital, exposure):
    rows, keep = [], {}
    for v in variants:
        tr = trades(bars, tab, v, cost)
        eur = simulate_eur(tr, cost, capital, exposure)
        s = metrics.summarize(tr, eur, capital)
        s.update(v.as_dict())
        rows.append(s)
        keep[v.name] = (tr, eur)
    return pd.DataFrame(rows).set_index("name"), keep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--market", choices=sorted(SAXO), required=True)
    ap.add_argument("--source", choices=("dukascopy", "yahoo", "csv"), required=True)
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--end", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    ap.add_argument("--ticker")
    ap.add_argument("--interval", default="5m")
    ap.add_argument("--range", default="60d")
    ap.add_argument("--csv")
    ap.add_argument("--freq", type=int, default=1, help="minuti per barra del CSV")
    ap.add_argument("--bar", type=int, default=0, help="ricampiona a N minuti (0 = come la fonte)")
    ap.add_argument("--capital", type=float, default=1500.0)
    ap.add_argument("--exposure", type=float, default=1.5)
    ap.add_argument("--stop-k", type=float, default=0.0, help="prova anche la variante primaria con questo stop")
    ap.add_argument("--cache", default="data_cache")
    ap.add_argument("--workers", type=int, default=16, help="download Dukascopy in parallelo")
    ap.add_argument("--timeout", type=float, default=None, help="secondi per file scaricato (default 120)")
    ap.add_argument("--out", default="research/momentum/results")
    args = ap.parse_args(argv)

    if args.timeout:
        data.TIMEOUT_S = args.timeout
    bars = load(args)
    if args.bar:
        bars = data.resample(bars, args.bar)
    freq = int(bars.attrs["freq_min"])
    tag = f"{args.market}_{args.source}_{freq}m"
    out = os.path.join(args.out, tag)
    os.makedirs(out, exist_ok=True)
    print(f"{bars.attrs['source']}: {len(bars)} barre dal {bars.index.min()} al {bars.index.max()}")

    tab = daily_table(bars)
    variants, primary = variants_for(freq)
    if args.stop_k and freq <= 5:
        variants = variants + [Variant(primary.signal, primary.filter_k, primary.confirm_r12,
                                       primary.entry, primary.exit, args.stop_k)]
    report = {"source": bars.attrs["source"], "market": args.market, "freq_min": freq,
              "sessions": int(len(tab)), "capital_eur": args.capital, "exposure": args.exposure,
              "n_variants": len(variants), "primary": primary.name, "scenarios": {}}

    if bars["spread"].notna().any():
        sess = bars.between_time("17:00", "17:29")
        report["source_spread_17h_median_pts"] = float(sess.spread.median())

    cut = metrics.split_date(tab.index)
    report["oos_from"] = str(cut.date())
    for scen, cost in (("base", SAXO[args.market]), ("stress", SAXO[args.market].stressed())):
        table, keep = evaluate(bars, tab, variants, cost, args.capital, args.exposure)
        # DSR: varianza degli Sharpe per seduta delle varianti provate
        sr_seduta = table.sharpe / np.sqrt(metrics.DAYS)
        var_sr = float(sr_seduta.var(ddof=1)) if len(table) > 1 else 0.0
        table["dsr"] = [metrics.deflated_sharpe(keep[n][0].net_ret.fillna(0.0), len(table), var_sr)
                        for n in table.index]
        table["perm_p"] = [metrics.permutation_pvalue(keep[n][0]) for n in table.index]
        table.to_csv(os.path.join(out, f"variants_{scen}.csv"))

        # scelta in-sample, giudizio out-of-sample
        is_rows = {n: metrics.summarize(tr[tr.index < cut]) for n, (tr, _) in keep.items()}
        best = max((n for n in is_rows if is_rows[n]["trades"] > 0), key=lambda n: is_rows[n]["sharpe"])
        tr_best = keep[best][0]
        oos_best = metrics.summarize(tr_best[tr_best.index >= cut])
        tr_p, eur_p = keep[primary.name]
        prim_oos = metrics.summarize(tr_p[tr_p.index >= cut])
        metrics.per_year(tr_p).to_csv(os.path.join(out, f"per_year_primary_{scen}.csv"))
        tr_p.join(eur_p).to_csv(os.path.join(out, f"trades_primary_{scen}.csv"))
        report["scenarios"][scen] = {
            "cost_points_round_trip": cost.points_round_trip(),
            "primary": dict(table.loc[primary.name].to_dict(), oos=prim_oos),
            "best_in_sample": {"name": best, "is": is_rows[best], "oos": oos_best},
            "variants_positive_net": int((table.net_return_1x > 0).sum()),
            "variants_dsr_over_95": int((table.dsr > 0.95).sum()),
            "variants_perm_p_under_5pct": int((table.perm_p < 0.05).sum()),
        }
        cols = ["trades", "net_bps_per_trade", "hit_rate", "net_return_1x", "sharpe", "max_dd_1x",
                "eur_return", "eur_max_dd", "dsr", "perm_p"]
        print(f"\n[{scen}] costo {cost.points_round_trip():g} punti A/R")
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(table[cols].round(4).sort_values("sharpe", ascending=False).to_string())
        print(f"migliore in-sample: {best} -> Sharpe OOS {oos_best['sharpe']:.2f}, "
              f"{oos_best['net_bps_per_trade']:.2f} bps/trade su {oos_best['trades']} trade")

    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(report, fh, indent=2, default=float)
    print(f"\nrisultati in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
