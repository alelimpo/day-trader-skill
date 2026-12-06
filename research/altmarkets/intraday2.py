"""Seconda tornata di idee intraday su crypto (perpetual), fissate prima di vedere i dati.

Tutte le posizioni durano al massimo 24 ore (day trading), una alla volta per simbolo.
Entrata alla chiusura della barra di segnale (mercato 24/7: = apertura della successiva),
uscita alla chiusura della barra di uscita. Costi da perpetual EU (base e stress).

  S1 reversal   : rendimento 4h oltre k deviazioni standard (30 giorni) -> posizione contraria per 4h
  S2 breakout   : chiusura sopra il massimo (sotto il minimo) delle 24h precedenti -> nel verso per 6h
  S3 volbreak   : apertura UTC + 0.5 x escursione di ieri -> long fino a fine giornata (e short simmetrico)
  S4 funding    : funding all'8h sopra il 95o percentile (90 giorni) -> short 8h; sotto il 5o -> long 8h
  S5 orario     : ogni mese la fascia di 2 ore migliore dei 12 mesi precedenti, tradata il mese dopo
                  nel verso del suo rendimento medio (fuori campione per costruzione)

  python -m research.altmarkets.intraday2
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np
import pandas as pd

from . import data

COSTS = {"perp": (0.0007, 0.0003), "perp_stress": (0.0012, 0.0005)}   # per lato, funding/giorno
BAR_H = 0.5


def trades_from_signals(df: pd.DataFrame, sig: pd.Series, hold: int) -> pd.DataFrame:
    """sig: +1/-1/0 indicizzato come df. Una posizione alla volta, durata ``hold`` barre."""
    c = df.close.to_numpy()
    s = sig.reindex(df.index).fillna(0).to_numpy()
    out, i, n = [], 0, len(c)
    while i < n - hold:
        if s[i] != 0 and np.isfinite(c[i]) and np.isfinite(c[i + hold]):
            out.append((df.index[i], s[i], c[i + hold] / c[i] - 1, hold))
            i += hold
        else:
            i += 1
    return pd.DataFrame(out, columns=["t", "dir", "ret", "bars"]).set_index("t")


def s1_reversal(df, k, look_bars=8, hold=8):
    r = df.close.pct_change(look_bars)
    sd = r.rolling(48 * 30, min_periods=48 * 10).std().shift(1)
    sig = pd.Series(0.0, index=df.index)
    sig[r > k * sd] = -1
    sig[r < -k * sd] = 1
    return trades_from_signals(df, sig, hold)


def s2_breakout(df, look=48, hold=12):
    hi = df.high.rolling(look).max().shift(1)
    lo = df.low.rolling(look).min().shift(1)
    sig = pd.Series(0.0, index=df.index)
    sig[df.close > hi] = 1
    sig[df.close < lo] = -1
    return trades_from_signals(df, sig, hold)


def s3_volbreak(df, kk=0.5):
    """Williams: entra al tocco di open +/- kk x range di ieri, esci alle 24:00 UTC."""
    day = df.index.normalize()
    g = df.groupby(day)
    d = pd.DataFrame({"o": g.open.first(), "h": g.high.max(), "l": g.low.min(), "c": g.close.last()})
    rng = (d.h - d.l).shift(1)
    rows = []
    for dd, grp in g:
        if dd not in rng.index or not np.isfinite(rng.get(dd, np.nan)):
            continue
        o = d.o[dd]
        up, dn = o + kk * rng[dd], o - kk * rng[dd]
        hit_up = grp.index[grp.high >= up]
        hit_dn = grp.index[grp.low <= dn]
        tu = hit_up[0] if len(hit_up) else None
        td = hit_dn[0] if len(hit_dn) else None
        if tu is None and td is None:
            continue
        if td is None or (tu is not None and tu <= td):
            # se nella stessa barra tocca entrambi non sappiamo l'ordine: scegliamo il caso peggiore
            same = td is not None and tu == td
            rows.append((tu, 1, (d.c[dd] / up - 1) if not same else (dn / up - 1), 0))
        else:
            rows.append((td, -1, -(d.c[dd] / dn - 1), 0))
    return pd.DataFrame(rows, columns=["t", "dir", "ret", "bars"]).set_index("t")


def s4_funding(df, fund: pd.Series, hold=16):
    if fund is None or fund.empty:
        return pd.DataFrame(columns=["dir", "ret", "bars"])
    hi = fund.rolling(270, min_periods=90).quantile(0.95).shift(1)
    lo = fund.rolling(270, min_periods=90).quantile(0.05).shift(1)
    sig = pd.Series(0.0, index=fund.index)
    sig[fund > hi] = -1
    sig[fund < lo] = 1
    sig.index = sig.index.floor("30min")
    sig = sig[~sig.index.duplicated()]
    return trades_from_signals(df, sig, hold)


def s5_hour(df, width=4):
    """width barre da 30 min (= 2 ore). Scelta della fascia sui 12 mesi precedenti."""
    r = df.close.pct_change().shift(-1)        # rendimento della barra successiva all'istante t
    slot = df.index.hour * 2 + df.index.minute // 30
    fwd = df.close.shift(-width) / df.close - 1
    months = pd.period_range(df.index[0].to_period("M") + 12, df.index[-1].to_period("M"), freq="M")
    rows = []
    per = df.index.to_period("M")
    for m in months:
        past = (per >= m - 12) & (per < m)
        means = fwd[past].groupby(slot[past]).mean()
        if means.empty:
            continue
        best = means.abs().idxmax()
        dirn = np.sign(means[best])
        cur = (per == m) & (slot == best)
        for t, v in fwd[cur].dropna().items():
            rows.append((t, dirn, v, width))
    return pd.DataFrame(rows, columns=["t", "dir", "ret", "bars"]).set_index("t")


def summarize(name, tr, side, carry_day, split=0.6):
    if tr.empty:
        return {"strategy": name, "trades": 0}
    net = tr.dir * tr.ret - 2 * side - carry_day * (tr.bars * BAR_H / 24)
    daily = net.groupby(net.index.normalize()).sum()
    full = pd.date_range(daily.index[0], daily.index[-1], freq="D")
    daily = daily.reindex(full, fill_value=0)
    sd = daily.std()
    yrs = len(full) / 365.25
    cut = full[int(len(full) * split)]
    sh = lambda x: x.mean() / x.std() * math.sqrt(365) if x.std() > 0 else float("nan")
    eq = (1 + daily).cumprod()
    yearly = daily.groupby(daily.index.year).sum()
    return {
        "strategy": name, "trades": len(tr), "trades_per_year": round(len(tr) / yrs, 1),
        "gross_bp_trade": round((tr.dir * tr.ret).mean() * 1e4, 2), "net_bp_trade": round(net.mean() * 1e4, 2),
        "net_ann_%": round(daily.mean() * 365 * 100, 1),
        "sharpe": round(sh(daily), 2), "t_stat": round(daily.mean() / (sd / math.sqrt(len(daily))), 2) if sd > 0 else None,
        "sharpe_IS": round(sh(daily[daily.index < cut]), 2), "sharpe_OOS": round(sh(daily[daily.index >= cut]), 2),
        "maxDD_%": round(((eq / eq.cummax()) - 1).min() * 100, 1),
        "pos_years": f"{(yearly > 0).sum()}/{len(yearly)}", "hit_%": round((net > 0).mean() * 100, 1),
    }


def load_funding(sym, start, end, cache):
    import io, zipfile
    parts = []
    for p in pd.period_range(start, end, freq="M"):
        url = (f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{sym}/"
               f"{sym}-fundingRate-{p.year}-{p.month:02d}.zip")
        path = os.path.join(cache, "binance_funding", sym, f"{p}.zip")
        try:
            raw = data._cached(path, url)
        except RuntimeError as e:
            print(f"funding {sym} {p}: {e}")
            continue
        if not raw:
            continue
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            f = pd.read_csv(z.open(z.namelist()[0]))
        t = pd.to_numeric(f.iloc[:, 0], errors="coerce")
        f = pd.Series(pd.to_numeric(f.iloc[:, -1], errors="coerce").to_numpy(),
                      index=pd.to_datetime(t, unit="ms", utc=True)).dropna()
        parts.append(f)
    if not parts:
        return None
    s = pd.concat(parts).sort_index()
    print(f"funding {sym}: {len(s)} valori, {s.index[0]:%Y-%m} -> {s.index[-1]:%Y-%m}", flush=True)
    return s[~s.index.duplicated()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--end", default=(pd.Timestamp.today() - pd.offsets.MonthBegin(1)).strftime("%Y-%m"))
    ap.add_argument("--cache", default="data_cache")
    ap.add_argument("--out", default=os.path.join("research", "altmarkets", "results"))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for sym, start in (("BTCUSDT", "2018-01"), ("ETHUSDT", "2018-01"), ("SOLUSDT", "2021-01")):
        df = data.load_binance(sym, start, a.end, cache=a.cache)
        fund = load_funding(sym, max(start, "2020-01"), a.end, a.cache)
        strat = {
            "S1_reversal_k2": s1_reversal(df, 2.0), "S1_reversal_k3": s1_reversal(df, 3.0),
            "S2_breakout24h": s2_breakout(df),
            "S3_volbreak0.5": s3_volbreak(df, 0.5),
            "S4_funding": s4_funding(df, fund),
            "S5_hour_oos": s5_hour(df),
        }
        for k, tr in strat.items():
            for cname, (side, carry) in COSTS.items():
                r = summarize(f"{sym}|{k}", tr, side, carry)
                r["costs"] = cname
                rows.append(r)
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(a.out, "summary_intraday2.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 500)
    print(f"\n===== INTRADAY 2 ({len(tab)} righe, {len(tab) // 2} prove) =====")
    print(tab.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
