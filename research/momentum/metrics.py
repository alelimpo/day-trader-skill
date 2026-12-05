"""Metriche e controlli di overfitting.

- rendimento, Sharpe annualizzato (252 sedute, giorni senza trade a zero), drawdown massimo;
- t-statistic del rendimento netto per trade e p-value di permutazione (segni casuali sugli stessi
  giorni: quanto spesso il caso fa meglio della strategia, costi inclusi);
- Deflated Sharpe Ratio (Bailey e Lopez de Prado, 2014): probabilita' che lo Sharpe vero sia > 0
  tenendo conto di quante varianti sono state provate, di asimmetria e curtosi;
- divisione in-sample / out-of-sample per data: la variante migliore si sceglie solo sulla prima parte.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

N = NormalDist()
DAYS = 252


def max_drawdown(cum: pd.Series) -> float:
    """Drawdown massimo di una curva cumulata additiva (rendimenti sommati)."""
    if cum.empty:
        return 0.0
    return float((cum - cum.cummax()).min())


def max_drawdown_pct(equity: pd.Series, start: float) -> float:
    eq = pd.concat([pd.Series([start]), equity.reset_index(drop=True)])
    return float((eq / eq.cummax() - 1).min())


def sharpe(daily: pd.Series) -> float:
    s = daily.std(ddof=1)
    return float(daily.mean() / s * math.sqrt(DAYS)) if s and s > 0 else 0.0


def summarize(tr: pd.DataFrame, eur: pd.DataFrame = None, capital: float = None) -> dict:
    t = tr[tr.side != 0]
    daily = tr.net_ret.fillna(0.0)
    n = len(t)
    res = {
        "sessions": int(len(tr)),
        "trades": n,
        "long": int((t.side > 0).sum()),
        "short": int((t.side < 0).sum()),
        "hit_rate": float((t.net_pts > 0).mean()) if n else float("nan"),
        "gross_bps_per_trade": float(t.gross_ret.mean() * 1e4) if n else float("nan"),
        "net_bps_per_trade": float(t.net_ret.mean() * 1e4) if n else float("nan"),
        "net_pts_per_trade": float(t.net_pts.mean()) if n else float("nan"),
        "t_stat": float(t.net_ret.mean() / t.net_ret.std(ddof=1) * math.sqrt(n)) if n > 2 else float("nan"),
        "net_return_1x": float(daily.sum()),            # somma dei rendimenti a esposizione 1x
        "annual_return_1x": float(daily.mean() * DAYS),
        "sharpe": sharpe(daily),
        "gross_sharpe": sharpe(tr.gross_ret.fillna(0.0)),
        "max_dd_1x": max_drawdown(daily.cumsum()),
        "stops": int((t.exit_reason == "stop").sum()) if "exit_reason" in t else 0,
        "first": str(tr.index.min().date()) if len(tr) else None,
        "last": str(tr.index.max().date()) if len(tr) else None,
    }
    if eur is not None and capital:
        res.update({
            "eur_final": float(eur.equity.iloc[-1]) if len(eur) else capital,
            "eur_return": float(eur.equity.iloc[-1] / capital - 1) if len(eur) else 0.0,
            "eur_max_dd": max_drawdown_pct(eur.equity, capital),
            "eur_sharpe": sharpe(eur.ret),
            "eur_avg_qty": float(eur.qty[eur.qty > 0].mean()) if (eur.qty > 0).any() else 0.0,
            "eur_days_no_margin": int(((tr.side != 0).values & (eur.qty.values == 0)).sum()),
        })
    return res


def per_year(tr: pd.DataFrame) -> pd.DataFrame:
    g = tr.groupby(tr.index.year)
    return pd.DataFrame({
        "trades": g.apply(lambda x: int((x.side != 0).sum())),
        "net_return_1x": g.net_ret.sum(),
        "sharpe": g.apply(lambda x: sharpe(x.net_ret.fillna(0.0))),
    })


def permutation_pvalue(tr: pd.DataFrame, n_iter: int = 2000, seed: int = 7) -> float:
    """p-value: segni casuali sugli stessi giorni di trade, stessi costi. Piccolo = non e' fortuna."""
    t = tr[tr.side != 0]
    if t.empty:
        return float("nan")
    move = ((t.exit - t.entry) / t.entry).values
    cost = (t.cost_pts / t.entry).values
    actual = float((t.side.values * move - cost).mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_iter, len(t)))
    sims = (signs * move - cost).mean(axis=1)
    return float((np.sum(sims >= actual) + 1) / (n_iter + 1))


def deflated_sharpe(daily: pd.Series, n_trials: int, sr_trials_var: float) -> float:
    """Probabilita' che lo Sharpe (per seduta) superi il massimo atteso dal caso su ``n_trials`` prove.

    ``sr_trials_var`` e' la varianza degli Sharpe per seduta delle varianti provate.
    """
    x = daily.dropna().values
    t = len(x)
    if t < 10 or x.std(ddof=1) == 0:
        return float("nan")
    sr = x.mean() / x.std(ddof=1)
    g = 0.5772156649
    if n_trials > 1:
        sr0 = math.sqrt(max(sr_trials_var, 1e-12)) * ((1 - g) * N.inv_cdf(1 - 1 / n_trials)
                                                       + g * N.inv_cdf(1 - 1 / (n_trials * math.e)))
    else:
        sr0 = 0.0
    sk = float(pd.Series(x).skew())
    ku = float(pd.Series(x).kurt()) + 3
    den = math.sqrt(max(1 - sk * sr + (ku - 1) / 4 * sr * sr, 1e-12))
    return float(N.cdf((sr - sr0) * math.sqrt(t - 1) / den))


def split_date(index: pd.DatetimeIndex, frac: float = 0.6) -> pd.Timestamp:
    days = index.sort_values()
    return days[int(len(days) * frac)]
