"""Momentum intraday: il rendimento di inizio seduta predice l'ultima mezz'ora.

Riferimento: Gao, Han, Li, Zhou, "Market intraday momentum", Journal of Financial Economics 2018
(SPY: rendimento dalla chiusura precedente alle 10:00 ET -> ultima mezz'ora). Adattato alla seduta
europea 09:00-17:30 (ora di Berlino e di Roma, la stessa):

- segnale ``first30``: 09:00 -> 09:30; ``on_first30``: chiusura precedente (17:30) -> 09:30;
  ``first60`` e ``on_first60``: lo stesso fino alle 10:00 (servono con le barre orarie di Yahoo);
- conferma facoltativa ``r12``: la penultima mezz'ora (16:30 -> 17:00) ha lo stesso segno;
- filtro di segnale forte: si opera solo se ``|segnale| > k x deviazione standard`` del segnale
  nei 60 giorni precedenti (solo passato, nessuno sguardo al futuro);
- trade: entrata alle 17:00 nel verso del segnale, uscita alle 17:30 (variante del paper) oppure
  alle 17:20 (variante compatibile con il validatore: ``flat_by`` 17:20, entrate fino alle 17:00);
- stop facoltativo a ``stop_k`` volte la mediana del movimento 17:00 -> uscita dei 60 giorni
  precedenti, simulato sulle barre al minuto (riempimento al prezzo di stop, poi slittamento).

I prezzi sono quelli medi della fonte; i costi sono quelli Saxo di ``costs.py``.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
import pandas as pd

from bridge.market.calendar import is_trading_day

from .costs import CfdCost

LOOKBACK = 60
MIN_PERIODS = 40


@dataclass(frozen=True)
class Variant:
    signal: str = "first30"          # first30 | on_first30 | first60 | on_first60
    filter_k: float = 0.0            # 0 = nessun filtro
    confirm_r12: bool = False
    entry: str = "17:00"
    exit: str = "17:30"
    stop_k: Optional[float] = None   # None = nessuno stop

    @property
    def name(self) -> str:
        s = f"{self.signal}|k={self.filter_k:g}|{'r12' if self.confirm_r12 else '-'}|{self.entry}-{self.exit}"
        return s + (f"|stop={self.stop_k:g}" if self.stop_k else "")

    def as_dict(self) -> dict:
        return dict(asdict(self), name=self.name)


def _t(hhmm: str) -> dt.time:
    h, m = hhmm.split(":")
    return dt.time(int(h), int(m))


def price_at(day_bars: pd.DataFrame, when: dt.time, freq_min: int, session_end: bool = False) -> float:
    """Prezzo all'istante ``when``: apertura della barra che inizia li', o chiusura di quella che vi finisce.

    ``session_end``: ``when`` e' la fine della seduta. Se nessuna barra inizia o finisce esattamente
    li' (barre orarie di Yahoo: l'ultima e' 17:00-17:30 ma e' etichettata come barra da 60 minuti)
    vale la chiusura dell'ultima barra iniziata nell'ultimo intervallo prima di ``when``.
    """
    times = day_bars.index.time
    hit = np.nonzero(times == when)[0]
    if len(hit):
        return float(day_bars.open.iloc[hit[0]])
    base = dt.datetime.combine(dt.date(2000, 1, 1), when)
    target = (base - dt.timedelta(minutes=freq_min)).time()
    hit = np.nonzero(times == target)[0]
    if len(hit):
        return float(day_bars.close.iloc[hit[0]])
    if session_end:
        hit = np.nonzero((times > target) & (times < when))[0]
        if len(hit):
            return float(day_bars.close.iloc[hit[-1]])
    return float("nan")


SIGNAL_END = {"first30": "09:30", "on_first30": "09:30", "first60": "10:00", "on_first60": "10:00"}
SESSION_END = "17:30"
MARKS = ("09:00", "09:30", "10:00", "16:30", "17:00", "17:20", "17:30")


def daily_table(bars: pd.DataFrame, holidays_check: bool = True) -> pd.DataFrame:
    """Un rigo per seduta con i prezzi agli orari che servono a tutte le varianti."""
    freq = int(bars.attrs.get("freq_min", 1))
    rows = []
    for day, g in bars.groupby(bars.index.date):
        if holidays_check and not is_trading_day(day):
            continue
        sess = g.between_time("08:59", "17:31")
        if sess.empty:
            continue
        rec = {"date": pd.Timestamp(day)}
        for m in MARKS:
            rec["p" + m.replace(":", "")] = price_at(sess, _t(m), freq, session_end=(m == SESSION_END))
        rows.append(rec)
    df = pd.DataFrame(rows).set_index("date")
    df["prev_close"] = df["p1730"].shift(1)
    return df


def _signal(tab: pd.DataFrame, kind: str) -> pd.Series:
    end = tab["p" + SIGNAL_END[kind].replace(":", "")]
    start = tab["prev_close"] if kind.startswith("on_") else tab["p0900"]
    return np.log(end / start)


def _path(bars: pd.DataFrame, day: pd.Timestamp, entry: str, exit_: str) -> pd.DataFrame:
    d = bars.loc[str(day.date())]
    return d.between_time(entry, exit_, inclusive="left")


def trades(bars: pd.DataFrame, tab: pd.DataFrame, v: Variant, cost: CfdCost) -> pd.DataFrame:
    """Un rigo per seduta valida: lato (+1, -1, 0), prezzi, punti lordi e netti, rendimento sul nozionale."""
    sig = _signal(tab, v.signal)
    sd = sig.rolling(LOOKBACK, min_periods=MIN_PERIODS).std().shift(1)
    p_in = tab["p" + v.entry.replace(":", "")]
    p_out = tab["p" + v.exit.replace(":", "")]
    side = np.sign(sig)
    if v.filter_k > 0:
        side = side.where(sig.abs() > v.filter_k * sd, 0.0)
    if v.confirm_r12:
        r12 = np.log(tab["p1700"] / tab["p1630"])
        side = side.where(np.sign(r12) == np.sign(sig), 0.0)
    ok = sig.notna() & sd.notna() & p_in.notna() & p_out.notna()
    out = pd.DataFrame({"signal": sig, "sd": sd, "side": side.where(ok, np.nan),
                        "entry": p_in, "exit": p_out}).loc[ok]
    out["exit_reason"] = "time"
    if v.stop_k:
        if int(bars.attrs.get("freq_min", 1)) > 5:
            raise ValueError("lo stop richiede barre di al massimo 5 minuti")
        move = (p_out - p_in).abs()
        stop_dist = (v.stop_k * move.rolling(LOOKBACK, min_periods=MIN_PERIODS).median().shift(1)).reindex(out.index)
        for day in out.index[out.side != 0]:
            dist = stop_dist.loc[day]
            if not np.isfinite(dist) or dist <= 0:
                continue
            path = _path(bars, day, v.entry, v.exit)
            s, e = out.at[day, "side"], out.at[day, "entry"]
            level = e - s * dist
            hit = (path.low <= level) if s > 0 else (path.high >= level)
            if hit.any():
                first = path.loc[hit.values].iloc[0]
                # se la barra apre gia' oltre lo stop si esce all'apertura (gap), altrimenti allo stop
                fill = min(level, first.open) if s > 0 else max(level, first.open)
                out.at[day, "exit"] = fill
                out.at[day, "exit_reason"] = "stop"
    out["gross_pts"] = out.side * (out.exit - out.entry)
    traded = out.side != 0
    out["cost_pts"] = np.where(traded, cost.points_round_trip(), 0.0)
    out["net_pts"] = out.gross_pts - out.cost_pts
    out["gross_ret"] = out.gross_pts / out.entry
    out["net_ret"] = out.net_pts / out.entry        # sul nozionale, esclusi i costi fissi in EUR
    return out


def simulate_eur(tr: pd.DataFrame, cost: CfdCost, capital: float = 1500.0, exposure: float = 1.5,
                 margin_buffer: float = 0.5, compound: bool = True) -> pd.DataFrame:
    """Conto in EUR: quantita' a passi di 0,1 contratti, esposizione ``exposure`` x capitale, minimo 0,1.

    Il conto si ferma (rovina) quando il margine di 0,1 contratti supera ``margin_buffer`` della cassa,
    come la regola ``margin_buffer_pct`` del validatore.
    """
    pv = cost.point_value
    step = cost.min_qty
    mr = float(cost.instrument.margin_rate or 0.05)
    eq = capital
    rows = []
    for day, r in tr.iterrows():
        qty = 0.0
        pnl = 0.0
        base = eq if compound else capital
        if r.side != 0 and eq > 0:
            qty = max(step, np.floor(base * exposure / (r.entry * pv) / step + 1e-9) * step)
            if qty * r.entry * pv * mr > margin_buffer * eq:
                qty = 0.0
            if qty > 0:
                pnl = (r.side * qty * (r.exit - r.entry) * pv - cost.eur_round_trip(qty, r.entry))
        prev = eq
        eq = eq + pnl
        rows.append({"date": day, "qty": qty, "pnl_eur": pnl, "equity": eq,
                     "ret": pnl / prev if prev > 0 else 0.0})
    if not rows:
        return pd.DataFrame(columns=["qty", "pnl_eur", "equity", "ret"], index=pd.DatetimeIndex([], name="date"))
    return pd.DataFrame(rows).set_index("date")


def grid(signals=("first30", "on_first30"), ks=(0.0, 0.5, 1.0), r12=(False, True),
         windows=(("17:00", "17:30"), ("17:00", "17:20"))):
    return [Variant(s, k, c, a, b) for s in signals for k in ks for c in r12 for a, b in windows]
