"""Test del motore di backtest su dati sintetici (nessuna rete)."""

import datetime as dt
import json
import lzma
import os
import struct
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from research.momentum import data, metrics  # noqa: E402
from research.momentum.costs import SAXO, CfdCost  # noqa: E402
from research.momentum.strategy import (Variant, daily_table, price_at, simulate_eur,  # noqa: E402
                                        trades)


def synthetic(days=260, beta=0.0, seed=1, start="2024-01-02", vol=0.0004, freq=1):
    """Minuti 08:00-18:00 Berlino; l'ultima mezz'ora segue il segno della prima con forza ``beta``."""
    rng = np.random.default_rng(seed)
    out = []
    price = 20000.0
    for d in pd.bdate_range(start, periods=days):
        idx = pd.date_range(f"{d.date()} 08:00", f"{d.date()} 17:59", freq=f"{freq}min", tz=data.TZ)
        r = rng.normal(0, vol, len(idx))
        t = idx.time
        first = (t >= dt.time(9, 0)) & (t < dt.time(9, 30))
        last = (t >= dt.time(17, 0)) & (t < dt.time(17, 30))
        s = np.sign(r[first].sum())
        r[last] += beta * s * vol
        closes = price * np.exp(np.cumsum(r))
        opens = np.concatenate([[price], closes[:-1]])
        price = closes[-1]
        out.append(pd.DataFrame({"open": opens, "close": closes,
                                 "high": np.maximum(opens, closes) + 1, "low": np.minimum(opens, closes) - 1,
                                 "spread": 1.0}, index=idx))
    df = pd.concat(out)
    df.attrs.update(freq_min=freq, source="sintetico")
    return df


class Costs(unittest.TestCase):
    def test_same_formula_as_validator(self):
        # validatore: 1 punto di spread x 0,1 contratti = 0,10 EUR (test_validator.py)
        self.assertAlmostEqual(SAXO["GER40"].eur_round_trip(0.1, 25500), 0.10)
        # Italy 40: spread 6 x 0,1 + 1 EUR di Tobin per lato = 2,60 EUR
        it = CfdCost(SAXO["IT40"].instrument, 6.0, 0, 1.0, 5.0)
        self.assertAlmostEqual(it.eur_round_trip(0.1, 34000), 2.60)
        # sopra 10.000 EUR di nozionale la Tobin per lato sale a 5 EUR
        self.assertAlmostEqual(it.eur_round_trip(0.4, 34000), 6 * 0.4 + 10)

    def test_stress_doubles_spread_and_adds_slippage(self):
        s = SAXO["GER40"].stressed()
        self.assertAlmostEqual(s.points_round_trip(), 2.0 + 2 * 0.25)


class Data(unittest.TestCase):
    def test_bi5_roundtrip(self):
        recs = [(0, 15000123, 15001000, 14999000, 15002000, 1.5), (60, 15001000, 15000500, 15000000, 15001500, 2.0)]
        raw = lzma.compress(b"".join(struct.pack(">IIIIIf", *r) for r in recs))
        df = data.decode_bi5_candles(raw, dt.date(2024, 3, 4), 1000)
        self.assertEqual(len(df), 2)
        self.assertAlmostEqual(df.open.iloc[0], 15000.123)
        self.assertAlmostEqual(df.close.iloc[0], 15001.0)
        self.assertAlmostEqual(df.low.iloc[1], 15000.0)
        self.assertEqual(df.index[1], pd.Timestamp("2024-03-04 00:01", tz="UTC"))

    def test_yahoo_parse(self):
        ts = [int(pd.Timestamp("2026-11-30 08:00", tz="UTC").timestamp()) + 3600 * k for k in range(3)]
        raw = json.dumps({"chart": {"result": [{"meta": {"symbol": "FTSEMIB.MI"}, "timestamp": ts,
                          "indicators": {"quote": [{"open": [1, 2, None], "high": [1, 2, 3],
                                                    "low": [1, 2, 3], "close": [1, 2, 3]}]}}]}}).encode()
        df = data.parse_yahoo(raw, "60m")
        self.assertEqual(len(df), 2)
        self.assertEqual(df.attrs["freq_min"], 60)
        self.assertEqual(df.index[0].hour, 9)   # 08:00 UTC = 09:00 Berlino d'inverno

    def test_csv_and_resample(self):
        bars = synthetic(days=3)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.csv")
            with open(p, "wb") as fh:
                fh.write(data.to_csv_bytes(bars))
            back = data.load_csv(p, 1)
        self.assertEqual(len(back), len(bars))
        r30 = data.resample(back, 30)
        self.assertEqual(r30.attrs["freq_min"], 30)
        day = r30.loc[str(bars.index[0].date())]
        self.assertAlmostEqual(price_at(day, dt.time(9, 30), 30), price_at(bars.loc[str(bars.index[0].date())],
                                                                          dt.time(9, 30), 1))


class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mom = synthetic(beta=6.0, seed=3)
        cls.rnd = synthetic(beta=0.0, seed=4)

    def test_price_at_open_or_previous_close(self):
        day = self.mom.loc[str(self.mom.index[0].date())]
        self.assertEqual(price_at(day, dt.time(9, 0), 1), day.at_time("09:00").open.iloc[0])
        # alle 18:00 non c'e' una barra che inizia: chiusura di quella delle 17:59
        self.assertEqual(price_at(day, dt.time(18, 0), 1), day.at_time("17:59").close.iloc[0])

    def test_planted_momentum_is_found_and_random_is_not(self):
        cost = SAXO["GER40"]
        v = Variant("first30")
        t_mom = trades(self.mom, daily_table(self.mom), v, cost)
        t_rnd = trades(self.rnd, daily_table(self.rnd), v, cost)
        self.assertGreater(metrics.summarize(t_mom)["sharpe"], 3)
        self.assertLess(metrics.permutation_pvalue(t_mom), 0.01)
        self.assertGreater(metrics.permutation_pvalue(t_rnd), 0.05)

    def test_no_lookahead_in_filter(self):
        tab = daily_table(self.rnd)
        v = Variant("first30", filter_k=1.0)
        full = trades(self.rnd, tab, v, SAXO["GER40"])
        cut = tab.index[150]
        part = trades(self.rnd, tab.loc[:cut], v, SAXO["GER40"])
        pd.testing.assert_series_equal(full.side.loc[:cut], part.side)

    def test_filter_reduces_trades_and_warmup_skips_days(self):
        tab = daily_table(self.rnd)
        t0 = trades(self.rnd, tab, Variant("first30"), SAXO["GER40"])
        t1 = trades(self.rnd, tab, Variant("first30", filter_k=1.0), SAXO["GER40"])
        self.assertLess((t1.side != 0).sum(), (t0.side != 0).sum())
        self.assertEqual(len(t0), len(tab) - 40)   # 40 sedute passate per la prima deviazione standard

    def test_net_equals_gross_minus_spread(self):
        tr = trades(self.rnd, daily_table(self.rnd), Variant("first30"), SAXO["GER40"])
        t = tr[tr.side != 0]
        np.testing.assert_allclose(t.gross_pts - t.net_pts, 1.0)

    def test_stop_caps_the_loss(self):
        tab = daily_table(self.rnd)
        tr = trades(self.rnd, tab, Variant("first30", stop_k=0.5), SAXO["GER40"])
        stopped = tr[tr.exit_reason == "stop"]
        self.assertGreater(len(stopped), 0)
        self.assertTrue((stopped.gross_pts < 0).all())

    def test_eur_simulation_min_lot_and_compounding(self):
        tr = trades(self.mom, daily_table(self.mom), Variant("first30"), SAXO["GER40"])
        eur = simulate_eur(tr, SAXO["GER40"], capital=1500, exposure=1.5)
        traded = eur[tr.side != 0]
        self.assertAlmostEqual(traded.qty.iloc[0], 0.1)          # 1500 x 1,5 < 0,1 x 20000: minimo
        self.assertGreater(eur.equity.iloc[-1], 1500)
        self.assertTrue(np.allclose((traded.qty * 10).round(), traded.qty * 10))

    def test_hourly_yahoo_bars_close_the_session_at_1730(self):
        # Yahoo a 60 minuti: barre 09:00 ... 16:00 e l'ultima, 17:00, che chiude alle 17:30
        idx = pd.date_range("2026-11-30 09:00", "2026-11-30 17:00", freq="60min", tz=data.TZ)
        day = pd.DataFrame({"open": np.arange(9.0), "close": np.arange(9.0) + 0.5}, index=idx)
        self.assertEqual(price_at(day, dt.time(17, 0), 60), 8.0)
        self.assertEqual(price_at(day, dt.time(17, 30), 60, session_end=True), 8.5)
        self.assertTrue(np.isnan(price_at(day, dt.time(17, 30), 60)))
        self.assertTrue(np.isnan(price_at(day, dt.time(9, 30), 60)))

    def test_hourly_run_end_to_end(self):
        from research.momentum import run
        bars = data.resample(synthetic(days=120, beta=3.0, seed=5), 60).between_time("09:00", "17:00")
        bars.attrs["freq_min"] = 60
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "h.csv")
            with open(p, "wb") as fh:
                fh.write(data.to_csv_bytes(bars))
            self.assertEqual(run.main(["--market", "IT40", "--source", "csv", "--csv", p, "--freq", "60",
                                       "--out", d]), 0)
            with open(os.path.join(d, "IT40_csv_60m", "summary.json")) as fh:
                rep = json.load(fh)
        self.assertGreater(rep["scenarios"]["base"]["primary"]["trades"], 50)

    def test_empty_trades_do_not_crash(self):
        tr = trades(self.rnd, daily_table(self.rnd).iloc[:10], Variant("first30"), SAXO["GER40"])
        self.assertTrue(tr.empty)
        self.assertTrue(simulate_eur(tr, SAXO["GER40"]).empty)
        metrics.summarize(tr, simulate_eur(tr, SAXO["GER40"]), 1500)

    def test_holidays_are_dropped(self):
        bars = synthetic(days=5, start="2024-12-23")   # 23, 24, 25, 26, 27 dicembre
        tab = daily_table(bars)
        self.assertEqual([d.day for d in tab.index], [23, 27])

    def test_deflated_sharpe_penalises_many_trials(self):
        rng = np.random.default_rng(0)
        x = pd.Series(rng.normal(0.0005, 0.005, 1000))
        self.assertGreater(metrics.deflated_sharpe(x, 1, 0.0), metrics.deflated_sharpe(x, 50, 0.0004))


if __name__ == "__main__":
    unittest.main()
