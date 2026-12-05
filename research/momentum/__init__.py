"""Backtest del momentum intraday (prima mezz'ora -> ultima mezz'ora) sui CFD indice Saxo.

Moduli: ``data`` (Dukascopy al minuto, Yahoo Finance, CSV), ``costs`` (spread e costi fissi dei
CFD Saxo, stessa formula del validatore), ``strategy`` (segnali, filtri, trade), ``metrics``
(rendimento, Sharpe, drawdown, controlli di overfitting), ``run`` (riga di comando).
"""
