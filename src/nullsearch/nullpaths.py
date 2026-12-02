"""Null price paths: same noise, no directional structure.

`sign_flip` keeps every timestamp, every gap and the absolute size of every move (so the intraday volatility shape,
volatility clustering and jumps are preserved) and keeps the overall drift, but randomises the direction of each
move around that drift. Any time-of-day, calendar or conditional pattern a search finds on such a path is noise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sign_flip(prices: pd.Series, seed: int | None = None, keep_drift: bool = True) -> pd.Series:
    """Return a null path with the same index as `prices` (strictly positive). Log returns r_t become mu + e_t (r_t - mu), e_t = +/-1."""
    p = np.asarray(prices, float)
    if (p <= 0).any():
        raise ValueError("prices must be strictly positive")
    lr = np.diff(np.log(p)); mu = lr.mean() if keep_drift else 0.0
    eps = np.random.default_rng(seed).choice([-1.0, 1.0], len(lr))
    out = np.exp(np.log(p[0]) + np.r_[0.0, np.cumsum(mu + eps * (lr - mu))])
    return pd.Series(out, index=prices.index, name=getattr(prices, "name", None))


def block_shuffle_days(prices: pd.Series, seed: int | None = None) -> pd.Series:
    """Re-order whole days (keeps each day's intraday shape, destroys multi-day structure). Useful for tests of multi-day rules,
    NOT for time-of-day searches (it keeps intraday patterns)."""
    lr = np.log(prices).diff().fillna(0.0); days = lr.index.normalize(); uniq = days.unique()
    order = np.random.default_rng(seed).permutation(len(uniq)); pieces = [lr[days == uniq[i]].to_numpy() for i in order]
    out = np.exp(np.log(prices.iloc[0]) + np.cumsum(np.concatenate(pieces)))
    return pd.Series(out, index=prices.index)


def sign_flip_days_ohlc(bars: pd.DataFrame, seed: int | None = None, keep_drift: bool = True) -> pd.DataFrame:
    """Null for intraday strategies that read whole bars (open / high / low / close).
    One random sign per calendar day multiplies all of that day's de-meaned close-to-close log returns, so within-day
    momentum or reversal structure is kept *as structure* but its direction is randomised day by day. Each bar's
    open / high / low are rebuilt around the new close with their original distances (wicks and ranges kept; a flipped
    bar's high and low swap roles). Any extra columns (spread, volume) are copied unchanged."""
    lc = np.log(bars["close"].to_numpy(float)); r = np.r_[0.0, np.diff(lc)]; mu = r[1:].mean() if keep_drift else 0.0
    _, day = np.unique(bars.index.normalize().asi8, return_inverse=True)
    e = np.random.default_rng(seed).choice([-1.0, 1.0], day.max() + 1)[day]
    r2 = e * (r - mu) + mu; r2[0] = 0.0; nc = lc[0] + np.cumsum(r2)
    rel = np.log(bars[["open", "high", "low"]].to_numpy(float)) - lc[:, None]
    o_rel = e * rel[:, 0]; hi_rel = np.where(e > 0, rel[:, 1], -rel[:, 2]); lo_rel = np.where(e > 0, rel[:, 2], -rel[:, 1])
    out = bars.copy()
    out["close"] = np.exp(nc); out["open"] = np.exp(nc + o_rel)
    out["high"] = np.maximum(np.exp(nc + hi_rel), np.maximum(out["open"], out["close"]))
    out["low"] = np.minimum(np.exp(nc + lo_rel), np.minimum(out["open"], out["close"]))
    return out
