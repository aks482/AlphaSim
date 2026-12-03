"""Compiled loops for turning alpha values into weights and running the book."""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def linear_decay(a, n):
    """Weights n, n-1, ... 1 over the last n sessions. Stocks with NaN today stay NaN."""
    T, N = a.shape
    out = np.full((T, N), np.nan)
    for j in range(N):
        for t in range(T):
            if a[t, j] != a[t, j]:
                continue
            total = 0.0
            weights = 0.0
            for age in range(0, min(n, t + 1)):
                v = a[t - age, j]
                if v == v:
                    w = float(n - age)
                    total += w * v
                    weights += w
            out[t, j] = total / weights
    return out


@njit(cache=True)
def hold_last(a, universe):
    """Replace NaN with the stock's last valid value, for as long as it stays in the universe."""
    T, N = a.shape
    out = np.full((T, N), np.nan)
    for j in range(N):
        last = np.nan
        for t in range(T):
            if not universe[t, j]:
                last = np.nan
                continue
            if a[t, j] == a[t, j]:
                last = a[t, j]
            out[t, j] = last
    return out


@njit(cache=True)
def neutralize_levels(a, levels):
    """Demean within groups, moving stocks in a group of one up to the next, broader level.

    levels: L x T x N group codes, narrowest first. Whatever remains after the last level is
    demeaned together. Returns the result and the number of stock-days that moved up a level.
    """
    L, T, N = levels.shape
    out = np.full((T, N), np.nan)
    moved = 0
    for t in range(T):
        remaining = np.empty(N, dtype=np.bool_)
        count = 0
        for j in range(N):
            remaining[j] = a[t, j] == a[t, j]
            if remaining[j]:
                count += 1
        if count == 0:
            continue
        for level in range(L):
            codes = levels[level, t]
            valid_codes = codes[remaining & (codes == codes)]
            for code in np.unique(valid_codes):
                members = np.flatnonzero(remaining & (codes == code))
                if len(members) < 2:
                    continue
                mean = 0.0
                for j in members:
                    mean += a[t, j]
                mean /= len(members)
                for j in members:
                    out[t, j] = a[t, j] - mean
                    remaining[j] = False
                    count -= 1
            if count == 0:
                break
            moved += count
        if count > 0:
            members = np.flatnonzero(remaining)
            mean = 0.0
            for j in members:
                mean += a[t, j]
            mean /= len(members)
            for j in members:
                out[t, j] = a[t, j] - mean
    return out, moved


@njit(cache=True)
def _cap_side(values, total, cap):
    """Scale non-negative values to sum to total with none above cap, redistributing the excess."""
    out = np.zeros(len(values))
    weight_sum = values.sum()
    if weight_sum <= 0.0 or total <= 0.0:
        return out
    out = values / weight_sum * total
    if cap <= 0.0:
        return out
    fixed = np.zeros(len(values), dtype=np.bool_)
    for _ in range(len(values) + 1):
        over = (out > cap * (1 + 1e-12)) & ~fixed
        if not over.any():
            break
        fixed |= over
        out[fixed] = cap
        free_total = total - cap * fixed.sum()
        free_weight = values[~fixed].sum()
        if free_total <= 0.0 or free_weight <= 0.0:
            # Not enough stocks to reach the total under this cap, so the book is partly deployed.
            out[~fixed] = np.minimum(out[~fixed], cap)
            break
        out[~fixed] = values[~fixed] / free_weight * free_total
    return out


@njit(cache=True)
def to_weights(a, cap):
    """Scale each day so sum|w| = 1 and cap each weight, keeping long and short totals unchanged."""
    T, N = a.shape
    out = np.zeros((T, N))
    undeployed = 0
    for t in range(T):
        row = a[t]
        row = np.where(row == row, row, 0.0)
        gross = np.abs(row).sum()
        if gross <= 0.0:
            continue
        long_mask = row > 0
        short_mask = row < 0
        if long_mask.any():
            out[t, long_mask] = _cap_side(row[long_mask], row[long_mask].sum() / gross, cap)
        if short_mask.any():
            out[t, short_mask] = -_cap_side(-row[short_mask], -row[short_mask].sum() / gross, cap)
        if np.abs(out[t]).sum() < 1.0 - 1e-9:
            undeployed += 1
    return out, undeployed


@njit(cache=True)
def run_book(weights, returns, tradable, listed, book, adv, max_trade, buy_rate, sell_rate):
    """Daily book. On day t: earn yesterday's closing position's return, then trade to target.

    Positions drift with returns before trading, so trades are what would really be done.
    A halted stock can't trade, so it's held. A stock past its last bar is closed out.
    Returns closing positions, trades, gross PnL by stock and costs by day (all INR).
    """
    T, N = weights.shape
    positions = np.zeros((T, N))
    trades = np.zeros((T, N))
    stock_pnl = np.zeros((T, N))
    costs = np.zeros(T)
    current = np.zeros(N)
    for t in range(T):
        for j in range(N):
            r = returns[t, j]
            held = current[j]
            if r == r and held != 0.0:
                stock_pnl[t, j] = held * r
                held = held * (1.0 + r)
            if not listed[t, j]:
                target = 0.0
            elif not tradable[t, j]:
                target = held
            else:
                target = weights[t, j] * book
            trade = target - held
            if max_trade > 0.0 and listed[t, j] and adv[t, j] == adv[t, j]:
                limit = max_trade * adv[t, j]
                if trade > limit:
                    trade = limit
                elif trade < -limit:
                    trade = -limit
            trades[t, j] = trade
            current[j] = held + trade
            positions[t, j] = current[j]
            costs[t] += trade * buy_rate if trade > 0.0 else -trade * sell_rate
    return positions, trades, stock_pnl, costs


@njit(cache=True)
def index_hedge(net, index_returns, cost_rate, roll):
    """Hold minus the stock book's net exposure in the index, so the whole book is dollar-neutral.

    On day t the hedge earns yesterday's position times the index return, then trades to
    -net[t] at the close. Futures expire monthly, so on each roll day the whole position
    also pays for two trades: buying back the old contract and selling the new one.
    Returns the closing hedge position, its PnL and its costs (all INR).
    """
    T = len(net)
    position = np.zeros(T)
    pnl = np.zeros(T)
    costs = np.zeros(T)
    held = 0.0
    for t in range(T):
        r = index_returns[t]
        if r == r and held != 0.0:
            pnl[t] = held * r
            held = held * (1.0 + r)
        if roll[t]:
            costs[t] += 2.0 * abs(held) * cost_rate
        target = -net[t]
        costs[t] += abs(target - held) * cost_rate
        held = target
        position[t] = held
    return position, pnl, costs


@njit(cache=True)
def row_correlation(a, b):
    """Correlation across stocks on each date, using stocks with both values."""
    T, N = a.shape
    out = np.full(T, np.nan)
    for t in range(T):
        n = 0
        sa = sb = saa = sbb = sab = 0.0
        for j in range(N):
            x, y = a[t, j], b[t, j]
            if x == x and y == y:
                n += 1
                sa += x
                sb += y
                saa += x * x
                sbb += y * y
                sab += x * y
        if n < 3:
            continue
        caa = saa - sa * sa / n
        cbb = sbb - sb * sb / n
        if caa > 1e-18 and cbb > 1e-18:
            out[t] = (sab - sa * sb / n) / np.sqrt(caa * cbb)
    return out
