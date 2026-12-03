"""Compiled loops for operators on dates x instruments matrices.

Window rules, shared by all time-series operators:
  * A window of d covers today and the previous d-1 sessions. It only ever looks backward.
  * NaNs inside the window are ignored.
  * A result needs enough valid values in the window (min_valid), otherwise it is NaN.
"""

from __future__ import annotations

import numpy as np
from numba import njit

MEAN, SUM, STD, MIN, MAX, MEDIAN, PRODUCT, SKEW, KURT, COUNT = range(10)


@njit(cache=True)
def rolling_stat(x, d, min_valid, kind):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    buffer = np.empty(d)
    for j in range(N):
        for t in range(T):
            n = 0
            for k in range(max(0, t - d + 1), t + 1):
                v = x[k, j]
                if v == v:
                    buffer[n] = v
                    n += 1
            if kind == COUNT:
                out[t, j] = n
                continue
            if n < min_valid or n == 0:
                continue
            values = buffer[:n]
            if kind == MEDIAN:
                out[t, j] = np.median(values)
            elif kind == MIN:
                out[t, j] = values.min()
            elif kind == MAX:
                out[t, j] = values.max()
            elif kind == PRODUCT:
                out[t, j] = values.prod()
            else:
                total = values.sum()
                if kind == SUM:
                    out[t, j] = total
                    continue
                mean = total / n
                if kind == MEAN:
                    out[t, j] = mean
                    continue
                m2 = 0.0
                m3 = 0.0
                m4 = 0.0
                for i in range(n):
                    delta = values[i] - mean
                    square = delta * delta
                    m2 += square
                    m3 += square * delta
                    m4 += square * square
                # Rounding on a constant series can leave m2 tiny but non-zero.
                if m2 <= 1e-24 * max(1.0, mean * mean) * n:
                    if kind == STD and n > 1:
                        out[t, j] = 0.0
                    continue
                if kind == STD:
                    if n > 1:
                        out[t, j] = np.sqrt(m2 / (n - 1))
                elif kind == SKEW:
                    if n > 2:
                        # Adjusted Fisher-Pearson, the same formula as pandas.
                        out[t, j] = (n * np.sqrt(n - 1.0) / (n - 2.0)) * m3 / m2 ** 1.5
                elif kind == KURT:
                    if n > 3:
                        # Excess kurtosis, bias-adjusted, the same formula as pandas.
                        out[t, j] = (
                            n * (n + 1.0) * (n - 1.0) * m4 / ((n - 2.0) * (n - 3.0) * m2 * m2)
                            - 3.0 * (n - 1.0) ** 2 / ((n - 2.0) * (n - 3.0))
                        )
    return out


@njit(cache=True)
def rolling_rank(x, d, min_valid):
    """Today's position in the window, 0 (lowest) to 1 (highest), ties averaged. NaN if today is NaN."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in range(N):
        for t in range(T):
            today = x[t, j]
            if today != today:
                continue
            n = 0
            lower = 0
            equal = 0
            for k in range(max(0, t - d + 1), t + 1):
                v = x[k, j]
                if v == v:
                    n += 1
                    if v < today:
                        lower += 1
                    elif v == today:
                        equal += 1
            if n >= min_valid and n > 1:
                out[t, j] = (lower + (equal - 1) / 2.0) / (n - 1.0)
    return out


@njit(cache=True)
def rolling_arg(x, d, min_valid, want_max):
    """Sessions since the window's extreme: 0 means today. Ties go to the most recent."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in range(N):
        for t in range(T):
            n = 0
            best = np.nan
            best_age = -1
            for k in range(t, max(0, t - d + 1) - 1, -1):
                v = x[k, j]
                if v == v:
                    n += 1
                    if best_age < 0 or (v > best if want_max else v < best):
                        best = v
                        best_age = t - k
            if n >= min_valid and best_age >= 0:
                out[t, j] = best_age
    return out


@njit(cache=True)
def rolling_weighted(x, d, min_valid, factor, linear):
    """Weighted mean, heaviest today. Linear: d, d-1, ... 1. Otherwise: 1, factor, factor^2, ..."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in range(N):
        for t in range(T):
            n = 0
            total = 0.0
            weights = 0.0
            weight = 1.0
            for age in range(0, min(d, t + 1)):
                v = x[t - age, j]
                w = float(d - age) if linear else weight
                weight *= factor
                if v == v:
                    n += 1
                    total += w * v
                    weights += w
            if n >= min_valid and n > 0 and weights > 0:
                out[t, j] = total / weights
    return out


@njit(cache=True)
def rolling_pair(y, x, d, min_valid, kind):
    """Pairwise statistics over dates where both values exist.

    kind: 0 correlation, 1 covariance, and regression of y on x:
    2 residual today, 3 intercept, 4 slope, 5 fitted today, 6 SSE, 7 SST, 8 R-squared,
    9 mean squared error, 10 slope standard error, 11 intercept standard error.
    """
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in range(N):
        for t in range(T):
            n = 0
            sx = sy = sxx = syy = sxy = 0.0
            for k in range(max(0, t - d + 1), t + 1):
                a, b = x[k, j], y[k, j]
                if a == a and b == b:
                    n += 1
                    sx += a
                    sy += b
                    sxx += a * a
                    syy += b * b
                    sxy += a * b
            if n < max(min_valid, 2):
                continue
            mean_x, mean_y = sx / n, sy / n
            cxx = sxx - n * mean_x * mean_x
            cyy = syy - n * mean_y * mean_y
            cxy = sxy - n * mean_x * mean_y
            tolerance_x = 1e-24 * max(1.0, mean_x * mean_x) * n
            tolerance_y = 1e-24 * max(1.0, mean_y * mean_y) * n
            if kind == 1:
                out[t, j] = cxy / (n - 1)
                continue
            if cxx <= tolerance_x:
                continue
            if kind == 0:
                if cyy > tolerance_y:
                    out[t, j] = cxy / np.sqrt(cxx * cyy)
                continue
            slope = cxy / cxx
            intercept = mean_y - slope * mean_x
            if kind == 3:
                out[t, j] = intercept
            elif kind == 4:
                out[t, j] = slope
            elif kind == 2 or kind == 5:
                if x[t, j] == x[t, j] and y[t, j] == y[t, j]:
                    fitted = intercept + slope * x[t, j]
                    out[t, j] = y[t, j] - fitted if kind == 2 else fitted
            else:
                sse = max(cyy - slope * cxy, 0.0)
                if kind == 6:
                    out[t, j] = sse
                elif kind == 7:
                    out[t, j] = cyy
                elif kind == 8:
                    if cyy > tolerance_y:
                        out[t, j] = 1.0 - sse / cyy
                elif n > 2:
                    mse = sse / (n - 2)
                    if kind == 9:
                        out[t, j] = mse
                    elif kind == 10:
                        out[t, j] = np.sqrt(mse / cxx)
                    elif kind == 11:
                        out[t, j] = np.sqrt(mse * (1.0 / n + mean_x * mean_x / cxx))
    return out


@njit(cache=True)
def backfill(x, d, k):
    """Today's value if valid, otherwise the k-th most recent valid value within d sessions."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in range(N):
        for t in range(T):
            if x[t, j] == x[t, j]:
                out[t, j] = x[t, j]
                continue
            found = 0
            for i in range(t - 1, max(0, t - d + 1) - 1, -1):
                if x[i, j] == x[i, j]:
                    found += 1
                    if found == k:
                        out[t, j] = x[i, j]
                        break
    return out


@njit(cache=True)
def days_since_change(x):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in range(N):
        last = np.nan
        since = -1
        for t in range(T):
            v = x[t, j]
            if v != v:
                continue
            if since >= 0 and v == last:
                since += 1
            else:
                since = 0
                last = v
            out[t, j] = since
    return out


@njit(cache=True)
def last_different(x, d):
    """The most recent value within d sessions that differs from today's."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in range(N):
        for t in range(T):
            today = x[t, j]
            if today != today:
                continue
            for i in range(t - 1, max(0, t - d + 1) - 1, -1):
                v = x[i, j]
                if v == v and v != today:
                    out[t, j] = v
                    break
    return out


@njit(cache=True)
def hump(x, limit):
    """Hold yesterday's value until today's differs by more than limit * sum|x|, then move by the limit."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for t in range(T):
        total = 0.0
        for j in range(N):
            if x[t, j] == x[t, j]:
                total += abs(x[t, j])
        threshold = limit * total
        for j in range(N):
            v = x[t, j]
            if v != v:
                continue
            previous = out[t - 1, j] if t > 0 else np.nan
            if previous != previous:
                out[t, j] = v
            elif abs(v - previous) <= threshold:
                out[t, j] = previous
            else:
                out[t, j] = previous + threshold if v > previous else previous - threshold
    return out


@njit(cache=True)
def trade_when(enter, alpha, exit_):
    """Exit (positive) gives NaN. Otherwise enter (positive) takes today's alpha, else the value is held."""
    T, N = alpha.shape
    out = np.full((T, N), np.nan)
    for j in range(N):
        held = np.nan
        for t in range(T):
            if exit_[t, j] > 0:
                held = np.nan
            elif enter[t, j] > 0:
                held = alpha[t, j]
            out[t, j] = held
    return out


@njit(cache=True)
def keep_recent(x, condition, period):
    """x while the condition was positive within the last period sessions, otherwise NaN."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in range(N):
        since = period
        for t in range(T):
            since = 0 if condition[t, j] > 0 else since + 1
            if since < period:
                out[t, j] = x[t, j]
    return out


@njit(cache=True)
def fir_filter(x, weights):
    """Sum of weights[i] * x[t-i]. NaN unless every lag exists and is valid."""
    T, N = x.shape
    n = len(weights)
    out = np.full((T, N), np.nan)
    for j in range(N):
        for t in range(n - 1, T):
            total = 0.0
            ok = True
            for i in range(n):
                v = x[t - i, j]
                if v != v:
                    ok = False
                    break
                total += weights[i] * v
            if ok:
                out[t, j] = total
    return out


# ---------------------------------------------------------------- cross-section

CS_RANK, CS_ZSCORE, CS_NORMALIZE, CS_SCALE, CS_DEMEAN, CS_STD = range(6)
G_MEAN, G_SUM, G_MAX, G_MIN, G_MEDIAN, G_STD, G_COUNT, G_RANK, G_ZSCORE, G_NEUTRAL, G_SCALE = range(11)


@njit(cache=True)
def _rank_into(values, out):
    n = len(values)
    if n == 1:
        out[0] = 0.5
        return
    order = np.argsort(values, kind="mergesort")
    i = 0
    while i < n:
        k = i
        while k + 1 < n and values[order[k + 1]] == values[order[i]]:
            k += 1
        position = (i + k) / 2.0 / (n - 1.0)
        for m in range(i, k + 1):
            out[order[m]] = position
        i = k + 1


@njit(cache=True)
def cs_rank(x):
    """Rank across stocks on each date: 0 lowest, 1 highest, ties averaged, 0.5 if alone."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    index = np.empty(N, dtype=np.int64)
    for t in range(T):
        n = 0
        for j in range(N):
            if x[t, j] == x[t, j]:
                index[n] = j
                n += 1
        if n == 0:
            continue
        values = np.empty(n)
        for i in range(n):
            values[i] = x[t, index[i]]
        ranks = np.empty(n)
        _rank_into(values, ranks)
        for i in range(n):
            out[t, index[i]] = ranks[i]
    return out


@njit(cache=True)
def group_stat(x, g, kind):
    """Apply a statistic within each group, on each date. Rows missing x or a group give NaN."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    index = np.empty(N, dtype=np.int64)
    for t in range(T):
        n = 0
        for j in range(N):
            if x[t, j] == x[t, j] and g[t, j] == g[t, j]:
                index[n] = j
                n += 1
        if n == 0:
            continue
        codes = np.empty(n)
        for i in range(n):
            codes[i] = g[t, index[i]]
        order = np.argsort(codes, kind="mergesort")
        start = 0
        while start < n:
            stop = start
            while stop + 1 < n and codes[order[stop + 1]] == codes[order[start]]:
                stop += 1
            size = stop - start + 1
            members = np.empty(size, dtype=np.int64)
            values = np.empty(size)
            for m in range(size):
                members[m] = index[order[start + m]]
                values[m] = x[t, members[m]]
            mean = values.mean()
            sum_abs = np.abs(values).sum()
            variance = ((values - mean) ** 2).sum() / (size - 1) if size > 1 else np.nan
            ranks = np.empty(size)
            if kind == G_RANK:
                _rank_into(values, ranks)
            for m in range(size):
                j = members[m]
                if kind == G_MEAN:
                    out[t, j] = mean
                elif kind == G_SUM:
                    out[t, j] = values.sum()
                elif kind == G_MAX:
                    out[t, j] = values.max()
                elif kind == G_MIN:
                    out[t, j] = values.min()
                elif kind == G_MEDIAN:
                    out[t, j] = np.median(values)
                elif kind == G_STD:
                    out[t, j] = np.sqrt(variance) if size > 1 else np.nan
                elif kind == G_COUNT:
                    out[t, j] = size
                elif kind == G_RANK:
                    out[t, j] = ranks[m]
                elif kind == G_ZSCORE:
                    if size > 1 and variance > 1e-24:
                        out[t, j] = (values[m] - mean) / np.sqrt(variance)
                elif kind == G_NEUTRAL:
                    out[t, j] = values[m] - mean
                elif kind == G_SCALE:
                    if sum_abs > 0:
                        out[t, j] = values[m] / sum_abs
            start = stop + 1
    return out


@njit(cache=True)
def group_weighted_mean(x, w, g):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for t in range(T):
        codes = np.unique(g[t][g[t] == g[t]])
        for code in codes:
            total = 0.0
            weights = 0.0
            for j in range(N):
                if g[t, j] == code and x[t, j] == x[t, j] and w[t, j] == w[t, j]:
                    total += x[t, j] * w[t, j]
                    weights += w[t, j]
            if weights != 0.0:
                mean = total / weights
                for j in range(N):
                    if g[t, j] == code:
                        out[t, j] = mean
    return out


@njit(cache=True)
def group_backfill(x, g, d, stdevs):
    """Fill NaN with the group's winsorized mean over the last d sessions. Valid values are unchanged."""
    T, N = x.shape
    out = x.copy()
    for t in range(T):
        for j in range(N):
            if x[t, j] == x[t, j] or g[t, j] != g[t, j]:
                continue
            code = g[t, j]
            values = []
            for k in range(max(0, t - d + 1), t + 1):
                for i in range(N):
                    if g[k, i] == code and x[k, i] == x[k, i]:
                        values.append(x[k, i])
            if len(values) == 0:
                continue
            array = np.array(values)
            mean = array.mean()
            std = array.std()
            out[t, j] = np.clip(array, mean - stdevs * std, mean + stdevs * std).mean()
    return out


@njit(cache=True)
def cs_regression(y, x, want_residual):
    """Daily single-variable regression of y on x across stocks. Residual, or fitted values."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for t in range(T):
        n = 0
        sx = sy = sxx = sxy = 0.0
        for j in range(N):
            a, b = x[t, j], y[t, j]
            if a == a and b == b:
                n += 1
                sx += a
                sy += b
                sxx += a * a
                sxy += a * b
        if n < 2:
            continue
        cxx = sxx - sx * sx / n
        if cxx <= 1e-24 * max(1.0, (sx / n) ** 2) * n:
            continue
        slope = (sxy - sx * sy / n) / cxx
        intercept = sy / n - slope * sx / n
        for j in range(N):
            a, b = x[t, j], y[t, j]
            if a == a and b == b:
                fitted = intercept + slope * a
                out[t, j] = b - fitted if want_residual else fitted
    return out


@njit(cache=True)
def cs_vector_projection(x, y, want_residual):
    """Daily projection of x onto y across stocks, with no intercept."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for t in range(T):
        sxy = 0.0
        syy = 0.0
        for j in range(N):
            if x[t, j] == x[t, j] and y[t, j] == y[t, j]:
                sxy += x[t, j] * y[t, j]
                syy += y[t, j] * y[t, j]
        if syy <= 0.0:
            continue
        beta = sxy / syy
        for j in range(N):
            if x[t, j] == x[t, j] and y[t, j] == y[t, j]:
                projection = beta * y[t, j]
                out[t, j] = x[t, j] - projection if want_residual else projection
    return out


@njit(cache=True)
def cs_truncate(x, max_fraction):
    """Cap each value's share of the day's sum |x|, repeating until stable."""
    T, N = x.shape
    out = x.copy()
    for t in range(T):
        for _ in range(20):
            total = 0.0
            for j in range(N):
                if out[t, j] == out[t, j]:
                    total += abs(out[t, j])
            if total == 0.0:
                break
            limit = max_fraction * total
            changed = False
            for j in range(N):
                v = out[t, j]
                if v == v and abs(v) > limit * (1.0 + 1e-12):
                    out[t, j] = limit if v > 0 else -limit
                    changed = True
            if not changed:
                break
    return out


# ------------------------------------------------------------ windows over raw values (M4)


@njit(cache=True)
def _empty_column(x, j):
    for t in range(x.shape[0]):
        if x[t, j] == x[t, j]:
            return False
    return True


@njit(cache=True)
def _window_values(x, t, j, d):
    start = max(0, t - d + 1)
    values = np.empty(t - start + 1)
    n = 0
    for k in range(start, t + 1):
        v = x[k, j]
        if v == v:
            values[n] = v
            n += 1
    return values[:n]


@njit(cache=True)
def rolling_moment(x, d, min_valid, order):
    """Central moment of the given order over the window's valid values."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in range(N):
        if _empty_column(x, j):
            continue
        for t in range(T):
            values = _window_values(x, t, j, d)
            if len(values) >= min_valid and len(values) > 0:
                out[t, j] = ((values - values.mean()) ** order).mean()
    return out


@njit(cache=True)
def rolling_quantile(x, d, min_valid, q):
    """Quantile with linear interpolation, like numpy's default."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in range(N):
        if _empty_column(x, j):
            continue
        for t in range(T):
            values = _window_values(x, t, j, d)
            n = len(values)
            if n >= min_valid and n > 0:
                values = np.sort(values)
                position = q * (n - 1)
                low = int(np.floor(position))
                high = min(low + 1, n - 1)
                out[t, j] = values[low] + (values[high] - values[low]) * (position - low)
    return out


@njit(cache=True)
def rolling_entropy(x, d, min_valid, buckets):
    """Shannon entropy (natural log) of the window's values in equal-width buckets."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    counts = np.zeros(buckets)
    for j in range(N):
        if _empty_column(x, j):
            continue
        for t in range(T):
            values = _window_values(x, t, j, d)
            n = len(values)
            if n < min_valid or n == 0:
                continue
            low, high = values.min(), values.max()
            if high == low:
                out[t, j] = 0.0
                continue
            counts[:] = 0.0
            for v in values:
                b = int((v - low) / (high - low) * buckets)
                counts[min(b, buckets - 1)] += 1.0
            h = 0.0
            for c in counts:
                if c > 0:
                    p = c / n
                    h -= p * np.log(p)
            out[t, j] = h
    return out


@njit(cache=True)
def _pair_window(y, x, t, j, d):
    start = max(0, t - d + 1)
    a = np.empty(t - start + 1)
    b = np.empty(t - start + 1)
    n = 0
    for k in range(start, t + 1):
        if y[k, j] == y[k, j] and x[k, j] == x[k, j]:
            a[n] = y[k, j]
            b[n] = x[k, j]
            n += 1
    return a[:n], b[:n]


@njit(cache=True)
def rolling_theilsen(y, x, d, min_valid):
    """Median of the slopes between every pair of points (y against x) in the window."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in range(N):
        if _empty_column(x, j):
            continue
        for t in range(T):
            a, b = _pair_window(y, x, t, j, d)
            n = len(a)
            if n < min_valid or n < 2:
                continue
            slopes = np.empty(n * (n - 1) // 2)
            m = 0
            for p in range(n):
                for q in range(p + 1, n):
                    if b[q] != b[p]:
                        slopes[m] = (a[q] - a[p]) / (b[q] - b[p])
                        m += 1
            if m > 0:
                out[t, j] = np.median(slopes[:m])
    return out


@njit(cache=True)
def rolling_comoment(y, x, d, min_valid, power):
    """E[(y - mean y)(x - mean x)^power] / (std y * std x^power), over jointly valid values."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in range(N):
        if _empty_column(x, j):
            continue
        for t in range(T):
            a, b = _pair_window(y, x, t, j, d)
            n = len(a)
            if n < min_valid or n < 2:
                continue
            da = a - a.mean()
            db = b - b.mean()
            sa = np.sqrt((da**2).mean())
            sb = np.sqrt((db**2).mean())
            if sa > 0 and sb > 0:
                out[t, j] = (da * db**power).mean() / (sa * sb**power)
    return out


@njit(cache=True)
def rolling_triple_corr(x, y, z, d, min_valid):
    """E[zx * zy * zz] over jointly valid values, using population standard deviations."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in range(N):
        for t in range(T):
            start = max(0, t - d + 1)
            a = np.empty(t - start + 1)
            b = np.empty(t - start + 1)
            c = np.empty(t - start + 1)
            n = 0
            for k in range(start, t + 1):
                if x[k, j] == x[k, j] and y[k, j] == y[k, j] and z[k, j] == z[k, j]:
                    a[n] = x[k, j]
                    b[n] = y[k, j]
                    c[n] = z[k, j]
                    n += 1
            if n < min_valid or n < 2:
                continue
            da = a[:n] - a[:n].mean()
            db = b[:n] - b[:n].mean()
            dc = c[:n] - c[:n].mean()
            sa = np.sqrt((da**2).mean())
            sb = np.sqrt((db**2).mean())
            sc = np.sqrt((dc**2).mean())
            if sa > 0 and sb > 0 and sc > 0:
                out[t, j] = (da * db * dc).mean() / (sa * sb * sc)
    return out


@njit(cache=True)
def _solve(A, b):
    """Gaussian elimination with partial pivoting. Returns NaNs if singular."""
    n = len(b)
    A = A.copy()
    b = b.copy()
    for i in range(n):
        p = i + np.argmax(np.abs(A[i:, i]))
        if abs(A[p, i]) < 1e-12:
            return np.full(n, np.nan)
        if p != i:
            for c in range(n):
                tmp = A[i, c]
                A[i, c] = A[p, c]
                A[p, c] = tmp
            tmp = b[i]
            b[i] = b[p]
            b[p] = tmp
        for r in range(i + 1, n):
            f = A[r, i] / A[i, i]
            for c in range(i, n):
                A[r, c] -= f * A[i, c]
            b[r] -= f * b[i]
    out = np.empty(n)
    for i in range(n - 1, -1, -1):
        s = b[i]
        for c in range(i + 1, n):
            s -= A[i, c] * out[c]
        out[i] = s / A[i, i]
    return out


@njit(cache=True)
def rolling_poly_residual(y, x, d, min_valid, degree):
    """Today's residual of y from a least-squares polynomial in x of the given degree, fitted on the window."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    m = degree + 1
    powers = np.empty(m)
    for j in range(N):
        if _empty_column(x, j):
            continue
        for t in range(T):
            if y[t, j] != y[t, j] or x[t, j] != x[t, j]:
                continue
            a, b = _pair_window(y, x, t, j, d)
            n = len(a)
            if n < min_valid or n <= m:
                continue
            centre = b.mean()
            scale = np.abs(b - centre).max()
            if scale == 0:
                continue
            A = np.zeros((m, m))
            r = np.zeros(m)
            for i in range(n):
                u = (b[i] - centre) / scale  # Scaled for a well-conditioned system.
                powers[0] = 1.0
                for p in range(1, m):
                    powers[p] = powers[p - 1] * u
                for p in range(m):
                    r[p] += powers[p] * a[i]
                    for q in range(m):
                        A[p, q] += powers[p] * powers[q]
            coef = _solve(A, r)
            u = (x[t, j] - centre) / scale
            fitted = 0.0
            power = 1.0
            for p in range(m):
                fitted += coef[p] * power
                power *= u
            out[t, j] = y[t, j] - fitted
    return out


@njit(cache=True)
def kth_valid(x, d, k):
    """The k-th most recent valid value within the window, counting today as the first."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in range(N):
        for t in range(T):
            seen = 0
            for s in range(t, max(-1, t - d), -1):
                if x[s, j] == x[s, j]:
                    seen += 1
                    if seen == k:
                        out[t, j] = x[s, j]
                        break
    return out


@njit(cache=True)
def delta_limit(x, y, limit):
    """Follow x, but move at most limit * |y| per session. Starts at x's first valid value."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in range(N):
        previous = np.nan
        for t in range(T):
            target = x[t, j]
            if target != target:
                continue
            if previous != previous:
                previous = target
            else:
                cap = limit * abs(y[t, j]) if y[t, j] == y[t, j] else 0.0
                step = min(max(target - previous, -cap), cap)
                previous = previous + step
            out[t, j] = previous
    return out


@njit(cache=True)
def hump_decay(x, p):
    """Keep the last kept value until x moves by more than p times its size, then take x."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in range(N):
        kept = np.nan
        for t in range(T):
            v = x[t, j]
            if v != v:
                continue
            if kept != kept or abs(v - kept) > p * abs(kept):
                kept = v
            out[t, j] = kept
    return out


@njit(cache=True)
def ema(x, weight):
    """Exponential average with `weight` on today. NaN inputs leave the state unchanged and give NaN."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in range(N):
        state = np.nan
        for t in range(T):
            v = x[t, j]
            if v != v:
                continue
            state = v if state != state else weight * v + (1.0 - weight) * state
            out[t, j] = state
    return out


# ------------------------------------------------------------ cross-sectional and group additions (M4)


@njit(cache=True)
def cs_generalized_rank(x, m):
    """Mean over other stocks of sign(x_i - x_j) * |x_i - x_j|^m, per date."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    index = np.empty(N, dtype=np.int64)
    for t in range(T):
        n = 0
        for j in range(N):
            if x[t, j] == x[t, j]:
                index[n] = j
                n += 1
        if n < 2:
            continue
        totals = np.zeros(n)
        for a in range(n):  # Each pair once: what a gains, b loses.
            xa = x[t, index[a]]
            for b in range(a + 1, n):
                diff = xa - x[t, index[b]]
                if diff != 0.0:
                    w = abs(diff) ** m if m != 1.0 else abs(diff)
                    if diff > 0:
                        totals[a] += w
                        totals[b] -= w
                    else:
                        totals[a] -= w
                        totals[b] += w
        for a in range(n):
            out[t, index[a]] = totals[a] / (n - 1)
    return out


@njit(cache=True)
def cs_multi_regression(y, xs, g, want_residual):
    """Per date (and per group if g isn't all-equal), least squares of y on an intercept and xs (K x T x N)."""
    K, T, N = xs.shape
    out = np.full((T, N), np.nan)
    m = K + 1
    powers = np.empty(m)
    for t in range(T):
        valid = np.zeros(N, dtype=np.bool_)
        for j in range(N):
            ok = y[t, j] == y[t, j] and g[t, j] == g[t, j]
            for k in range(K):
                ok = ok and xs[k, t, j] == xs[k, t, j]
            valid[j] = ok
        codes = np.unique(g[t][valid])
        for code in codes:
            members = np.flatnonzero(valid & (g[t] == code))
            if len(members) <= m:
                continue
            A = np.zeros((m, m))
            r = np.zeros(m)
            for j in members:
                powers[0] = 1.0
                for k in range(K):
                    powers[k + 1] = xs[k, t, j]
                for p in range(m):
                    r[p] += powers[p] * y[t, j]
                    for q in range(m):
                        A[p, q] += powers[p] * powers[q]
            coef = _solve(A, r)
            if coef[0] != coef[0]:
                continue
            for j in members:
                fitted = coef[0]
                for k in range(K):
                    fitted += coef[k + 1] * xs[k, t, j]
                out[t, j] = y[t, j] - fitted if want_residual else fitted
    return out


@njit(cache=True)
def group_vector_projection(x, y, g, want_residual):
    """Within each group and date, project x onto y with no intercept."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for t in range(T):
        valid = np.zeros(N, dtype=np.bool_)
        for j in range(N):
            valid[j] = x[t, j] == x[t, j] and y[t, j] == y[t, j] and g[t, j] == g[t, j]
        for code in np.unique(g[t][valid]):
            sxy = 0.0
            syy = 0.0
            for j in range(N):
                if valid[j] and g[t, j] == code:
                    sxy += x[t, j] * y[t, j]
                    syy += y[t, j] * y[t, j]
            if syy <= 0.0:
                continue
            beta = sxy / syy
            for j in range(N):
                if valid[j] and g[t, j] == code:
                    projection = beta * y[t, j]
                    out[t, j] = x[t, j] - projection if want_residual else projection
    return out


@njit(cache=True)
def group_quantile(x, g, q):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for t in range(T):
        valid = np.zeros(N, dtype=np.bool_)
        for j in range(N):
            valid[j] = x[t, j] == x[t, j] and g[t, j] == g[t, j]
        for code in np.unique(g[t][valid]):
            members = np.flatnonzero(valid & (g[t] == code))
            values = np.sort(x[t][members])
            n = len(values)
            position = q * (n - 1)
            low = int(np.floor(position))
            high = min(low + 1, n - 1)
            value = values[low] + (values[high] - values[low]) * (position - low)
            for j in members:
                out[t, j] = value
    return out
