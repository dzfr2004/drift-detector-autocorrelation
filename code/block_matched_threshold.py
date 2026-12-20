"""Algorithm 1 of the article as a function: the most sensitive threshold whose false alarm rate on block-resampled
errors does not exceed a target. Works with any detector that can be written as a function (errors, threshold) -> alarm count.
Run this file for a small example. Needs numpy."""
import numpy as np

def block_length(e):
    """Politis-White automatic block length for the stationary bootstrap, with the correction of Patton et al. (2009)."""
    e = np.asarray(e, float); n = len(e); x = e - e.mean()
    kn = max(5, int(np.ceil(np.sqrt(np.log10(n))))); mmax = int(np.ceil(np.sqrt(n))) + kn
    g = np.array([np.dot(x[:n - k], x[k:]) / n for k in range(mmax + 1)])
    if g[0] == 0: return 1.0
    small = np.abs(g[1:] / g[0]) < 2 * np.sqrt(np.log10(n) / n)
    m = next((i for i in range(len(small) - kn + 1) if small[i:i + kn].all()), None)
    if m is None: big = np.nonzero(~small)[0]; m = big[-1] + 1 if len(big) else 0
    M = min(2 * max(m, 1), mmax); k = np.arange(-M, M + 1); t = np.abs(k) / M
    lam = np.where(t <= .5, 1, 2 * (1 - t)); gk = g[np.abs(k)]
    G = (lam * np.abs(k) * gk).sum(); D = 2 * (lam * gk).sum() ** 2
    return float(np.clip((2 * G * G / D) ** (1 / 3) * n ** (1 / 3) if D > 0 else 1, 1, np.ceil(min(3 * np.sqrt(n), n / 3))))

def resample(e, b, rng):
    """One stationary bootstrap sample with mean block length b. b = 1 gives a shuffle with replacement."""
    n = len(e); start = rng.random(n) < 1 / b; start[0] = True
    pos = np.arange(n); first = np.maximum.accumulate(np.where(start, pos, 0)); origin = rng.integers(0, n, n)
    return np.asarray(e)[(origin[first] + pos - first) % n]

def matched_threshold(errors, count_alarms, thresholds, target=1.0, b=None, n_resamples=30, seed=0):
    """errors: calibration errors (0/1). count_alarms(errors, threshold): alarms, with the detector reset after each one.
    thresholds: ordered from sensitive to strict. target: false alarms per 10,000. Returns (threshold or None, block length)."""
    rng = np.random.default_rng(seed); b = block_length(errors) if b is None else b
    Y = [resample(errors, b, rng) for _ in range(n_resamples)]; n = len(errors) * n_resamples
    rate = lambda t: 1e4 * sum(count_alarms(y, t) for y in Y) / n
    lo, hi = -1, len(thresholds)
    while hi - lo > 1:                       # assumes that the rate falls as the threshold gets stricter
        m = (lo + hi) // 2
        if rate(thresholds[m]) <= target: hi = m
        else: lo = m
    return (thresholds[hi] if hi < len(thresholds) else None), b

if __name__ == '__main__':
    def cusum(e, h, delta=.005, burn=30):    # one-sided CUSUM on the running mean, reset after an alarm
        c = n = 0; mean = s = 0.
        for x in e:
            n += 1; mean += (x - mean) / n; s = max(0., s + x - mean - delta)
            if n >= burn and s > h: c += 1; n = 0; mean = s = 0.
        return c
    def markov(n, p, rho, rng):
        keep = rng.random(n) < rho; keep[0] = False; new = rng.random(n) < p
        return new[np.maximum.accumulate(np.where(keep, 0, np.arange(n)))].astype(int)
    rng = np.random.default_rng(1); grid = np.geomspace(3, 300, 40); cal = markov(10000, .2, .6, rng); test = markov(200000, .2, .6, rng)
    for name, b in (('shuffled', 1), ('blocks', None)):
        h, bl = matched_threshold(cal, cusum, grid, b=b, n_resamples=10)
        print(f'{name}: block length {bl:.1f}, threshold {h:.1f}, false alarms per 10,000 on new dependent errors {cusum(test, h) / 20:.2f}')
