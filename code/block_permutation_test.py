"""Block-permutation test of a constant error rate, in the spirit of Kirch (2007). Standalone version of the test in Section 4.6.
Run: python code/block_permutation_test.py   (repeats the dependent part of Table 10 with fewer streams)"""
import numpy as np

def statistic(x, b):
    """Largest deviation of the partial sums from a constant rate, at block ends. x: streams by instances."""
    s = x[:, :x.shape[1] // b * b].reshape(len(x), -1, b).sum(2).astype(float)
    s -= s.mean(1, keepdims=True)
    return np.abs(s.cumsum(1)).max(1)

def p_value(e, b, n_perm=999, rng=None):
    rng = rng or np.random.default_rng(0)
    s = e[:len(e) // b * b].reshape(-1, b).sum(1).astype(float); s -= s.mean()
    t = np.abs(s.cumsum()).max(); perm = rng.permuted(np.tile(s, (n_perm, 1)), axis=1)
    return (1 + (np.abs(perm.cumsum(1)).max(1) >= t - 1e-9).sum()) / (n_perm + 1)

def stream(rate, rho, rng):
    """Markov errors whose rate follows the array `rate`."""
    keep = rng.random(len(rate)) < rho; new = rng.random(len(rate)) < rate
    idx = np.where(keep, 0, np.arange(len(rate))); keep[0] = False
    return new[np.maximum.accumulate(idx)].astype(int)

if __name__ == '__main__':
    n = 40000; t = np.arange(n); rng = np.random.default_rng(1)
    pat = {'no drift': np.full(n, .2), 'one doubling': np.where(t < n // 2, .2, .4), 'four steps': np.array([.1, .2, .3, .4])[t // 10000],
           'alternating 5,000': np.where(t // 5000 % 2, .4, .2), 'alternating 2,000': np.where(t // 2000 % 2, .3, .2)}
    for k, r in pat.items():
        print(k, {b: round(np.mean([p_value(stream(r, .6, rng), b, 199, rng) <= .05 for _ in range(60)]) * 100) for b in (50, 200, 1000)})
