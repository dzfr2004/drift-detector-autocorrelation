"""Does bisection find the same threshold as an exhaustive search? Run from the repository folder. Needs pandas.
Uses the saved E2 operating curves (every fourth candidate threshold, ordered from sensitive to strict). These are
false alarm rates on the evaluation streams, not on the calibration resamples, which were not saved."""
import numpy as np, pandas as pd
d = pd.read_csv('raw/e2_operating_curves.csv.gz')
rows = []
for (cond, det), x in d.groupby(['cond', 'det']):
    far = (x.groupby('g').fa.sum() / (x.rep.nunique() * 2)).values      # 20,000 drift-free instances per stream
    ok = far <= 1; first = int(np.argmax(ok)) if ok.any() else None
    lo, hi = -1, len(far) - 1
    while hi - lo > 1:
        m = (lo + hi) // 2
        if far[m] <= 1: hi = m
        else: lo = m
    rows.append((det, np.diff(far).max(), bool(ok.any()), bool(ok.any() and not ok[first:].all()), hi == first))
r = pd.DataFrame(rows, columns=['det', 'largest_rise', 'meets_target', 'crosses_back', 'same'])
print('curves:', len(r), '| with a rise somewhere:', int((r.largest_rise > 0).sum()), '| largest rise per 10,000:', round(r.largest_rise.max(), 2))
print('rises by detector:', r[r.largest_rise > 0].det.value_counts().to_dict())
print('curves that meet the target of 1:', int(r.meets_target.sum()), '| that cross back above it:', int(r.crosses_back.sum()), '| where bisection equals exhaustive search:', int((r.same & r.meets_target).sum()))
