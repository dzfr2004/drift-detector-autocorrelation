"""Compares a rerun of one condition with the saved raw results, row by row.
Usage: python code/compare_rerun.py e1 E1_RERUN.csv     or     python code/compare_rerun.py e2 E2_RERUN.csv
Run it from the repository folder. Needs pandas."""
import sys, pandas as pd
kind, path = sys.argv[1], sys.argv[2]
raw = pd.read_csv({'e1': 'raw/e1_sequences.csv.gz', 'e2': 'raw/e2_streams.csv.gz'}[kind]); new = pd.read_csv(path)
key = ['cond', 'rep', 'det'] + (['arm', 'variant'] if kind == 'e2' else [])
val = 'alarms' if kind == 'e1' else 'fa'
m = new[key + [val]].merge(raw[key + [val]], on=key, how='left', suffixes=('_rerun', '_saved'))
print('rows in the rerun:', len(new), '| rows with no saved partner:', int(m[val + '_saved'].isna().sum()))
m = m.dropna(); m['differs'] = m[val + '_rerun'] != m[val + '_saved']
if kind == 'e2': m = m[m.variant == 0]
scale = 5 if kind == 'e1' else 1   # E1 sequences have 50,000 errors, E2 has 10,000 before the change
g = m.groupby(['cond', 'det'] + (['arm'] if kind == 'e2' else []))
t = pd.DataFrame({'false alarms per 10,000, rerun': g[val + '_rerun'].mean() / scale, 'saved': g[val + '_saved'].mean() / scale, 'rows that differ': g.differs.sum(), 'rows': g.size()})
print(t.round(3).to_string())
