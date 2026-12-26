"""Table S55 (database ranking without a model) and the worst-case row of Table S50.
Run in this folder: python database_baseline.py"""
import numpy as np
import pandas as pd

N_ML_SELECTED = 31  # unique devices chosen by the four strategies; 25 were accepted
db = pd.read_csv('database1405.csv')
sq = pd.read_csv('sq_reference.csv')
ml = pd.read_csv('ml25.csv')
rnd = pd.read_csv('random20_audit.csv')
db['SQ'] = np.interp(db.Abs_Eg_eV, sq.Eg_eV, sq.SQ_PCE_pct)


def boot(a, b, n=10000):
    r = np.random.default_rng(42)
    d = r.choice(a, (n, len(a))).mean(1) - r.choice(b, (n, len(b))).mean(1)
    return np.percentile(d, [2.5, 97.5])


def pick(below_sq, cap, n):
    t = db[db.PCE_original <= db.SQ] if below_sq else db
    t = t.sort_values('PCE_original', ascending=False, kind='stable')
    return t[t.groupby('Abs_Material_ID').cumcount() < cap].head(n)


x = ml.P1_PCE.to_numpy()
assert len(x) == 25 and len(db) == 1405
print('ML n=25 mean %.2f max %.2f absorbers %d' % (x.mean(), x.max(), ml.Abs_Material_ID.nunique()))
for below_sq in (False, True):
    for cap, n in ((2, 20), (2, 25), (1, 10)):
        t = pick(below_sq, cap, n)
        y = t.PCE_P1.to_numpy()
        lo, hi = boot(x, y)
        same = ((t.Abs_log10_NA == 19) & (t.Abs_log10_Nt == 14)).sum()
        print('database below_SQ=%s cap=%d n=%d mean %.2f max %.2f absorbers %d ML_setting %d diff %.2f [%.2f, %.2f]'
              % (below_sq, cap, n, y.mean(), y.max(), t.Abs_Material_ID.nunique(), same, x.mean() - y.mean(), lo, hi))
        if (below_sq, cap, n) == (False, 2, 20):
            t.to_csv('database_top20.csv', index=False)
best = db.groupby('Abs_Material_ID').PCE_P1.max()
print('ML devices above the best database P1 value of the same absorber:', (ml.P1_PCE > ml.Abs_Material_ID.map(best)).sum(), 'of 25')
print('best database P1 value %.2f' % db.PCE_P1.max())
for mode, col in (('P1', 'P1_PCE'), ('P2H', 'P2H_PCE')):
    r = rnd[rnd['mode'] == mode]
    worst = ml[col].sum() / N_ML_SELECTED - r.accepted_PCE.fillna(r.SQ).mean()
    print(mode, 'unassessed ML = 0 and unassessed random = SQ: difference %.2f' % worst)
