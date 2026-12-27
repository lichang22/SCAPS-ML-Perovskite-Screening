"""Fig. 11 and the P2-H rows of Table S55. Run in this folder: python plot_fig11.py"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ml = pd.read_csv('ml25.csv')
db = pd.read_csv('database20_P2H.csv')
rnd = pd.read_csv('random20_audit.csv')
ct = pd.read_csv('random_contrasts.csv').set_index('mode')
assert len(ml) == 25 and len(db) == 20 and db.accepted_PCE.notna().all()
DB = {'P1': 'P1_PCE', 'P2H': 'accepted_PCE'}


def contrast(mode, n=10000):
    x = ml[['Abs_Material_ID', mode + '_PCE']].set_axis(['m', 'p'], axis=1)
    y = db[['Abs_Material_ID', DB[mode]]].set_axis(['m', 'p'], axis=1)
    r = np.random.default_rng(42)

    def device(v):
        return v[r.integers(len(v), size=(n, len(v)))].mean(1)

    def absorber(t):
        g = t.groupby('m').p.agg(['sum', 'count']).to_numpy()
        s = g[r.integers(len(g), size=(n, len(g)))].sum(1)
        return s[:, 0] / s[:, 1]

    d = device(x.p.to_numpy()) - device(y.p.to_numpy())
    c = absorber(x) - absorber(y)
    return (x.p.mean() - y.p.mean(), *np.percentile(d, [2.5, 97.5]), *np.percentile(c, [2.5, 97.5]))


dbc = {m: contrast(m) for m in DB}
rows = []
for m in DB:
    a, b = ml[m + '_PCE'], db[DB[m]]
    ref = ml.Abs_Material_ID.map(db.groupby('Abs_Material_ID')[DB[m]].max())
    rows.append(dict(setting=m, ML_mean=a.mean(), DB_mean=b.mean(), ML_median=a.median(), DB_median=b.median(),
                     ML_max=a.max(), DB_max=b.max(), ML_below_20=(a < 20).sum(), DB_below_20=(b < 20).sum(),
                     difference=dbc[m][0], CI_low=dbc[m][1], CI_high=dbc[m][2],
                     cluster_low=dbc[m][3], cluster_high=dbc[m][4],
                     ML_shared_absorber=ref.notna().sum(), ML_above_best_of_20=(a > ref).sum()))
res = pd.DataFrame(rows)
res.to_csv('database_contrasts.csv', index=False)
print(res.T.to_string())

blue, gold, purple, teal, gray = '#4C78A8', '#D6A052', '#B7A7C7', '#398E85', '#9299A3'
plt.rcParams.update({'font.family': 'Times New Roman', 'mathtext.fontset': 'stix', 'font.size': 10,
                     'axes.labelweight': 'bold', 'axes.titleweight': 'bold', 'axes.linewidth': .85,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'pdf.fonttype': 42})


def style(ax, letter, title):
    ax.set_title(title, pad=9, fontsize=11)
    ax.text(-.15, 1.08, f'({letter})', transform=ax.transAxes, fontweight='bold', fontsize=12, va='bottom')
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#D6D6D6', linewidth=.55)


def distribution(ax, mode, letter):
    v = [ml[mode + '_PCE'], db[DB[mode]], rnd.loc[rnd['mode'] == mode, 'accepted_PCE'].dropna()]
    v = [np.asarray(x) for x in v]
    style(ax, letter, ('P1' if mode == 'P1' else 'P2-H') + ' efficiency distribution')
    b = ax.boxplot(v, positions=[1, 2, 3], widths=.46, patch_artist=True, showfliers=False,
                   medianprops={'color': '#333333', 'linewidth': 1}, whiskerprops={'color': '#555555'},
                   capprops={'color': '#555555'})
    r = np.random.default_rng(42)
    for i, (x, c) in enumerate(zip(v, [blue, gold, purple]), 1):
        b['boxes'][i - 1].set(facecolor=c, alpha=.35, edgecolor=c)
        ax.scatter(i + r.uniform(-.14, .14, len(x)), x, s=17, c=c, edgecolors='white', linewidths=.35, alpha=.9, zorder=3)
        ax.scatter(i, x.mean(), marker='D', s=30, facecolor='white', edgecolor='#333333', linewidth=.8, zorder=4)
    ax.set_xticks([1, 2, 3], [f'ML-selected\n({len(v[0])}/31)', f'Database top\n({len(v[1])}/20)',
                              f'Random\n({len(v[2])}/20)'], fontsize=9)
    ax.set_ylim(0, 35)
    ax.set_ylabel('SCAPS PCE (%)')
    ax.legend(handles=[Line2D([], [], marker='D', markerfacecolor='white', markeredgecolor='#333333',
                              linestyle='none', label='Mean', markersize=5)], loc='lower center', frameon=False, fontsize=9)


def forest(ax):
    style(ax, 'c', 'Bootstrap contrasts')
    ax.grid(False)
    ax.axvline(0, ymax=.82, color=gray, ls='--', lw=.8)
    keys = ['difference', 'CI_low', 'CI_high', 'cluster_low', 'cluster_high']
    data = [tuple(ct.loc[m, keys]) for m in ('P1', 'P2H')] + [dbc['P1'], dbc['P2H']]
    for y, (d, lo, hi, clo, chi) in zip([3, 2, 1, 0], data):
        for dy, l, h, c, k in ((.15, lo, hi, blue, 'o'), (-.15, clo, chi, teal, 's')):
            ax.errorbar(d, y + dy, xerr=[[d - l], [h - d]], fmt=k, color=c, capsize=2.5, markersize=4.5, lw=1.2)
    ax.set_yticks([3, 2, 1, 0], ['Random, P1', 'Random, P2-H', 'Database, P1', 'Database, P2-H'], fontsize=9)
    ax.set_ylim(-.6, 4.5)
    ax.set_xlim(-8, 24)
    ax.set_xlabel('ML minus control (pp)')
    ax.legend(handles=[Line2D([], [], color=blue, marker='o', label='By device'),
                       Line2D([], [], color=teal, marker='s', label='By absorber')],
              loc='upper center', frameon=False, fontsize=8.5, ncol=2)


def sensitivity(ax):
    style(ax, 'd', 'Unassessed random devices')
    x = np.arange(3)
    cols = ['difference', 'difference_if_missing_zero', 'difference_if_missing_SQ']
    for i, (m, c) in enumerate([('P1', blue), ('P2H', teal)]):
        bars = ax.bar(x + (i - .5) * .34, ct.loc[m, cols].astype(float), .34, color=c, label='P1' if i == 0 else 'P2-H')
        ax.bar_label(bars, fmt='%.2f', fontsize=8, padding=2)
    ax.set_xticks(x, ['Excluded', 'Set to 0', 'Set to SQ'])
    ax.set_ylim(0, 24)
    ax.set_ylabel('ML minus random (pp)')
    ax.legend(frameon=False, loc='upper right', ncol=2, fontsize=9)


panels = {'a': lambda ax: distribution(ax, 'P1', 'a'), 'b': lambda ax: distribution(ax, 'P2H', 'b'),
          'c': forest, 'd': sensitivity}
for k, f in panels.items():
    fig, ax = plt.subplots(figsize=(3.65, 2.85))
    fig.subplots_adjust(left=.27 if k == 'c' else .19, right=.97, bottom=.23, top=.86)
    f(ax)
    fig.savefig(f'../Fig11{k}.pdf')
    fig.savefig(f'Fig11{k}.png', dpi=200)
    plt.close(fig)
