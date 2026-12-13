# -*- coding: utf-8 -*-
"""Figure 7(a), minimal single-column style, all-bold typography; Python 3.7 compatible.
Run beside Step05_SQ_Results. No data are changed or regenerated.
PDF and SVG are vector; PNG is 1200 dpi.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'Step05_SQ_Results'
STEM = 'Fig7a_Original_Database_SQ_Minimal_v3_Bold'
DPI = 1200
WIDTH_MM = 89.0
HEIGHT_MM = 72.0

# Use the paper's serif typography, with a portable fallback.
available = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ['Times New Roman', 'Liberation Serif', 'DejaVu Serif']
             if f in available), 'DejaVu Serif')
plt.rcParams.update({
    'font.family': FONT, 'font.size': 8,
    'font.weight': 'bold', 'axes.labelweight': 'bold',
    'axes.titleweight': 'bold',
    'mathtext.fontset': 'custom',
    'mathtext.rm': FONT + ':weight=bold',
    'mathtext.it': FONT + ':style=italic:weight=bold',
    'mathtext.bf': FONT + ':weight=bold',
    'mathtext.default': 'bf', 'axes.labelsize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.linewidth': 0.65, 'axes.unicode_minus': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'svg.fonttype': 'path', 'savefig.facecolor': 'white',
})
C = {'normal': '#7795AB', 'sq': '#B94E3B', 'voc': '#137D73',
     'star': '#E7B650', 'line': '#24282D', 'ref': '#909399'}


def read_csv(name):
    path = OUT / name
    if not path.is_file():
        raise FileNotFoundError(str(path))
    # File object avoids old pandas Windows Unicode-path problems.
    with open(str(path), 'rb') as f:
        return pd.read_csv(f, encoding='utf-8-sig')


def bool_col(df, name):
    text = df[name].astype(str).str.strip().str.lower()
    mapping = {'true': True, 'false': False, '1': True, '0': False,
               '1.0': True, '0.0': False}
    if not text.isin(list(mapping)).all():
        raise ValueError('Invalid boolean values in ' + name)
    return text.map(mapping).values.astype(bool)


def num_col(df, name):
    a = pd.to_numeric(df[name], errors='raise').values.astype(float)
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite values in ' + name)
    return a


def main():
    d = read_csv('Master_SQ_Row_Audit.csv')
    sq = read_csv('Ruhle2016_Table1_Reference.csv').sort_values('Eg_eV')
    back = read_csv('Table6_Backvalidation_SQ_Audit.csv')
    x, y = num_col(d, 'Abs_Eg_eV'), num_col(d, 'PCE')
    v, p = bool_col(d, 'Flag_Voc_gt_Eg'), bool_col(d, 'Flag_PCE_gt_SQ')
    normal = ~(v | p)
    sx, sy = num_col(sq, 'Eg_eV'), num_col(sq, 'SQ_PCE_pct')
    b = back.loc[bool_col(back, 'Converged')].copy()
    bx, by = num_col(b, 'Eg_plot_eV'), num_col(b, 'PCE')
    err = num_col(b, 'Eg_plot_half_range_eV')
    # Fail loudly instead of dropping points or guessing column names.
    counts = (len(d), int(normal.sum()), int(p.sum()), int(v.sum()), int((p & v).sum()), len(b))
    if counts != (10011, 9287, 590, 134, 0, 18):
        raise ValueError('Unexpected Step05 counts: ' + str(counts))
    if len(sx) < 2 or np.any(np.diff(sx) <= 0) or sx[0] > x.min() or sx[-1] < x.max():
        raise ValueError('Invalid SQ reference coverage')
    if not np.allclose(np.interp(x, sx, sy), num_col(d, 'SQ_PCE_Table1_pct'), rtol=0, atol=1e-7):
        raise ValueError('SQ reference and row audit disagree')
    if not np.array_equal(y - np.interp(x, sx, sy) > 1e-9, p):
        raise ValueError('SQ flags disagree with reference')
    if not np.array_equal(num_col(d, 'Voc') - x > 1e-9, v):
        raise ValueError('Voltage flags disagree with audit')
    if np.any(err < 0) or not np.allclose(bx-err, num_col(b,'Eg_min_eV')) or not np.allclose(bx+err, num_col(b,'Eg_max_eV')):
        raise ValueError('Invalid back-validation band-gap ranges')
    if set(back.loc[~bool_col(back, 'Converged'), 'Rank']) != {9, 13}:
        raise ValueError('Unexpected non-converged devices')

    fig = plt.figure(figsize=(WIDTH_MM/25.4, HEIGHT_MM/25.4), facecolor='white')
    ax = fig.add_axes([0.155, 0.255, 0.81, 0.665])
    # Panel tag outside the data axes; fixed position for future panel (b).
    fig.text(0.025, 0.976, '(a)', fontsize=10, fontweight='bold', va='top', ha='left')
    ax.set_axisbelow(True)
    ax.axhline(33.16, color=C['ref'], lw=0.75, ls=(0,(4,3)), zorder=1)
    # All rows are drawn; no jitter, sampling, binning or rasterisation.
    ax.scatter(x[normal], y[normal], s=3.5, c=C['normal'], alpha=0.42,
               marker='o', edgecolors='none', zorder=2)
    ax.scatter(x[p], y[p], s=6.5, c=C['sq'], alpha=0.79,
               marker='o', edgecolors='none', zorder=3)
    ax.scatter(x[v], y[v], s=9, c=C['voc'], alpha=0.85,
               marker='^', edgecolors='none', zorder=4)
    # Connecting the exact table points is linear interpolation, not a spline.
    ax.plot(sx, sy, color=C['line'], lw=1.0, zorder=5, solid_capstyle='round')
    ax.errorbar(bx, by, xerr=err, fmt='none', ecolor=C['line'],
                elinewidth=0.65, capsize=0, zorder=6)
    ax.scatter(bx, by, marker='*', s=25, facecolors=C['star'],
               edgecolors=C['line'], linewidths=0.40, zorder=7)
    ax.set_xlim(0.6, 2.6)
    ax.set_ylim(-0.35, 40)
    ax.set_xticks([0.6, 1.0, 1.4, 1.8, 2.2, 2.6])
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.set_yticks([0,10,20,30,40])
    ax.xaxis.set_minor_locator(MultipleLocator(0.1))
    ax.yaxis.set_minor_locator(MultipleLocator(5))
    ax.tick_params(which='major', direction='in', length=3.0, width=0.65,
                   top=True, right=True, pad=3)
    ax.tick_params(which='minor', direction='in', length=1.55, width=0.45,
                   top=True, right=True)
    ax.set_xlabel(r'Absorber band gap, $\mathit{E}_{\mathrm{g}}$ (eV)', labelpad=4)
    ax.set_ylabel('Simulated PCE (%)', labelpad=5)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_color(C['line'])
    # Explicitly bold every major/minor tick label and math symbol.
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight('bold')
    ax.xaxis.get_offset_text().set_fontweight('bold')
    ax.yaxis.get_offset_text().set_fontweight('bold')

    # Label both reference lines directly in the empty upper-right region.
    ax.text(2.55, 34.15, '33.16% reference', ha='right', va='bottom',
            color='#60666B', fontsize=7.0, fontweight='bold', zorder=8)
    # Rotation is computed in screen coordinates so the text follows the
    # local slope of the original piecewise-linear SQ reference.
    pt = ax.transData.transform([[2.0, 22.62], [2.4, 14.4]])
    angle = np.degrees(np.arctan2(*(pt[1] - pt[0])[::-1]))
    ax.text(2.19, 20.15, 'SQ (linear interp.)', rotation=angle,
            rotation_mode='anchor', ha='center', va='bottom',
            color=C['line'], fontsize=7.0, fontweight='bold', zorder=8)

    # Only the four data classes remain in a compact two-column legend.
    handles = [
        Line2D([], [], ls='None', marker='o', color=C['normal'], markeredgewidth=0, markersize=4.0, label='Neither flag (9287)'),
        Line2D([], [], ls='None', marker='o', color=C['sq'], markeredgewidth=0, markersize=4.0, label='PCE > SQ (590)'),
        Line2D([], [], ls='None', marker='^', color=C['voc'], markeredgewidth=0, markersize=4.3, label=r'$\mathit{V}_{\mathrm{OC}}>\mathit{E}_{\mathrm{g}}/\mathit{q}$ (134)'),
        Line2D([], [], ls='None', marker='*', markerfacecolor=C['star'], markeredgecolor=C['line'], markeredgewidth=.40, markersize=5.8, label='Back-validation (18)'),
    ]
    legend = fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.53,.024),
               ncol=2, frameon=False, prop={'family': FONT, 'size': 7.0, 'weight': 'bold'},
               handlelength=1.15, handletextpad=.45, columnspacing=1.6,
               labelspacing=.50, borderaxespad=0)
    for text in legend.get_texts():
        text.set_fontweight('bold')
    # Fixed canvas size, not tight cropping: makes future panels align exactly.
    for ext in ['pdf','svg','png']:
        path = OUT / (STEM + '.' + ext)
        with open(str(path), 'wb') as f:
            fig.savefig(f, format=ext, dpi=DPI, facecolor='white')
        print('Saved:', str(path))
    plt.close(fig)
    print('Rows: {}; neither: {}; PCE > SQ: {}; Voc > Eg/q: {}; overlap: {}; back-validation: {}'.format(*counts))
    print('Font: {}; PNG: {} dpi; size: {} x {} mm'.format(FONT,DPI,WIDTH_MM,HEIGHT_MM))
    print('Band gaps of ranks 4 and 16 remain inferred; midpoint and range retained.')


if __name__ == '__main__':
    main()
