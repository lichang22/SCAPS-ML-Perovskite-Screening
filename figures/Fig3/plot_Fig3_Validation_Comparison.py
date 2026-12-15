# -*- coding: utf-8 -*-
"""Fig. 3: repeated random-split and grouped-validation performance.
Sources: revised manuscript, Interpolation versus generalization;
revised SI, Tables S8 and S9. All values are reported means and sample SD.
No external input files or model fitting needed.
Run: python plot_Fig3_Validation_Comparison.py
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
from matplotlib.patches import Patch

OUT = Path(__file__).resolve().parent
STEM = 'Fig3_Validation_Comparison_10Seed'
TARGETS = [r'$V_{\mathrm{OC}}$', r'$J_{\mathrm{SC}}$', 'FF', 'PCE']
TARGET_IDS = ['Voc', 'Jsc', 'FF', 'PCE']
# Values ordered Voc, Jsc, FF, PCE. These are NOT pooled OOF scores.
SERIES = [
    ('Random split (10 repeats)', 10, '#466C8B',
     [0.9928, 0.9931, 0.9545, 0.9925], [0.0026, 0.0013, 0.0064, 0.0017],
     'Manuscript, Interpolation versus generalization'),
    ('Absorber-grouped (5 folds)', 5, '#397B73',
     [0.6690, 0.7358, 0.5057, 0.7755], [0.2024, 0.0714, 0.0849, 0.0208],
     'SI Table S8'),
    ('ETL/HTL-grouped (5 folds)', 5, '#B68B4D',
     [0.7212, 0.7184, 0.4540, 0.7283], [0.0919, 0.1205, 0.2045, 0.0736],
     'SI Table S9'),
]


def boxed(ax, *, categorical=False):
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color('black'); sp.set_linewidth(.8); sp.set_zorder(10)
    ax.xaxis.set_ticks_position('bottom'); ax.yaxis.set_ticks_position('left')
    ax.tick_params(axis='both',which='both',direction='in',top=False,right=False,bottom=True,left=True,labeltop=False,labelright=False,width=.75,length=3)
    ax.tick_params(which='minor',length=1.5)
    if categorical: ax.tick_params(which='minor',length=0)

def configure_style():
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = 'Times New Roman' if 'Times New Roman' in available else 'Liberation Serif'
    if font not in available:
        font = 'DejaVu Serif'
    plt.rcParams.update({
        'font.family': font, 'font.size': 9.5,
        'mathtext.fontset': 'custom', 'mathtext.rm': font,
        'mathtext.it': font + ':italic', 'mathtext.bf': font + ':bold',
        'axes.labelsize': 10.5, 'axes.linewidth': 0.8,
        'xtick.labelsize': 10, 'ytick.labelsize': 9.5,
        'legend.fontsize': 9, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'svg.fonttype': 'none', 'savefig.facecolor': 'white',
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
    })
    return font


def export_data():
    with (OUT / 'Fig3_plot_data.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Target', 'Protocol', 'N_splits_or_folds', 'Mean_R2', 'Sample_SD_R2', 'Source'])
        for name, n, _, means, sds, src in SERIES:
            for target, mean, sd in zip(TARGET_IDS, means, sds):
                writer.writerow([target, name, n, f'{mean:.4f}', f'{sd:.4f}', src])


def main():
    font = configure_style()
    fig, ax = plt.subplots(figsize=(3.55, 3.35))
    fig.subplots_adjust(left=0.17, right=0.985, bottom=0.18, top=0.745)
    x = np.arange(len(TARGETS)); w = 0.225
    for i, (name, n, color, means, sds, _) in enumerate(SERIES):
        centers = x + (i - 1)*0.25
        ax.bar(centers, means, w, color=color, edgecolor=color, linewidth=0.5,
               zorder=3, label=name)
        ax.errorbar(centers, means, yerr=sds, fmt='none', ecolor='#26333B',
                    elinewidth=0.9, capsize=2.5, capthick=0.9, zorder=5)
    ax.set_xlim(-0.49, 3.49)
    ax.set_ylim(0, 1.06)
    ax.set_xticks(x, TARGETS)
    ax.set_ylabel(r'Coefficient of determination ($R^2$)', labelpad=7)
    ax.set_xlabel('Photovoltaic target', labelpad=7)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.grid(axis='y', color='#DCE2E6', linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    for spine in ['left', 'bottom']:
        ax.spines[spine].set_color('#333C43')
    ax.tick_params(axis='both', which='major', length=3, width=0.75,
                   direction='out', colors='#26333B', pad=4)
    handles = [Patch(facecolor=color, edgecolor=color, label=name)
               for name, _, color, *_ in SERIES]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.165, 0.975),
               frameon=False, ncol=1, handlelength=1.6, handleheight=0.85,
               labelspacing=0.35, borderaxespad=0, handletextpad=0.6)
    boxed(ax)
    export_data()
    fig.savefig(OUT / f'{STEM}.pdf')
    fig.savefig(OUT / f'{STEM}.svg')
    fig.savefig(OUT / f'{STEM}.png', dpi=1200)
    fig.savefig(OUT / 'Preview.png', dpi=240)
    plt.close(fig)
    print(f'Font: {font}; exported PDF, SVG, PNG (1200 dpi) and plot data to {OUT}')

if __name__ == '__main__':
    main()
