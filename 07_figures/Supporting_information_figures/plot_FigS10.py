# -*- coding: utf-8 -*-
"""Fig. S10: nominal band offsets of five low-PCE baselines and Rank 11.
Python 3.7 compatible. All data embedded; no CSV required.
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

# Data verified against Near_zero_baseline_audit.csv and Rank11_band_parameters.csv.
# Signed offsets (eV): CBO = EC_ETL - EC_Abs; VBO = EV_HTL - EV_Abs.
LABELS = [r'$\mathbf{Ba_3PBr_3}$', r'$\mathbf{Sr_3PBr_3}$',
          r'$\mathbf{Mg_3SbBr_3}$', r'$\mathbf{RbGeBr_3}$',
          r'$\mathbf{InSnCl_3}$', r'Rank 11 ($\mathbf{CsSnBr_3}$)']
CBO = [-0.400, -0.490, -0.500, -0.850, -0.400, +0.230]
VBO = [-0.298, +0.088, -0.643, -0.310, -0.110, +0.490]


def main():
    fonts = set(f.name for f in font_manager.fontManager.ttflist)
    font = ('Times New Roman' if 'Times New Roman' in fonts else
            'Liberation Serif' if 'Liberation Serif' in fonts else 'DejaVu Serif')
    plt.rcParams.update({
        'font.family': font, 'font.weight': 'bold', 'font.size': 12,
        'axes.labelweight': 'bold', 'axes.titleweight': 'bold',
        'axes.linewidth': 1.1, 'axes.unicode_minus': False,
        'mathtext.fontset': 'custom', 'mathtext.rm': font + ':bold',
        'mathtext.it': font + ':italic:bold', 'mathtext.bf': font + ':bold',
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'savefig.facecolor': 'white', 'figure.facecolor': 'white'
    })
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    y = list(range(len(LABELS)))
    h = 0.29
    blue, gold = '#4C78A8', '#D6A052'
    ax.barh([i-h/2 for i in y], CBO, height=h, color=blue, label='CBO', zorder=3)
    ax.barh([i+h/2 for i in y], VBO, height=h, color=gold, label='VBO', zorder=3)
    for vals, offset in [(CBO, -h/2), (VBO, h/2)]:
        for i, value in enumerate(vals):
            ax.text(value + (0.024 if value >= 0 else -0.024), i+offset,
                    '%+.3f' % value, ha='left' if value >= 0 else 'right',
                    va='center', fontsize=11, fontweight='bold', zorder=4)
    ax.axvline(0, color='#333333', linewidth=1.15, zorder=2)
    # Separate Rank 11 from the five low-efficiency baseline devices.
    ax.axhline(4.5, color='#A0A0A0', linewidth=0.9, linestyle='--', zorder=1)
    ax.set_xlim(-1.09, 0.72)
    ax.set_ylim(5.55, -0.55)
    ax.set_yticks(y)
    ax.set_yticklabels(LABELS, fontsize=12, fontweight='bold')
    ax.set_xlabel('Band offset (eV)', fontsize=13, labelpad=8)
    ax.xaxis.set_major_locator(MultipleLocator(0.25))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.grid(axis='x', linestyle='--', linewidth=0.7, color='#D5D5D5', zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis='x', direction='in', length=4, width=1)
    ax.tick_params(axis='y', length=0, pad=9)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight('bold')
    for side in ['top', 'right', 'left']:
        ax.spines[side].set_visible(False)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=2,
              frameon=False, prop={'family':font, 'weight':'bold', 'size':12})
    fig.subplots_adjust(left=0.26, right=0.985, bottom=0.15, top=0.87)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Figure_outputs')
    os.makedirs(out, exist_ok=True)
    stem = os.path.join(out, 'FigS10_Band_Offsets_Comparison')
    for ext in ['pdf', 'svg', 'png']:
        fig.savefig(stem + '.' + ext, dpi=1200 if ext == 'png' else 300)
    fig.savefig(stem + '_preview.png', dpi=180)
    plt.close(fig)
    print('Font:', font)
    print('Output directory:', out)
    print('Completed: PDF, SVG, 1200 dpi PNG and preview.')


if __name__ == '__main__':
    main()
