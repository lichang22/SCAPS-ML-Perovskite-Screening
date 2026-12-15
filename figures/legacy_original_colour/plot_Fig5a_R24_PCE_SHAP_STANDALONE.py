# -*- coding: utf-8 -*-
"""Standalone R24 PCE importance panel. Original numerical data embedded.
Permutation error bars, when present: sample SD of the five fold mean R2 drops.
Requires only matplotlib. Save in F:/huitu and run with Python.
"""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

DPI = 1200
SHOW = False
DATA = [('Absorber $\\log_{10}N_t$', 3.5384530818462814),
 ('Absorber $E_g$', 2.6444732060562),
 ('Absorber $d$', 1.4377889873340406),
 ('Absorber $\\log_{10}N_A$', 1.0243331958143285),
 ('ETL $\\chi$', 0.8217082699728894),
 ('HTL $\\chi$', 0.612995696896328),
 ('ETL $\\log_{10}N_D$', 0.5895897570500072),
 ('HTL $\\log_{10}N_A$', 0.5201703561875021),
 ('Absorber $\\chi$', 0.4729266513919222),
 ('ETL $\\mu_p$', 0.3989674174417722)]

def main():
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    serif = next((f for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif") if f in available), "DejaVu Serif")
    plt.rcParams.update({
        "font.family": serif, "font.weight": "bold",
        "font.size": 9.5, "axes.labelweight": "bold", "axes.titleweight": "bold",
        "axes.linewidth": 0.8, "axes.unicode_minus": False,
        "mathtext.fontset": "custom", "mathtext.rm": serif + ":bold",
        "mathtext.it": serif + ":italic:bold", "mathtext.bf": serif + ":bold",
        "mathtext.default": "bf", "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "text.usetex": False,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    print("Font:", serif)
    fig, ax = plt.subplots(figsize=(4.35, 3.05))
    fig.subplots_adjust(left=0.33, right=0.96, bottom=0.17, top=0.88)
    y = list(range(len(DATA)))
    values = [r[1] for r in DATA]
    ax.barh(y, values, height=0.70, color='#4D7FB5', edgecolor='#344B5A', linewidth=0.45, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in DATA], fontsize=9.5, fontweight='bold')
    ax.set_ylim(len(DATA)-0.5, -0.5)
    ax.set_xlim(0, 3.8)
    ax.xaxis.set_major_locator(MultipleLocator(1.0))
    ax.set_xlabel('Mean |SHAP value| (pp)', fontsize=10, fontweight="bold")
    ax.set_title('Global SHAP importance', fontsize=10.5, fontweight="bold", pad=6)
    fig.text(0.025, 0.96, '(a)', fontsize=12, fontweight="bold", ha="left", va="top")
    ax.grid(axis='x', color='#DDE2E6', linewidth=0.45, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis='x', direction='out', length=3, width=0.8, pad=3, labelsize=9)
    ax.tick_params(axis='y', length=0, pad=3)
    for tick in ax.get_xticklabels():
        tick.set_fontweight('bold')
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
    out = Path(__file__).resolve().parent
    stem = 'Fig5a_R24_PCE_SHAP'
    for suffix, kwargs in [(".pdf", {}), (".svg", {}), ("_1200dpi.png", {"dpi": DPI})]:
        path = out / (stem + suffix)
        fig.savefig(str(path), facecolor="white", **kwargs)
        print("Saved:", path)
    if SHOW:
        plt.show()
    plt.close(fig)

if __name__ == '__main__':
    main()
