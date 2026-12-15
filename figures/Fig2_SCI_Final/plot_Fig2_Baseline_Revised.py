# -*- coding: utf-8 -*-
"""Fig. 2: paired simulated PCE of 89 baseline architectures.
Data from the supplied original plotting code, verified against SI Tables S1-S3.
Run: python plot_Fig2_Baseline_Revised.py
Outputs: vector PDF/SVG, 1200 dpi PNG, and preview next to this script.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MultipleLocator
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection

DATA = [
    (1, 28.62, 33.14),
    (2, 17.07, 31.68),
    (3, 27.50, 29.31),
    (4, 16.42, 21.22),
    (5, 31.08, 33.33),
    (6, 3.09, 13.67),
    (7, 11.80, 15.28),
    (8, 24.36, 27.18),
    (9, 24.46, 30.69),
    (10, 19.62, 30.25),
    (11, 18.67, 24.24),
    (12, 18.09, 21.32),
    (13, 6.15, 10.91),
    (14, 21.09, 22.96),
    (15, 28.64, 32.49),
    (16, 22.00, 22.60),
    (17, 1.48, 1.54),
    (18, 0.77, 26.37),
    (19, 0.04, 0.04),
    (20, 24.55, 29.48),
    (21, 28.88, 30.72),
    (22, 28.71, 33.09),
    (23, 0.07, 0.07),
    (24, 22.33, 24.64),
    (25, 24.33, 24.70),
    (26, 10.86, 14.96),
    (27, 10.23, 13.29),
    (28, 28.28, 32.62),
    (29, 29.55, 32.54),
    (30, 20.72, 25.07),
    (31, 15.14, 16.84),
    (32, 0.50, 0.50),
    (33, 12.35, 15.86),
    (34, 24.05, 27.12),
    (35, 27.24, 27.57),
    (36, 28.02, 29.53),
    (37, 27.98, 34.66),
    (38, 31.77, 33.90),
    (39, 23.32, 31.12),
    (40, 7.47, 8.30),
    (41, 2.58, 2.79),
    (42, 12.06, 11.35),
    (43, 1.28, 15.82),
    (44, 24.75, 28.69),
    (45, 15.45, 19.69),
    (46, 16.60, 19.67),
    (47, 23.94, 31.48),
    (48, 27.21, 30.53),
    (49, 23.21, 29.09),
    (50, 19.63, 25.66),
    (51, 19.98, 24.66),
    (52, 24.17, 28.51),
    (53, 6.53, 8.31),
    (54, 20.11, 26.13),
    (55, 0.86, 3.14),
    (56, 3.75, 14.40),
    (57, 17.51, 20.76),
    (58, 16.50, 17.81),
    (59, 17.06, 18.77),
    (60, 11.20, 11.64),
    (61, 31.57, 33.77),
    (62, 18.65, 27.15),
    (63, 12.64, 37.28),
    (64, 26.00, 32.05),
    (65, 18.16, 23.58),
    (66, 3.82, 18.62),
    (67, 12.59, 15.70),
    (68, 26.74, 31.64),
    (69, 20.39, 31.84),
    (70, 0.06, 0.06),
    (71, 20.85, 25.77),
    (72, 23.83, 29.98),
    (73, 14.77, 16.86),
    (74, 21.58, 32.97),
    (75, 19.68, 36.68),
    (76, 12.08, 5.60),
    (77, 14.62, 19.08),
    (78, 14.73, 26.03),
    (79, 13.76, 21.27),
    (80, 10.83, 25.37),
    (81, 11.96, 21.52),
    (82, 14.58, 19.68),
    (83, 0.46, 0.70),
    (84, 14.29, 28.63),
    (85, 29.10, 34.89),
    (86, 12.19, 20.61),
    (87, 6.96, 14.88),
    (88, 8.74, 15.06),
    (89, 21.90, 19.83),
]


SQ_REF = 33.16
BLUE = '#466C8B'
GOLD = '#B68B4D'
INK = '#27343E'
REF = '#A44848'
TEAL = '#397B73'
PURPLE = '#776584'
fonts = {f.name for f in font_manager.fontManager.ttflist}
font = next(f for f in ('Times New Roman', 'Liberation Serif', 'DejaVu Serif') if f in fonts)
plt.rcParams.update({
    'font.family': font, 'font.size': 10, 'axes.labelsize': 11,
    'axes.labelweight': 'normal', 'axes.linewidth': .85,
    'axes.edgecolor': INK, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK, 'ytick.color': INK, 'xtick.direction': 'in',
    'ytick.direction': 'in', 'mathtext.fontset': 'stix',
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'savefig.facecolor': 'white', 'figure.facecolor': 'white',
})
assert len(DATA) == 89 and [r[0] for r in DATA] == list(range(1,90))
low = [r for r in DATA if r[2] < 1.0]
normal = [r for r in DATA if r[2] >= 1.0]
assert [r[0] for r in low] == [19,23,32,70,83]
fig, ax = plt.subplots(figsize=(7.1,3.9))
fig.subplots_adjust(left=.095,right=.984,bottom=.14,top=.79)
# Family boundaries and a restrained header strip, without obscuring data.
families = [(0.5,37.5,r'$\mathrm{A_3BX_3}$ (37)',BLUE),
            (37.5,62.5,r'$\mathrm{A_3BX}$ (25)',TEAL),
            (62.5,89.5,r'$\mathrm{ABX_3}$ (27)',PURPLE)]
for left,right,label,c in families:
    ax.axvspan(left,right,ymin=1.014,ymax=1.113,color=c,alpha=.085,clip_on=False,lw=0)
    ax.plot([left+.25,right-.25],[1.115,1.115],transform=ax.get_xaxis_transform(),
            color=c,lw=1.5,clip_on=False,solid_capstyle='butt')
    ax.text((left+right)/2,1.064,label,transform=ax.get_xaxis_transform(),
            color=c,fontsize=10.5,fontweight='bold',ha='center',va='center',clip_on=False)
for x in (37.5,62.5):
    ax.axvline(x,color='#9CAEB7',ls=(0,(2,3)),lw=.85,zorder=1)
# Paired observations remain at their original coordinates.
ax.add_collection(LineCollection([[(i,a),(i,b)] for i,a,b in DATA],
    colors='#BBC3C9',linewidths=.75,zorder=2))
ax.axhline(SQ_REF,color=REF,ls=(0,(5,3)),lw=1.15,zorder=3)
ax.scatter([i for i,a,b in DATA],[a for i,a,b in DATA],s=17,
    facecolors=BLUE,edgecolors='white',linewidths=.28,zorder=4)
ax.scatter([i for i,a,b in normal],[b for i,a,b in normal],s=19,
    facecolors=GOLD,edgecolors='white',linewidths=.28,zorder=5)
# Hollow outer rings retain visibility of coincident before values.
ax.scatter([i for i,a,b in low],[b for i,a,b in low],s=52,
    facecolors='none',edgecolors=GOLD,linewidths=1.35,zorder=6)
ax.set_xlim(.5,89.5); ax.set_ylim(-1.25,40)
ax.set_xticks([1,10,20,30,40,50,60,70,80,89])
ax.set_yticks(range(0,41,5))
ax.yaxis.set_minor_locator(MultipleLocator(2.5))
ax.tick_params(which='major',length=4,width=.8,labelsize=10)
ax.tick_params(which='minor',length=2,width=.55)
ax.set_axisbelow(True)
ax.grid(axis='y',which='major',color='#E8ECEF',linewidth=.45)
ax.set_xlabel('Device architecture index',labelpad=5)
ax.set_ylabel('PCE (%)',labelpad=7)
handles = [
    Line2D([],[],marker='o',ls='',markersize=4.5,markerfacecolor=BLUE,markeredgecolor='white',label='Before optimization'),
    Line2D([],[],marker='o',ls='',markersize=5,markerfacecolor=GOLD,markeredgecolor='white',label='After optimization'),
    Line2D([],[],color=REF,lw=1.15,ls=(0,(5,3)),label='Global SQ reference (33.16%)'),
    Line2D([],[],marker='o',ls='',markersize=6.8,markerfacecolor='none',markeredgecolor=GOLD,markeredgewidth=1.35,label='Optimized PCE < 1% (5)')]
# Matplotlib fills columns first: arrange two clear rows, two columns.
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.54,.983),
           ncol=2,frameon=False,fontsize=9.5,handlelength=2.3,
           handletextpad=.55,columnspacing=1.7,labelspacing=.45)
out=Path(__file__).resolve().parent
base=out/'SCAPS_89_PCE_before_after_revised'
fig.savefig(str(base)+'.pdf')
fig.savefig(str(base)+'.svg')
fig.savefig(str(base)+'.png',dpi=1200)
fig.savefig(out/'Preview.png',dpi=180)
plt.close(fig)
print('Font:',font)
print('Low-PCE indices:', [i for i,a,b in low])
print('Outputs:',out)
