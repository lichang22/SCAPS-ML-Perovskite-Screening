# -*- coding: utf-8 -*-
"""Standalone Run37 figure: embedded audited data; no CSV required."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
DPI=1200
SHOW=False
fontnames={x.name for x in font_manager.fontManager.ttflist}
font=next(x for x in ['Times New Roman','Liberation Serif','DejaVu Serif'] if x in fontnames)
plt.rcParams.update({'font.family':font,'font.size':11,'axes.labelweight':'bold','axes.titleweight':'bold','axes.linewidth':.9,'pdf.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'stix'})
BLUE='#4C78A8'; GOLD='#D6A052'; TEAL='#398E85'; RED='#BC6866'; GREY='#A4ADB7'

def boxed(ax, *, categorical=False):
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color('black'); sp.set_linewidth(.8); sp.set_zorder(10)
    ax.xaxis.set_ticks_position('bottom'); ax.yaxis.set_ticks_position('left')
    ax.tick_params(axis='both',which='both',direction='in',top=False,right=False,bottom=True,left=True,labeltop=False,labelright=False,width=.75,length=3)
    ax.tick_params(which='minor',length=1.5)
    if categorical: ax.tick_params(which='minor',length=0)

def finish(fig,stem,panel):
    boxed(fig.axes[0],categorical=True)
    fig.text(.02,.98,panel,fontsize=15,fontweight='bold',va='top')
    out=Path(__file__).resolve().parent
    if out.name=='codes': out=out.parent/'figures'
    out.mkdir(exist_ok=True)
    for ext in ['.pdf','.svg','.png']:
        fig.savefig(out/(stem+ext),dpi=DPI if ext.endswith('.png') else 150,facecolor='white')
    fig.savefig(out/(stem+'_preview.png'),dpi=150,facecolor='white')
    if SHOW: plt.show()
    plt.close(fig)
def style(ax):
    ax.spines[['top','right']].set_visible(False); ax.tick_params(direction='in',length=3)

DATA=[-0.0097999999999984, -0.0931999999999959, -0.4786999999999999, -0.4100999999999999, 0.0075000000000002, 0.0118000000000009, -0.0611999999999994]
LABELS=['ZnO 3 → 2', 'PTAA 2 → 1', 'TiO$_2$ 2 → 1', 'Cu$_2$O 4 → 1', 'Cu$_2$O 4 → 3', 'Cu$_2$O 4 → 5', 'Mg$_3$SbCl$_3$ 2 → 1']

fig,ax=plt.subplots(figsize=(6.5,4.2));fig.subplots_adjust(left=.31,right=.95,bottom=.16,top=.85)
y=np.arange(len(DATA));d=np.asarray(DATA);ax.barh(y,d,color=[RED if v<0 else TEAL for v in d],height=.55);ax.axvline(0,color='#444444',lw=.85)
for i,v in enumerate(d): ax.text(v+(.013 if v>=0 else -.013),i,f'{v:+.4f}',va='center',ha='left' if v>=0 else 'right',fontsize=10)
ax.set_yticks(y,LABELS);ax.invert_yaxis();ax.set_xlim(-.62,.13);ax.set_xlabel('PCE change (percentage points)');style(ax);ax.grid(axis='x',color='#D9DEE3',linewidth=.5);ax.set_axisbelow(True)
fig.text(.5,.93,'Paired PCE sensitivity (7 alternatives)',ha='center',fontweight='bold',fontsize=12)
finish(fig,'Run37c_PCE_Sensitivity','(a)')
