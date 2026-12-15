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
def finish(fig,stem,panel):
    fig.text(.02,.98,panel,fontsize=15,fontweight='bold',va='top')
    out=Path(__file__).resolve().parent
    if out.name=='codes': out=out.parent/'figures'
    out.mkdir(exist_ok=True)
    for ext in ['.pdf','.svg','_1200dpi.png']:
        fig.savefig(out/(stem+ext),dpi=DPI if ext.endswith('.png') else 150,facecolor='white')
    fig.savefig(out/(stem+'_preview.png'),dpi=150,facecolor='white')
    if SHOW: plt.show()
    plt.close(fig)
def style(ax):
    ax.spines[['top','right']].set_visible(False); ax.tick_params(direction='in',length=3)

DATA=[32.096, 32.0862, 32.0028, 31.3971, 30.9184, 30.987, 31.4046, 31.4089, 23.4801, 23.4189]
TICKS=['Base', 'ZnO-2', 'PTAA-1', 'Base', 'TiO$_2$-1', 'Cu$_2$O-1', 'Cu$_2$O-3', 'Cu$_2$O-5', 'Base', 'Abs-1']

fig,axs=plt.subplots(1,3,figsize=(6.8,4.3),sharey=True);fig.subplots_adjust(left=.1,right=.98,bottom=.27,top=.79,wspace=.19)
groups=[(0,3,'K$_3$BrO'),(3,8,'Ba$_3$NCl$_3$'),(8,10,'Mg$_3$SbCl$_3$')]
for ax,(i,j,title) in zip(axs,groups):
    vals=DATA[i:j]; x=np.arange(len(vals));ax.bar(x,vals,color=[BLUE]+[TEAL]*(len(vals)-1),width=.69)
    ax.set_title(title,fontsize=12);ax.set_xticks(x,TICKS[i:j],rotation=50,ha='right',fontsize=9);ax.set_ylim(0,35);style(ax)
    ax.grid(axis='y',color='#D9DEE3',linewidth=.5);ax.set_axisbelow(True)
    for k,v in enumerate(vals): ax.text(k,v+.5,f'{v:.2f}',ha='center',fontsize=8,rotation=90,va='bottom')
axs[0].set_ylabel('SCAPS PCE (%)');fig.text(.5,.93,'PCE under controlled parameter-set replacement',ha='center',fontweight='bold',fontsize=12)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=BLUE,label='Baseline'),Patch(color=TEAL,label='Alternative')],loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.015))
finish(fig,'Run37b_PCE_Comparison','(b)')
