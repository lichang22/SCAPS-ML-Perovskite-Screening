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

DATA=[[7, 16, 56], [4, 0, 28], [0, 0, 41]]

fig,ax=plt.subplots(figsize=(6.5,4.2));fig.subplots_adjust(left=.13,right=.97,bottom=.23,top=.79)
colors=[TEAL,GOLD,GREY]; names=['Direct comparison','SI comparison; recheck pending','Not verified']
x=np.arange(3); bottom=np.zeros(3)
for vals,col,name in zip(np.asarray(DATA).T,colors,names):
    ax.bar(x,vals,bottom=bottom,width=.56,color=col,label=name)
    for i,v in enumerate(vals):
        if v: ax.text(i,bottom[i]+v/2,str(v),ha='center',va='center',fontsize=11)
    bottom+=vals
for i,v in enumerate(bottom): ax.text(i,v+1,str(int(v)),ha='center',va='bottom',fontweight='bold')
ax.set_xticks(x,['Absorber','ETL','HTL']);ax.set_ylabel('Number of parameter sets');ax.set_ylim(0,90);style(ax)
ax.legend(loc='lower center',bbox_to_anchor=(.5,-.35),ncol=2,frameon=False,fontsize=9)
fig.text(.5,.92,'Literature evidence coverage (152 parameter sets)',ha='center',fontsize=12,fontweight='bold')
fig.text(.5,.85,'Historical provenance confirmed: 0/152',ha='center',fontsize=10)
finish(fig,'Run37a_Provenance_Coverage','(a)')
