from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[1]; data=root/'data'; codes=root/'codes'
f=pd.read_csv(data/'Run37_Final_Results10.csv'); p=pd.read_csv(data/'Run37_Paired_Sensitivity7.csv'); prov=pd.read_csv(data/'Run37_Provenance_Coverage.csv')
labels=['ZnO 3 → 2','PTAA 2 → 1','TiO$_2$ 2 → 1','Cu$_2$O 4 → 1','Cu$_2$O 4 → 3','Cu$_2$O 4 → 5','Mg$_3$SbCl$_3$ 2 → 1']
bases=f.set_index('Run_ID').loc[p.Baseline_ID,'eta'].to_list()
common='''# -*- coding: utf-8 -*-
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
'''
body_a='''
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
'''
body_b='''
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
'''
body_c='''
fig,ax=plt.subplots(figsize=(6.5,4.2));fig.subplots_adjust(left=.31,right=.95,bottom=.16,top=.85)
y=np.arange(len(DATA));d=np.asarray(DATA);ax.barh(y,d,color=[RED if v<0 else TEAL for v in d],height=.55);ax.axvline(0,color='#444444',lw=.85)
for i,v in enumerate(d): ax.text(v+(.013 if v>=0 else -.013),i,f'{v:+.4f}',va='center',ha='left' if v>=0 else 'right',fontsize=10)
ax.set_yticks(y,LABELS);ax.invert_yaxis();ax.set_xlim(-.62,.13);ax.set_xlabel('PCE change (percentage points)');style(ax);ax.grid(axis='x',color='#D9DEE3',linewidth=.5);ax.set_axisbelow(True)
fig.text(.5,.93,'Paired PCE sensitivity (7 alternatives)',ha='center',fontweight='bold',fontsize=12)
finish(fig,'Run37c_PCE_Sensitivity','(c)')
'''
body_d='''
fig,ax=plt.subplots(figsize=(6.5,4.2));fig.subplots_adjust(left=.30,right=.86,bottom=.16,top=.85)
d=np.asarray(DATA);lim=max(abs(d.min()),abs(d.max()));im=ax.imshow(d,cmap=LinearSegmentedColormap.from_list('sensitivity',['#A34E4C','#F7F7F7','#26776D']),norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),aspect='auto')
ax.set_xticks(range(4),['$V_{oc}$','$J_{sc}$','FF','PCE']);ax.set_yticks(range(7),LABELS)
for i in range(7):
    for j in range(4):
        v=d[i,j];ax.text(j,i,('0.00' if abs(v)<.005 else f'{v:+.2f}'),ha='center',va='center',fontsize=10,color='white' if abs(v)>.60*lim else '#202020')
ax.tick_params(length=0);ax.set_xticks(np.arange(-.5,4,1),minor=True);ax.set_yticks(np.arange(-.5,7,1),minor=True);ax.grid(which='minor',color='white',linewidth=1);ax.tick_params(which='minor',length=0)
cbar=fig.colorbar(im,ax=ax,pad=.025);cbar.set_label('Relative change (%)',fontsize=10)
fig.text(.5,.93,'Relative photovoltaic parameter changes',ha='center',fontweight='bold',fontsize=12)
finish(fig,'Run37d_Photovoltaic_Sensitivity','(d)')
'''
cols=['Direct comparison; provenance unconfirmed','Existing SI comparison; recheck pending','Not verified']
items=[('a_Provenance_Coverage',{'DATA':prov[cols].values.tolist()},body_a),('b_PCE_Comparison',{'DATA':f.eta.tolist(),'TICKS':['Base','ZnO-2','PTAA-1','Base','TiO$_2$-1','Cu$_2$O-1','Cu$_2$O-3','Cu$_2$O-5','Base','Abs-1']},body_b),('c_PCE_Sensitivity',{'DATA':p.Delta_eta.tolist(),'LABELS':labels},body_c),('d_Photovoltaic_Sensitivity',{'DATA':p[['Relative_Voc_pct','Relative_Jsc_pct','Relative_FF_pct','Relative_eta_pct']].values.tolist(),'LABELS':labels},body_d)]
for stem,d,body in items: (codes/f'plot_Run37{stem}_STANDALONE.py').write_text(common+'\n'+'\n'.join(f'{k}={v!r}' for k,v in d.items())+'\n'+body,encoding='utf8')
