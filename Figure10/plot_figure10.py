from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.path import Path as MarkerPath
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'figures'; OUT.mkdir(exist_ok=True)
d=pd.read_csv(ROOT/'data/Device_results40.csv'); s=pd.read_csv(ROOT/'data/Strategy_memberships.csv')
f=d.loc[d.cohort.eq('formal')].copy()
groups=['R24','Original','P0','P1','Random','Rule']; labels=['Full-data','Original','P0','P1','Random','Rule']
colors=dict(zip(groups,['#4875A6','#969DA7','#D69E4C','#358B83','#B4A1C5','#A87B60']))
assert len(f)==38 and f.Candidate_ID.is_unique and len(s)==46
assert not s.duplicated(['Group','Candidate_ID']).any() and set(s.Candidate_ID)==set(f.Candidate_ID) and set(s.Group)==set(groups)
assert s.groupby('Group').size().reindex(groups).tolist()==[9,7,8,9,7,6]
assert np.isfinite(f[['eta','SCAPS_PCE','SQ_reference_pct']]).all().all() and (f.SQ_reference_pct>0).all()
m=s[['Group','Candidate_ID']].merge(f[['Candidate_ID','eta','SCAPS_PCE','SQ_reference_pct']],validate='many_to_one')
for col,new in [('eta','P1_norm'),('SCAPS_PCE','P2_norm')]: m[new]=100*m[col]/m.SQ_reference_pct
rho=f.eta.corr(f.SCAPS_PCE,method='spearman')
font='Times New Roman' if any(x.name=='Times New Roman' for x in font_manager.fontManager.ttflist) else 'Liberation Serif'
plt.rcParams.update({'font.family':font,'font.size':7,'mathtext.fontset':'stix','pdf.fonttype':42,'axes.linewidth':.8,'xtick.direction':'in','ytick.direction':'in','xtick.major.size':3,'ytick.major.size':3,'xtick.major.width':.7,'ytick.major.width':.7,'hatch.linewidth':.5})
def panel(letter):
 fig=plt.figure(figsize=(8.3/2.54,8.3/2.54),facecolor='white'); ax=fig.add_axes([.19,.21,.75,.75]); ax.set_box_aspect(1); ax.set_axisbelow(True); ax.tick_params(which='both',direction='in',top=False,right=False,pad=3); ax.grid(axis='y',color='#E1E3E5',lw=.4); fig.text(.025,.975,letter,weight='bold',va='top'); return fig,ax
def save(fig,name):
 for ext in ['pdf','png']: fig.savefig(OUT/f'{name}.{ext}',dpi=1200,facecolor='white')
 plt.close(fig)
fig,ax=panel('(a)'); ax.plot([0,35],[0,35],'--',color='#777777',lw=.75,zorder=2)
for r in f.itertuples():
 gs=[g for g in groups if ((m.Candidate_ID==r.Candidate_ID)&(m.Group==g)).any()]
 # All sectors share a common radius in marker coordinates; one center per device.
 for j,g in enumerate(gs):
  t=np.linspace(np.pi/2+2*np.pi*j/len(gs),np.pi/2+2*np.pi*(j+1)/len(gs),64)
  v=np.vstack([[0,0],np.column_stack([np.cos(t),np.sin(t)]),[0,0]])
  path=MarkerPath(v)
  ax.scatter(r.eta,r.SCAPS_PCE,marker=path,s=22,color=colors[g],edgecolors='none',zorder=4)
 ax.scatter(r.eta,r.SCAPS_PCE,s=22,facecolors='none',edgecolors='white',linewidths=.3,zorder=5)
ax.set(xlim=(-.7,35),ylim=(-.7,35),xticks=range(0,36,5),yticks=range(0,36,5),xlabel='P1 PCE (%)',ylabel='P2 PCE (%)')
ax.text(.04,.96,rf'$r_s$ = {rho:.3f} ($n$ = 38)',transform=ax.transAxes,va='top')
handles=[Line2D([],[],marker='o',linestyle='none',markersize=3.5,color=colors[g],label=l) for g,l in zip(groups,labels)]
ax.legend(handles=handles,loc='lower right',ncol=2,frameon=False,fontsize=7,columnspacing=.6,handletextpad=.2,handlelength=.8)
save(fig,'Figure10a')
fig,ax=panel('(b)')
for i,g in enumerate(groups):
 t=m[m.Group.eq(g)].sort_values('Candidate_ID'); c=colors[g]
 for col,offset,hatch,alpha in [('P1_norm',-.19,'///',.13),('P2_norm',.19,'',.48)]:
  v=t[col].to_numpy(); x=i+offset
  ax.boxplot(v,positions=[x],widths=.31,patch_artist=True,showfliers=False,boxprops=dict(facecolor=(*plt.matplotlib.colors.to_rgb(c),alpha),edgecolor=c,hatch=hatch,linewidth=.75),medianprops=dict(color='#333333',linewidth=.8),whiskerprops=dict(color='#555555',linewidth=.65),capprops=dict(color='#555555',linewidth=.65))
  ax.scatter(x+np.linspace(-.075,.075,len(v)),v,s=6,color=c,edgecolors='white',linewidths=.2,zorder=3)
  ax.scatter(x,v.mean(),marker='D',s=10,facecolor='white',edgecolor='#333333',linewidth=.55,zorder=4)
ax.set(xlim=(-.55,5.55),ylim=(-2,105),yticks=range(0,101,20),xticks=range(6),xticklabels=labels,ylabel=r'$\eta_{\mathrm{norm}}$ (%)')
plt.setp(ax.get_xticklabels(),rotation=30,ha='right',rotation_mode='anchor')
ax.legend(handles=[Patch(facecolor='#eeeeee',edgecolor='#777777',hatch='///',label='P1'),Patch(facecolor='#999999',edgecolor='#777777',label='P2'),Line2D([],[],marker='D',linestyle='none',markerfacecolor='white',markeredgecolor='#333333',markersize=3,label='Mean')],loc='lower left',ncol=3,frameon=True,facecolor='white',edgecolor='none',fontsize=7,handlelength=1,columnspacing=.6,handletextpad=.3)
save(fig,'Figure10b')
m.to_csv(OUT/'Figure10_plot_data.csv',index=False)
print(f'38 devices; 46 memberships; Spearman = {rho:.6f}; font = {font}')
print(m.groupby('Group')[['P1_norm','P2_norm']].mean().reindex(groups)); print('Saved:',OUT)
