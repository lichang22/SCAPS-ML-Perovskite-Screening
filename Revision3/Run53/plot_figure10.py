from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.offsetbox import DrawingArea, AnnotationBbox
from matplotlib.patches import Polygon
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'figures'; OUT.mkdir(exist_ok=True)
d=pd.read_csv(ROOT/'data/Run51_Device_results40.csv'); s=pd.read_csv(ROOT/'data/Run51_Strategy_memberships.csv')
f=d[d.cohort.eq('formal')].copy()
groups=['R24','Original','P0','P1','Random','Rule']; labels=['Full-data','Original','P0','P1','Random','Rule']
colors=dict(zip(groups,['#4875A6','#969DA7','#D69E4C','#358B83','#B4A1C5','#A87B60']))
cols=['P1_PCE','P2L_PCE','P2H_PCE']; norms=['P1_SQ_pct','P2L_SQ_pct','P2H_SQ_pct']
assert len(f)==38 and f.Candidate_ID.is_unique and len(s)==46
assert not s.duplicated(['Group','Candidate_ID']).any() and set(s.Candidate_ID)==set(f.Candidate_ID)
assert s.groupby('Group').size().reindex(groups).tolist()==[9,7,8,9,7,6]
assert np.isfinite(f[cols+norms]).all().all() and (f.SQ_reference_pct>0).all()
assert np.allclose(f[norms].values,100*f[cols].values/f.SQ_reference_pct.values[:,None])
m=s[['Group','Candidate_ID']].merge(f[['Candidate_ID']+cols+norms],validate='many_to_one')
font='Times New Roman' if any(x.name=='Times New Roman' for x in font_manager.fontManager.ttflist) else 'Liberation Serif'
plt.rcParams.update({'font.family':font,'font.size':7,'mathtext.fontset':'stix','pdf.fonttype':42,'axes.linewidth':.8,'xtick.direction':'in','ytick.direction':'in','xtick.major.size':3,'ytick.major.size':3,'xtick.major.width':.7,'ytick.major.width':.7,'hatch.linewidth':.5})
def panel(letter):
 fig=plt.figure(figsize=(8.3/2.54,8.3/2.54),facecolor='white'); ax=fig.add_axes([.18,.20,.76,.76]); ax.set_box_aspect(1); ax.set_axisbelow(True); ax.grid(axis='y',color='#E1E3E5',lw=.4); fig.text(.025,.975,letter,weight='bold',va='top'); return fig,ax
def save(fig,name):
 for ext in ['pdf','png']: fig.savefig(OUT/f'{name}.{ext}',dpi=1200,facecolor='white')
 plt.close(fig)
def marker(ax,x,y,gs,triangle):
 # Fixed-size vector marker with equal angular sectors clipped to its outline.
 size=5.0 if triangle else 3.8; r=size/2; da=DrawingArea(size,size,0,0)
 theta=np.linspace(np.pi/2,np.pi/2+2*np.pi,4 if triangle else 121)
 outline=np.column_stack([r+r*np.cos(theta),r+r*np.sin(theta)])
 clip=Polygon(outline,closed=True,transform=da.get_transform())
 for j,g in enumerate(gs):
  t=np.linspace(np.pi/2+2*np.pi*j/len(gs),np.pi/2+2*np.pi*(j+1)/len(gs),100)
  v=np.vstack([[r,r],np.column_stack([r+2*r*np.cos(t),r+2*r*np.sin(t)])])
  p=Polygon(v,closed=True,facecolor=colors[g],edgecolor='none'); da.add_artist(p); p.set_clip_path(clip)
 da.add_artist(Polygon(outline,closed=True,facecolor='none',edgecolor='white',linewidth=.35))
 ax.add_artist(AnnotationBbox(da,(x,y),frameon=False,pad=0,zorder=4 if triangle else 5))
fig,ax=panel('(a)'); ax.plot([0,35],[0,35],'--',color='#777777',lw=.75,zorder=2)
for r in f.itertuples():
 gs=[g for g in groups if ((m.Candidate_ID==r.Candidate_ID)&(m.Group==g)).any()]
 marker(ax,r.P1_PCE,r.P2H_PCE,gs,True); marker(ax,r.P1_PCE,r.P2L_PCE,gs,False)
ax.set(xlim=(-.7,35),ylim=(-.7,35),xticks=range(0,36,5),yticks=range(0,36,5),xlabel='P1 PCE (%)',ylabel='P2 PCE (%)')
rhos=[f.P1_PCE.corr(f[c],method='spearman') for c in cols[1:]]
ax.text(.04,.96,f'P2-L: $r_s$ = {rhos[0]:.3f}\nP2-H: $r_s$ = {rhos[1]:.3f}\n$n$ = 38',transform=ax.transAxes,va='top',fontsize=7)
handles=[Patch(facecolor=colors[g],edgecolor='none',label=l) for g,l in zip(groups,labels)]
leg=ax.legend(handles=handles,loc='lower right',bbox_to_anchor=(1,.005),ncol=1,labelspacing=.25,frameon=False,fontsize=6.0,columnspacing=.7,handletextpad=.35,handlelength=1.0,title='Screening strategy',title_fontsize=6.0); ax.add_artist(leg)
ax.legend(handles=[Line2D([],[],marker=k,linestyle='none',color='#555555',markersize=z,label=l) for k,l,z in [('o','P2-L',3.8),('^','P2-H',5.0)]],loc='upper left',bbox_to_anchor=(.035,.76),frameon=False,fontsize=6.0,handletextpad=.35,handlelength=1.0,title='Condition',title_fontsize=6.0)
save(fig,'Figure10a')
fig,ax=panel('(b)')
for i,g in enumerate(groups):
 t=m[m.Group.eq(g)].sort_values('Candidate_ID'); c=colors[g]
 for col,offset,hatch,alpha in zip(norms,[-.27,0,.27],['///','','xxx'],[.13,.48,.18]):
  v=t[col].to_numpy(); x=i+offset
  ax.boxplot(v,positions=[x],widths=.23,patch_artist=True,showfliers=False,boxprops=dict(facecolor=(*plt.matplotlib.colors.to_rgb(c),alpha),edgecolor=c,hatch=hatch,linewidth=.75),medianprops=dict(color='#333333',linewidth=.8),whiskerprops=dict(color='#555555',linewidth=.65),capprops=dict(color='#555555',linewidth=.65))
  ax.scatter(x+np.linspace(-.05,.05,len(v)),v,s=5,color=c,edgecolors='white',linewidths=.2,zorder=3)
  ax.scatter(x,v.mean(),marker='D',s=9,facecolor='white',edgecolor='#333333',linewidth=.55,zorder=4)
ax.set(xlim=(-.55,5.55),ylim=(-2,105),yticks=range(0,101,20),xticks=range(6),xticklabels=labels,ylabel=r'$\eta_{\mathrm{norm}}$ (%)')
plt.setp(ax.get_xticklabels(),rotation=30,ha='right',rotation_mode='anchor')
ax.legend(handles=[Patch(facecolor='#eeeeee',edgecolor='#777777',hatch='///',label='P1'),Patch(facecolor='#999999',edgecolor='#777777',label='P2-L'),Patch(facecolor='#eeeeee',edgecolor='#777777',hatch='xxx',label='P2-H'),Line2D([],[],marker='D',linestyle='none',markerfacecolor='white',markeredgecolor='#333333',markersize=3,label='Mean')],loc='upper center',bbox_to_anchor=(.5,-.18),ncol=4,frameon=False,fontsize=6.5,handlelength=1,columnspacing=.6,handletextpad=.3)
save(fig,'Figure10b')
m.to_csv(OUT/'Figure10_plot_data.csv',index=False)
print('38 devices; 46 memberships; Spearman:',rhos,'font:',font)
