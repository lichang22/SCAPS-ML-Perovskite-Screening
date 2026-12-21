import argparse, zipfile, pathlib, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--run46',required=True);p.add_argument('--supp',required=True);p.add_argument('--out',default='Run47_outputs');a=p.parse_args();o=pathlib.Path(a.out);o.mkdir(parents=True,exist_ok=True)
def read(path,suffix):
 with zipfile.ZipFile(path) as z:
  assert z.testzip() is None
  names=[n for n in z.namelist() if n.endswith(suffix)];assert len(names)==1,names
  return pd.read_csv(z.open(names[0]))
d=read(a.run46,'Run46_Audit_Server/Results.csv');m=read(a.supp,'Run36_Strategy_Membership61.csv');assert len(d)==40 and d.Candidate_ID.is_unique and d.SCAPS_Status.eq('Result_audit_pass').all() and d.physical_flag.eq(False).all()
f=d[d.cohort.eq('formal')].copy();assert len(f)==38
s=m.merge(f[['Candidate_ID','eta','SCAPS_PCE']],on='Candidate_ID',validate='many_to_one',suffixes=('_old',''));assert np.allclose(s.eta_old,s.eta);assert set(s.Candidate_ID)==set(f.Candidate_ID)
groups=['R24','Original','P0','P1','Random','Rule'];assert set(s.Group)==set(groups)
rows=[]
for g in groups:
 t=s[s.Group.eq(g)];assert t.Candidate_ID.is_unique
 rows.append(dict(Group=g,n=len(t),P1_mean=t.eta.mean(),P2_mean=t.SCAPS_PCE.mean(),P2_median=t.SCAPS_PCE.median(),P2_min=t.SCAPS_PCE.min(),P2_max=t.SCAPS_PCE.max()))
stat=pd.DataFrame(rows);stat.to_csv(o/'Strategy_statistics.csv',index=False)
metrics=[]
for g in groups[:4]:
 for label,col in [('P1','eta'),('P2','SCAPS_PCE')]:
  pred=f[g+'_PCE_Pred_Mean'];y=f[col];e=pred-y;assert e.notna().all()
  metrics.append(dict(Model=g,Label=label,n=len(e),MAE=abs(e).mean(),RMSE=np.sqrt((e**2).mean()),MBE=e.mean(),Spearman=pred.corr(y,method='spearman')))
met=pd.DataFrame(metrics);met.to_csv(o/'Model_metrics.csv',index=False)
ml=set(s[s.Group.isin(groups[:4])].Candidate_ID);ct=set(s[s.Group.isin(groups[4:])].Candidate_ID);assert not ml&ct and len(ml)==25 and len(ct)==13
x=f[f.Candidate_ID.isin(ml)].sort_values('Candidate_ID').SCAPS_PCE.to_numpy();y=f[f.Candidate_ID.isin(ct)].sort_values('Candidate_ID').SCAPS_PCE.to_numpy();rng=np.random.default_rng(42);b=rng.choice(x,(2000,len(x)),replace=True).mean(1)-rng.choice(y,(2000,len(y)),replace=True).mean(1)
pd.DataFrame([dict(n_ML=len(x),n_control=len(y),ML_mean=x.mean(),control_mean=y.mean(),difference=x.mean()-y.mean(),CI_low=np.quantile(b,.025),CI_high=np.quantile(b,.975))]).to_csv(o/'Unique_group_comparison.csv',index=False)
summary=dict(n=len(f),P1_mean=f.eta.mean(),P2_mean=f.SCAPS_PCE.mean(),P2_min=f.SCAPS_PCE.min(),P2_max=f.SCAPS_PCE.max(),SQ_min_pct=100*f.SQ_ratio.min(),SQ_max_pct=100*f.SQ_ratio.max(),SQ_mean_pct=100*f.SQ_ratio.mean(),Spearman=f.eta.corr(f.SCAPS_PCE,method='spearman'))
pd.DataFrame([summary]).to_csv(o/'Summary.csv',index=False)
d.to_csv(o/'Device_results40.csv',index=False);s.to_csv(o/'Strategy_memberships.csv',index=False)
t=d[d.cohort.ne('formal') | d.Run_ID.isin(['R36_004_P1','R36_006_P1'])];t.to_csv(o/'Table9_candidates.csv',index=False)
plt.rcParams.update({'font.size':7,'pdf.fonttype':42,'axes.linewidth':.8,'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],'mathtext.fontset':'stix','xtick.direction':'in','ytick.direction':'in','xtick.major.size':3,'ytick.major.size':3,'xtick.major.width':.7,'ytick.major.width':.7})
colors=['#4875A6','#969DA7','#D69E4C','#358B83','#B4A1C5','#A87B60']
def panel():
 fig=plt.figure(figsize=(8.3/2.54,8.3/2.54),facecolor='white')
 ax=fig.add_axes([.20,.23,.72,.72])
 ax.set_box_aspect(1)
 ax.set_axisbelow(True)
 ax.tick_params(which='both',direction='in',top=False,right=False,pad=3)
 ax.grid(axis='y',color='#DDE1E5',lw=.45)
 return fig,ax
def save(fig,name):
 fig.savefig(o/(name+'.pdf'))
 fig.savefig(o/(name+'.png'),dpi=1200)
 plt.close(fig)
fig,ax=panel()
ax.plot([0,35],[0,35],'--',color='#777777',lw=.8,zorder=2)
ax.scatter(f.eta,f.SCAPS_PCE,s=15,color=colors[3],edgecolors='white',linewidths=.35,alpha=.9,zorder=3)
ax.set(xlim=(-.7,35),ylim=(-.7,35),xticks=range(0,36,5),yticks=range(0,36,5),xlabel='P1 PCE (%)',ylabel='P2 PCE (%)')
ax.text(.045,.94,r'$r_s$ = '+f'{summary["Spearman"]:.3f}'+r'  ($n$ = 38)',transform=ax.transAxes,va='top')
fig.text(.035,.965,'(a)',weight='bold',va='top')
save(fig,'Figure10a')
fig,ax=panel()
for i,g in enumerate(groups):
 v=np.sort(s[s.Group.eq(g)].SCAPS_PCE.to_numpy());c=colors[i]
 ax.boxplot(v,positions=[i],widths=.52,patch_artist=True,showfliers=False,boxprops=dict(facecolor=c,alpha=.28,edgecolor=c,linewidth=.8),medianprops=dict(color='#333333',linewidth=.9),whiskerprops=dict(color='#444444',linewidth=.7),capprops=dict(color='#444444',linewidth=.7))
 ax.scatter(i+np.linspace(-.15,.15,len(v)),v,s=12,color=c,edgecolors='white',linewidths=.3,zorder=3)
 ax.scatter(i,v.mean(),marker='D',s=17,facecolor='white',edgecolor='#333333',linewidth=.75,zorder=4)
ax.set(xlim=(-.55,5.55),ylim=(-.7,35),yticks=range(0,36,5),xticks=range(6),xticklabels=[f'{g}\n({len(s[s.Group.eq(k)])}/10)' for g,k in zip(['Full-data','Original','P0','P1','Random','Rule'],groups)],ylabel='P2 PCE (%)')
plt.setp(ax.get_xticklabels(),rotation=30,ha='right',rotation_mode='anchor')
ax.scatter([],[],marker='D',s=17,facecolor='white',edgecolor='#333333',linewidth=.75,label='Mean');ax.legend(loc='lower left',frameon=False,handletextpad=.25,borderpad=.3)
fig.text(.035,.965,'(b)',weight='bold',va='top')
save(fig,'Figure10b')
(o/'Input_SHA256.txt').write_text('\n'.join(f'{hashlib.sha256(pathlib.Path(q).read_bytes()).hexdigest()}  {pathlib.Path(q).name}' for q in [a.run46,a.supp]));print(summary);print(stat.to_string(index=False));print(met.to_string(index=False));print(pd.read_csv(o/'Unique_group_comparison.csv').to_string(index=False));print(t[['Run_ID','Abs_Material_ID','ETL_Material_ID','HTL_Material_ID','eta','SCAPS_PCE']].to_string(index=False))
