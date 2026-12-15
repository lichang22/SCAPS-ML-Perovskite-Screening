"""Family colouring requires the original R24 OOF CSV, not the plot raster.
Without --oof, reproduce the existing verified single-colour figure.
Required CSV columns: Database_Row_1based, Target, Fold, y_true, y_pred.
Run: python plot_FigS1_Family.py --oof original_oof.csv
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parent
FAMS=['A3BX3','A3BX','ABX3']; COLORS=['#4C78A8','#D6A052','#398E85']; LABELS=[r'A$_3$BX$_3$',r'A$_3$BX',r'ABX$_3$']
TARGETS=['Voc','Jsc','FF','PCE']; NAMES=[r'$V_{\mathrm{OC}}$',r'$J_{\mathrm{SC}}$','FF','PCE']; UNITS=['V',r'mA cm$^{-2}$','%','%']; MODELS=['CatBoost','CatBoost','Random Forest','LightGBM']
POOLED=[.7218,.7593,.5003,.7812]; MEAN=[.6690,.7358,.5057,.7755]; SD=[.2024,.0714,.0849,.0208]
def r2(y,p): return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
def draw(path,master):
    m=pd.read_csv(master); assert len(m)==10011; d=pd.read_csv(path); req=['Database_Row_1based','Target','Fold','y_true','y_pred']; assert set(req)<=set(d),f'Required: {req}'
    assert len(d)==40044 and not d.duplicated(['Database_Row_1based','Target']).any(), 'Expected 4 x 10011 unique OOF rows'
    assert set(d.Target)==set(TARGETS) and np.isfinite(d[['y_true','y_pred']]).all().all()
    fam=m.Abs_Family.astype(str).str.replace(' ','',regex=False); assert set(fam)==set(FAMS)
    font=next(x for x in ['Times New Roman','Liberation Serif','DejaVu Serif'] if x in {f.name for f in font_manager.fontManager.ttflist}); plt.rcParams.update({'font.family':font,'font.size':9,'axes.linewidth':.8,'pdf.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'stix'})
    fig,axs=plt.subplots(2,2,figsize=(7.2,7.5)); fig.subplots_adjust(left=.12,right=.97,bottom=.10,top=.86,wspace=.35,hspace=.5)
    for i,(t,ax) in enumerate(zip(TARGETS,axs.flat)):
        q=d[d.Target==t].sort_values('Database_Row_1based').copy(); assert np.array_equal(q.Database_Row_1based.to_numpy(),np.arange(1,10012)); assert np.allclose(q.y_true,m[t],rtol=1e-7,atol=1e-7),f'{t}: true values do not match master-row order'
        assert q.Fold.nunique()==5; scores=np.array([r2(g.y_true,g.y_pred) for _,g in q.groupby('Fold')]); p=r2(q.y_true,q.y_pred); assert np.allclose([p,scores.mean(),scores.std(ddof=1)],[POOLED[i],MEAN[i],SD[i]],atol=.00015,rtol=0),f'{t}: metrics do not match archived R24'
        for fa,col,lab in zip(FAMS,COLORS,LABELS):
            mask=fam.to_numpy()==fa; ax.scatter(q.y_true.to_numpy()[mask],q.y_pred.to_numpy()[mask],s=5,c=col,alpha=.52,edgecolors='none',rasterized=False,label=lab)
        lo=min(q.y_true.min(),q.y_pred.min()); hi=max(q.y_true.max(),q.y_pred.max()); pad=(hi-lo)*.04; lo-=pad; hi+=pad; ax.plot([lo,hi],[lo,hi],'--',color='#A64E50',lw=.9); ax.set(xlim=(lo,hi),ylim=(lo,hi)); ax.set_aspect('equal'); ax.set_title(f'({chr(97+i)}) {MODELS[i]} | {NAMES[i]}',fontweight='bold'); ax.set_xlabel(f'SCAPS-1D {NAMES[i]} ({UNITS[i]})'); ax.set_ylabel(f'OOF-predicted {NAMES[i]} ({UNITS[i]})')
        ax.text(.04,.95,rf'$R^2_{{\mathrm{{OOF}}}}={p:.4f}$',transform=ax.transAxes,va='top',bbox=dict(facecolor='white',edgecolor='none',alpha=.85)); ax.text(.5,-.26,f'Fold R²: {scores.mean():.4f} ± {scores.std(ddof=1):.4f}',transform=ax.transAxes,ha='center')
        if t=='PCE': ax.axhline(33.16,color='#A64E50',lw=.8,ls='--'); ax.axvline(33.16,color='#A64E50',lw=.8,ls='--')
        for s in ax.spines.values(): s.set_visible(True); s.set_color('black'); s.set_linewidth(.8)
        ax.tick_params(which='both',direction='in',top=False,right=False,left=True,bottom=True,length=3)
    handles=[Line2D([],[],marker='o',linestyle='None',color=c,label=l,markersize=5) for c,l in zip(COLORS,LABELS)]+[Line2D([],[],color='#A64E50',linestyle='--',label='33.16% SQ reference (d)')]
    fig.legend(handles=handles,loc='upper center',ncol=4,frameon=False,bbox_to_anchor=(.5,.965))
    for ext in ['pdf','svg','png']: fig.savefig(ROOT/f'FigS1_family_verified.{ext}',dpi=1200 if ext=='png' else 300)
    plt.close(fig); print('Verified family-coloured figure generated. Replace final S1 only after review and update SI caption.')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--oof',type=Path); p.add_argument('--master',type=Path,default=ROOT/'SCAPS_ML_Master_Dataset_v1.csv'); a=p.parse_args()
    if a.oof is None:
        from plot_FigS1_preserve import s1
        print('No original OOF provided: retain archived single-colour S1; no invented family labels.'); s1()
    else: draw(a.oof,a.master)
