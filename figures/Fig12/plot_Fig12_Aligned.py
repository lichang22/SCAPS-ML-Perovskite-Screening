"""Redraw audited back-validation panels; run directly or --panel a/b/c/d."""
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from data_fig12 import DATA_A, DATA_B, DATA_C, DATA_D
OUT=Path(__file__).resolve().parent
font=next(f for f in ['Times New Roman','Liberation Serif','DejaVu Serif'] if f in {x.name for x in font_manager.fontManager.ttflist})
plt.rcParams.update({'font.family':font,'font.size':8.5,'axes.labelsize':9,'axes.titlesize':9,'axes.linewidth':.8,'xtick.labelsize':8.2,'ytick.labelsize':8.2,'legend.fontsize':8.2,'mathtext.fontset':'stix','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
COLORS=['#4C78A8','#9299A3','#D6A052','#398E85','#B7A7C7','#A77D66']; GROUPS=['Full-data','Original','P0','P1','Random','Rule']; MODELS=GROUPS[:4]
STEMS={'a':'Run36a_PCE_Distribution','b':'Run36b_Predicted_vs_SCAPS','c':'Run36c_Numerical_Physical','d':'Run36d_Model_Performance'}
SIZE=(3.55,3.65)
# Shared outer plot edges in normalized page coordinates.
L,R,B,T=.18,.97,.18,.84
W,H=R-L,T-B
UPPER=[L,.54,W,T-.54]
LOWER=[L,B,W,.44-B]
def boxed(ax,grid=True):
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_color('black'); sp.set_linewidth(.8); sp.set_zorder(10)
    ax.xaxis.set_ticks_position('bottom'); ax.yaxis.set_ticks_position('left'); ax.tick_params(which='both',direction='in',top=False,right=False,bottom=True,left=True,length=3,width=.75,pad=2.5)
    if grid: ax.grid(axis='y',color='#D9DEE3',linewidth=.45); ax.set_axisbelow(True)
def canvas(k,title):
    f=plt.figure(figsize=SIZE); f.text(.025,.97,f'({k})',va='top',fontweight='bold',fontsize=10.5); f.text(.12,.965,title,ha='left',va='top',fontweight='bold',fontsize=9.5); return f
def a():
    f=canvas('a','Back-simulated efficiency by strategy'); ax=f.add_axes([L,B,W,H]); xs=np.arange(6)
    bp=ax.boxplot(DATA_A,positions=xs,widths=.53,patch_artist=True,showfliers=False,medianprops={'color':'#222222','linewidth':1},whiskerprops={'linewidth':.8},capprops={'linewidth':.8}); rng=np.random.RandomState(36)
    for i,(box,y) in enumerate(zip(bp['boxes'],DATA_A)):
        box.set(facecolor=COLORS[i],alpha=.30,edgecolor=COLORS[i],linewidth=1); ax.scatter(xs[i]+rng.uniform(-.16,.16,len(y)),y,c=COLORS[i],s=14,edgecolors='white',linewidths=.3,zorder=4); ax.scatter(xs[i],np.mean(y),marker='D',s=20,c='white',edgecolors='#333333',linewidths=.7,zorder=5)
    ax.set_xticks(xs,[g+'\n'+f'({len(y)}/10)' for g,y in zip(GROUPS,DATA_A)],rotation=20,ha='right'); ax.set_ylim(-.8,35); ax.set_ylabel('SCAPS PCE (%)'); ax.legend(handles=[Line2D([],[],marker='D',markerfacecolor='white',markeredgecolor='#333333',linestyle='None',label='Mean',markersize=4)],loc='lower left',frameon=False); boxed(ax); return f
def b():
    f=canvas('b','Predicted vs. SCAPS PCE (n = 38)'); # Four square parity axes, enclosing edges match panel (a).
    gap_y=.09
    h=(H-gap_y)/2
    w=h*SIZE[1]/SIZE[0]
    axs=np.empty((2,2),dtype=object)
    for row in range(2):
        for col in range(2):
            axs[row,col]=f.add_axes([L if col==0 else R-w, T-h if row==0 else B,w,h])
    y=np.array(DATA_B['obs']); assert len(y)==38; limit=int(np.ceil(max(35,max(max(p) for p in DATA_B['pred'])+1)/5)*5)
    for i,ax in enumerate(axs.flat):
        x=np.array(DATA_B['pred'][i]); mae=np.mean(abs(x-y)); ax.plot([0,limit],[0,limit],'--',lw=.8,color='#777777',zorder=1); ax.scatter(x,y,s=12,c=COLORS[i],edgecolors='white',linewidths=.25,zorder=3,alpha=.9); ax.set(xlim=(0,limit),ylim=(0,limit)); ax.set_title(MODELS[i],pad=2); ax.set_aspect('equal',adjustable='box'); ax.set_xticks([0,10,20,30]); ax.set_yticks([0,10,20,30]); ax.text(.04,.94,f'MAE = {mae:.2f} pp',transform=ax.transAxes,va='top',fontsize=8.1); boxed(ax,False); ax.tick_params(labelbottom=i>=2,labelleft=i%2==0)
    f.text((L+R)/2,.065,'Predicted PCE (%)',ha='center',fontsize=9); f.text(.035,(B+T)/2,'SCAPS PCE (%)',va='center',rotation=90,fontsize=9); return f
def c():
    f=canvas('c','Numerical and physical screening'); ax1=f.add_axes(UPPER); ax2=f.add_axes(LOWER); x=np.arange(6); w=.35; colors=['#398E85','#D6A052']
    for i,mode in enumerate(['strict','relaxed']):
        d=np.array(DATA_C[mode]); pos=x+(i-.5)*w
        for ax,k in [(ax1,2),(ax2,3)]: ax.bar(pos,d[:,k],w,color=colors[i],edgecolor='white',lw=.3,zorder=3)
    for j in range(6):
        a0,a1=DATA_C['strict'][j],DATA_C['relaxed'][j]; ax1.text(j,max(a0[2],a1[2])+3,f'{int(a0[0])}|{int(a1[0])}',ha='center',va='bottom',fontsize=8.0); ax2.text(j,max(a0[3],a1[3])+.65,f'{int(a0[1])}|{int(a1[1])}',ha='center',va='bottom',fontsize=8.0)
    ax1.set_ylim(0,117); ax1.set_yticks([0,25,50,75,100]); ax1.set_ylabel('Numerical pass (%)'); ax2.set_ylim(0,15.5); ax2.set_yticks([0,5,10,15]); ax2.set_ylabel('Physical flags (%)')
    for ax in [ax1,ax2]: ax.set_xlim(-.5,5.5); ax.set_xticks(x,GROUPS); boxed(ax)
    ax1.tick_params(labelbottom=False); ax2.tick_params(axis='x',labelrotation=22); plt.setp(ax2.get_xticklabels(),ha='right'); f.legend(handles=[Patch(facecolor=c,label=t) for c,t in zip(colors,['Strict','Relaxed'])],loc='upper center',bbox_to_anchor=((L+R)/2,.925),ncol=2,frameon=False); f.text(.57,.023,'Labels: counts (strict | relaxed)',ha='center',fontsize=8.1); return f
def d():
    f=canvas('d','Paired model evaluation (n = 38)'); ax1=f.add_axes(UPPER); ax2=f.add_axes(LOWER); d=np.array(DATA_D['strict']); x=np.arange(4); w=.34
    for j,(label,color) in enumerate([('MAE','#4C78A8'),('RMSE','#D6A052')]):
        pos=x+(j-.5)*w; ax1.bar(pos,d[:,j],w,color=color,label=label,zorder=3)
        for xx,yy in zip(pos,d[:,j]): ax1.text(xx,yy+.13,f'{yy:.2f}',ha='center',va='bottom',fontsize=8.1)
    ax2.bar(x,d[:,2],width=.54,color=COLORS[:4],zorder=3)
    for xx,yy in zip(x,d[:,2]): ax2.text(xx,yy+.025,f'{yy:.3f}',ha='center',va='bottom',fontsize=8.1)
    ax1.set_ylabel('Prediction error (pp)'); ax1.set_ylim(0,7.6); ax1.set_yticks([0,2,4,6]); ax2.set_ylabel('Spearman $r_s$'); ax2.set_ylim(0,1); ax2.set_yticks([0,.25,.5,.75,1]);
    for ax in [ax1,ax2]: ax.set_xlim(-.5,3.5); ax.set_xticks(x,MODELS); boxed(ax)
    ax1.tick_params(labelbottom=False); f.legend(*ax1.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=((L+R)/2,.925),ncol=2,frameon=False); return f
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--panel',choices=['a','b','c','d','all'],default='all'); p.add_argument('--dpi',type=int,default=1200); args=p.parse_args()
    for k,fn in zip('abcd',[a,b,c,d]):
        if args.panel not in ('all',k): continue
        f=fn()
        for ext in ['pdf','png','svg']: f.savefig(OUT/(STEMS[k]+'.'+ext),dpi=args.dpi if ext=='png' else 300)
        f.savefig(OUT/(STEMS[k]+'_preview.png'),dpi=170); plt.close(f); print('Saved',STEMS[k],flush=True)
