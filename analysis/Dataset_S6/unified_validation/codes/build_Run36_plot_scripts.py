from pathlib import Path
import pandas as pd, numpy as np,json
P=Path(__file__).resolve().parent.parent; D=P/'data'; C=P/'codes'
groups=['R24','Original','P0','P1','Random','Rule']; models=groups[:4]
p=pd.read_csv(D/'Run36_Strategy_Membership61.csv'); d=pd.read_csv(D/'Run36_Strict_Results39.csv'); d=d[d.Primary]; s=pd.read_csv(D/'Run36_Strategy_Statistics.csv'); m=pd.read_csv(D/'Run36_Model_Metrics.csv');
base='''# -*- coding: utf-8 -*-
"""Run36.3 standalone figure. Embedded actual data; NumPy and Matplotlib only.
Run from any directory; outputs to figures/ beside codes/ if present, otherwise beside script.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
DPI=1200
SHOW=False  # Change to True to display interactively.
COLORS=['#4C78A8','#9299A3','#D6A052','#398E85','#B7A7C7','#A77D66']
GROUPS=['R24','Original','P0','P1','Random','Rule']
MODELS=GROUPS[:4]
'''
common='''
def style():
    names={f.name for f in font_manager.fontManager.ttflist}
    font='Times New Roman' if 'Times New Roman' in names else ('Liberation Serif' if 'Liberation Serif' in names else 'DejaVu Serif')
    plt.rcParams.update({'font.family':font,'font.weight':'bold','font.size':10,'axes.labelweight':'bold','axes.titleweight':'bold','axes.linewidth':0.9,'axes.unicode_minus':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'path','figure.facecolor':'white','savefig.facecolor':'white'})

def axes_style(ax,grid=True):
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.tick_params(direction='in',length=3,width=.8,labelsize=9)
    if grid: ax.grid(axis='y',color='#D9DEE3',linewidth=.45); ax.set_axisbelow(True)

def finish(fig,stem,panel):
    fig.text(.025,.975,panel,fontsize=12,fontweight='bold',ha='left',va='top')
    out=Path(__file__).resolve().parent
    if out.name=='codes' and (out.parent/'figures').is_dir(): out=out.parent/'figures'
    for ext in ['.pdf','.svg','_1200dpi.png']:
        path=out/(stem+ext); fig.savefig(str(path),dpi=DPI if ext.endswith('.png') else 150,facecolor='white'); print('Saved:',path)
    if SHOW: plt.show()
    plt.close(fig)
'''
def write(name,data,body):
    (C/('plot_'+name+'_STANDALONE.py')).write_text(base+'\nDATA='+repr(data)+'\n'+common+'\n'+body+'\nif __name__=="__main__": main()\n',encoding='utf8')
write('Run36a_PCE_Distribution',[p[(p.Group==g)&p.numerical_curve_pass].eta.tolist() for g in groups],'''def main():
    style(); fig,ax=plt.subplots(figsize=(5.9,3.7)); fig.subplots_adjust(left=.13,right=.98,bottom=.22,top=.87)
    xs=np.arange(1,7)
    bp=ax.boxplot(DATA,positions=xs,widths=.55,patch_artist=True,showfliers=False,medianprops={'color':'#222222','linewidth':1.1},whiskerprops={'linewidth':.9},capprops={'linewidth':.9})
    rng=np.random.RandomState(36)
    for i,(box,y) in enumerate(zip(bp['boxes'],DATA)):
        box.set(facecolor=COLORS[i],alpha=.30,edgecolor=COLORS[i],linewidth=1.1)
        ax.scatter(xs[i]+rng.uniform(-.16,.16,len(y)),y,c=COLORS[i],s=23,edgecolors='white',linewidths=.45,zorder=4)
        ax.scatter(xs[i],np.mean(y),marker='D',s=27,c='white',edgecolors='#333333',linewidths=.8,zorder=5)
    ax.set_xticks(xs); ax.set_xticklabels([g+'\\n('+str(len(y))+'/10)' for g,y in zip(GROUPS,DATA)])
    ax.set_ylim(-.8,35); ax.set_ylabel('SCAPS PCE (%)'); ax.set_title('Back-simulated efficiency by strategy',fontsize=11,pad=8)
    ax.legend(handles=[Line2D([],[],marker='D',markerfacecolor='white',markeredgecolor='#333333',linestyle='None',label='Mean',markersize=5)],loc='lower left',frameon=False,fontsize=9)
    axes_style(ax); finish(fig,'Run36a_PCE_Distribution','(a)')''')
write('Run36b_Predicted_vs_SCAPS',{'obs':d.eta.tolist(),'pred':[d[g+'_PCE_Pred_Mean'].tolist() for g in models]},'''def main():
    style(); fig,axs=plt.subplots(2,2,figsize=(5.9,5.55),sharex=True,sharey=True); fig.subplots_adjust(left=.14,right=.97,bottom=.13,top=.88,wspace=.13,hspace=.24)
    y=np.asarray(DATA['obs']); maximum=max(35, max(max(p) for p in DATA['pred'])+1); limit=int(np.ceil(maximum/5)*5)
    for i,ax in enumerate(axs.flat):
        x=np.asarray(DATA['pred'][i]); mae=np.mean(abs(x-y))
        ax.plot([0,limit],[0,limit],ls='--',lw=.9,color='#777777',zorder=1); ax.scatter(x,y,s=20,c=COLORS[i],edgecolors='white',linewidths=.35,zorder=3,alpha=.9)
        ax.set(xlim=(0,limit),ylim=(0,limit),title=MODELS[i]); ax.set_aspect('equal',adjustable='box')
        ax.text(.04,.94,'MAE = %.2f pp'%mae,transform=ax.transAxes,va='top',fontsize=9)
        axes_style(ax,False)
    fig.suptitle('Predicted vs. SCAPS PCE (n = %d)'%len(y),fontsize=11,y=.955)
    fig.text(.55,.04,'Predicted PCE (%)',ha='center',fontsize=11,fontweight='bold'); fig.text(.035,.51,'SCAPS PCE (%)',va='center',rotation=90,fontsize=11,fontweight='bold')
    finish(fig,'Run36b_Predicted_vs_SCAPS','(b)')''')
rows={mode:s[(s['mode']==mode)&s.Group.isin(groups)].set_index('Group').loc[groups][['N_assessed','N_flagged','Numerical_rate_pct','Physical_flag_rate_pct']].values.tolist() for mode in ['strict','relaxed']}
write('Run36c_Numerical_Physical',rows,'''def main():
    style(); fig,axs=plt.subplots(2,1,figsize=(5.9,5.0)); fig.subplots_adjust(left=.15,right=.98,bottom=.1,top=.87,hspace=.48)
    x=np.arange(6); width=.34; colors=['#398E85','#D6A052']
    for i,mode in enumerate(['strict','relaxed']):
        d=np.asarray(DATA[mode]); pos=x+(i-.5)*width
        for ax,k in zip(axs,[2,3]):
            ax.bar(pos,d[:,k],width=width,color=colors[i],edgecolor='white',linewidth=.4,zorder=3,label=mode.capitalize())
            for j,v in enumerate(d[:,k]):
                text=('%d/10'%d[j,0]) if k==2 else ('%d/%d'%(d[j,1],d[j,0]))
                ax.text(pos[j],v+(2 if k==2 else .45),text,ha='center',va='bottom',fontsize=7.4,color=colors[i],rotation=0)
    for ax in axs:
        ax.set_xticks(x); ax.set_xticklabels(GROUPS); axes_style(ax)
    axs[0].set_ylabel('Numerical pass (%)'); axs[0].set_ylim(0,112); axs[1].set_ylabel('Physical flags (%)'); axs[1].set_ylim(0,15)
    handles,labels=axs[0].get_legend_handles_labels(); fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.57,.925),ncol=2,frameon=False,fontsize=9)
    fig.suptitle('Numerical acceptance and physical screening',fontsize=11,y=.97)
    finish(fig,'Run36c_Numerical_Physical','(c)')''')
write('Run36d_Model_Performance',{mode:m[m['mode']==mode].set_index('Model').loc[models][['MAE_pp','RMSE_pp','Spearman_rho']].values.tolist() for mode in ['strict','relaxed']},'''def main():
    style(); fig,axs=plt.subplots(1,2,figsize=(6.4,3.65),gridspec_kw={'width_ratios':[1.22,1]}); fig.subplots_adjust(left=.11,right=.98,bottom=.19,top=.80,wspace=.35)
    d=np.asarray(DATA['strict']); x=np.arange(4); w=.32
    for j,(label,col) in enumerate([('MAE','#4C78A8'),('RMSE','#D6A052')]):
        pos=x+(j-.5)*w; axs[0].bar(pos,d[:,j],width=w,color=col,label=label,zorder=3)
        for xx,yy in zip(pos,d[:,j]): axs[0].text(xx,yy+.12,'%.2f'%yy,ha='center',va='bottom',fontsize=7.3)
    axs[1].bar(x,d[:,2],width=.57,color=COLORS[:4],zorder=3)
    for xx,yy in zip(x,d[:,2]): axs[1].text(xx,yy+.025,'%.3f'%yy,ha='center',va='bottom',fontsize=8)
    axs[0].set_ylabel('Prediction error (pp)'); axs[0].set_ylim(0,7.5); axs[0].legend(loc='upper center',bbox_to_anchor=(.5,1.16),ncol=2,frameon=False,fontsize=8.5)
    axs[1].set_ylabel('Spearman correlation'); axs[1].set_ylim(0,1.0)
    for ax in axs:
        ax.set_xticks(x); ax.set_xticklabels(MODELS,rotation=20,ha='right'); axes_style(ax)
    fig.suptitle('Paired model evaluation (n = 38)',fontsize=11,y=.96)
    finish(fig,'Run36d_Model_Performance','(d)')''')
