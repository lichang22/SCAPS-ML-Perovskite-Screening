# -*- coding: utf-8 -*-
"""Rank 11 vacuum-level band alignment, verified from 11.def and Run27.
Python 3.7 compatible; no external data file required.
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator

# Values from 11.def, in manuscript ETL/absorber/HTL order.
# name, role, thickness (nm), chi (eV), Eg (eV), Nc, Nv (cm^-3)
LAYERS = [('IGZO','ETL',150,4.16,3.05,5e18,5e18),
          ('CsSnBr3','Absorber',1200,4.39,1.27,8.59e18,1.52e17),
          ('C6TBTAPH2','HTL',300,3.58,1.59,1.3e18,1.8e18)]

def main():
    fonts = set(f.name for f in font_manager.fontManager.ttflist)
    font = 'Times New Roman' if 'Times New Roman' in fonts else 'Liberation Serif' if 'Liberation Serif' in fonts else 'DejaVu Serif'
    plt.rcParams.update({'font.family':font,'font.weight':'bold','font.size':12,
        'axes.labelweight':'bold','axes.linewidth':1.1,'pdf.fonttype':42,
        'ps.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'custom',
        'mathtext.rm':font+':bold','mathtext.it':font+':italic:bold',
        'mathtext.bf':font+':bold','axes.unicode_minus':False})
    fig, ax = plt.subplots(figsize=(7.0,4.6))
    colors = ['#4C78A8','#D6A052','#398E85']
    names = ['IGZO',r'$\mathbf{CsSnBr_3}$',r'$\mathbf{C_6TBTAPH_2}$']
    xleft = [0.20,1.75,3.30]; w=1.13
    ec=[-r[3] for r in LAYERS]; ev=[-r[3]-r[4] for r in LAYERS]
    for i,r in enumerate(LAYERS):
        x=xleft[i]; c=colors[i]
        ax.add_patch(Rectangle((x,ev[i]),w,ec[i]-ev[i],facecolor=c,alpha=.14,edgecolor='none'))
        for y in (ec[i],ev[i]): ax.plot([x,x+w],[y,y],color=c,lw=3,solid_capstyle='butt')
        ax.text(x+w/2,ec[i]+.12,'%.2f'%ec[i],ha='center',va='bottom',fontsize=13)
        ax.text(x+w/2,ev[i]-.12,'%.2f'%ev[i],ha='center',va='top',fontsize=13)
        ax.text(x+w/2,(ec[i]+ev[i])/2,r'$\mathbf{E_g}$ = %.2f eV'%r[4],ha='center',va='center',fontsize=11)
    # Signed offset labels above/below respective interfaces; dashed links identify energy discontinuities.
    for i,y1,y2,txt,ty in [(0,ec[0],ec[1],'CBO = +0.23 eV',-3.62),(1,ev[1],ev[2],'VBO = +0.49 eV',-6.37)]:
        x1=xleft[i]+w; x2=xleft[i+1]; mid=(x1+x2)/2
        ax.plot([x1,mid,mid,x2],[y1,y1,y2,y2],color='#6B6B6B',lw=1.2,ls='--')
        ax.annotate(txt,xy=(mid,(y1+y2)/2),xytext=(mid,ty),ha='center',va='center',fontsize=11,color='#333333',arrowprops=dict(arrowstyle='-',color='#777777',lw=.85))
    ax.set_xlim(-.05,4.68);ax.set_ylim(-7.75,-3.10)
    ax.set_ylabel('Energy relative to vacuum (eV)')
    ax.set_xticks([x+w/2 for x in xleft]);ax.set_xticklabels([n+'\n'+r[1]+' | '+str(r[2])+' nm' for n,r in zip(names,LAYERS)],fontsize=12,fontweight='bold')
    ax.yaxis.set_major_locator(MultipleLocator(1));ax.tick_params(axis='x',length=0,pad=10)
    ax.tick_params(axis='y',direction='in',width=1.0)
    for label in ax.get_yticklabels(): label.set_fontweight('bold')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False);ax.spines['bottom'].set_visible(False)
    fig.subplots_adjust(left=.15,right=.98,bottom=.17,top=.96)
    out=os.path.join(os.path.dirname(os.path.abspath(__file__)),'Figure_outputs'); os.makedirs(out,exist_ok=True)
    stem=os.path.join(out,'FigS9_Rank11_Band_Alignment')
    for ext in ['pdf','svg','png']: fig.savefig(stem+'.'+ext,dpi=1200 if ext=='png' else 300,facecolor='white')
    fig.savefig(stem+'_preview.png',dpi=180,facecolor='white');plt.close(fig)
    print('Font:',font,'; CBO:',round(ec[0]-ec[1],3),'; VBO:',round(ev[2]-ev[1],3))
if __name__=='__main__': main()
