# -*- coding: utf-8 -*-
# Step 08: self-contained, measured-from-SCAPS data (28 simulations).
# Python 3.7 / NumPy / Matplotlib; no external CSV or pandas required.
import os
import csv
import io
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

DATA = """Material,Case,Eg_eV,Abs_B_cm3_s,Abs_Na_cm3,Abs_Na_over_Nv,Interface_sigma_cm2,SCAPS_Voc_V,SCAPS_Jsc_mA_cm2,SCAPS_FF_pct,SCAPS_PCE_pct,SQ_reference_pct
CsSnI3,A01,1.3,0.0,1e+19,10.0,1e-19,1.1954,35.123228,89.68,37.65,32.57
CsSnI3,B01,1.3,3.6e-11,1e+19,10.0,1e-19,1.0442,34.490953,88.25,31.78,32.57
CsSnI3,C01,1.3,0.0,1e+18,1.0,1e-19,1.1358,35.121894,89.26,35.61,32.57
CsSnI3,C02,1.3,0.0,1e+17,0.1,1e-19,1.0775,35.11539,88.72,33.57,32.57
CsSnI3,D01,1.3,3.6e-11,1e+18,1.0,1e-19,1.043,35.065932,88.49,32.36,32.57
CsSnI3,D02,1.3,3.6e-11,1e+17,0.1,1e-19,1.0372,35.111361,88.49,32.23,32.57
CsSnI3,E01,1.3,3.6e-11,1e+17,0.1,1e-17,1.0363,35.111315,88.38,32.16,32.57
CsSnI3,E02,1.3,3.6e-11,1e+17,0.1,1e-15,0.9887,35.106745,86.04,29.86,32.57
RbPbI3,A01,1.38,0.0,1e+19,1.0330578512396695,1e-19,1.2011,32.417295,89.66,34.91,32.842
RbPbI3,B01,1.38,2.37e-12,1e+19,1.0330578512396695,1e-19,1.1189,31.432619,89.05,31.32,32.842
RbPbI3,C01,1.38,0.0,9.68e+18,1.0,1e-19,1.1999,32.417297,89.68,34.88,32.842
RbPbI3,C02,1.38,0.0,9.68e+17,0.1,1e-19,1.1403,32.418858,89.25,32.99,32.842
RbPbI3,D01,1.38,2.37e-12,9.68e+18,1.0,1e-19,1.1189,31.461814,89.05,31.35,32.842
RbPbI3,D02,1.38,2.37e-12,9.68e+17,0.1,1e-19,1.109,32.322198,89.06,31.92,32.842
RbPbI3,E01,1.38,2.37e-12,9.68e+17,0.1,1e-17,1.1086,32.321802,89.04,31.9,32.842
RbPbI3,E02,1.38,2.37e-12,9.68e+17,0.1,1e-15,1.0825,32.282571,88.15,30.8,32.842
Sr3SbI3,A01,1.309,0.0,1e+19,0.5263157894736843,1e-19,1.0746,34.470714,88.68,32.85,32.6006
Sr3SbI3,B01,1.309,2.43e-13,1e+19,0.5263157894736843,1e-19,1.0431,34.366799,88.41,31.69,32.6006
Sr3SbI3,C02,1.309,0.0,1.9e+18,0.1,1e-19,1.031,34.44881,88.13,31.3,32.6006
Sr3SbI3,D02,1.309,2.43e-13,1.9e+18,0.1,1e-19,1.0217,34.430279,88.06,30.98,32.6006
Sr3SbI3,E01,1.309,2.43e-13,1.9e+18,0.1,1e-17,1.0184,34.430198,86.67,30.39,32.6006
Sr3SbI3,E02,1.309,2.43e-13,1.9e+18,0.1,1e-15,0.8894,34.422144,78.52,24.04,32.6006
K3BrO,A01,1.343,0.0,1e+19,0.6993006993006994,1e-19,1.1344,33.359645,89.26,33.78,32.7162
K3BrO,B01,1.343,7.2e-13,1e+19,0.6993006993006994,1e-19,1.0806,33.200255,88.82,31.87,32.7162
K3BrO,C02,1.343,0.0,1.43e+18,0.1,1e-19,1.0843,33.357515,88.85,32.14,32.7162
K3BrO,D02,1.343,7.2e-13,1.43e+18,0.1,1e-19,1.0659,33.335113,88.73,31.53,32.7162
K3BrO,E01,1.343,7.2e-13,1.43e+18,0.1,1e-17,1.0556,33.335081,87.96,30.95,32.7162
K3BrO,E02,1.343,7.2e-13,1.43e+18,0.1,1e-15,0.9454,33.331956,86.6,27.29,32.7162
"""

MATS = ['CsSnI3','RbPbI3','Sr3SbI3','K3BrO']
LABELS = [r'CsSnI$_3$',r'RbPbI$_3$',r'Sr$_3$SbI$_3$',r'K$_3$BrO']
COLORS = ['#4C78A8','#398E85','#D6A052','#9278AD']
MARKERS = ['o','s','^','D']
CASES = ['A01','B01','C02','D02','E01','E02']
R = {(r['Material'],r['Case']):r for r in csv.DictReader(io.StringIO(DATA))}
assert len(R)==28
assert [sum(m==k[0] for k in R) for m in MATS]==[8,8,6,6]
def val(m,c,k='SCAPS_PCE_pct'):
    return float(R[m,c][k])
assert sum(float(r['SCAPS_PCE_pct'])>float(r['SQ_reference_pct']) for r in R.values())==8
assert all(abs(float(r['SCAPS_PCE_pct'])-float(r['SCAPS_Voc_V'])*float(r['SCAPS_Jsc_mA_cm2'])*float(r['SCAPS_FF_pct'])/100)<0.006 for r in R.values())
FONT = 'Times New Roman' if any(f.name=='Times New Roman' for f in font_manager.fontManager.ttflist) else 'Liberation Serif'
plt.rcParams.update({'font.family':FONT,'font.weight':'bold','font.size':10,
 'axes.labelweight':'bold','axes.titleweight':'bold','axes.linewidth':1.0,
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'path',
 'mathtext.fontset':'custom','mathtext.rm':FONT+':bold','mathtext.it':FONT+':bold:italic','mathtext.bf':FONT+':bold','mathtext.default':'bf',
 'xtick.direction':'in','ytick.direction':'in','legend.fontsize':8.5,'axes.unicode_minus':False})

def style(ax,letter):
    ax.text(-0.16,1.04,'('+letter+')',transform=ax.transAxes,fontsize=13,va='bottom',ha='left',fontweight='bold')
    ax.tick_params(axis='both',length=3.5,width=1,labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dddddd',linewidth=0.5)
    for t in ax.get_xticklabels()+ax.get_yticklabels(): t.set_fontweight('bold')

def legend(ax,**kw):
    ax.legend(frameon=False,prop={'family':FONT,'weight':'bold','size':8.2},**kw)

def a(ax):
    x=np.arange(6)
    for m,l,c,mk in zip(MATS,LABELS,COLORS,MARKERS):
        ax.plot(x,[val(m,k) for k in CASES],marker=mk,color=c,label=l,lw=1.6,ms=4.6)
    ax.set_xticks(x); ax.set_xticklabels(CASES)
    ax.set_ylim(22,40); ax.set_yticks([24,28,32,36,40]); ax.set_ylabel('PCE (%)'); ax.set_xlabel('Simulation case')
    legend(ax,loc='lower left',ncol=2,columnspacing=0.9,handlelength=1.5)
    style(ax,'a')

def b(ax):
    x=np.arange(4); w=.32
    no=[val(m,'C02')-val(m,'A01') for m in MATS]
    yes=[val(m,'D02')-val(m,'B01') for m in MATS]
    ax.bar(x-w/2,no,w,color='#4C78A8',label='Without radiative term')
    ax.bar(x+w/2,yes,w,color='#D6A052',label='With radiative term')
    ax.axhline(0,color='#444444',lw=.9)
    ax.set_xticks(x); ax.set_xticklabels(LABELS)
    ax.set_ylim(-5.1,2.15); ax.set_ylabel('Doping-induced PCE change (pp)')
    for xx,v,u in zip(x,no,yes):
        for offset,z in [(-w/2,v),(w/2,u)]:
            ax.text(xx+offset,z+(.12 if z>=0 else -.12),'{:+.2f}'.format(z),ha='center',va='bottom' if z>=0 else 'top',fontsize=7.5)
    legend(ax,loc='upper left',ncol=1,handlelength=1.4,labelspacing=.25)
    style(ax,'b')

def c(ax):
    x=np.arange(3)
    for m,l,co,mk in zip(MATS,LABELS,COLORS,MARKERS):
        ax.plot(x,[val(m,k) for k in ['D02','E01','E02']],color=co,marker=mk,label=l,lw=1.6,ms=5)
    ax.set_xticks(x); ax.set_xticklabels([r'$10^{-19}$',r'$10^{-17}$',r'$10^{-15}$'])
    ax.set_ylim(22,34); ax.set_yticks([22,24,26,28,30,32,34]); ax.set_ylabel('PCE (%)'); ax.set_xlabel(r'Interface capture cross-section (cm$^2$)')
    legend(ax,loc='lower left',ncol=2,columnspacing=.9,handlelength=1.5)
    style(ax,'c')

def d(ax):
    x=np.arange(4); w=.32
    ref=[val(m,'A01','SQ_reference_pct') for m in MATS]
    before=[val(m,'A01')-s for m,s in zip(MATS,ref)]
    after=[val(m,'E02')-s for m,s in zip(MATS,ref)]
    ax.bar(x-w/2,before,w,color='#9299A3',label='A01: original')
    ax.bar(x+w/2,after,w,color='#398E85',label='E02: combined')
    ax.axhline(0,color='#A34C42',lw=1.2,ls='--')
    ax.set_xticks(x); ax.set_xticklabels(LABELS)
    ax.set_ylim(-10,7.5); ax.set_ylabel('PCE minus SQ reference (pp)')
    for xx,v,u in zip(x,before,after):
        ax.text(xx-w/2,v+.2,'{:+.2f}'.format(v),ha='center',va='bottom',fontsize=7.5)
        ax.text(xx+w/2,u-.2,'{:+.2f}'.format(u),ha='center',va='top',fontsize=7.5)
    legend(ax,loc='upper right',ncol=2,columnspacing=.7,handlelength=1.3)
    style(ax,'d')

PLOTS=[(a,'Fig10a_PCE_Sensitivity'),(b,'Fig10b_Radiative_Doping_Interaction'),(c,'Fig10c_Interface_Sensitivity'),(d,'Fig10d_SQ_Deviation')]
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'Figure10_outputs')
def save(fig,name):
    base=os.path.join(OUT,name)
    for ext in ['pdf','svg','png']:
        fig.savefig(base+'.'+ext,dpi=1200 if ext=='png' else 300,facecolor='white')
    fig.savefig(base+'_preview.png',dpi=170,facecolor='white')
    plt.close(fig)

def main():
    if not os.path.isdir(OUT): os.makedirs(OUT)
    for draw,name in PLOTS:
        fig,ax=plt.subplots(figsize=(4.25,3.1))
        fig.subplots_adjust(left=.19,right=.97,bottom=.19,top=.87)
        draw(ax); save(fig,name)
    fig,axes=plt.subplots(2,2,figsize=(8.5,6.2))
    fig.subplots_adjust(left=.10,right=.985,bottom=.095,top=.94,wspace=.32,hspace=.42)
    for (draw,name),ax in zip(PLOTS,axes.flat): draw(ax)
    save(fig,'Fig10_Sensitivity_Combined')
    print('Font:',FONT,'; saved in',OUT)

if __name__=='__main__': main()
