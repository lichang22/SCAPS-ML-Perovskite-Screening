# -*- coding: utf-8 -*-
"""Standalone Figure 6 (a,b,c). Python 3.7 compatible.
No external data files required. All plotting fields are embedded verbatim
from the final reviewed result files. Failed results remain blank.
"""
import os
import csv
import io
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

# Source: Run27_20_reviewed.csv
# Source SHA256: 8dcc95a362e0bd06706dce6b62873167364ccac1d719789f31b2ca916d402ef7
RUN27 = """Rank,Candidate_ID,PCE,Run24_PCE_Pred,Run22_PCE_Pred,SQ,Status
1,R26_CAND_1242488,34.36,34.30837829047007,34.20866308866647,32.842,Result_obtained
2,R26_CAND_1197585,36.39,34.11244486303899,34.13930856605397,32.57,Result_obtained
3,R26_CAND_1410874,37.58,34.03170951472019,35.791062140583286,32.57,Result_obtained
4,R26_CAND_1896590,32.85,34.05216926185261,33.80211247497126,32.6006,Result_obtained
5,R26_CAND_1048786,37.37,33.87897589262141,33.76373824226155,32.57,Result_obtained
6,R26_CAND_1591102,37.65,33.71616571369212,34.35080562773634,32.57,Result_obtained
7,R26_CAND_1929850,29.34,33.70785063844621,34.323862736420715,32.862399999999994,Result_obtained
8,R26_CAND_1880380,36.15,33.643104773805376,34.84450588652797,32.621,Result_obtained
9,R26_CAND_1305405,,34.31596138851377,33.39732545936298,32.621,No_result
10,R26_CAND_1772809,33.78,33.25024203651244,33.72997733037442,32.7162,Result_obtained
11,R26_CAND_0809872,23.44,33.918159658293085,33.169558049660395,32.621,Result_obtained
12,R26_CAND_0989312,37.54,34.218999039922885,33.16695017005947,32.57,Result_obtained
13,R26_CAND_1328830,,33.15366195901754,33.227260731351954,32.74,No_result
14,R26_CAND_0563091,34.09,34.07986330678942,33.08561641877539,32.842,Result_obtained
15,R26_CAND_1889014,33.04,33.03591839084083,33.605519080187506,32.862399999999994,Result_obtained
16,R26_CAND_1454852,32.06,33.64928080491377,33.01360120798045,32.6006,Result_obtained
17,R26_CAND_1167729,34.84,33.756523532044056,33.00377998555033,32.842,Result_obtained
18,R26_CAND_0384305,34.03,33.977571628721606,32.97806479202086,32.842,Result_obtained
19,R26_CAND_0384302,34.46,33.91014575079026,32.89901645687564,32.842,Result_obtained
20,R26_CAND_1381487,34.78,33.70976035691964,32.699061476962775,32.842,Result_obtained
"""

# Source: Run31_SCAPS_60_Results_voltage_reviewed.csv
# Source SHA256: 081a737ee63fa041d3d7414cb7352164cf2f8d2a2fa93e335fd1a332f810365e
RUN31 = """Group,Group_Rank,Candidate_ID,SCAPS_PCE_pct,SCAPS_Status,Run24_PCE_Pred,Run22_PCE_Pred,SQ_PCE_Table1_pct,SCAPS_Voc_V,Abs_Eg_eV
ML_consensus,1,R26_CAND_1330237,34.91,Converged,32.841762812660306,33.66979128189342,32.842,1.2007,1.38
ML_consensus,2,R26_CAND_1373394,33.23,Converged,32.78941136278087,33.01923103314357,32.842,1.1924,1.38
ML_consensus,3,R26_CAND_0030106,34.57,Converged,32.73539698116984,33.145885190800705,32.842,1.1943,1.38
ML_consensus,4,R26_CAND_1776256,32.5,Converged,32.71587639599235,33.33905686276029,32.862399999999994,1.165,1.386
ML_consensus,5,R26_CAND_1011827,32.89,Converged,32.70616035801716,33.27258228051058,32.74,0.9881,1.2
ML_consensus,6,R26_CAND_0695518,,Run_failed,32.66932298487549,32.891657595814124,32.862399999999994,,1.386
ML_consensus,7,R26_CAND_1901254,34.31,Converged,32.640212307036606,33.563034932107776,32.842,1.1964,1.38
ML_consensus,8,R26_CAND_0289515,,Run_failed,32.50309114226828,33.301823064084175,32.57,,1.3
ML_consensus,9,R26_CAND_1794856,32.05,Converged,32.46793082589237,32.540694911581454,32.6295,1.0275,1.265
ML_consensus,10,R26_CAND_1202393,34.0,Converged,32.68797345679244,32.29602713325298,32.842,1.195,1.38
ML_consensus,11,R26_CAND_1641786,33.61,Converged,32.75659533945007,32.252792446878786,32.842,1.1712,1.38
ML_consensus,12,R26_CAND_1163495,31.71,Converged,32.65772630286851,32.242541405826,32.842,1.1771,1.38
ML_consensus,13,R26_CAND_1920288,33.05,Converged,32.63028468103282,32.2127150964531,32.74,0.9922,1.2
ML_consensus,14,R26_CAND_1559489,33.36,Converged,32.78911955216665,32.15088828088999,32.842,1.171,1.38
ML_consensus,15,R26_CAND_0190273,26.6,Converged,32.55008715563362,32.14057859096527,32.621,0.9835,1.27
ML_consensus,16,R26_CAND_1099547,34.65,Converged,32.32864927040373,31.98479689476032,32.6227,1.0933,1.269
ML_consensus,17,R26_CAND_0240056,32.29,Converged,32.27909117350574,31.92280993467957,32.604,1.0511,1.31
ML_consensus,18,R26_CAND_0515780,37.01,Converged,32.53763340776668,31.57965879730972,32.57,1.1994,1.3
ML_consensus,19,R26_CAND_1143086,33.97,Converged,32.67257062934628,31.531964504370567,32.7162,1.1308,1.343
ML_consensus,20,R26_CAND_1556022,34.83,Converged,32.80733919727411,31.434504416331748,32.842,1.2020,1.38
Random,1,R26_CAND_1514392,,Run_failed,2.1469657399731648,0.9102666308149908,32.7576,,1.412
Random,2,R26_CAND_1089001,17.07,Converged,14.854265929787152,11.690824078834558,32.862399999999994,0.7932,1.386
Random,3,R26_CAND_0501526,11.02,Converged,8.629299435938824,8.383825126228345,32.7162,0.6539,1.343
Random,4,R26_CAND_0855775,0.51,Converged,14.853619996319626,16.110484572214652,32.23,0.6432,1.1
Random,5,R26_CAND_1540776,22.38,Converged,21.30222708054074,18.812290685048648,32.655,0.7772,1.25
Random,6,R26_CAND_0311557,,Run_failed,6.732665998551792,11.230473844786257,31.384,,1.04
Random,7,R26_CAND_0233817,,Run_failed,11.45225672620156,11.44116118091829,32.5938,,1.307
Random,8,R26_CAND_0942399,0.04,Converged,2.350396128151752,5.566124359508704,25.2775,0.7002,1.875
Random,9,R26_CAND_1329687,21.46,Converged,20.17609648563648,17.824752496756297,32.529,0.9106,1.43
Random,10,R26_CAND_1314922,15.35,Converged,12.025569500702048,12.149016880431224,25.2775,1.2183,1.875
Random,11,R26_CAND_1787666,11.91,Converged,13.983019805525185,13.169611421864468,26.016,1.1438,1.84
Random,12,R26_CAND_0174951,,Run_failed,7.523234202752516,8.60564814724095,30.602,,0.99
Random,13,R26_CAND_0845402,,Run_failed,4.770132095396828,6.134161114057131,32.655,,1.25
Random,14,R26_CAND_1286550,8.45,Converged,4.292362938676205,5.906758620153876,25.832,0.3628,0.82
Random,15,R26_CAND_0580854,,Run_failed,24.93915702617246,25.770930817272657,32.621,,1.27
Random,16,R26_CAND_0033727,16.36,Converged,20.522179328396028,18.81863883470696,31.767,0.8101,1.49
Random,17,R26_CAND_0227358,0.16,Converged,8.353130176340134,11.111043393902625,30.2968,0.4799,0.976
Random,18,R26_CAND_1295505,3.58,Converged,16.04205472703693,15.472736819793392,29.7736,0.7701,0.952
Random,19,R26_CAND_0154065,10.47,Converged,8.699614928146406,10.0640164197224,32.621,0.6115,1.27
Random,20,R26_CAND_0530842,1.51,Converged,6.499910758984453,5.112526078225376,24.111,1.4612,1.93
Rule-based,1,R26_CAND_0022523,24.81,Converged,20.234243867791022,21.640148467247077,32.7162,0.9401,1.343
Rule-based,2,R26_CAND_0026017,,Run_failed,26.34309683336788,25.411922574389887,32.7162,,1.343
Rule-based,3,R26_CAND_0026034,,Run_failed,26.789623425979432,26.92255967917442,32.7162,,1.343
Rule-based,4,R26_CAND_0034935,14.25,Converged,20.684675897501688,19.44193286809964,32.7162,0.5788,1.343
Rule-based,5,R26_CAND_0037666,4.04,Converged,18.65126509795187,19.815627221623856,32.7162,0.5322,1.343
Rule-based,6,R26_CAND_0037675,,Run_failed,26.09786420062484,23.775471458360308,32.7162,,1.343
Rule-based,7,R26_CAND_0042798,20.08,Converged,20.207251804385123,20.285909089404385,32.7162,0.7214,1.343
Rule-based,8,R26_CAND_0046330,,Run_failed,25.43097742895003,23.87621408755216,32.7162,,1.343
Rule-based,9,R26_CAND_0055313,0.05,Converged,3.9369161387786207,1.5769036401210128,32.7162,0.8868,1.343
Rule-based,10,R26_CAND_0055452,25.75,Converged,24.887109148511016,22.374960876645204,32.7162,0.94,1.343
Rule-based,11,R26_CAND_0059289,,Run_failed,23.070249073231555,22.181621773533923,32.7162,,1.343
Rule-based,12,R26_CAND_0059810,29.93,Converged,25.17305865208733,22.47312272645413,32.7162,1.0082,1.343
Rule-based,13,R26_CAND_0063129,,Run_failed,24.90649779244749,22.05983001135475,32.7162,,1.343
Rule-based,14,R26_CAND_0071198,31.69,Converged,28.603250789554828,26.70241331325636,32.7162,1.0629,1.343
Rule-based,15,R26_CAND_0074061,23.73,Converged,24.17773785235196,22.910396287224824,32.7162,0.9408,1.343
Rule-based,16,R26_CAND_0080912,18.43,Converged,18.86895018132333,21.485891156199923,32.7162,0.6909,1.343
Rule-based,17,R26_CAND_0084503,33.62,Converged,29.405610845383684,31.44566568918424,32.7162,1.126,1.343
Rule-based,18,R26_CAND_0092659,10.09,Converged,18.348932255267208,14.466125409649662,32.7162,0.558,1.343
Rule-based,19,R26_CAND_0092667,,Run_failed,21.149908471099355,17.515954555646065,32.7162,,1.343
Rule-based,20,R26_CAND_0093594,29.73,Converged,25.203185513263577,25.22871320005788,32.7162,1.0063,1.343
"""

# --------- Styling ---------
FONTS = set(f.name for f in font_manager.fontManager.ttflist)
FONT = 'Times New Roman' if 'Times New Roman' in FONTS else 'Liberation Serif'
plt.rcParams.update({'font.family': FONT, 'font.weight': 'bold',
    'font.size': 10, 'axes.labelweight': 'bold', 'axes.titleweight': 'bold',
    'axes.linewidth': 1.0, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'svg.fonttype': 'none', 'xtick.direction': 'in', 'ytick.direction': 'in',
    'legend.fontsize': 8.5, 'mathtext.default': 'bf', 'axes.unicode_minus': False})
BLUE='#4C78A8'; GOLD='#D6A052'; GREEN='#398E85'; RED='#A34C42'; DARK='#30343B'
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Figure6_ABC_outputs')

def num(r,k):
    return float(r[k]) if r[k] else np.nan

r27=sorted(list(csv.DictReader(io.StringIO(RUN27))),key=lambda r:int(r['Rank']))
r31=list(csv.DictReader(io.StringIO(RUN31)))
x=np.array([int(r['Rank']) for r in r27])
y=np.array([num(r,'PCE') for r in r27])
ag=np.array([num(r,'Run24_PCE_Pred') for r in r27])
rs=np.array([num(r,'Run22_PCE_Pred') for r in r27])
sq=np.array([num(r,'SQ') for r in r27])
valid=np.isfinite(y)
above=valid & (y>sq+1e-9)
passed=valid & ~above
assert np.array_equal(x,np.arange(1,21))
assert valid.sum()==18 and above.sum()==15
assert list(x[~valid])==[9,13]
assert len(set(r['Candidate_ID'] for r in r31))==60
GROUPS=['ML_consensus','Random','Rule-based']
LABELS=['ML-ranked','Random','Rule-based']
COLORS=[BLUE,GREEN,GOLD]
allrows=[sorted([r for r in r31 if r['Group']==g],key=lambda r:int(r['Group_Rank'])) for g in GROUPS]
rows=[[r for r in rr if r['SCAPS_Status']=='Converged' and r['SCAPS_PCE_pct']] for rr in allrows]
vals=[np.array([num(r,'SCAPS_PCE_pct') for r in rr]) for rr in rows]
ns=[len(rr) for rr in rows]
passes=[sum(num(r,'SCAPS_PCE_pct')<=num(r,'SQ_PCE_Table1_pct')+1e-9 and num(r,'SCAPS_Voc_V')<num(r,'Abs_Eg_eV') for r in rr) for rr in rows]
exceeds=[sum(num(r,'SCAPS_PCE_pct')>num(r,'SQ_PCE_Table1_pct')+1e-9 for r in rr) for rr in rows]
assert [len(rr) for rr in allrows]==[20,20,20]
assert ns==[18,14,13] and passes==[5,14,12] and exceeds==[13,0,1]

def style(ax,letter):
    ax.text(-0.105,1.035,'('+letter+')',transform=ax.transAxes,ha='left',va='bottom',fontsize=12,fontweight='bold',clip_on=False)
    ax.tick_params(width=1,length=4)
    for t in ax.get_xticklabels()+ax.get_yticklabels(): t.set_fontweight('bold')
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#DDDFE2',lw=.6)

def rank_axis(ax):
    for n in x[~valid]: ax.axvspan(n-.43,n+.43,color='#E7E8EA',zorder=0)
    ax.set_xlim(.45,20.55); ax.set_xticks(x)
    ax.set_xlabel('Candidate rank')

def draw_a(ax):
    rank_axis(ax)
    ax.scatter(x-.16,ag,c=BLUE,s=25,marker='o',label='Absorber-grouped',zorder=3)
    ax.scatter(x+.16,rs,c=GOLD,s=25,marker='s',label='Random-split',zorder=3)
    ax.scatter(x[passed],y[passed],c=DARK,s=34,marker='D',label='SCAPS: at or below SQ',zorder=4)
    ax.scatter(x[above],y[above],facecolors='none',edgecolors=RED,s=43,marker='D',linewidths=1.4,label='SCAPS: above SQ',zorder=4)
    ax.axhline(33.16,ls='--',color=RED,lw=1,label='33.16% reference')
    ax.set_ylabel('PCE (%)'); ax.set_ylim(20,40); ax.set_yticks([20,25,30,35,40])
    for n in x[~valid]: ax.text(n,20.6,'NC',ha='center',fontsize=8,color='#61666E')
    ax.legend(loc='lower center',bbox_to_anchor=(.52,1.02),ncol=3,frameon=False,columnspacing=1.05,handletextpad=.45)
    style(ax,'a')

def draw_b(ax):
    rank_axis(ax)
    ax.bar(x[valid]-.17,np.abs(y[valid]-ag[valid]),width=.31,color=BLUE,edgecolor='none',label='Absorber-grouped')
    ax.bar(x[valid]+.17,np.abs(y[valid]-rs[valid]),width=.31,color=GOLD,edgecolor='none',label='Random-split')
    for n in x[~valid]: ax.text(n,.35,'NC',ha='center',fontsize=8,color='#61666E')
    ax.set_ylim(0,12); ax.set_yticks(np.arange(0,13,2)); ax.set_ylabel('Absolute PCE error (pp)')
    ax.legend(loc='upper right',frameon=False,ncol=2)
    style(ax,'b')

def draw_c(ax):
    xx=np.arange(3)
    bp=ax.boxplot(vals,positions=xx,widths=.42,patch_artist=True,whis=(0,100),showfliers=False,medianprops={'color':DARK,'linewidth':1.5})
    for i,c in enumerate(COLORS):
        bp['boxes'][i].set(facecolor=c,alpha=.23,edgecolor=c,linewidth=1.25)
        for k in ('whiskers','caps'):
            for line in bp[k][2*i:2*i+2]: line.set_color(c); line.set_linewidth(1.1)
        ax.scatter(i+np.linspace(-.14,.14,len(vals[i])),vals[i],s=25,c=c,edgecolors='white',linewidths=.35,zorder=3)
        ax.text(i,44.7,'n = %d/20'%ns[i],ha='center',va='top',fontsize=9)
        ax.text(i,41.8,'Pass: %d | Above SQ: %d'%(passes[i],exceeds[i]),ha='center',va='top',fontsize=8)
    ax.axhline(33.16,color=RED,ls='--',lw=1)
    ax.text(2.47,34.0,'33.16%',ha='right',fontsize=8,color=RED)
    ax.set_xticks(xx);ax.set_xticklabels(LABELS)
    ax.set_xlim(-.55,2.55);ax.set_ylim(-1,46);ax.set_yticks([0,10,20,30,40]);ax.set_ylabel('Simulated PCE (%)')
    style(ax,'c')

def save(fig,name):
    for ext in ('pdf','svg','png'):
        fig.savefig(os.path.join(OUT,name+'.'+ext),dpi=1200 if ext=='png' else 300)
    fig.savefig(os.path.join(OUT,name+'_preview.png'),dpi=160)
    plt.close(fig)

def main():
    if not os.path.isdir(OUT): os.makedirs(OUT)
    # A and B full-width, C centered below: rank labels remain readable.
    fig=plt.figure(figsize=(7.4,7.65))
    draw_a(fig.add_axes([.13,.685,.84,.23]))
    draw_b(fig.add_axes([.13,.385,.84,.23]))
    draw_c(fig.add_axes([.20,.075,.70,.235]))
    save(fig,'Fig6_ABC_Combined')
    for f,name,size,rect in [
        (draw_a,'Fig6a_Run27_Predicted_vs_SCAPS',(7.4,3.15),[.13,.19,.84,.61]),
        (draw_b,'Fig6b_Run27_Absolute_Error',(7.4,2.85),[.13,.20,.84,.68]),
        (draw_c,'Fig6c_Run31_Controls_Comparison',(5.55,3.45),[.15,.15,.81,.76])]:
        fig=plt.figure(figsize=size);f(fig.add_axes(rect));save(fig,name)
    print('Font:',FONT)
    print('Run27: %d successful, %d above SQ'%(valid.sum(),above.sum()))
    print('Run31 successful:',ns,'Pass:',passes,'Above SQ:',exceeds)
    print('Run31 mean PCE:',[float(np.mean(v)) for v in vals])
    print('Done:',OUT)

if __name__=='__main__':
    main()
