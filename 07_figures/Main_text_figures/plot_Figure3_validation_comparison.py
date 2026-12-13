# -*- coding: utf-8 -*-
"""Figure 3: repeated random splits and grouped outer folds, mean +/- sample SD.
Standalone; all five source CSV files are embedded losslessly.
Python 3.7-compatible syntax and legacy pandas/matplotlib interfaces.
"""
from pathlib import Path
import base64
import gzip
import hashlib
import io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'Figure3'
DPI = 1200
WIDTH_MM, HEIGHT_MM = 89.0, 73.0
STEM = 'Fig3_Validation_Comparison_10Seed'
TARGETS = ['Voc', 'Jsc', 'FF', 'PCE']
SEEDS = [0, 7, 21, 42, 77, 100, 123, 2024, 2025, 2026]
COLORS = ['#4C78A8', '#E4A45E', '#398E85']
EDGES = ['#355675', '#B47C3D', '#286A64']

def read(name):
    payload, sha = EMBEDDED_CSV[name]
    raw = gzip.decompress(base64.b64decode(payload))
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError('Embedded CSV checksum mismatch: ' + name)
    print('Embedded CSV:', name)
    return pd.read_csv(io.BytesIO(raw))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def main():
    raw = read('RUN22_ALL_10SEED_METRICS.csv')
    ref = read('RUN22_10SEED_SUMMARY.csv')
    paper = read('RUN22_FINAL_PAPER_SUMMARY.csv')
    a = read('R24_All_Targets_Summary.csv').set_index('Target').loc[TARGETS]
    b = read('Run28_Fixed_R24_Models_Summary.csv').set_index('Target').loc[TARGETS]
    keys = ['Dataset', 'Target', 'Model']
    require(len(raw) == 160 and not raw.duplicated(keys + ['Seed']).any(), 'Unexpected R22 row count or duplicates')
    require(len(ref) == 16 and len(paper) == 16, 'Unexpected R22 summary row count')
    require(np.isfinite(raw['R2'].values).all(), 'Invalid R22 R2')
    for _, g in raw.groupby(keys):
        require(sorted(g['Seed'].tolist()) == SEEDS, 'Missing or unexpected seed')
    calc = raw.groupby(keys)['R2'].agg(['mean', 'std', 'min', 'max']).reset_index()
    audit = calc.merge(ref, on=keys, how='inner')
    require(len(audit) == 16, 'R22 summary key mismatch')
    for k, j in [('mean','R2_Mean'), ('std','R2_Std'), ('min','R2_Min'), ('max','R2_Max')]:
        require(np.allclose(audit[k].values, audit[j].values, atol=1e-10, rtol=0), 'R22 summary mismatch: '+k)
    r = calc[calc.Dataset == 'Combined'].set_index('Target').loc[TARGETS]
    original = paper[paper.Dataset == 'Combined'].set_index('Target').loc[TARGETS]
    require(list(r.Model)==list(original.Model), 'R22 model mismatch')
    require(np.all(original.Rows_Total.values==10011) and np.all(original.Features.values==24), 'Unexpected R22 input protocol')
    require(np.allclose(r['mean'].values, original.R2_Mean.values, atol=1e-10, rtol=0), 'R22 paper mean mismatch')
    require(np.allclose(r['std'].values, original.R2_Std.values, atol=1e-10, rtol=0), 'R22 paper SD mismatch')
    require(list(a.Model)==['CatBoost','CatBoost','RF','LightGBM'], 'Unexpected R24 algorithms')
    require(list(b.Model)==['CatBoost','CatBoost','RandomForest','LightGBM'], 'Unexpected R28 algorithms')
    means = [r['mean'].values, a.Fold_Mean_R2.values, b.R2_mean.values]
    sds = [r['std'].values, a.Fold_Sample_SD_R2.values, b.R2_std.values]
    require(np.isfinite(np.concatenate(means+sds)).all() and np.all(np.concatenate(sds)>=0), 'Invalid plot values')
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ['Times New Roman','Liberation Serif','DejaVu Serif'] if f in available),'DejaVu Serif')
    plt.rcParams.update({
        'font.family': font, 'font.size': 8, 'font.weight': 'bold',
        'axes.labelweight': 'bold', 'axes.titleweight': 'bold', 'axes.labelsize': 9,
        'mathtext.fontset': 'custom', 'mathtext.rm': font+':weight=bold',
        'mathtext.it': font+':style=italic:weight=bold', 'mathtext.bf': font+':weight=bold',
        'mathtext.cal': font+':weight=bold', 'mathtext.sf': font+':weight=bold',
        'mathtext.tt': font+':weight=bold', 'mathtext.default': 'bf',
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.linewidth': .65,
        'axes.unicode_minus': False, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'svg.fonttype': 'path', 'savefig.facecolor': 'white'
    })
    fig = plt.figure(figsize=(WIDTH_MM/25.4, HEIGHT_MM/25.4), facecolor='white')
    ax = fig.add_axes([.14, .19, .835, .70])
    x = np.arange(4)
    w = .245
    err = {'ecolor':'#25292D','elinewidth':.75,'capsize':2.1,'capthick':.75,'zorder':5}
    labels = ['Random split','Absorber-grouped','ETL/HTL-grouped']
    handles = []
    for j in range(3):
        handles.append(ax.bar(x+(j-1)*w, means[j], w*.91, yerr=sds[j], error_kw=err,
                              color=COLORS[j], edgecolor=EDGES[j], linewidth=.4, zorder=3, label=labels[j]))
    ax.set_xlim(-.51,3.51)
    ax.set_ylim(0,1.06)
    ax.set_xticks(x)
    ax.set_xticklabels([r'$\mathit{V}_{\mathrm{OC}}$',r'$\mathit{J}_{\mathrm{SC}}$','FF','PCE'],fontweight='bold')
    ax.set_xlabel('Photovoltaic output',labelpad=5)
    ax.set_ylabel(r'$\mathit{R}^{2}$',labelpad=4)
    ax.yaxis.set_major_locator(MultipleLocator(.2))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.tick_params(axis='both',which='major',direction='in',length=3,width=.65,top=False,right=True,pad=3)
    for tick in ax.get_xticklabels()+ax.get_yticklabels():
        tick.set_fontweight('bold')
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#E1E5E8',linewidth=.45)
    for s in ax.spines.values():
        s.set_color('#25292D')
        s.set_linewidth(.65)
    # Three entries on a single centered line; actual test checked for clipping.
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.54,.98),
               ncol=3, frameon=False, prop={'family':font,'weight':'bold','size':7.0},
               handlelength=1.2, handletextpad=.4, columnspacing=.85, borderaxespad=0)
    OUT.mkdir(exist_ok=True)
    for ext in ['pdf','svg','png']:
        fig.savefig(str(OUT/(STEM+'.'+ext)),dpi=DPI,facecolor='white')
    plt.close(fig)
    data = pd.DataFrame({
        'Target':TARGETS, 'Random_Model':r.Model.values, 'Random_N_Splits':[10]*4,
        'Random_Original_Test_R2':original.Test_R2.values,
        'Random_Mean_R2':means[0], 'Random_SD':sds[0],
        'Absorber_Grouped_Model':a.Model.values, 'Absorber_Grouped_N_Folds':[5]*4,
        'Absorber_Grouped_Pooled_R2':a.Pooled_OOF_R2.values,
        'Absorber_Grouped_Mean_R2':means[1], 'Absorber_Grouped_SD':sds[1],
        'ETL_HTL_Grouped_Model':b.Model.values, 'ETL_HTL_Grouped_N_Folds':[5]*4,
        'ETL_HTL_Grouped_Pooled_R2':b.R2_OOF.values,
        'ETL_HTL_Grouped_Mean_R2':means[2], 'ETL_HTL_Grouped_SD':sds[2]
    })
    with (OUT/'Fig3_Plot_Data_10Seed.csv').open('w', encoding='utf-8-sig', newline='') as f:
        data.to_csv(f,index=False,float_format='%.10f')
    print('R22 all 16 groups: 10 seeds and summary checks PASS')
    for i,t in enumerate(TARGETS):
        print(t, ' | '.join('{:.6f} +/- {:.6f}'.format(means[j][i],sds[j][i]) for j in range(3)))
    print('Font:',font,'| PNG dpi:',DPI,'| Saved:',OUT)

# Original CSV bytes, compressed losslessly and verified at runtime.
EMBEDDED_CSV = {
'RUN22_ALL_10SEED_METRICS.csv': (
    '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'
    'VchX/w8TdqRWaD4AAA=='
    , '9dc1638eba1eb4191cdd343d6c67efc27f15c272fd48a73ed7988a862944e241'
),
'RUN22_10SEED_SUMMARY.csv': (
    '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'
),
'RUN22_FINAL_PAPER_SUMMARY.csv': (
    'H4sIAAAAAAAC/8Wa3Y4cx5GF7/UUfID2oPI/E3slyaaBhQkYotfrO2IsDayBKc6CHMG7b7/fF1k9JGXyengx7K7OrsqMPHHOicj+'
    '/e3j7Ye7x8urh5/u3l7+cvv+H7z54eFfH9785eHx9u358v3t/bvz5d2Hx8vLu9vHX9/ffbi8/p+3949vXt/d/XT5/q9v4t0HX/3w'
    '6vUf3ry6u3339Ob1Ywz5IX+8nK8XX337cbCvvRyPZMz1Bfc4XzLi+sprzCeGxf9PV2JQvODK67u3dz8+3j+8e/Pn9/e/3L7/P572'
    '+P7+xz3ivz7c/fTm5cP7N0/DLv99/+7d3ScX3vzw69u7y3Xu58R9ex/vXt3+7+Xjip+W+7Ss65qehpwjvvm2fPe3cvnT/T9+fvzj'
    'd68uf3348VJK7pfc+3HpnRf1UvOlXY6boxyzp5xrnzOP2VpcPMo66qy1zCPVNfrsXF0zr1nm4s+x6rFiYG1l5NFGGqWV1qcXU259'
    'HcdqPa/aryOPMXPuq82x+OSYw1vy8sjHXLMXHhbjWsmrr8KUCv+nERfT5N9ItbfZW1rMMt/MeviE2Xuaud797mgxyZ56r7Pn5jyL'
    '3859lH7UVGs/Cp/sSTLBtMoo3LWuldI5yVRnaouIHDWvVj5H3cvbtx/uLn96+Bcb/OLTT/7jxeP93e/+/v7u9p8vfibu18/z9dOf'
    '7969ePv0vesW3rwQKi9+Cdh8ePHu4fHFr8DmJhayKrMeRIPwzh2bXBKTJvq9t5pG/8qK18q99b7GGkc/WoQwM76x2dwks96S9w3b'
    '4Eu9DCKTGNx2aFJJk6dUgTHbdf9GX4tIjsY+szP7agMppbU0UptH6XVfTbnkwa75YWkMODH5/e3jdw8PpPp/fvgaJtMNG1zy7HwL'
    'bLFp3DKNCU5GzsU1paNuPE6v84BElDZuiUNfhC2x3par6xmsuLGfeTHPuQE+Rkq1NSIyV+NNBG22nPgyeForwFTJgTkAbA6QDGOb'
    'JzkxchNNPMcrB/dKZZA9pRLnADbPGZX7DWJcWWa64TNiktIEcq3GzFhicoPclQmqGTVWr6NzK5bKo54RfqMt8ngmdmKcYKmDdbLN'
    'JN7sM8cw1s08Y50EOOJ4DJZXWBgbAx4TMYNfama/07EjmwgZKPYvyQt0udZAJfcyQ0dJmw0K/0jv2t1QAmMgewNz2SekASZzbAp7'
    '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'
    , '95ecfe24d1cc9c96f4bebd537941638ad03361bd411bee09bce99d965c888c36'
),
'R24_All_Targets_Summary.csv': (
    'H4sIAAAAAAAC/32SzU7cQAzH7zxFj600ijwfHnuOsGVRKwIoS+EYDZsRRArJNgni4XroI/UV6tmlCytVm8No/PEf+2fnz6/fZ8Mw'
    'T/MYN/XiW305vKZRHbh+bDYHrir9fEnTnJoPvrvYtY1aDl1Tlyn2dWV2xio+b7pUr75mTzk0qVNX9enDNIwPaZzkXg2vk7oZhi6J'
    '8vT83/X6epkVb1ZVrs5VdXWhVkmq3saHLtkc3t/qMs7rJ7HHxzSr2zG2fds/qm1XH8rdt/NT2+8d9WqT4vgs7ZapaWN/AoXXjsh7'
    '7a2CggHROU/ISgPA7pAcHyCnhZxjwDgQBVi1iLMMZJoVYU7VWsIQAnoG61EMMppdYLRGDG1dMDp461QV+2Z4Xs1xTp8+l7c6BEtf'
    'lDNvEth+QvWS1N2wVsKaxjZ2Z7GL/To196l9fNpWlZYtEPjg2GYYZA7ISLSLWAqeHB7AkEVirZk4d0vaMsrp/gPjCsukdUDkkIUY'
    'rDwhRMoXqA2zAwzHYXaSPcz36TgMeakmJckIjCUOPkiVXBxD4GBsoMPNICCB8Y63o5dUAx6NV9XyHYMK8Xlm46TZLAETyHomiRfO'
    'kLGyFTrKIZoDjuXyOAbJiI31Dk7yvK1D8Lt+WZOTCRp59WAnhI6d7C6jggFZHUtX6jK/eXFWvsPYwmoPhBrCViibDJ6Nxrwta4P2'
    '2mhzdCeszUeWm8X58R+MIGgwjHjyFz5ihZQ7BAAA'
    , 'd16e4df9241b4cd30ca1010274757b0ddfcb45e59a830943cb3e3d9d96b04645'
),
'Run28_Fixed_R24_Models_Summary.csv': (
    'H4sIAAAAAAAC/1WQS2sCUQyF9/6Wy5D3Y1lFC6VisaVbkSq2UB3Q+f80M7rpKveGJN8552N/PR2Htu4Px9+2pd1ms2rb9ftyeqyf'
    '7rX65+P+MtbbcGjV2l1mn/1XW+yHed/fhgadM1hEsHNaQHC1kMkNIkMtiDyjepCJYWxACIHpOq4SEmNkjWOQyzSG4SxprmBIyg0B'
    'EGcvt/9Q9Egk4iRFT2vegUKEuAlFalKTTlJCSFCNkTKntagvCEiw1uColUASAERMWTHlAVyV+/3l0J9X/fU4MeucBqqTO2W5GKV1'
    'EmYZUABJBykdaGTsjqaR5XdcVC6/lMLGYu5jREVVsrTSVgm42gP7tli215/T9/A8X9/DBWIQAueilqlAQUIpIqtZ484kXJjqYJ0n'
    'sinXYIGKP0pHxTvm6qzKEgUp8UL04P0Bqi98bgcCAAA='
    , '239c235ac0f074f01205e9b3463f3d0533adf15b5e8b47897c8d9012fb5b7514'
),
}

if __name__ == '__main__':
    main()
