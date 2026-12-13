# -*- coding: utf-8 -*-
r"""Read SCAPS 3.3.07 scripted IV/TXT pairs; Python 3.7+, standard library only.
Usage: python collect_scaps_results.py "D:\path\results" --out audit.csv
Optional --manifest Simulation_manifest.csv includes expected V12 runs and missing records.
Never changes simulation output files. V12/V15 are separate records.
"""
import argparse, csv, math, re
from pathlib import Path

NUM = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
def get(s, pattern):
    m = re.search(pattern, s, re.M)
    if not m:
        raise ValueError('Missing field: ' + pattern)
    return m.group(1).strip()
def read(p):
    return p.read_bytes().decode('latin1')
def audit(iv, txt):
    s, t = read(iv), read(txt)
    def num(k, body, sep):
        return float(get(body, r'^\s*'+re.escape(k)+sep+'('+NUM+r')'))
    d = {}
    d['DEF_File_Actual'] = get(s, r'^problem definition file\s*:\s*([^\r\n]+)').replace('\\','/').split('/')[-1]
    expected = re.sub(r'_V\d+$','',iv.stem)+'.def'
    if d['DEF_File_Actual'].lower() != expected.lower():
        raise ValueError('DEF filename mismatch')
    d['Temperature_K'] = num('Temperature',s,r'\s+')
    d['Incident_power_mW_cm2'] = num('Incident power on solar cell structure',s,r'\s+')
    d['Spectrum_AM15G'] = 'AM1_5G 1 sun.spe' in s
    header = re.search(r'^\s*v\(V\)\s+jtot\(mA/cm2\)[^\r\n]*',s,re.M)
    if not header:
        raise ValueError('Missing JV header')
    parts=s[header.end():].split('solar cell parameters deduced from calculated IV-curve:',1)
    if len(parts)!=2:
        raise ValueError('Missing IV summary')
    pts=[]
    for line in parts[0].splitlines():
        fields=line.split()
        if not fields:
            continue
        if len(fields)!=11:
            raise ValueError('Unexpected IV data row')
        pts.append([float(a) for a in fields])
    if len(pts)<2 or not all(math.isfinite(x) for r in pts for x in r):
        raise ValueError('Invalid IV data')
    if not all(b[0]>a[0] for a,b in zip(pts,pts[1:])):
        raise ValueError('Non-increasing voltage grid')
    for key,ivkey,txtkey,tol in [('Voc','Voc','xvalue',2e-6),('Jsc','Jsc','yvalue',6e-6),('FF','FF','zvalue',6e-5),('PCE','eta','uvalue',6e-5)]:
        val=num(ivkey,parts[1],r'\s*=\s*')
        other=num(txtkey,t,r'\s+')
        d['SCAPS_'+key]=val
        d['TXT_'+key]=other
        if not math.isfinite(val) or not math.isfinite(other) or abs(val-other)>tol:
            raise ValueError('IV/TXT mismatch: '+key)
    d['N_JV_points']=len(pts)
    d['Actual_Vmin']=pts[0][0]
    d['Actual_Vmax']=pts[-1][0]
    d['J_at_Vmax']=pts[-1][1]
    d['J0_bracketed']=any(a[1]<=0<=b[1] for a,b in zip(pts,pts[1:]))
    d['V_MPP']=num('V_MPP',parts[1],r'\s*=\s*')
    d['J_MPP']=num('J_MPP',parts[1],r'\s*=\s*')
    d['MPP_inside_grid']=pts[0][0]<=d['V_MPP']<=pts[-1][0]
    d['Jsc_from_grid']=-pts[0][1] if abs(pts[0][0])<1e-9 else ''
    d['Grid_Pmax_mW_cm2']=max(-r[0]*r[1] for r in pts)
    d['Max_radiative_current_mA_cm2']=max(abs(r[9]) for r in pts)
    d['Max_Auger_current_mA_cm2']=max(abs(r[10]) for r in pts)
    d['PCE_identity_residual_pp']=d['SCAPS_PCE']-d['SCAPS_Voc']*d['SCAPS_Jsc']*d['SCAPS_FF']/d['Incident_power_mW_cm2']
    flags=[]
    if not d['J0_bracketed']: flags.append('No_J0_bracket')
    if not d['MPP_inside_grid']: flags.append('MPP_outside_grid')
    if abs(d['Temperature_K']-300)>0.01 or abs(d['Incident_power_mW_cm2']-100)>0.01 or not d['Spectrum_AM15G']: flags.append('Working_conditions_mismatch')
    if d['Jsc_from_grid']=='' or abs(d['Jsc_from_grid']-d['SCAPS_Jsc'])>1e-5: flags.append('Jsc_grid_mismatch')
    if abs(d['PCE_identity_residual_pp'])>0.001: flags.append('PCE_identity_mismatch')
    if not (d['SCAPS_Voc']>0 and d['SCAPS_Jsc']>0 and 0<=d['SCAPS_FF']<=100 and d['SCAPS_PCE']>=0): flags.append('Unusual_PV_metrics')
    if d['J0_bracketed'] and not pts[0][0]<=d['SCAPS_Voc']<=pts[-1][0]: flags.append('Voc_outside_grid')
    d['SCAPS_Status']='Result_review_required' if flags else 'Result_audit_pass'
    d['Notes']='; '.join(flags)
    return d
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('results_dir',type=Path)
    ap.add_argument('--out',type=Path,default=Path('SCAPS_output_audit.csv'))
    ap.add_argument('--manifest',type=Path)
    a=ap.parse_args()
    if not a.results_dir.is_dir(): ap.error('Results directory not found')
    found={x.stem for x in a.results_dir.glob('S08*.iv')}|{x.stem for x in a.results_dir.glob('S08*.txt')}
    manifest={}
    if a.manifest:
        with a.manifest.open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                manifest[Path(r['IV_file']).stem]=r
        found |= set(manifest)
    rows=[]
    for stem in sorted(found):
        iv=a.results_dir/(stem+'.iv'); txt=a.results_dir/(stem+'.txt')
        key=re.sub(r'_V\d+$','_V12',stem)
        r=dict(manifest.get(stem,manifest.get(key,{})))
        # Never inherit previous output labels or status from the manifest.
        for k in ['SCAPS_Voc','SCAPS_Jsc','SCAPS_FF','SCAPS_PCE','Actual_Vmax','J0_bracketed','Notes']:
            r[k]=''
        r.update(Output_ID=stem,IV_file=iv.name,TXT_file=txt.name)
        m=re.search(r'_V(\d+)$',stem)
        r['Nominal_V2']=float(m[1])/10 if m else ''
        r['SCAPS_Status']='Missing_output'
        r['Notes']=''
        if iv.is_file() and txt.is_file():
            try: r.update(audit(iv,txt))
            except (ValueError,IndexError,ZeroDivisionError) as e:
                r.update(SCAPS_Status='Parse_or_consistency_error',Notes=str(e))
        else:
            r['Notes']='Missing IV or TXT; not proof of non-convergence'
        rows.append(r)
    if not rows: ap.error('No matching S08 output files')
    fields=list(dict.fromkeys(k for r in rows for k in r))
    if a.out.exists(): ap.error('Output exists; choose a new --out filename')
    with a.out.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    from collections import Counter
    print(dict(Counter(r['SCAPS_Status'] for r in rows)))
    print('Saved:',a.out)
if __name__=='__main__': main()
