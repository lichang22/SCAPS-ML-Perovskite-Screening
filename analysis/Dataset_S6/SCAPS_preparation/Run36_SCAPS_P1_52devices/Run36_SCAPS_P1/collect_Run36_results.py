# -*- coding: utf-8 -*-
"""SCAPS Run36 output audit, Python 3.7+, standard library only."""
import argparse, csv, hashlib, collections, math
from pathlib import Path
from scaps_iv_parser import audit
ROOT = Path(__file__).resolve().parent

def table(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r)) or ['Run_ID']
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('results_dir', type=Path)
    ap.add_argument('--def-dir', type=Path, default=ROOT/'def')
    ap.add_argument('--out', type=Path, default=ROOT/'Run36_audit')
    a = ap.parse_args()
    if not a.results_dir.is_dir(): ap.error('Results directory not found')
    if a.out.exists(): ap.error('Output directory already exists; use a new --out path')
    with (ROOT/'Run36_Simulation_manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        manifest = list(csv.DictReader(f))
    assert len(manifest)==52 and len(set(r['Run_ID'] for r in manifest))==52
    for r in manifest:
        p = a.def_dir/r['DEF_File']
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=r['DEF_SHA256']:
            ap.error('Missing or modified DEF: '+str(p))
    a.out.mkdir(parents=True)
    allrows=[];selected=[];review=[];missing=[]
    for r in manifest:
        candidates=[]
        for tag in ('V12','V15','V16'):
            stem=r['Run_ID']+'_'+tag; iv=a.results_dir/(stem+'.iv');txt=a.results_dir/(stem+'.txt')
            if tag!='V12' and not (iv.exists() or txt.exists()): continue
            d=dict(r,Output_ID=stem,IV_file=iv.name,TXT_file=txt.name,Nominal_V2=int(tag[1:])/10.,SCAPS_Status='Missing_output',Notes='Missing IV or TXT')
            if iv.is_file() and txt.is_file():
                try:
                    d.update(audit(iv,txt))
                    d['Illuminated']='Calculation under illumination' in iv.read_bytes().decode('latin1')
                    d['Actual_step_V']=(d['Actual_Vmax']-d['Actual_Vmin'])/(d['N_JV_points']-1)
                    extra=[]
                    if not d['Illuminated']:extra.append('Not_illuminated')
                    if abs(d['Actual_step_V']-0.02)>1e-6:extra.append('Unexpected_voltage_step')
                    if d['Actual_Vmax']>d['Nominal_V2']+1e-6:extra.append('Unexpected_scan_endpoint')
                    if d['Max_radiative_current_mA_cm2']<=0:extra.append('Radiative_output_zero_review')
                    if d['Max_Auger_current_mA_cm2']!=0:extra.append('Unexpected_Auger_output')
                    if extra:
                        d['SCAPS_Status']='Result_review_required';d['Notes']='; '.join([d['Notes']]+extra).strip('; ')
                    d['Delta_PCE_minus_SQ_pp']=d['SCAPS_PCE']-float(r['SQ_PCE_Table1_pct'])
                    d['Voc_ge_Eg']=d['SCAPS_Voc']>=float(r['Abs_Eg_eV'])
                    d['PCE_above_SQ']=d['Delta_PCE_minus_SQ_pp']>1e-9
                    d['Physical_screen_pass']=not(d['Voc_ge_Eg'] or d['PCE_above_SQ'])
                except (ValueError, IndexError, ZeroDivisionError, KeyError) as e:
                    d.update(SCAPS_Status='Parse_or_consistency_error',Notes=str(e))
            allrows.append(d);candidates.append(d)
        passed=[d for d in candidates if d['SCAPS_Status']=='Result_audit_pass']
        # Prefer original V12; otherwise take earliest audited extended scan.
        if passed:
            best=dict(passed[0]);best['Selected_scan']=best['Output_ID'].rsplit('_',1)[1];selected.append(best)
        else:
            first=candidates[0]
            if first['SCAPS_Status']=='Missing_output':missing.append(first)
            review.append(dict(Run_ID=r['Run_ID'],Candidate_ID=r['Candidate_ID'],Group_membership=r['Group_membership'],Status=candidates[-1]['SCAPS_Status'],Reason=candidates[-1]['Notes']))
    table(a.out/'Run36_All_outputs_audit.csv',allrows)
    table(a.out/'Run36_Selected_results.csv',selected)
    table(a.out/'Run36_Pending_review.csv',review)
    print('Expected:',len(manifest),'Audited results selected:',len(selected),'Pending/review:',len(review))
    print(dict(collections.Counter(d['SCAPS_Status'] for d in allrows)))
    print('Saved:',a.out)
if __name__=='__main__':main()
