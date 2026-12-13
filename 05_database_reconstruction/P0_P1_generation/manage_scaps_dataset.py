# -*- coding: utf-8 -*-
"""Python 3.7+, standard library only. Audit outputs, build CSVs and resume scripts.
Does not launch SCAPS, delete results or replace existing IV/TXT files.
"""
import argparse,csv,collections,math,hashlib
from pathlib import Path
from collect_scaps_results import audit

def table(path, rows, fields=None):
    fields=fields or list(dict.fromkeys(k for r in rows for k in r))
    if not fields: fields=['Status']
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def commands(run,v):
    tag='V'+str(int(round(v*10)));stem=run+'_'+tag
    return ['clear simulations','load definitionfile '+run+'.def','action iv.startV 0','action iv.stopV '+str(v),'action iv.increment 0.02','action iv.stopafterVoc 1','action iv.checkaction 1','action cv.checkaction 0','action cf.checkaction 0','action qe.checkaction 0','calculate singleshot','save results.iv '+stem+'.iv','get characteristics.voc xvalue','get characteristics.jsc yvalue','get characteristics.ff zvalue','get characteristics.eta uvalue','save scriptvariables '+stem+'.txt','']

def scripts(folder, prefix, jobs, v):
    folder.mkdir(parents=True,exist_ok=True);children=[]
    for i in range(0,len(jobs),20):
        name=prefix+'_%03d.script'%(i//20+1);children.append(name)
        (folder/name).write_bytes(('\r\n'.join(c for run in jobs[i:i+20] for c in commands(run,v))+'\r\n').encode('ascii'))
    master=folder/(prefix+'_master.script')
    # Do not leave a stale executable master when no jobs remain.
    master.write_bytes(('\r\n'.join('run script '+n for n in children)+'\r\n').encode('ascii') if children else b'// No pending jobs.\r\n')
    return master

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('results_dir',type=Path);ap.add_argument('--manifest',type=Path,default=Path(__file__).resolve().parent/'Rebuild_outputs'/'Simulation_manifest.csv');ap.add_argument('--out',type=Path,default=Path('Dataset_reports'));ap.add_argument('--script-dir',type=Path);ap.add_argument('--def-dir',type=Path,help='Optional check of the installed DEF bytes before making scripts')
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True);sc=a.script_dir or a.out/'script'
    if not a.results_dir.is_dir():ap.error('Results directory does not exist')
    with a.manifest.open(encoding='utf-8-sig',newline='') as f:manifest=list(csv.DictReader(f))
    runs={r['Run_ID']:r for r in manifest};assert len(runs)==len(manifest),'Duplicate run IDs'
    if a.def_dir:
        for r in manifest:
            p=a.def_dir/r['DEF_File'];assert p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==r['DEF_SHA256'],'Missing or changed DEF: '+str(p)
    auditrows=[];found={};pending=[];manual=[]
    for run,r in runs.items():
        for tag in ('V12','V15'):
            stem=run+'_'+tag;iv=a.results_dir/(stem+'.iv');txt=a.results_dir/(stem+'.txt');both=iv.is_file() and txt.is_file();either=iv.is_file() or txt.is_file()
            if tag=='V15' and not either:continue
            d=dict(r,Output_ID=stem,IV_file=iv.name,TXT_file=txt.name,Nominal_V2=int(tag[1:])/10.,SCAPS_Status='Missing_output',Notes='Missing IV or TXT')
            for k in ('SCAPS_Voc','SCAPS_Jsc','SCAPS_FF','SCAPS_PCE','Actual_Vmax','J0_bracketed'):d[k]=''
            if both:
                try:
                    d.update(audit(iv,txt));d['Actual_step_V']=(d['Actual_Vmax']-d['Actual_Vmin'])/(d['N_JV_points']-1)
                    if tag=='V12' and abs(d['Actual_step_V']-.02)>1e-6:
                        d['SCAPS_Status']='Result_review_required';d['Notes']+='; Unexpected_V12_step'
                    d['Delta_PCE_minus_SQ_pp']=d['SCAPS_PCE']-float(r['Original_SQ_reference_pct']);d['Voc_ge_Eg']=d['SCAPS_Voc']>=float(r['Abs_Eg_eV']);d['PCE_above_SQ']=d['Delta_PCE_minus_SQ_pp']>1e-9;d['Physical_screen_pass']=not (d['Voc_ge_Eg'] or d['PCE_above_SQ'])
                    d['Radiative_output_check']='Zero_as_expected' if r['Mode']=='P0' and d['Max_radiative_current_mA_cm2']==0 else ('Nonzero_as_expected' if r['Mode']=='P1' and d['Max_radiative_current_mA_cm2']>0 else 'Review')
                    if r['Mode']=='P0' and d['Max_radiative_current_mA_cm2']!=0:d['SCAPS_Status']='Result_review_required';d['Notes']+='; Unexpected_P0_radiative'
                except (ValueError,IndexError,ZeroDivisionError,KeyError) as e:d.update(SCAPS_Status='Parse_or_consistency_error',Notes=str(e))
            if tag=='V12' and not either:pending.append(run)
            if either and (not both or d['SCAPS_Status']=='Parse_or_consistency_error'):manual.append(dict(Output_ID=stem,Reason=d['Notes'],Action='Inspect and archive existing files before rerun'))
            auditrows.append(d);found[(run,tag)]=d
    selected=[];review=[];pairs=[];byid=collections.defaultdict(dict)
    for run,r in runs.items():byid[r['Master_Row_ID']][r['Mode']]=run
    def passed(x):return x and x['SCAPS_Status']=='Result_audit_pass'
    for rid,g in sorted(byid.items()):
        assert set(g)=={'P0','P1'};u=[g['P0'],g['P1']];v12=[found.get((run,'V12')) for run in u];v15=[found.get((run,'V15')) for run in u];chosen=None;state='Pending_V12_or_manual_review'
        if all(passed(x) for x in v12):chosen=v12;state='Selected_V12'
        elif all(passed(x) for x in v15):
            if abs(v15[0]['Actual_step_V']-v15[1]['Actual_step_V'])<1e-6:chosen=v15;state='Selected_V15'
            else:state='V15_grid_mismatch'
        elif all(x and x['SCAPS_Status'] in ('Result_audit_pass','Result_review_required') for x in v12) and any(x and 'No_J0_bracket' in x['Notes'] for x in v12):
            state='Needs_V15_pair_review'
            for run,x in zip(u,v15):
                if x is None:review.append(run)
                elif not passed(x):manual.append(dict(Output_ID=run+'_V15',Reason=x['Notes'],Action='Inspect; may require wider scan or rerun both at same grid'))
        q=dict(Master_Row_ID=rid,Abs_Family=runs[u[0]]['Abs_Family'],Abs_Material_ID=runs[u[0]]['Abs_Material_ID'],Pair_status=state,Original_PCE=runs[u[0]]['Original_PCE'])
        if chosen:
            # Both labels from same scan and both pass numerical audit; physical check stays separate.
            p0,p1=chosen;q.update(P0_PCE=p0['SCAPS_PCE'],P1_PCE=p1['SCAPS_PCE'],Delta_PCE_pp=p1['SCAPS_PCE']-p0['SCAPS_PCE'],Pair_physical_screen_pass=all(x['Physical_screen_pass'] for x in chosen),P0_abs_PCE_error_pp=abs(p0['SCAPS_PCE']-float(p0['Original_PCE'])))
            for x in chosen:selected.append(dict(x,Pair_status=state,Pair_physical_screen_pass=q['Pair_physical_screen_pass']))
        pairs.append(q)
    table(a.out/'All_runs_audit.csv',auditrows);table(a.out/'Pair_progress.csv',pairs);table(a.out/'Selected_pairs.csv',selected,fields=list(dict.fromkeys(k for r in selected for k in r)) if selected else list(manifest[0]));table(a.out/'P0_dataset.csv',[r for r in selected if r['Mode']=='P0'],fields=list(dict.fromkeys(k for r in selected for k in r)) if selected else list(manifest[0]));table(a.out/'P1_dataset.csv',[r for r in selected if r['Mode']=='P1'],fields=list(dict.fromkeys(k for r in selected for k in r)) if selected else list(manifest[0]));table(a.out/'Manual_review.csv',manual,['Output_ID','Reason','Action']);
    p=scripts(sc,'S08_1180_pending',pending,1.2);v=scripts(sc,'S08_1180_review',review,1.5)
    # Test nested execution on the first two pending runs using distinct child scripts; refresh after test.
    smoke=[]
    for i,run in enumerate(pending[:2],1):
        n='S08_1180_smoke_%02d.script'%i;smoke.append(n);(sc/n).write_bytes(('\r\n'.join(commands(run,1.2))+'\r\n').encode('ascii'))
    (sc/'S08_1180_smoke_master.script').write_bytes(('\r\n'.join('run script '+n for n in smoke)+'\r\n').encode('ascii') if smoke else b'// No pending jobs.\r\n')
    print('Expected configurations:',len(byid),'expected V12 runs:',len(manifest),'pending V12:',len(pending),'pending V15:',len(review),'selected pairs:',len(selected)//2,'manual review entries:',len(manual));print('Pair states:',dict(collections.Counter(x['Pair_status'] for x in pairs)));print('Reports:',a.out,'Scripts:',sc)
if __name__=='__main__':main()
