#!/usr/bin/env python3
"""Generate audited P0/P1/P2H from the frozen server DEF; standard library only."""
import argparse, csv, difflib, hashlib, math, re, shutil, zipfile
from pathlib import Path

EXPECTED='31ca8e8c4db3f04d3ce43404b7de8519d2d88195f2d6c19fce8ce79a37dff609'

def sha(b): return hashlib.sha256(b).hexdigest()
def check(ok,msg):
    if not ok: raise ValueError(msg)
def one(s,key):
    m=list(re.finditer(r'(?m)^'+re.escape(key)+r'\s*:[ \t]*([^\r\n]*)',s))
    check(len(m)==1,f'{key}: expected one occurrence, found {len(m)}')
    return m[0].group(1)
def val(s,k): return float(one(s,k).split()[0])
def eq(s,k,v): check(math.isclose(val(s,k),v,rel_tol=1e-6,abs_tol=0),f'{k}: expected {v}, found {val(s,k)}')
def split(s):
    b=re.split(r'(?m)(?=^layer\r?$)',s)
    check(len(b)==5,'Expected exactly four layer blocks')
    return b

def replace(s,k,indices,target,floor=False):
    pattern=r'(?m)^('+re.escape(k)+r'[ \t]*:[ \t]*)([^\r\n]*)'
    hits=list(re.finditer(pattern,s)); check(len(hits)==1,f'Nonunique field {k}')
    m=hits[0]; spans=list(re.finditer(r'\S+',m[2])); body=m[2]
    for i in sorted(indices,reverse=True):
        t=spans[i]; old=float(t.group()); new=max(old,target) if floor else target
        if new!=old: body=body[:t.start()]+f'{new:.6e}'+body[t.end():]
    return s[:m.start(2)]+body+s[m.end(2):]

def csvwrite(p,header,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f); w.writerow(header); w.writerows(rows)

def run(src,out,expected):
    raw=src.read_bytes(); check(sha(raw)==expected,'Source SHA256 mismatch; do not bypass on server')
    s=raw.decode('latin1'); blocks=split(s)
    names=[one(b,'name').strip() for b in blocks[1:]]
    check(names==['BCP','ICBA','CsSnI3-PTM','PEDOT-PSS'],str(names))
    # SI-valued baseline fields, in layer order; exact active endpoints checked for graded fields.
    keys=['d','Eg','chi','eps','Nc','Nv','v_th_n','v_th_p','mu_n','mu_p','Na(uniform)','Nd(uniform)','Nt(uniform)','sigma_n','sigma_p','Et','K_rad','c_n_auger','c_p_auger']
    expected_rows=[
        [1e-8,3.5,3.8,10,2.2e24,1.8e25,1e5,1e5,.11,.11,0,1e24,1e20,1e-19,1e-19,.6,0,0,0],
        [5e-8,2,3.6,9,2.2e24,1.8e25,1e5,1e5,2e-5,2e-5,0,6e23,1e21,1e-19,1e-19,.6,0,0,0],
        [3e-7,1.31,3.61,29,1e24,1e25,1e5,1e5,7.63e-4,5.91e-4,1e23,0,3.165e21,1e-19,1e-19,.4,0,0,0],
        [5e-8,1.3,3.6,3.5,2.2e24,1.8e25,1e5,1e5,4.5e-6,4.5e-6,5e25,0,1e20,1e-19,1e-19,.6,0,0,0]]
    factors=[1e9,1,1,1,1e-6,1e-6,100,100,1e4,1e4,1e-6,1e-6,1e-6,1e4,1e4,1,1e6,1e12,1e12]
    units=['nm','eV','eV','1','cm^-3','cm^-3','cm/s','cm/s','cm^2/V/s','cm^2/V/s','cm^-3','cm^-3','cm^-3','cm^2','cm^2','eV','cm^3/s','cm^6/s','cm^6/s']
    evidence=[]; material=[]
    for i,(b,vs) in enumerate(zip(blocks[1:],expected_rows)):
        bulk=b.split('interface properties')[0].split('front contact')[0]
        check(bulk.count('srhrecombination')==1,'Bulk defect count'); check(one(bulk,'type').startswith('neutral'),'Bulk defect type')
        check(one(bulk,'energy distribution').strip()=='single','Bulk distribution'); eq(bulk,'Reference for defect energy',0)
        for k,v,f,u in zip(keys,vs,factors,units):
            eq(bulk,k,v)
            if k in keys[1:13]+keys[16:]:
                tokens=one(bulk,k).split(); check(all(math.isclose(float(tokens[j]),v,rel_tol=1e-6,abs_tol=0) for j in (0,5,6)),f'{names[i]} {k} endpoints')
            source='Prabhu 2026 Table 1 (simulation input)'
            note='Supplementary literature parameter, not Ye measurement.'
            if k=='d': note='Thickness proxy; Ye Fig. 4b has SEM scale but no explicit layer thickness in extracted text. 300 nm absorber is not a Ye measurement; SEM suggests a thicker film.'
            if i==2 and k in ('Eg','chi','eps','mu_n','mu_p','Nt(uniform)'):
                source={'Eg':'Ye 2021 Fig. 1a / SI Note 3','chi':'Ye 2021 SI Note 3: CBM=-3.61 eV','eps':'Ye 2021 SI Note 5: approximately 29','mu_n':'Ye 2021 main text SCLC','mu_p':'Ye 2021 main text SCLC','Nt(uniform)':'Ye 2021 SCLC trap densities 3.18e15 and 3.15e15 cm^-3'}[k]
                note='Arithmetic mean mapped to one neutral SRH defect; assumption, not measured total Nt.' if k=='Nt(uniform)' else 'Ye-derived value; chi is negative CBM relative to vacuum.'
            if k in ('K_rad','c_n_auger','c_p_auger'): source='P0 protocol / inherited baseline'; note='Zero in baseline, not measured by Ye.'
            evidence.append([names[i],k,v*f,u,source,note]); material.append([names[i],k,v*f,u])
    for idx,sig,ref,et in [(2,1e-22,4,.17),(3,1e-20,3,.20)]:
        it=blocks[idx].split('interface properties',1)[1]; check(it.count('interface recombination')==1,'Interface count')
        check(one(it,'type').strip()=='acceptor','Interface type'); check(one(it,'energy distribution').strip()=='single','Interface distribution')
        for key in ('sigma_nleft','sigma_nright','sigma_pleft','sigma_pright'): eq(it,key,sig)
        eq(it,'Reference for defect energy',ref); eq(it,'Et',et); eq(it,'N',6e15)
        for k,v,u in [('sigma_n',sig*1e4,'cm^2'),('sigma_p',sig*1e4,'cm^2'),('Et',et,'eV'),('N',6e11,'cm^-2'),('type','acceptor',''),('reference',ref,'SCAPS code')]:
            evidence.append([one(it,'interfacename'),k,v,u,'Prabhu 2026 Table 2','ETL reference interpreted as below lowest EC; paper says above; author DEF unavailable.' if idx==2 and k in ('reference','Et') else 'Supplementary simulation parameter.'])
    check(s.count('\ninterface recombination')==2,'Unexpected extra interface defects')
    eq(blocks[0],'Fi_m',4.26); front=blocks[4].split('front contact',1)[1]; eq(front,'Fi_m',4.7)
    eq(front,'filter value',.02); eq(front,'wavelength independent',1); check(one(front,'optical filter').strip()=='reflection','Filter mode')
    for k,v in [('Series resistance',1),('Rs [Ohm.m2]',1.7e-4),('Shunt conductance',1),('Gsh [S/m2]',1.398601),('voltage V applied to',1),('cell reference system',1),('internal Rfront',0),('internal Tfront',1)]: eq(front,k,v)
    check(one(front,'illuminated from').strip()=='right','Light direction')
    for k,v in [('maxiter',3000),('clamp_psi',.2),('clamp_n',.2),('clamp_p',.2)]: eq(blocks[0],k,v)
    for side,b in [('Ag rear',blocks[0]),('ITO effective front',front)]:
        for k in ('Sn','Sp'): evidence.append([side,k,val(b,k)*100,'cm/s','Inherited contact assumption','Not Ye-measured.'])
    evidence.extend([['Ag rear','work function',4.26,'eV','Prabhu Table 7','Optimization-table value, not verified Ye contact.'],['ITO front','work function',4.7,'eV','Supplementary ITO work-function literature; DOI 10.3390/polym15040869','Effective contact, not measured on Ye cell. Explicit ITO model failed; no FTO substitution.'],['Front','reflection',.02,'fraction','Prabhu calibration','Not Ye measured.'],['Device','Rs',1.7,'ohm cm^2','Prabhu calibration','Held fixed; inherited from a calibrated simulation.'],['Device','Rsh',7150,'ohm cm^2','Prabhu calibration','Held fixed; inherited from a calibrated simulation.'],['All layers','absorption model','SCAPS traditional sqrt(hv-Eg)','', 'Inherited model','Not measured optical constants.'],['Device','temperature',300,'K','Study protocol','Set in Action Panel.'],['Device','incident power',1000,'W/m^2','Study protocol','AM1.5G; Neutral=0; set in Action Panel.']])
    a=blocks[3]; d,nc,nv,eg=(val(a,k) for k in ('d','Nc','Nv','Eg'))
    Braw=2*math.pi*299792458*1.380649e-23*300*(eg*1.602176634e-19)**2/((6.62607015e-34*299792458)**3*d*nc*nv)*1e6
    B=float(f'{Braw:.2e}'); check(B==1.46e-11,'Unexpected B')
    p1=blocks.copy(); p1[3]=replace(a,'K_rad',(0,5,6),B*1e-6)
    p2=p1.copy()
    for k,inds in [('Nt(uniform)',(0,5,6)),('Nleft',(0,)),('Nright',(0,))]: p2[3]=replace(p2[3],k,inds,1e22,True)
    for idx in (2,3):
        for k in ('sigma_nleft','sigma_nright','sigma_pleft','sigma_pright'): p2[idx]=replace(p2[idx],k,(0,),1e-19,True)
    # Check every changed line; block-level construction restricts scope.
    variants={'P0':s,'P1':''.join(p1),'P2H':''.join(p2)}
    audit=[]; diffs=[]
    for left,right,num in [('P0','P1',1),('P1','P2H',11)]:
        x,y=variants[left].splitlines(),variants[right].splitlines(); check(len(x)==len(y),'Line count changed')
        ch=[(i+1,u,v) for i,(u,v) in enumerate(zip(x,y)) if u!=v]; check(len(ch)==num,f'{left}->{right}: {len(ch)} changes')
        for i,u,v in ch: audit.append([left,right,i,u.split(':')[0],u,v])
        diffs.extend(difflib.unified_diff(x,y,fromfile=left,tofile=right,lineterm=''))
    check(out.exists()==False,f'Output exists: {out}; use fresh --output directory')
    for sub in ('def','script','audit','data'): (out/sub).mkdir(parents=True,exist_ok=True)
    (out/'data'/src.name).write_bytes(raw); shutil.copy2(__file__,out/'Run67_V2_Prepare.py')
    csvwrite(out/'data/Material_Parameters.csv',['Material','Field','Value','Unit'],material)
    csvwrite(out/'audit/Parameter_Evidence.csv',['Scope','Field','Value','Unit','Source','Limitation'],evidence)
    csvwrite(out/'audit/DEF_Changes.csv',['From','To','Line','Field','Old','New'],audit)
    (out/'audit/DEF_Diff.txt').write_text('\n'.join(diffs)+'\n')
    csvwrite(out/'data/Experimental_Reference.csv',['Source','Voc_V','Jsc_mA_cm2','FF_pct','PCE_pct'],[['Ye 2021 Fig. 4d',.64,21.81,72.1,10.1]])
    csvwrite(out/'data/Protocol.csv',['Mode','B_cm3_s','Nt_cm3','ETL_sigma_cm2','HTL_sigma_cm2'],[['P0',0,3.165e15,1e-18,1e-16],['P1',B,3.165e15,1e-18,1e-16],['P2H',B,1e16,1e-15,1e-15]])
    scripts=[]; manifest=[]
    for mode,t in variants.items():
        stem='R67_V2_Ye2021_'+mode; dest=out/'def'/f'{stem}.def'; dest.write_bytes(t.encode('latin1'))
        script=f'''clear simulations\nload definitionfile {stem}.def\naction iv.startV 0\naction iv.stopV 1.4\naction iv.increment 0.02\naction iv.stopafterVoc 1\naction iv.checkaction 1\naction cv.checkaction 0\naction cf.checkaction 0\naction qe.checkaction 0\ncalculate singleshot\nsave results.iv {stem}.iv\nget characteristics.voc xvalue\nget characteristics.jsc yvalue\nget characteristics.ff zvalue\nget characteristics.eta uvalue\nsave scriptvariables {stem}.txt\n'''
        (out/'script'/f'{stem}.script').write_bytes(script.replace('\n','\r\n').encode('ascii')); scripts.append(script)
        manifest.append([mode,dest.name,sha(dest.read_bytes()),stem+'.iv',stem+'.txt'])
    (out/'script/R67_V2_Ye2021_All.script').write_bytes('\n'.join(scripts).replace('\n','\r\n').encode('ascii'))
    csvwrite(out/'data/Manifest.csv',['Mode','DEF','SHA256','IV','TXT'],manifest)
    (out/'audit/Notes.txt').write_text(f'''Source SHA256: {sha(raw)}\nB raw cm3/s: {Braw:.16g}\nB rounded cm3/s: {B:.3g}\nP0 is byte-identical to source. P0->P1: 1 changed line; P1->P2H: 11 changed lines.\nCandidate reconstruction, not exact experimental reproduction. Thicknesses from Prabhu Table 1, not Ye measured thicknesses. Ye Fig.4b SEM scale suggests absorber about 0.5 um (rough visual estimate); 300 nm retained as agreed literature proxy, discrepancy must be disclosed and preferably checked in a separate SEM-thickness sensitivity model. Prabhu Fig.2 experimental comparison is 13.68%, not the Ye 10.1% target. ITO effective contact and ETL energy-reference interpretation are modeling assumptions. No performance matching.\nSCAPS execution not validated by this generator. Check 300 K, AM1_5G 1 sun.spe, light, Neutral=0, right incidence, 1000 W/m2, Rs/Rsh enabled on Action Panel. Run individual scripts if batch fails; retain failures, never report zero or stale output.\n''',encoding='utf-8')
    files=sorted(p for p in out.rglob('*') if p.is_file()); (out/'SHA256SUMS.txt').write_text(''.join(f'{sha(p.read_bytes())}  {p.relative_to(out).as_posix()}\n' for p in files))
    archive=out.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file(): z.write(p,out.name+'/'+p.relative_to(out).as_posix())
    with zipfile.ZipFile(archive) as z: check(z.testzip() is None,'ZIP failure')
    print('PASS: baseline audit; P0 identical; 1/11 changed lines; ZIP integrity')
    print('B =',B,'cm^3/s; package:',archive); print('SHA256:',sha(archive.read_bytes()))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,default=Path('data/R67_V2_Reference_P0.def')); p.add_argument('--output',type=Path,default=Path('results/Run67_V2_Ye2021_Package')); p.add_argument('--expected-sha256',default=EXPECTED,help='For testing on an explicitly identified alternate copy only'); args=p.parse_args(); run(args.input,args.output,args.expected_sha256)
