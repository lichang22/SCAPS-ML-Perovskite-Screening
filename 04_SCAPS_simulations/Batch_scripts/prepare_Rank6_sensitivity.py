# -*- coding: utf-8 -*-
"""Step 8.1: reproduce eight Rank 6 sensitivity cases. Python 3.7+, stdlib only."""
import base64
import csv
import gzip
import hashlib
import math
import re
from pathlib import Path

ORIGINAL_SHA256 = '9bb8c2f853e78c32f90b5f0a39e087addcefeb40d356ed362cb82765c3f45822'
ORIGINAL_B64 = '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'
CASES = [
    ('A01', 'Baseline', 0.0, 1e19, 1e-19),
    ('B01', 'Radiative only', 3.6e-11, 1e19, 1e-19),
    ('C01', 'Doping at Nv only', 0.0, 1e18, 1e-19),
    ('C02', 'Doping at 0.1 Nv only', 0.0, 1e17, 1e-19),
    ('D01', 'Radiative plus doping at Nv', 3.6e-11, 1e18, 1e-19),
    ('D02', 'Radiative plus doping at 0.1 Nv', 3.6e-11, 1e17, 1e-19),
    ('E01', 'D02 plus interface sensitivity 1', 3.6e-11, 1e17, 1e-17),
    ('E02', 'D02 plus interface sensitivity 2', 3.6e-11, 1e17, 1e-15),
]

def field(line, key):
    return line.split(':', 1)[0].strip() == key

def number(line):
    return float(line.split(':', 1)[1].split()[0])

def patch_uniform(line, val):
    # SCAPS stores SI, with repeated active and endpoint fields (0, 5, 6).
    # Preserve defaults, grading flags, units and whitespace.
    start, rest = line.split(':', 1)
    tokens = list(re.finditer(r'\S+', rest))
    assert len(tokens) >= 10
    for i in (6, 5, 0):
        t = tokens[i]
        rest = rest[:t.start()] + ('%.6e' % val) + rest[t.end():]
    return start + ':' + rest

def patch_scalar(line, val):
    start, rest = line.split(':', 1)
    t = re.search(r'\S+', rest)
    return start + ':' + rest[:t.start()] + ('%.3e' % val) + rest[t.end():]

def parse(lines):
    layer = None
    interface = None
    vals = {}
    for i, line in enumerate(lines):
        if line.strip() == 'layer':
            layer = None
            interface = None
        if line.startswith('name :'):
            layer = line.split(':',1)[1].strip()
        if line.startswith('interfacename :'):
            interface = line.split(':',1)[1].strip()
        if layer == 'CsSnI3' and interface is None:
            for k in ('K_rad', 'Na(uniform)', 'Nd(uniform)', 'Nc', 'Nv', 'Eg', 'd'):
                if field(line,k): vals[k] = (i,number(line))
        if interface in ('Cu2O / CsSnI3','CsSnI3 / TiO2'):
            for k in ('sigma_nleft','sigma_nright','sigma_pleft','sigma_pright','N'):
                if field(line,k): vals[interface+'|'+k]=(i,number(line))
    assert len(vals)==17, vals.keys()
    return vals

def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    original = gzip.decompress(base64.b64decode(ORIGINAL_B64))
    assert hashlib.sha256(original).hexdigest() == ORIGINAL_SHA256
    # latin-1 provides lossless byte round trip, including original comments.
    lines = original.decode('latin-1').splitlines(keepends=True)
    v = parse(lines)
    assert v['K_rad'][1] == 0 and v['Na(uniform)'][1] == 1e25
    assert v['Nc'][1] == v['Nv'][1] == 1e24
    assert v['Eg'][1] == 1.30 and v['d'][1] == 1.2e-6
    assert v['Nd(uniform)'][1] == 0
    for k,(i,val) in v.items():
        if '|sigma_' in k: assert val == 1e-23
        elif k.endswith('|N'): assert val == 1e14
    out = Path(__file__).resolve().parent / 'Rank6_outputs'
    devices = out / 'Devices'
    devices.mkdir(parents=True, exist_ok=True)
    manifest=[]; audits=[]; results=[]
    for cid,desc,B,Na,sigma in CASES:
        new=list(lines)
        target={'K_rad':B*1e-6,'Na(uniform)':Na*1e6}
        target.update({k:sigma*1e-4 for k in v if '|sigma_' in k})
        changed=set()
        for k,val in target.items():
            i,old=v[k]
            if not math.isclose(old,val,rel_tol=1e-12,abs_tol=0):
                new[i]=patch_uniform(lines[i],val) if '|' not in k else patch_scalar(lines[i],val)
                changed.add(i)
        after=parse(new)
        assert {i for i,(a,b) in enumerate(zip(lines,new)) if a!=b}==changed
        for k,(i,old) in v.items():
            expected=target.get(k,old)
            got=after[k][1]
            assert math.isclose(got,expected,rel_tol=1e-12,abs_tol=0), (cid,k,got,expected)
            if k in ('K_rad','Na(uniform)'):
                items=new[i].split(':',1)[1].split()
                assert all(math.isclose(float(items[j]),expected,rel_tol=1e-12,abs_tol=0) for j in (0,5,6))
            audits.append(dict(Case=cid,Field=k,Original_SI=old,Expected_SI=expected,Readback_SI=got,Check='PASS'))
        blob=''.join(new).encode('latin-1')
        filename='Rank6_'+cid+'.def'
        if cid=='A01': assert blob==original
        (devices/filename).write_bytes(blob)
        row=dict(Case=cid,Description=desc,DEF=filename,Abs_B_cm3_s=B,Abs_Na_cm3=Na,Abs_Na_over_Nv=Na/1e18,Interface_sigma_cm2=sigma,Interface_Nt_cm2=1e10,Nominal_interface_S_cm_s=1e10*sigma*1e7,Changed_lines=len(changed),SHA256=hashlib.sha256(blob).hexdigest())
        manifest.append(row)
        results.append(dict(Case=cid,DEF=filename,Abs_B_cm3_s=B,Abs_Na_cm3=Na,Interface_sigma_cm2=sigma,SCAPS_Status='Not_run',SCAPS_Voc_V='',SCAPS_Jsc_mA_cm2='',SCAPS_FF_pct='',SCAPS_PCE_pct='',Actual_scan_end_V='',J0_bracketed='',JV_file='',Notes=''))
    write_csv(out/'Rank6_manifest.csv',manifest)
    write_csv(out/'Rank6_parameter_audit.csv',audits)
    # Do not overwrite an already populated result template.
    result_path=out/'Rank6_results_template.csv'
    if not result_path.exists(): write_csv(result_path,results)
    print('PASS: 8 cases, 136 field checks, unchanged source SHA256:', ORIGINAL_SHA256)

if __name__ == '__main__':
    main()
