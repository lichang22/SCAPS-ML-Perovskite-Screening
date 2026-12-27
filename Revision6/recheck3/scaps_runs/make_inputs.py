"""Write the SCAPS definition files and scripts for the CsSnI3 checks.
Source: the three R67_V2_Ye2021 definition files in source/. Run: python make_inputs.py"""
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = {m: (HERE / 'source' / f'R67_V2_Ye2021_{m}.def').read_bytes().decode('latin1') for m in ('P0', 'P1', 'P2H')}


def crad(d_cm, eg=1.31, nc=1e18, nv=1e19, t=300.0):
    """Detailed-balance radiative coefficient (cm3/s), eq. 1 of the paper."""
    h, c, kb = 4.135667696e-15, 2.99792458e10, 8.617333262e-5
    return 2 * math.pi * c * kb * t * eg ** 2 / ((h * c) ** 3 * d_cm * nc * nv)


def block(t, start, end):
    i = t.index(start)
    return i, t.index(end, i)


def edit(t, start, end, changes):
    """changes: {line key: (old, new)}; every occurrence of the old number on that line is replaced."""
    i, j = block(t, start, end)
    b = t[i:j]
    for key, (old, new) in changes.items():
        lines = [m for m in re.finditer(r'(?m)^' + re.escape(key) + r'\s*:[^\r\n]*', b)]
        assert len(lines) == 1, (key, len(lines))
        m = lines[0]
        n = 0

        def sub(x):
            nonlocal n
            if math.isclose(float(x[0]), old, rel_tol=1e-9):
                n += 1
                return new
            return x[0]
        # numbers only, after the colon
        head, tail = m[0].split(':', 1)
        tail = re.sub(r'(?<![\w.])\d+\.\d+(?:e[+-]\d+)?', sub, tail)
        assert n, (key, m[0])
        b = b[:m.start()] + head + ':' + tail + b[m.end():]
    return t[:i] + b + t[j:]


ABS = ('name : CsSnI3-PTM', 'interfacename : CsSnI3-PTM/ PEDOT-P')
ICBA = ('interfacename : ICBA/ CsSnI3-PTM', 'name : CsSnI3-PTM')
BACK = ('back contact', 'name : BCP')

runs = {}
runs['T0_Ye300_P0'] = SRC['P0']  # unchanged; must return PCE 16.8743 as in Table S57
prabhu = edit(SRC['P0'], *ABS, {
    'eps': (29.0, '48.200000'), 'chi': (3.61, '3.600000'),
    'mu_n': (7.63e-4, '1.500000e-01'), 'mu_p': (5.91e-4, '5.850000e-02'),
    'Nt(uniform)': (3.165e21, '5.000000e+20'), 'Nleft': (3.165e21, '5.000e+20'), 'Nright': (3.165e21, '5.000e+20')})
runs['A1_Prabhu'] = prabhu
runs['A2_Prabhu_Ag43'] = edit(prabhu, *BACK, {'Fi_m': (4.26, '4.3000')})
# source table: defect 0.17 eV above the lowest EC, so -0.17 eV on the "below lowest EC" scale
runs['A3_Prabhu_Ag43_EtAboveEc'] = edit(runs['A2_Prabhu_Ag43'], *ICBA, {'Et': (0.17, '-0.17')})
b300, b500 = crad(300e-7), crad(500e-7)
assert abs(b300 / 1.4615613e-11 - 1) < 1e-3, b300
for m in SRC:
    ch = {'d': (3e-7, '5.000e-07')}
    if m != 'P0':
        ch['K_rad'] = (1.46e-17, f'{b500 * 1e-6:.6e}')
    runs[f'B_Ye500_{m}'] = edit(SRC[m], *ABS, ch)

for sub in ('def', 'script', 'results'):
    (HERE / sub).mkdir(exist_ok=True)
diff = []
for name, t in runs.items():
    (HERE / 'def' / f'{name}.def').write_bytes(t.encode('latin1'))
    s = ['clear simulations', f'load definitionfile {name}.def', 'action spectrumfile AM1_5G 1 sun.spe', 'action light',
         'action intensity.T 100', 'action workingpoint.temperature 300', 'action iv.startV 0', 'action iv.stopV 1.4', 'action iv.increment 0.02',
         'action iv.stopafterVoc 1', 'action iv.checkaction 1', 'action cv.checkaction 0', 'action cf.checkaction 0',
         'action qe.checkaction 0', 'calculate singleshot', f'save results.iv {name}.iv',
         'set quitscript.quitSCAPS']
    (HERE / 'script' / f'{name}.script').write_bytes(('\r\n'.join(s) + '\r\n').encode('ascii'))
    ref = SRC[name.rsplit('_', 1)[1]] if name.startswith('B_') else SRC['P0']
    a, b = ref.splitlines(), t.splitlines()
    assert len(a) == len(b)
    diff.append(f'== {name}')
    diff += [f'  {x.strip()}\n    new: {y.strip()}' for x, y in zip(a, b) if x != y]
(HERE / 'changes.txt').write_text('\n'.join(diff) + '\n', encoding='utf-8')
print('radiative coefficient, cm3/s: 300 nm %.4e, 500 nm %.4e' % (b300, b500))
print('\n'.join(diff))
