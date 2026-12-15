"""Writes Table IV (the decision map) as LaTeX and text from the final result file. Usage: python table4_decision_map.py tidy_final.json OUTPUT_STEM
"""
import json, os, sys, math
from decimal import Decimal, ROUND_HALF_UP
def f2(x): return str(Decimal(str(round(float(x), 3))).quantize(Decimal('0.01'), ROUND_HALF_UP))
def e2(x): return str(Decimal(repr(float(x))).quantize(Decimal('0.01'), ROUND_HALF_UP))
L = os.path.dirname(os.path.abspath(__file__))
src, stem = sys.argv[1:3]
for e in ('.md', '.tex'):
    if os.path.exists(stem + e): sys.exit('refused: %s%s exists' % (stem, e))
d = json.load(open(src))
if not d['complete']['decision_map']: sys.exit('refused: results incomplete; missing decision-map entries: %s' % json.dumps(d['missing']['decision_map']))
print('input %s (generated %s); evidence module sha256 %s' % (src, d['generated'], d['evidence_module_sha256']))
_MED = sorted({r.get('draw') for r in d['decision_map'] if r.get('inj') == 'NS' and r.get('inj_row') == 'median'}, key=repr); _MEDR = ((d.get('rules') or {}).get('draws') or {}).get('median')
if len(_MED) != 1 or isinstance(_MED[0], bool) or not isinstance(_MED[0], int) or _MED[0] != _MEDR: sys.exit('refused: the median-EOS draw of the decision-map rows %s and rules.draws.median %r disagree or are missing' % (_MED, _MEDR))
PAIRS = sorted([(0.4, 0.3), (0.5, 0.3), (0.4, 0.4), (0.6, 0.4), (0.5, 0.5), (0.7, 0.5), (0.8, 0.4), (0.6, 0.6), (1.0, 0.7), (0.8, 0.8)], key=lambda p: (p[0]*p[1])**0.6/(p[0] + p[1])**0.2)
def mc(a, b): return (a*b)**0.6/(a + b)**0.2
runs = {}
for r in d['decision_map']:
    key = (r['inj'], r['inj_row'], r['m1'], r['m2'], r['rec'])
    if key in runs: raise SystemExit('duplicate run for %s' % (key,))
    runs[key] = r
NFULL = [sum(1 for r in d['decision_map'] if r['lnB'] is not None), 0]; NBF = list(NFULL)
def lnb(inj, row, m1, m2, num, den):
    a = runs.get((inj, row, m1, m2, num))
    if a is None or a['rec_den'] != den or a['lnB'] is None: return None
    return a['lnB'], a['err'], a, {'source': a['files'][1]}
import re
def wide(m1, m2):
    return lnb('NS', 'median', m1, m2, 'NS[nuc]', 'PBHlow')
rows = []
for m1, m2 in PAIRS:
    out = {'pair': '%.1f + %.1f' % (m1, m2), 'Mc': mc(m1, m2)}
    for row in ('pct5', 'median', 'pct95'):
        out[row] = lnb('NS', row, m1, m2, 'NSlow[nuc]', 'PBHlow')
    out['fcut'] = runs[('NS', 'median', m1, m2, 'NSlow[nuc]')]['f_cut']
    out['pbh'] = lnb('PBH', '-', m1, m2, 'PBHlow', 'NSlow[nuc]')
    out['wide'] = wide(m1, m2)
    rows.append(out)
f = lambda v: '%s +- %s' % (e2(v[0]), e2(v[1])) if v else 'missing'
md = ['# Table IV (runs from %s, %s; ln B and errors from the result JSONs, one rounding)' % (os.path.basename(src), d.get('generated', '?')),
      '| pair (Msun) | source-frame Mc (Msun) | f_cut median (Hz) | ln B soft (p5) | ln B median (draw %d) | ln B stiff (p95) | ln B median, NS |chi| <= 0.5 | ln B(PBH/NS), PBH signal |' % _MED[0], '|---|---|---|---|---|---|---|---|']
tex = [r'\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{lccccccc}', r'\hline\hline', r'$m_1+m_2$ & $\mathcal{M}$ & $f_\mathrm{cut}$ & \multicolumn{4}{c}{$\ln B(\mathrm{NS}/\mathrm{PBH})$, NS signal} & $\ln B(\mathrm{PBH}/\mathrm{NS})$ \\', r'($M_\odot$) & ($M_\odot$) & (Hz) & soft & median & stiff & median, $|\chi_i|\le0.5$ & PBH signal \\', r'\hline']
for o in rows:
    md.append('| %s | %.3f | %.0f | %s | %s | %s | %s | %s |' % (o['pair'], o['Mc'], o['fcut'], f(o['pct5']), f(o['median']), f(o['pct95']), f(o['wide']), f(o['pbh'])))
    t = lambda v: '$%s$' % e2(v[0]) if v else '--'
    tex.append('%s & %.3f & %.0f & %s & %s & %s & %s & %s \\\\' % (o['pair'].replace(' ', ''), o['Mc'], o['fcut'], t(o['pct5']), t(o['median']), t(o['pct95']), t(o['wide']), t(o['pbh'])))
tex += [r'\hline\hline', r'\end{tabular}']
errs = [v[1] for o in rows for v in (o['pct5'], o['median'], o['pct95'], o['wide'], o['pbh']) if v]
md.append(''); md.append('Sampling errors of ln B: %s to %s (quadrature sum of the two dynesty ln Z errors).' % (e2(min(errs)), e2(max(errs))))
md.append('Sources: ' + '; '.join(sorted({os.path.basename(x['source']) for o in rows for v in (o['pct5'], o['median'], o['pct95'], o['wide'], o['pbh']) if v for x in v[2:] if 'source' in x})))
open(stem + '.md', 'w').write('\n'.join(md) + '\n'); open(stem + '.tex', 'w').write('\n'.join(tex) + '\n')
print('\n'.join(md[:14])); print(md[-2]); print('full-precision errors used: %d, 3-decimal fallbacks: %d; full-precision ln BF used: %d, fallbacks: %d' % (tuple(NFULL) + tuple(NBF)))
