"""Writes Table V (the noise maps) as LaTeX, text and JSON from the final result file and the design record. Usage: python table5_noise_maps.py tidy_final.json OUTPUT_STEM design_record.json
"""
import os, re, sys, json, math, datetime, numpy as np
from decimal import Decimal, ROUND_HALF_UP
from scipy.stats import beta
if len(sys.argv) != 4: sys.exit('usage: python make_noise_table_v_redo3.py TIDY.json OUTSTEM DESIGN.json   (the paper-design record is the third argument)')
src, out, design = sys.argv[1:4]
for p in (out + '.tex', out + '.md', out + '.json'): assert not os.path.exists(p), ('exists', p)
T = json.load(open(src))
if not T['complete']['decision_map']: sys.exit('refused: results incomplete; missing decision-map entries: %s' % json.dumps(T['missing']['decision_map']))
import importlib.util as _ilu, hashlib as _hl
_PDP = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'paper_design.py'); _PDS = '49a4a1918b9966d34f40175c2a9757c81b7faf5694f06b39ba0c94ce437bb05c'
if _hl.sha256(open(_PDP, 'rb').read()).hexdigest() != _PDS: sys.exit('refused: %s is not the pinned paper_design.py (sha256 %s...)' % (_PDP, _PDS[:16]))
_sp = _ilu.spec_from_file_location('paper_design', _PDP); PD = _ilu.module_from_spec(_sp); _sp.loader.exec_module(PD)
try: T = PD.read_tidy(src); D = PD.load(design); PD.check_noise_maps(T, D, need_restricted=True)
except PD.DesignError as e: sys.exit('refused (paper-design record): %s' % e)
print(PD.describe(D))
def mc(m1, m2): return (m1*m2)**0.6/(m1 + m2)**0.2
print('input %s (generated %s); evidence module sha256 %s' % (src, T['generated'], T['evidence_module_sha256']))
ROWS = [dict(r) for r in T['noise_maps']]
ROWS.sort(key=lambda r: (mc(r['m1'], r['m2']), r['signal'] != 'NS'))
r2 = lambda x: str(Decimal(repr(float(x))).quantize(Decimal('0.01'), ROUND_HALF_UP)); r2s = lambda x: r2(x) if r2(x).startswith('-') else '+' + r2(x)
pct = lambda ci: '%d--%d' % (math.floor(100*ci[0]), math.ceil(100*ci[1]))
tex = ['\\setlength{\\tabcolsep}{4pt}', '\\begin{tabular}{lcccccccccc}', '\\hline\\hline',
       '$m_1+m_2$ & $\\mathcal{M}$ & signal & $n$ & noise-free & median & $\\ln B>3$ & $\\ln B<0$ & below & mean shift & restricted prior \\\\',
       '($M_\\odot$) & ($M_\\odot$) & & & $\\ln B$ & $\\ln B$ & (95\\,\\% CI, \\%) & (95\\,\\% CI, \\%) & noise-free & & ($\\rho_\\mathrm{opt}\\ge6$) \\\\', '\\hline']
md = ['| m1+m2 (Msun) | Mc (Msun) | signal | n | noise-free ln B | median ln B | ln B > 3 (95 % CI, %) | ln B < 0 (95 % CI, %) | below noise-free | mean shift | restricted prior (SNR >= 6) |', '|' + '---|'*11]
for r in ROWS:
    sg = 'NS' if r['signal'] == 'NS' else 'BH'; head = ('%.1f+%.1f' % (r['m1'], r['m2']), '%.3f' % mc(r['m1'], r['m2']), sg, '%d' % r['n'])
    rr = r['restricted']; rcell = '--' if rr is None else ('$%s\\pm%s$' % (r2s(rr['mean']), r2(rr['err'])) if rr['err'] is not None else '$%s$' % r2s(rr['mean']))
    cells = head + ('$%s$' % r2(r['noise_free']), '$%s$' % r2(r['median']), '%d (%s)' % (r['strong'], pct(r['strong_ci'])), '%d (%s)' % (r['below_zero'], pct(r['wrong_sign_ci'])),
                    '%d' % r['below_noise_free'], '$%s\\pm%s$' % (r2s(r['shift']), r2(r['shift_err'])), rcell)
    tex.append(' & '.join(cells) + ' \\\\'); md.append('| ' + ' | '.join(c.replace('$', '').replace('\\pm', ' +- ').replace('--', '-') for c in cells) + ' |')
tex += ['\\hline\\hline', '\\end{tabular}']
NOTES = PD.table_notes(T, D)
if NOTES:
    tex += ['% table notes'] + ['\\par\\noindent{\\footnotesize %s.}' % n_['text'] for n_ in NOTES]
    md += ['', 'Table notes:'] + ['- %s.' % n_['text'] for n_ in NOTES]
    for r in ROWS:
        rn_ = [n_['text'] for n_ in NOTES if (n_['m1'], n_['m2'], n_['signal']) == (r['m1'], r['m2'], r['signal'])]
        if rn_: r['table_notes_placeholder'] = rn_
open(out + '.tex', 'w').write('\n'.join(tex) + '\n'); open(out + '.md', 'w').write('\n'.join(md) + '\n'); json.dump(ROWS, open(out + '.json', 'w'), indent=1)
print('input: %s (generated %s)' % (src, T['generated']))
for r in ROWS:
    print('%.1f+%.1f %-3s n %2d | noise-free %.6f | median %.4f | strong %d | below zero %d | below noise-free %d | mean shift %+.6f +- %.6f | lowest ln B %.2f | strong for the other model (ln B < -3) %d'
          % (r['m1'], r['m2'], r['signal'], r['n'], r['noise_free'], r['median'], r['strong'], r['below_zero'], r['below_noise_free'], r['shift'], r['shift_err'], r['min'], r['strong_other']))
print('SUMMARY table rows %d -> %s.tex/.md/.json' % (len(ROWS), out))
for n_ in NOTES: print('TABLE NOTE: %s' % n_['text'])
