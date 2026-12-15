"""Draws Figure 1 (the decision map) from the final result file and the design record. Usage: python figure1_decision_map.py tidy_final.json OUTPUT_STEM design_record.json
"""
import json, os, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
L = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) != 4: sys.exit('usage: python fig_decision_map_v_redo3.py TIDY.json OUTSTEM DESIGN.json   (the paper-design record is the third argument)')
src, stem, design = sys.argv[1:4]
for e in ('.pdf', '.png'):
    if os.path.exists(stem + e): sys.exit('refused: %s%s exists' % (stem, e))
d = json.load(open(src))
if not d['complete']['decision_map']:
    sys.exit('refused: results incomplete; missing decision-map entries: %s; missing noise-map entries: %s' % (json.dumps(d['missing']['decision_map']), json.dumps(d['missing']['noise_maps'])))
print('input %s (generated %s); evidence module sha256 %s' % (src, d['generated'], d['evidence_module_sha256']))
import importlib.util as _ilu, hashlib as _hl
_PDP = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'paper_design.py'); _PDS = '49a4a1918b9966d34f40175c2a9757c81b7faf5694f06b39ba0c94ce437bb05c'
if _hl.sha256(open(_PDP, 'rb').read()).hexdigest() != _PDS: sys.exit('refused: %s is not the pinned paper_design.py (sha256 %s...)' % (_PDP, _PDS[:16]))
_sp = _ilu.spec_from_file_location('paper_design', _PDP); PD = _ilu.module_from_spec(_sp); _sp.loader.exec_module(PD)
try: d = PD.read_tidy(src); D = PD.load(design); PD.check_noise_maps(d, D)
except PD.DesignError as e: sys.exit('refused (paper-design record): %s' % e)
print(PD.describe(D))
NREC, NMIN_FIXED = len(D['_seeds']), 8
if NREC < NMIN_FIXED: sys.exit('refused: the design record has %d realisations per row; the figure draws a noise bar only from %d values on, so every bar would be left out without notice' % (NREC, NMIN_FIXED))
NOTES = PD.table_notes(d, D)
for n_ in NOTES: print('CAPTION NOTE: %s%s' % (n_['text'], ('; its 16-84 %% band is not drawn (fewer than %d values)' % NMIN_FIXED) if n_['kind'] == 'fixed-order gap' else ''))
PAIRS = [(0.4, 0.3), (0.5, 0.3), (0.4, 0.4), (0.6, 0.4), (0.5, 0.5), (0.7, 0.5), (0.8, 0.4), (0.6, 0.6), (1.0, 0.7), (0.8, 0.8)]
mc = lambda a, b: (a*b)**0.6/(a + b)**0.2
runs = {}
for r in d['decision_map']:
    key = (r['inj'], r['inj_row'], r['m1'], r['m2'], r['rec'])
    if key in runs: raise SystemExit('duplicate %s' % (key,))
    runs[key] = r
def lnb(inj, row, m1, m2, num, den):
    a = runs.get((inj, row, m1, m2, num))
    return (a['lnB'], a['err']) if a and a['rec_den'] == den and a['lnB'] is not None else None
YL_FIXED = (-2.6, 11.2)
_out = ['%s %s %s %s: %.2f +- %.2f' % (r['pair'], r['inj'], r['inj_row'], r['rec'], r['lnB'], r['err']) for r in d['decision_map'] if r['rec'] != 'NS[nuc]' and (r['inj_row'] != 'pct50')
        and not (YL_FIXED[0] < r['lnB'] - r['err'] and r['lnB'] + r['err'] < YL_FIXED[1])]
_out += ['noise %s %s 16-84 %%: %s' % (r['pair'], r['signal'], np.percentile(r['values'], [16, 84]).round(2).tolist()) for r in d['noise_maps']
         if not (YL_FIXED[0] < np.percentile(r['values'], 16) and np.percentile(r['values'], 84) < YL_FIXED[1])]
if _out: sys.exit('refused: values outside the fixed y range %s (an axis change is a change of the fixed look): %s' % (YL_FIXED, '; '.join(_out)))
fig, ax = plt.subplots(figsize=(8, 6))
OFF_UNUSED = {(0.4, 0.3): (6, 4), (0.5, 0.3): (-44, -4), (0.4, 0.4): (6, 2), (0.6, 0.4): (-46, 4), (0.5, 0.5): (6, -2), (0.7, 0.5): (6, 6), (0.8, 0.4): (-46, -10),
       (0.6, 0.6): (6, -12), (1.0, 0.7): (6, 2), (0.8, 0.8): (-46, -4)}
DX = {(0.5, 0.3): -0.003, (0.4, 0.4): 0.003, (0.6, 0.4): -0.003, (0.5, 0.5): 0.003, (0.7, 0.5): -0.002, (0.6, 0.6): 0.004}
lab = set()
def once(s): 
    if s in lab: return None
    lab.add(s); return s
for m1, m2 in PAIRS:
    x = mc(m1, m2) + DX.get((m1, m2), 0.0); eq = m1 == m2
    med, soft, stiff = lnb('NS', 'median', m1, m2, 'NSlow[nuc]', 'PBHlow'), lnb('NS', 'pct5', m1, m2, 'NSlow[nuc]', 'PBHlow'), lnb('NS', 'pct95', m1, m2, 'NSlow[nuc]', 'PBHlow')
    pbh = lnb('PBH', '-', m1, m2, 'PBHlow', 'NSlow[nuc]')
    if soft and stiff: ax.plot([x, x], [min(soft[0], stiff[0], med[0]), max(soft[0], stiff[0], med[0])], color='C3', lw=1.0, alpha=0.6, zorder=2)
    if soft: ax.errorbar(x, soft[0], yerr=soft[1], fmt='v', color='C3', mfc='none', ms=7, capsize=2, zorder=3, label=once('NS signal, soft EOS (5th percentile)'))
    if stiff: ax.errorbar(x, stiff[0], yerr=stiff[1], fmt='^', color='C3', mfc='none', ms=7, capsize=2, zorder=3, label=once('NS signal, stiff EOS (95th percentile)'))
    ax.errorbar(x, med[0], yerr=med[1], fmt='o', color='C3', mfc='white' if eq else 'C3', ms=8, capsize=2, zorder=4, label=once('NS signal, median EOS: ln B(NS/PBH)'))
    if pbh: ax.errorbar(x + 0.008, pbh[0], yerr=pbh[1], fmt='s', color='C0', mfc='white' if eq else 'C0', ms=7, capsize=2, zorder=4, label=once('PBH signal: ln B(PBH/NS)'))
    ax.text(x + 0.003, -2.3, '%.1f + %.1f' % (m1, m2), rotation=90, ha='center', va='bottom', fontsize=8.5, color='0.25')
SETS = [(('NS ' if r['signal'] == 'NS' else 'PBH ') + r['pair'].replace(' ', ''), r['pair'].replace(' ', ''), np.array(r['values'])) for r in d['noise_maps']]
for base, m, v in SETS:
    m1, m2 = (float(t) for t in m.split('+'))
    if len(v) >= 8:
        lo, hi = np.percentile(v, [16, 84]); x = mc(m1, m2) + DX.get((m1, m2), 0.0) + (0.0 if base.startswith('NS ') else 0.008)
        ax.plot([x, x], [lo, hi], color='C3' if base.startswith('NS ') else 'C0', lw=7, alpha=0.45, solid_capstyle='butt', zorder=1,
                label=once('16-84 % range in Gaussian noise (NS red, PBH blue)'))
ax.axhline(3, color='k', ls='--', lw=1)
ax.set_xlabel(r'source-frame chirp mass $\mathcal{M}$ ($M_\odot$)', fontsize=13); ax.set_ylabel(r'$\ln\mathcal{B}$ in favour of the true hypothesis, SNR 9', fontsize=13)
ax.set_xlim(0.27, 0.76); ax.set_ylim(*YL_FIXED)
for a in (ax.xaxis, ax.yaxis): a.set_minor_locator(AutoMinorLocator())
ax.tick_params(which='both', direction='in', top=True, right=True, labelsize=12); ax.tick_params(which='major', length=6); ax.tick_params(which='minor', length=3)
ax.plot([], [], 'o', color='0.35', mfc='white', ms=8, ls='none', label='open circles and squares: equal masses')
ax.legend(loc='upper right', fontsize=9.5, frameon=False)
os.makedirs(os.path.dirname(stem), exist_ok=True); fig.tight_layout(); fig.savefig(stem + '.pdf'); fig.savefig(stem + '.png', dpi=130); print('saved', stem)
