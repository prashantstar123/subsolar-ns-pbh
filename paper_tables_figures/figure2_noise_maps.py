"""Draws Figure 2 (the noise maps) from the final result file and the design record. Usage: python figure2_noise_maps.py tidy_final.json OUTPUT_STEM design_record.json
"""
import os, sys, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
if len(sys.argv) != 4: sys.exit('usage: python fig_noise_v_redo3.py TIDY.json OUTSTEM DESIGN.json   (the paper-design record is the third argument)')
src, out, design = sys.argv[1:4]
for e in ('.pdf', '.png'):
    if os.path.exists(out + e): sys.exit('refused: %s%s exists' % (out, e))
mc = lambda m1, m2: (m1*m2)**0.6/(m1 + m2)**0.2
T = json.load(open(src))
R = T['noise_maps']; print('input %s (generated %s); evidence module sha256 %s' % (src, T['generated'], T['evidence_module_sha256']))
import importlib.util as _ilu, hashlib as _hl
_PDP = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'paper_design.py'); _PDS = '49a4a1918b9966d34f40175c2a9757c81b7faf5694f06b39ba0c94ce437bb05c'
if _hl.sha256(open(_PDP, 'rb').read()).hexdigest() != _PDS: sys.exit('refused: %s is not the pinned paper_design.py (sha256 %s...)' % (_PDP, _PDS[:16]))
_sp = _ilu.spec_from_file_location('paper_design', _PDP); PD = _ilu.module_from_spec(_sp); _sp.loader.exec_module(PD)
try: T = PD.read_tidy(src); D = PD.load(design); R = PD.check_noise_maps(T, D)
except PD.DesignError as e: sys.exit('refused (paper-design record): %s' % e)
print(PD.describe(D))
NREC = len(D['_seeds'])
assert len(R) == 10 and all(len(r['values']) == r['n'] for r in R)
NOTES = PD.table_notes(T, D); GAPROWS = {(n_['m1'], n_['m2'], n_['signal']) for n_ in NOTES if n_['kind'] == 'fixed-order gap'}
assert all(r['n'] == NREC or (r['m1'], r['m2'], r['signal']) in GAPROWS for r in R), [(r['pair'], r['signal'], r['n']) for r in R]
for n_ in NOTES: print('CAPTION NOTE: %s' % n_['text'])
pairs = sorted({(r['m1'], r['m2']) for r in R}, key=lambda p: mc(*p)); assert len(pairs) == 5
ypos = {p: 4 - i for i, p in enumerate(pairs)}
XL, YL, YTOP = (-3.0, 15.0), (-0.6, 6.45), 4.55
assert all(XL[0] < min(r['values']) and max(r['values']) < XL[1] for r in R)
MS, D = 5.5, 0.12

fig, axs = plt.subplots(1, 2, figsize=(8, 6), sharey=True)
for ax, xl in ((axs[0], r'$\ln\mathcal{B}(\mathrm{NS}/\mathrm{PBH})$, NS signals'),
               (axs[1], r'$\ln\mathcal{B}(\mathrm{PBH}/\mathrm{NS})$, PBH signals')):
    ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_xlabel(xl, fontsize=12)
    ax.set_yticks([ypos[p] for p in pairs]); ax.set_yticklabels(['%.1f + %.1f' % p for p in pairs])
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which='both', direction='in', top=True, right=True, labelsize=12); ax.tick_params(which='major', length=6); ax.tick_params(which='minor', length=3)
axs[0].set_ylabel(r'component masses (M$_\odot$)', fontsize=13)
fig.tight_layout(); fig.subplots_adjust(wspace=0.06)

def swarm(v, ax):
    bb = ax.get_window_extent(); sx = bb.width/fig.dpi/(XL[1] - XL[0]); sy = bb.height/fig.dpi/(YL[1] - YL[0])
    dmin = 1.05*MS/72.0; cand = [0.0] + [s*k*D for k in (1, 2, 3) for s in (1, -1)]
    placed, off = [], np.zeros(len(v)); order = np.argsort(v)
    for i in order:
        best, bestd = None, -1.0
        for c in cand:
            d = min([np.hypot((v[i] - x)*sx, (c - y)*sy) for x, y in placed] or [9e9])
            if d >= dmin: best = c; break
            if d > bestd: best, bestd = c, d
        off[i] = best; placed.append((v[i], best))
    return off

fig.canvas.draw()
for ax, sig, tag, col, mk, lab in ((axs[0], 'NS', '(a)', 'C3', 'o', 'one noise realisation'),
                                   (axs[1], 'PBH', '(b)', 'C0', 's', 'one noise realisation')):
    ax.plot([3, 3], [YL[0], YTOP], color='k', ls='--', lw=1, zorder=1)
    for r in sorted((r for r in R if r['signal'] == sig), key=lambda r: mc(r['m1'], r['m2'])):
        v = np.array(r['values']); y0 = ypos[(r['m1'], r['m2'])]
        ax.plot(v, y0 + swarm(v, ax), ls='none', marker=mk, ms=MS, color=col, mec='white', mew=0.4, zorder=3)
        ax.plot(r['noise_free'], y0, ls='none', marker='D', ms=9, mfc='none', mec='k', mew=1.6, zorder=5)
        print('%s %.1f+%.1f: n %d, noise-free %.4f, > 3: %d, < 0: %d' % (sig, r['m1'], r['m2'], len(v), r['noise_free'], (v > 3).sum(), (v < 0).sum()))
    ax.text(0.04, 0.975, tag, transform=ax.transAxes, ha='left', va='top', fontsize=13)
    h = [Line2D([], [], ls='none', marker=mk, ms=MS + 1, color=col, mec='white', mew=0.4),
         Line2D([], [], ls='none', marker='D', ms=8, mfc='none', mec='k', mew=1.6),
         Line2D([], [], color='k', ls='--', lw=1)]
    t = [lab, 'zero-noise value', r'$\ln\mathcal{B} = 3$ (strong evidence)']
    ax.legend(h, t, loc='upper right', bbox_to_anchor=(1.0, 1.0), fontsize=9.5, frameon=False, handlelength=1.8, borderaxespad=0.5)
fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=130)
print('saved %s.pdf/.png' % out)
