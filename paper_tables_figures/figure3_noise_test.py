"""Figure 3, the noise test of SSM200308. Reads only the final count of the noise test (noise_test_count.json, written by
noise_test/nt_count.py count --final) and draws the statistic T = ln Z(|chi_i| <= 0.9) - ln Z(|chi_i| <= 0.05) of the PBH hypothesis for each
Gaussian-noise realisation and each real-noise stretch with a slowly spinning PBH signal, the noise-free value, and, as a shaded band, the range of
the four observed values of the event. Realisations without a valid value are not drawn (their numbers are in the legend). Never overwrites.
Usage: python -I -B figure3_noise_test.py noise_test_count.json OUTSTEM (writes OUTSTEM.pdf and OUTSTEM.png)
"""
import json, os, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
src, stem = sys.argv[1:3]
for e in ('.pdf', '.png'):
    if os.path.exists(stem + e): sys.exit('refused: %s%s exists' % (stem, e))
d = json.load(open(src)); assert d['mode'] == 'count --final'
g = np.array([v['T'] for v in d['gaussian'].values() if v['T'] is not None]); ng = len(d['gaussian'])
r = np.array([v['T'] for v in d['real_noise'].values() if v['T'] is not None]); nr = len(d['real_noise'])
z = d['noise_free']['T']; obs = np.array([c['T_obs'] for c in d['combinations']])
print('Gaussian valid %d of %d; real valid %d of %d; zero noise %.3f; observed %.3f..%.3f' % (len(g), ng, len(r), nr, z, obs.min(), obs.max()))
fig, ax = plt.subplots(figsize=(8, 6))
ax.axvspan(obs.min(), obs.max(), color='0.80', lw=0, zorder=0, label='SSM200308, observed values')
def swarm(v, y0, dy=0.07):
    off, placed = np.zeros(len(v)), []
    for i in np.argsort(v):
        for c in [0.0] + [s*k*dy for k in (1, 2, 3, 4) for s in (1, -1)]:
            if all(abs(v[i] - x) > 0.13 or abs(c - yy) > 0.9*dy for x, yy in placed): break
        off[i] = c; placed.append((v[i], c))
    return y0 + off
ax.plot(g, swarm(g, 3), 'o', color='C0', ms=7, mec='white', mew=0.5, zorder=3, label='Gaussian noise (%d of %d realisations with a value)' % (len(g), ng))
ax.plot(r, swarm(r, 2), 's', color='C2', ms=8, mec='white', mew=0.5, zorder=3, label='real detector noise (%d of %d stretches with a value)' % (len(r), nr))
ax.plot([z], [1], 'D', color='k', mfc='none', ms=9, mew=1.6, zorder=4, label='no noise')
ax.set_yticks([3, 2, 1]); ax.set_yticklabels(['Gaussian\nnoise', 'real\nnoise', 'no\nnoise'])
ax.set_ylim(0.4, 4.6); ax.set_xlim(-3, 8)
ax.set_xlabel(r'$\ln\mathcal{B}$ of PBHs with $|\chi_i|\leq0.9$ over PBHs with $|\chi_i|\leq0.05$', fontsize=13)
ax.xaxis.set_minor_locator(AutoMinorLocator())
ax.tick_params(which='both', direction='in', top=True, right=True, labelsize=12); ax.tick_params(which='major', length=6); ax.tick_params(which='minor', length=3)
ax.tick_params(axis='y', which='minor', left=False, right=False)
ax.legend(loc='upper right', fontsize=10, frameon=False)
fig.tight_layout(); fig.savefig(stem + '.pdf'); fig.savefig(stem + '.png', dpi=130); print('saved', stem)
