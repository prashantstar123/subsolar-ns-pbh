"""Counts, for each row of Table V, the realisations above the threshold with the full and with the restricted prior, and the smallest distances from the threshold.
"""
import sys, json
d = json.load(open(sys.argv[1])); worst, full = [], []
for r in d['rows']:
    key = '%s %s' % (r['pair'].replace(' ', ''), r['signal'])
    print('%-12s n %d | ' % (key, len(r['seeds_used'])) + ' | '.join('rho_th %s: full %d, restricted %d, both %d' % (t, r['th'][t]['n_strong_full'], r['th'][t]['n_strong_restricted'], r['th'][t]['n_strong_both']) for t in ('6', '7', '8')))
    for i, s in enumerate(r['seeds_used']):
        full.append((abs(r['lnB'][i] - 3), key, s, r['lnB'][i]))
        for t in ('6', '7', '8'):
            x = r['lnB'][i] + r['delta'][t][i]; worst.append((abs(x - 3), key, s, t, r['lnB'][i], r['delta'][t][i], x))
print('counted realisations %d; rows where a restricted count differs from the full count: %s' % (len(full), [('%s %s' % (r['pair'].replace(' ', ''), r['signal']), t) for r in d['rows'] for t in ('6', '7', '8') if r['th'][t]['n_strong_restricted'] != r['th'][t]['n_strong_full'] or r['th'][t]['n_strong_both'] != r['th'][t]['n_strong_full']] or 'none'))
m = min(worst); f = min(full)
print('smallest |ln B + Delta - 3|: %.4f (%s, realisation %d, rho_th %s: ln B %.4f, Delta %+.4f, restricted ln B %.4f)' % m)
print('smallest |ln B - 3|: %.4f (%s, realisation %d, ln B %.4f)' % f)
print('the five smallest |ln B + Delta - 3|: %s' % [('%.4f' % w[0], w[1], w[2], w[3]) for w in sorted(worst)[:5]])
