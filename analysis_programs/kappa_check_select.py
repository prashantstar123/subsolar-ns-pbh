"""Quadrupole (kappa) check of the decision map, step 1: selects the runs of the final result file whose evidence the check changes (every
Table IV run with an NS recovery, 66 runs) and ties each to its Table IV comparison (as numerator, or as denominator for the PBH-signal comparisons,
which are stored as ln B(PBH/NS)). An earlier output of the check is reused only if it was made from the same run (same run ID and same sha256 of
the result file) and passed its own checks; every other run is marked for computation. Writes the selection file (never overwritten).
Usage: python -I -B kappa_check_select.py TIDY_FINAL_JSON EARLIER_OUTPUT_DIR OUT.json
"""
import sys, os, json, hashlib
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
tidy, old, out = sys.argv[1], sys.argv[2], sys.argv[3]
T = json.load(open(tidy))
runs = [r for r in T['runs'] if r.get('used_in') == 'Table IV' and str(r.get('recovery', '')).startswith('NS')]
comps = T['decision_map']; byfile = {}
for c in comps:
    byfile.setdefault(c['files'][0], []).append((c, +1)); byfile.setdefault(c['files'][1], []).append((c, -1))
sel = []
for r in sorted(runs, key=lambda r: (r['m1'], r['m2'], r['injection'], r['eos_row'], r['recovery'], r['run_id'])):
    rs = sha(r['result']); o = os.path.join(old, 'kappa_' + r['label'] + '.json'); why = None; dec = 'COMPUTE'
    if not os.path.exists(o): why = 'no 10 Dec output for this label'
    else:
        J = json.load(open(o)); oo = J['output']
        if J['run_id'] != r['run_id']: why = '10 Dec output has run_id %s' % J['run_id']
        elif J['result_sha256'] != rs: why = '10 Dec output was made from a result with sha256 %s, the final result has %s' % (J['result_sha256'][:12], rs[:12])
        elif not (oo['fit_minus_stored_max_abs'] < 1e-6 and oo['scale2_check']['lnl'] != oo['scale2_check']['lnl_scale2']): why = '10 Dec output failed its own checks'
        else: dec = 'REUSE'; why = 'same run_id and result sha256'
    cs = byfile.get(r['result'], [])
    sel.append(dict(run_id=r['run_id'], label=r['label'], result=r['result'], result_sha256=rs, code=r['code'], code_sha256=r['code_sha256'], m1=r['m1'], m2=r['m2'],
                    injection=r['injection'], eos_row=r['eos_row'], recovery=r['recovery'], lnZ=r['lnZ'], lnZ_err=r['lnZ_err'], decision=dec, reason=why,
                    old_output=o if dec == 'REUSE' else None, old_output_sha256=sha(o) if dec == 'REUSE' else None,
                    comparisons=[dict(pair=c['pair'], inj=c['inj'], inj_row=c['inj_row'], rec=c['rec'], rec_den=c['rec_den'], lnB=c['lnB'], err=c['err'],
                                      lnZ_num=c['lnZ_num'], lnZ_den=c['lnZ_den'], num_file=c['files'][0], den_file=c['files'][1], sign=sg) for c, sg in cs if str(c['rec' if sg > 0 else 'rec_den']).startswith('NS')]))
ncomp = sum(len(s['comparisons']) for s in sel)
res = dict(tool='kappa_check_select.py', tool_sha256=sha(os.path.abspath(__file__)), tidy=os.path.abspath(tidy), tidy_sha256=sha(tidy), old_dir=os.path.abspath(old),
           n_runs=len(sel), n_reuse=sum(s['decision'] == 'REUSE' for s in sel), n_compute=sum(s['decision'] == 'COMPUTE' for s in sel),
           n_comparisons_total=len(comps), n_comparisons_tied=ncomp, runs=sel)
with open(out, 'x') as f: json.dump(res, f, indent=1)
print('selected %d NS-recovery Table IV runs: reuse %d, compute %d; comparisons tied %d of %d' % (len(sel), res['n_reuse'], res['n_compute'], ncomp, len(comps)))
for s in sel:
    if s['decision'] == 'COMPUTE': print('COMPUTE', s['run_id'], s['code'], s['m1'], s['m2'], s['injection'], s['eos_row'], s['recovery'], '|', s['reason'])
for s in sel:
    if len(s['comparisons']) != 1: print('WARNING run %s is the numerator of %d comparisons' % (s['run_id'], len(s['comparisons'])))
