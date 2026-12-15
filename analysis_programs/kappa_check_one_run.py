"""Spin-induced quadrupole check of one simulation run (the version that computed 24 of the 66 runs of the check of the decision map): rebuilds
the run's likelihood with rebuild_simulation_run.py, reweights 200 random posterior samples (numpy seed 2) with kappa multiplied by the ratio of the
Hartle-Thorne value to the fit at each star's Lambda, and gives the change of ln Z, its error and the effective sample size. The rebuilt
likelihood must equal the stored one (within 1e-6) at every sample used, and a constant factor 2 on kappa must change the likelihood. Samples,
checks and formulas are those of kappa_check_one_run_reused_outputs.py.
Usage: python -I kappa_check_one_run.py RESULT_JSON --code CODE --root ROOT --out PREFIX --scratch NEWDIR [--nkappa 200] [--kappa-file F]
"""
import os, sys, json, time, argparse, hashlib, importlib.util, shutil
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(os.path.dirname(HERE))
KAPPA_FILE = 'ANALYSIS_ROOT/analysis/codes/kappa_ht_ratio_v4b_v3.json'
def refuse(msg): print('REFUSED (kappa_check_one_run): ' + msg, flush=True); raise SystemExit(2)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('result'); ap.add_argument('--out', required=True); ap.add_argument('--nkappa', type=int, default=200)
    ap.add_argument('--kappa-file', dest='kappa_file'); ap.add_argument('--code', required=True); ap.add_argument('--root', required=True); ap.add_argument('--scratch', required=True); a = ap.parse_args()
    for ext in ('.json', '.npz'):
        if os.path.exists(a.out + ext): refuse('%s exists; not overwritten' % (a.out + ext))
    spec = importlib.util.spec_from_file_location('rebuild_simulation_run', os.path.join(HERE, 'rebuild_simulation_run.py')); SR = importlib.util.module_from_spec(spec); spec.loader.exec_module(SR)
    t0 = time.time(); ns, r, cfg, rb = SR.rebuild(a.result, a.code, a.root, a.scratch)
    if cfg['identity']['argv']['recovery'] != 'NS': refuse('kappa: the check applies to NS-recovery runs only (recovery %r)' % cfg['identity']['argv']['recovery'])
    import bilby
    like, priors = ns['like'], ns['priors']; post = r['posterior']['content'] if 'content' in r['posterior'] else r['posterior']
    post = {k: np.asarray(v) for k, v in post.items() if isinstance(v, list) and len(v) and not isinstance(v[0], (dict, list, str))}
    keys = [k for k in priors.keys() if k in post and not isinstance(priors[k], bilby.core.prior.Constraint)]; n = len(post['log_likelihood'])
    orig = ns['kappa']; K = json.load(open(a.kappa_file or KAPPA_FILE)); cv = K['curve']; xl = np.log(np.asarray(cv['lambda_'], float)); rr = np.asarray(cv['ratio'], float)
    SEEN = []
    def kht(L): SEEN.append(float(L)); return orig(L)*(float(np.interp(np.log(L), xl, rr, left=rr[0], right=rr[-1])) if L > 0 else 1.0)
    wg = like.waveform_generator; idx = np.random.default_rng(2).choice(n, size=min(a.nkappa, n), replace=False); out = []; big = 0
    p0 = {k: float(post[k][idx[0]]) for k in keys}
    try:
        ns['kappa'] = orig; wg._cache['parameters'] = None; like.parameters.update(p0); q0 = float(like.log_likelihood_ratio())
        ns['kappa'] = (lambda L: 2.0*orig(L)); wg._cache['parameters'] = None; like.parameters.update(p0); q2 = float(like.log_likelihood_ratio())
    finally:
        ns['kappa'] = orig; wg._cache['parameters'] = None
    if q2 == q0: refuse('kappa: a scale of 2 does not change the likelihood at the first sample; the replacement does not reach the waveform')
    try:
        for i in idx:
            p = {k: float(post[k][i]) for k in keys}
            ns['kappa'] = orig; wg._cache['parameters'] = None; like.parameters.update(p); l0 = float(like.log_likelihood_ratio())
            SEEN.clear(); ns['kappa'] = kht; wg._cache['parameters'] = None; like.parameters.update(p); l1 = float(like.log_likelihood_ratio()); big += int(bool(SEEN) and max(SEEN) > 1e8)
            out.append((float(post['log_likelihood'][i]), l0, l1))
    finally:
        ns['kappa'] = orig; wg._cache['parameters'] = None
    o = np.array(out); chk = float(np.max(np.abs(o[:, 1] - o[:, 0])))
    if not chk < 1e-6: refuse('the rebuilt likelihood differs from the stored values by %.3e' % chk)
    dl = o[:, 2] - o[:, 1]; ww = np.exp(dl - dl.max()); lz = float(np.log(np.mean(ww)) + dl.max()); se = float(np.std(ww)/np.sqrt(len(ww))/np.mean(ww)); ess = float(ww.sum()**2/np.sum(ww**2))
    print('RESULT kappa %s: %d random samples, ratio of %s | fit minus stored max |%.3e| | lnL change: mean %+.5f, sd %.5f, range %+.4f..%+.4f | Delta ln Z = %+.5f +- %.5f | ESS %.0f | share with Lambda > 1e8: %.3f'
          % (r['label'], len(o), K['used'], chk, dl.mean(), dl.std(), dl.min(), dl.max(), lz, se, ess, big/len(o)), flush=True)
    res = dict(nkappa=int(len(o)), ratio=K['used'], ratio_file=os.path.abspath(a.kappa_file or KAPPA_FILE), ratio_file_sha256=hashlib.sha256(open(a.kappa_file or KAPPA_FILE, 'rb').read()).hexdigest(),
               fit_minus_stored_max_abs=chk, dlnl_mean=float(dl.mean()), dlnl_sd=float(dl.std()), dlnl_min=float(dl.min()), dlnl_max=float(dl.max()), delta_ln_z=lz, delta_ln_z_err=se, ess=ess, share_lambda_above_1e8=big/len(o), scale2_check=dict(lnl=q0, lnl_scale2=q2))
    summ = dict(script='kappa_check_one_run.py', rebuild=dict(module='rebuild_simulation_run.py', module_sha256=hashlib.sha256(open(os.path.join(HERE, 'rebuild_simulation_run.py'), 'rb').read()).hexdigest(), code=os.path.abspath(a.code), code_sha256=hashlib.sha256(open(a.code, 'rb').read()).hexdigest(), lookup_copied=rb['lookup_copied'], schema=rb['schema']), script_sha256=hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest(), result=os.path.abspath(a.result),
                result_sha256=hashlib.sha256(open(a.result, 'rb').read()).hexdigest(), label=r['label'], run_id=cfg['run_id'], log_evidence=float(r['log_evidence']), output=res, seconds=time.time() - t0)
    with open(a.out + '.json', 'x') as fh: json.dump(summ, fh, indent=1, default=float)
    np.savez(a.out + '.npz', idx=idx, lnl_stored=o[:, 0], lnl_fit=o[:, 1], lnl_ht=o[:, 2]); print('WROTE %s.json (%.0f s)' % (a.out, time.time() - t0), flush=True)
    shutil.rmtree(rb['scratch'])
if __name__ == '__main__':
    main()
