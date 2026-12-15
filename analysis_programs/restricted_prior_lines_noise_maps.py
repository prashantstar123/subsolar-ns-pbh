"""Restricted prior of one relative-binning noise-map run (posterior fractions computed with the run's own likelihood).
Usage: python -I restricted_prior_lines_noise_maps.py RUN_DIR GWSS_ROOT OUTJSONL [--nsamp 2000]
"""
import sys, os, json, time, fcntl, shutil, argparse
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import post_restricted_prior_v3 as P
TH = P.TH


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('run_dir'); ap.add_argument('gwss_root'); ap.add_argument('outjsonl'); ap.add_argument('--nsamp', type=int, default=2000)
    A = ap.parse_args()
    t0 = time.time(); run_dir = os.path.abspath(A.run_dir); od = os.path.dirname(os.path.abspath(A.outjsonl)); os.makedirs(od, exist_ok=True)
    scratch = os.path.join(od, 'scratch_post_%s_%d' % (os.path.basename(run_dir), os.getpid()))
    like, ns, cfg, cfg_path = P.rebuild(run_dir, A.gwss_root, scratch, need_noise_free=False)
    t1 = time.time()
    import numpy as np, bilby
    from bilby.gw.likelihood import base as B
    trap = getattr(np, 'trapezoid', None) or np.trapz
    like_snr = P.mb_like(like, ns)
    ident = cfg['identity']; a = ident['argv']; ab_own = P.make_ab(like); ab = P.make_ab(like_snr) if like_snr is not like else ab_own
    rf = os.path.join(run_dir, cfg['label'] + '_result.json')
    RJ = json.load(open(rf)); c = RJ['posterior']['content']; n = len(c['log_likelihood'])
    use_ratio = bool(RJ.get('use_ratio', False)); lnN = float(RJ['log_noise_evidence'])
    keys = [k for k in c if k in ('chirp_mass', 'mass_ratio', 'chi_1', 'chi_2', 'theta_jn', 'psi', 'phase', 'ra', 'dec', 'geocent_time', 'eos_index', 'luminosity_distance', 'lambda_1', 'lambda_2')]
    dref = like._ref_dist; lo, hi = float(like._distance_array[0]), float(like._distance_array[-1])
    P1 = bilby.gw.prior.UniformSourceFrame(minimum=lo, maximum=hi, name='luminosity_distance', unit='Mpc'); dg = np.linspace(lo, hi, 4000); g = P1.prob(dg)
    idx = np.random.default_rng(1).choice(n, size=min(A.nsamp, n), replace=False)
    post = {th: [] for th in TH}; chk = []
    for j, i in enumerate(idx):
        p = {k: c[k][i] for k in keys}; ao, bo = ab_own(p); lnl = B.ln_i0(ao/dg) - bo/(2*dg**2); w = np.exp(lnl - lnl.max())*g
        bb = ab(p)[1] if ab is not ab_own else bo; rho = np.sqrt(bb)/dg
        if j < 20:
            stored = c['log_likelihood'][i] if use_ratio else c['log_likelihood'][i] - lnN
            chk.append(abs(lnl.max() + np.log(trap(w, dg)) - stored))
        den = trap(w, dg)
        for th in TH:
            post[th].append(trap(w*(rho >= th), dg)/den)
    t2 = time.time()
    ok = bool(max(chk) < 1e-3)
    ns_seed = ident['gwss'].get('GWSS_NOISE_SEED')
    out = dict(kind='restricted_posterior_fraction_v2', run_dir=run_dir, config=cfg_path, config_sha256=P.sha256(cfg_path), run_id=cfg['run_id'], label=cfg['label'],
               setup_key=P.setup_key(ident), injection=a['injection'], recovery=P.rec_name(ident), m1=float(a['m1']), m2=float(a['m2']),
               noise_seed=(int(ns_seed) if ns_seed is not None else None), result=rf, result_sha256=P.sha256(rf), lnZ=float(RJ['log_evidence']),
               lnZ_err=float(RJ['log_evidence_err']), lnBF=float(RJ['log_bayes_factor']), log_noise_evidence=lnN, use_ratio=use_ratio, n_posterior=n, n_used=int(len(idx)),
               check_n=len(chk), check_max_absdiff=float(max(chk)), check_ok=ok, distance_prior=[lo, hi], th={},
               runtime_s=dict(rebuild=round(t1 - t0, 2), posterior=round(t2 - t1, 2), total=round(time.time() - t0, 2)),
               code_sha256=P.sha256(os.path.abspath(__file__)), prior_code_sha256=P.sha256(P.__file__), pinned_code_sha256=P.sha256(ns['__file__']), snr_likelihood=type(like_snr).__name__, weight_likelihood=type(like).__name__)
    for th in TH:
        xp = np.array(post[th]); fp = float(xp.mean())
        out['th'][str(int(th))] = dict(post_fraction=fp, post_ln_err=(float(xp.std(ddof=1)/np.sqrt(len(xp))/fp) if (fp > 0 and len(xp) > 1) else None))
        print('RESULT post %s-signal %s m%s+%s noise seed %s rho_th %.0f: posterior fraction %.6f (ln err %s) at %d of %d samples'
              % (a['injection'], out['recovery'], a['m1'], a['m2'], ns_seed, th, fp, out['th'][str(int(th))]['post_ln_err'], len(idx), n), flush=True)
    print('CHECK rebuilt distance-marginalised lnL vs stored at %d samples: max |diff| %.3e -> %s' % (len(chk), max(chk), 'OK' if ok else 'FAILED (>= 1e-3)'), flush=True)
    with open(A.outjsonl, 'a') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX); fh.write(json.dumps(out) + '\n'); fh.flush(); fcntl.flock(fh, fcntl.LOCK_UN)
    shutil.rmtree(scratch)
    print('RUNTIME rebuild %.1f s, %d posterior samples %.1f s, total %.1f s' % (t1 - t0, len(idx), t2 - t1, time.time() - t0), flush=True)
    sys.exit(0 if ok else 3)


if __name__ == '__main__':
    main()
