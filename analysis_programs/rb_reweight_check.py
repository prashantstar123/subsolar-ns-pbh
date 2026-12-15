"""Reweighting check of a relative-binning run: evaluates the multibanded likelihood at the run's posterior samples and gives the change of the log evidence and the effective sample size of the reweighting.
Usage: python -I rb_reweight_check.py RUN_DIR OUT_DIR [N]
       python -I rb_reweight_check.py selftest                      (arithmetic of step 3 on synthetic numbers)
       python -I rb_reweight_check.py plumbing LINE OUT_DIR [N]     (test only: a rebuild of LINE with prior draws as 'posterior'; marks the file test=true)
"""
import os, sys, json, time, copy, hashlib
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1'); sys.dont_write_bytecode = True
import numpy as np
PW = 'ANALYSIS_ROOT/analysis/codes/rb_build/rb_pointwise_check.py'
V16_SHA = '7a54eb849939da54939b5920eaed18e3b9f7efe6e3bfb12854ddb43513765e6b'
RB_ENV = {'GWSS_LIKELIHOOD': 'RB', 'GWSS_RB_EPSILON': '0.005', 'GWSS_RB_FIDUCIAL_RULE': 'injmatched_fitmismatched_v1'}
ESS_MIN, DLNZ_MAX = 100.0, 0.1

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''): h.update(b)
    return h.hexdigest()

def reweight_stats(lnl_target, lnl_base):
    d = np.asarray(lnl_target, float) - np.asarray(lnl_base, float)
    if d.size == 0 or not np.all(np.isfinite(d)): return float('nan'), 0.0
    m = float(d.max()); w = np.exp(d - m)
    return float(m + np.log(w.mean())), float(w.sum()**2/(w**2).sum())

def load_pw():
    import importlib.util
    if sha256_file(PW) != PW_SHA: raise SystemExit('refused: %s is not the pinned rebuild module (sha256 %s)' % (PW, PW_SHA[:16]))
    spec = importlib.util.spec_from_file_location('rb_pointwise_check', PW); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    if sha256_file(m.CODE) != V16_SHA: raise SystemExit('refused: %s is not the v16rb code (sha256 %s)' % (m.CODE, V16_SHA[:16]))
    return m

def build(M, line, nlive, npool, outdir):
    import shutil, bilby
    os.makedirs(outdir, exist_ok=True); entry = dict(tag='reweight', line=line)
    TPL = os.path.join(os.path.dirname(PW), 'pointwise', 'lookup_template.npz')
    if os.path.exists(TPL):
        ns0 = M.rebuild(entry, outdir, nlive=nlive, npool=npool, upto="if __name__ == '__main__':"); dml = os.path.join(outdir, ns0['LABEL_ID'] + '_distance_marginalization_lookup.npz'); del ns0
        if not os.path.exists(dml): shutil.copyfile(TPL, dml)
    ns = M.rebuild(entry, outdir, nlive=nlive, npool=npool); bilby.core.utils.logger.setLevel('WARNING')
    if type(ns['like']).__name__ != 'RelativeBinningGravitationalWaveTransient': raise SystemExit('refused: the rebuilt likelihood is %s' % type(ns['like']).__name__)
    po = ns['priors_orig']
    mb = bilby.gw.likelihood.MBGravitationalWaveTransient(interferometers=ns['ifos'], waveform_generator=ns['wfg'], reference_chirp_mass=po['chirp_mass'].minimum,
            priors=copy.deepcopy(po), phase_marginalization=True, distance_marginalization=ns['DMARG'], distance_marginalization_lookup_table=ns['DMLOOKUP'])
    fixed = {k: float(v) for k, v in ns['priors'].items() if isinstance(v, (float, int))}
    fixed.update({k: float(v.peak) for k, v in ns['priors'].items() if isinstance(v, bilby.core.prior.DeltaFunction)})
    return ns, mb, list(ns['RBKEYS']), fixed

def evaluate(ns, mb, keys, fixed, samples):
    rb = np.empty(len(samples)); mbl = np.empty(len(samples))
    for j, s in enumerate(samples):
        q = {k: float(s[k]) for k in keys}; q.update(fixed)
        rb[j] = ns['like'].log_likelihood_ratio(parameters=dict(q)); mbl[j] = mb.log_likelihood_ratio(parameters=dict(q))
    return rb, mbl

def line_of(cfg):
    I = cfg['identity']; a = I['argv']; g = {k: v for k, v in I['gwss'].items() if k not in RB_ENV}
    if a['recovery'] not in ('NS', 'PBH', 'PBHlow'): raise SystemExit('refused: recovery %r' % a['recovery'])
    return '%r %r %r %r %s %s %s' % (a['m1'], a['m2'], a['chi'], a['snr_target'], a['injection'], a['recovery'], ' '.join('%s=%s' % kv for kv in sorted(g.items()))), int(a['nlive']), int(a['npool'])

def write(out_dir, label, rec):
    os.makedirs(out_dir, exist_ok=True); p = os.path.join(out_dir, label + '_rbreweight.json')
    with open(p, 'x') as fh: json.dump(rec, fh, indent=1, allow_nan=True)
    return p

def check_run(run_dir, out_dir, n=1000):
    t0 = time.time(); cf = [f for f in os.listdir(run_dir) if f.endswith('_config.json')]
    if len(cf) != 1: raise SystemExit('refused: %d config files in %s' % (len(cf), run_dir))
    cfp = os.path.join(run_dir, cf[0]); cfg = json.load(open(cfp)); label = cfg['label']; rp = os.path.join(run_dir, label + '_result.json')
    I = cfg['identity']
    if I['inputs'].get('code_sha256') != V16_SHA or any(I['gwss'].get(k) != v for k, v in RB_ENV.items()): raise SystemExit('refused: not a relative-binning run of v16rb')
    if os.path.exists(os.path.join(out_dir, label + '_rbreweight.json')): raise SystemExit('refused: a check file for %s exists' % label)
    M = load_pw(); line, nlive, npool = line_of(cfg)
    outdir = os.path.join(out_dir, 'rebuild_' + cfg['run_id'])
    ns, mb, keys, fixed = build(M, line, nlive, npool, outdir); t1 = time.time()
    if ns['RUN_ID'] != cfg['run_id'] or ns['LABEL_ID'] != label: raise SystemExit('refused: the rebuild gives run ID %s / label %s, the run has %s / %s (not rebuilt exactly)' % (ns['RUN_ID'], ns['LABEL_ID'], cfg['run_id'], label))
    res = json.load(open(rp)); post = res['posterior']; post = post.get('content', post) if isinstance(post, dict) else post
    L = len(post['log_likelihood']); seed = int(hashlib.sha256(('reweight|' + label).encode()).hexdigest()[:8], 16); rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(L, size=min(n, L), replace=False)); samples = [{k: post[k][i] for k in keys} for i in idx]
    stored = np.array([post['log_likelihood'][i] for i in idx], float)
    rb, mbl = evaluate(ns, mb, keys, fixed, samples); t2 = time.time()
    nll = float(ns['like'].noise_log_likelihood()); off = [abs(float(np.max(np.abs(stored - rb - c)))) for c in (0.0, nll)]; rebuild_ok = min(off) <= 1e-4
    dlnz, ess = reweight_stats(mbl, rb)
    rec = dict(kind='rb_reweight_check_v1', tool=os.path.abspath(__file__), tool_sha256=sha256_file(os.path.abspath(__file__)), label=label, run_id=cfg['run_id'], result=rp,
               result_sha256=sha256_file(rp), config_sha256=sha256_file(cfp), code_sha256=V16_SHA, n=int(len(idx)), seed=seed, ess=ess, dlnz=dlnz,
               rebuild_check=dict(max_abs_difference_from_stored=min(off), constant=('0' if off[0] <= off[1] else 'noise ln L'), passed=bool(rebuild_ok)),
               passed=bool(rebuild_ok and ess >= ESS_MIN and abs(dlnz) <= DLNZ_MAX), limits=dict(ess_min=ESS_MIN, dlnz_max=DLNZ_MAX),
               seconds=dict(rebuild=round(t1 - t0, 1), evaluate=round(t2 - t1, 1), total=round(time.time() - t0, 1)), test=False)
    if not rebuild_ok: rec['passed'] = False; rec['why'] = 'the rebuilt relative-binning ln L does not reproduce the stored log_likelihood'
    print('%s: n %d, ESS %.1f, evidence change %+.4f, rebuild check %s, %s (%.0f s)' % (label, rec['n'], ess, dlnz, 'ok' if rebuild_ok else 'FAILED', 'PASS' if rec['passed'] else 'FAIL', rec['seconds']['total']))
    print('written %s' % write(out_dir, label, rec)); return 0 if rec['passed'] else 1

def plumbing(line, out_dir, n=1000):
    import bilby
    t0 = time.time(); M = load_pw(); ns, mb, keys, fixed = build(M, line, 1000, 4, os.path.join(out_dir, 'rebuild_plumbing')); t1 = time.time()
    bilby.core.utils.random.seed(20261212); S = ns['priors_orig'].sample(n); samples = [{k: float(S[k][j]) for k in keys} for j in range(n)]
    rb, mbl = evaluate(ns, mb, keys, fixed, samples); t2 = time.time(); dlnz, ess = reweight_stats(mbl, rb)
    rec = dict(kind='rb_reweight_check_v1', test=True, tool_sha256=sha256_file(os.path.abspath(__file__)), label=ns['LABEL_ID'], run_id=ns['RUN_ID'], n=n, ess=ess, dlnz=dlnz,
               max_abs_rb_minus_mb=float(np.max(np.abs(rb - mbl))), seconds=dict(rebuild=round(t1 - t0, 1), evaluate=round(t2 - t1, 1), total=round(time.time() - t0, 1)))
    print('PLUMBING %s: n %d prior draws, ESS %.1f, evidence change %+.5f, max |lnL_RB - lnL_MB| %.4f; rebuild %.0f s, %d RB + %d MB evaluations %.0f s'
          % (rec['label'], n, ess, dlnz, rec['max_abs_rb_minus_mb'], rec['seconds']['rebuild'], n, n, rec['seconds']['evaluate']))
    print('written %s' % write(out_dir, rec['label'] + '_PLUMBING_TEST', rec)); return 0

def selftest():
    fails = []
    def chk(ok, msg): print(('PASS ' if ok else 'FAIL ') + msg); fails.extend([] if ok else [msg])
    rng = np.random.default_rng(1); b = rng.normal(0, 1, 1000)
    d, e = reweight_stats(b, b); chk(abs(d) < 1e-12 and abs(e - 1000) < 1e-9, 'identical likelihoods: evidence change 0, ESS = N')
    d, e = reweight_stats(b + 0.07, b); chk(abs(d - 0.07) < 1e-12 and abs(e - 1000) < 1e-9, 'a constant offset 0.07: evidence change 0.07, ESS = N')
    t = b.copy(); t[0] += 20.0; d, e = reweight_stats(t, b); chk(e < 2 and d > 10, 'one sample dominating: ESS %.2f (< 100: the check does not count), evidence change %.1f' % (e, d))
    w = rng.normal(0, 0.05, 1000); d, e = reweight_stats(b + w, b); chk(e > 990 and abs(d - np.log(np.mean(np.exp(w)))) < 1e-12, 'small scatter: ESS %.1f, evidence change = ln mean exp' % e)
    d, e = reweight_stats(np.array([1.0, np.nan]), np.array([0.0, 0.0])); chk(e == 0.0 and d != d, 'a non-finite value: no ESS (does not count)')
    print('RESULT rb_reweight_check_v1 selftest: %s (%d failures)' % ('ALL PASS' if not fails else 'FAIL', len(fails))); return 1 if fails else 0

PW_SHA = 'f748902d1d878238d5bed2e9aa9a7b20ad20b7b755f81fc98ea7969fdb739870'
if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest': sys.exit(selftest())
    if len(sys.argv) > 3 and sys.argv[1] == 'plumbing': sys.exit(plumbing(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 1000))
    if len(sys.argv) < 3: sys.exit(__doc__)
    sys.exit(check_run(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1000))
