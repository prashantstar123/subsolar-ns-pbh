"""Rebuilds the relative-binning likelihood of a finished noise-map run and evaluates it at given posterior points (used by the reweighting check).
Usage: python -I rb_pointwise_check.py worker NAME   |   python -I rb_pointwise_check.py one TAG
"""
import os, sys, json, time, copy, hashlib, resource, gc, contextlib, traceback
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1'); sys.dont_write_bytecode = True
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(HERE), 'subsolar_injection_relative_binning.py')
CODE_SHA = '7a54eb849939da54939b5920eaed18e3b9f7efe6e3bfb12854ddb43513765e6b'
GROOT = 'ANALYSIS_ROOT/analysis/runs_main/root'
TABLE = 'lambda_table_nuc2000_sub_stdcrust_nofallback_v4b_clean_sortL05.npz'
RB_ENV = {'GWSS_LIKELIHOOD': 'RB', 'GWSS_RB_EPSILON': '0.005', 'GWSS_RB_FIDUCIAL_RULE': 'injmatched_fitmismatched_v1'}
REC = {'NSlow': ('NS', {'GWSS_NSAMAX': '0.05'}), 'NS': ('NS', {}), 'PBHlow': ('PBHlow', {}), 'PBH': ('PBH', {})}
P = {'prior': 200, 'near': 200, 'displaced': 40, 'timing': 40}; G = 0.1; SEED0 = 12122026
TAIL = 'GWSS_INJ_EXT=4.0143,1.0136,0.6,0.4,1.0,1446995943.362 GWSS_FS=4096 GWSS_FMAX=2048 GWSS_DPRIOR=10,1000'


def configs():
    out = []
    for m1, m2 in (('0.5', '0.3'), ('0.5', '0.5'), ('0.8', '0.4'), ('0.7', '0.5'), ('0.6', '0.6')):
        for inj, rec in (('NS', 'PBHlow'), ('PBH', 'NSlow'), ('NS', 'NSlow'), ('PBH', 'PBHlow')):
            for s in ('zero', '1', '2', '3', '4', '17', '18', '19', '20'):
                line = '%s %s 0.0 9 %s %s %s%s%s' % (m1, m2, inj, rec, '' if s == 'zero' else 'GWSS_NOISE_SEED=%s ' % s, 'GWSS_INJ_DRAW=1393 ' if inj == 'NS' else '', TAIL)
                tag = 'm%s_%s_%s_%s_%s' % (m1.replace('.', ''), m2.replace('.', ''), inj, rec, 'zero' if s == 'zero' else 'n' + s)
                out.append(dict(tag=tag, line=line))
    return out


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def stamp(): return time.strftime('%Y-%m-%d %H:%M:%S %Z')


def rebuild(entry, outdir, nlive=1000, npool=4, upto='    config_check(True)'):
    s = open(CODE).read(); key = upto
    assert s.count(key) == 1
    parts = entry['line'].split(); m1, m2, chi, snr, inj, rec = parts[:6]; env = dict(kv.split('=', 1) for kv in parts[6:])
    rec_arg, extra = REC[rec]; env.update(extra); env.update(RB_ENV)
    for k in [k for k in os.environ if k.startswith('GWSS_')]: os.environ.pop(k)
    os.environ['GWSS_ROOT'] = GROOT; os.environ['GWSS_TABLE'] = TABLE
    for k, v in env.items(): os.environ[k] = v
    argv0 = sys.argv; sys.argv = [CODE, outdir, m1, m2, chi, snr, inj, str(nlive), str(npool), rec_arg]
    ns = {'__name__': '__main__', '__file__': CODE}
    try:
        exec(compile(s[:s.index(key)], CODE, 'exec'), ns)
    finally:
        sys.argv = argv0
    return ns


def fcut_of(ns, p):
    import bilby
    m1, m2 = bilby.gw.conversion.chirp_mass_and_mass_ratio_to_component_masses(p['chirp_mass'], p['mass_ratio'])
    RTAB, RRtab = ns['RTAB'], ns['RRtab']; r = RTAB.rows[int(np.clip(np.floor(p['eos_index']), 0, RTAB.n() - 1))]
    R1 = float(np.interp(m1, RTAB.M, RRtab[r])); R2 = float(np.interp(m2, RTAB.M, RRtab[r]))
    return float(ns['f_contact_or_rl'](max(m1, m2), min(m1, m2), R1 if m1 >= m2 else R2, R2 if m1 >= m2 else R1))


def lnl_all(like, pts, fixed):
    out = np.empty(len(pts))
    for j, p in enumerate(pts):
        q = dict(p); q.update(fixed); out[j] = like.log_likelihood_ratio(parameters=q)
    return out


def timed_interleaved(a, b, pts, fixed):
    lnl_all(a, pts[:2], fixed); lnl_all(b, pts[:2], fixed); ta = tb = wa = wb = 0.0
    for p in pts:
        q = dict(p); q.update(fixed)
        w0 = time.perf_counter(); t0 = time.process_time(); a.log_likelihood_ratio(parameters=dict(q)); t1 = time.process_time(); w1 = time.perf_counter()
        b.log_likelihood_ratio(parameters=dict(q)); t2 = time.process_time(); w2 = time.perf_counter()
        ta += t1 - t0; tb += t2 - t1; wa += w1 - w0; wb += w2 - w1
    n = len(pts); return ta/n, tb/n, wa/n, wb/n


def stats(d, gate):
    d = np.asarray(d); fin = np.isfinite(d); a = np.abs(d[fin])
    if a.size == 0: return dict(n=int(d.size), n_nonfinite=int((~fin).sum()))
    return dict(n=int(d.size), n_nonfinite=int((~fin).sum()), max=float(a.max()), p99=float(np.percentile(a, 99)), median=float(np.median(a)), n_above_gate=int((a > gate).sum()))


def ball(fid, keys, priors, n, rng, scale, sig_mc):
    pts = []; tries = 0
    while len(pts) < n and tries < 200*n:
        tries += 1; p = {}
        for k in keys:
            v = fid[k]; Pk = priors[k]
            if k == 'chirp_mass': v = v*(1 + scale*sig_mc*rng.normal())
            elif k == 'mass_ratio': v = v + scale*0.1*rng.normal()
            elif k in ('chi_1', 'chi_2'): v = v + scale*0.25*(Pk.maximum - Pk.minimum)*rng.normal()
            elif k == 'theta_jn': v = v + scale*0.3*rng.normal()
            elif k == 'psi': v = (v + scale*0.5*rng.normal()) % np.pi
            elif k == 'geocent_time': v = v + scale*3e-4*rng.normal()
            elif k == 'eos_index': v = v + scale*100*rng.normal()
            p[k] = float(v)
        if not all(priors[k].minimum <= p[k] <= priors[k].maximum for k in keys): continue
        if priors.constraint_keys and not priors.evaluate_constraints(dict(p)): continue
        pts.append(p)
    return pts


def displaced(ns, base, keys, priors, n, rng):
    N = ns['RTAB'].n(); cand = []
    for k in range(N):
        p = {kk: base[kk] for kk in keys}; p['eos_index'] = k + float(rng.uniform(0.05, 0.95))
        if priors.evaluate_constraints(dict(p)): cand.append((fcut_of(ns, p), p))
    if not cand: return []
    cand.sort(key=lambda t: t[0]); edges = np.linspace(0, len(cand), n + 1).astype(int); out = []
    for i in range(n):
        if edges[i + 1] > edges[i]: out.append(cand[int(rng.integers(edges[i], edges[i + 1]))][1])
    return out


def run_entry(entry, idx):
    import bilby
    seed = SEED0 + 1000*idx
    outdir = os.path.join(HERE, 'scratch', 'pointwise', entry['tag']); os.makedirs(outdir, exist_ok=True)
    res = dict(tag=entry['tag'], line=entry['line'], seed=seed, started=stamp(), gate=G, code=CODE, code_sha256=CODE_SHA)
    TPL = os.path.join(HERE, 'pointwise', 'lookup_template.npz'); res['lookup_from_template'] = False
    if os.path.exists(TPL):
        import shutil
        ns0 = rebuild(entry, outdir, upto="if __name__ == '__main__':"); dml = os.path.join(outdir, ns0['LABEL_ID'] + '_distance_marginalization_lookup.npz'); del ns0
        if not os.path.exists(dml): shutil.copyfile(TPL, dml); res['lookup_from_template'] = True; res['lookup_template_sha256'] = sha256_file(TPL)
    t0 = time.time(); ns = rebuild(entry, outdir); res['t_build_candidate_s'] = time.time() - t0
    if not os.path.exists(TPL) and os.path.exists(ns['DMLOOKUP']):
        import shutil
        tmp = TPL + '.%d.tmp' % os.getpid(); shutil.copyfile(ns['DMLOOKUP'], tmp)
        try: os.link(tmp, TPL)
        except FileExistsError: pass
        os.remove(tmp)
    if res['lookup_from_template']:
        res['lookup_equal_to_template'] = bool(np.array_equal(ns['like']._dist_margd_loglikelihood_array, np.load(TPL)['lookup_table']))
    bilby.core.utils.logger.setLevel('WARNING')
    rb, priors, priors_orig, ifos, wfg = ns['like'], ns['priors'], ns['priors_orig'], ns['ifos'], ns['wfg']
    assert type(rb).__name__ == 'RelativeBinningGravitationalWaveTransient', type(rb).__name__
    res.update(label=ns['LABEL'], run_id=ns['RUN_ID'], injection=ns['hyp'], rec=ns['rec'], matched=bool(ns['MATCHED']), duration=float(wfg.duration),
               rb_bins=int(rb.number_of_bins), rb_band=[float(rb.bin_freqs[0]), float(rb.bin_freqs[-1])], fiducial=ns['FID'], fit=ns['RBFIT'],
               identity_gwss=ns['IDENTITY']['gwss'], noise_seed_used=(int(ns['NSEED_ACT']) if 'NSEED_ACT' in ns else None))
    t0 = time.time()
    mb = bilby.gw.likelihood.MBGravitationalWaveTransient(interferometers=ifos, waveform_generator=wfg, reference_chirp_mass=priors_orig['chirp_mass'].minimum,
            priors=copy.deepcopy(priors_orig), phase_marginalization=True, distance_marginalization=ns['DMARG'], distance_marginalization_lookup_table=ns['DMLOOKUP'])
    res['t_build_mb_s'] = time.time() - t0
    full = bilby.gw.likelihood.GravitationalWaveTransient(interferometers=ifos, waveform_generator=ns['_wfg']('full'), priors=copy.deepcopy(priors_orig),
            distance_marginalization=ns['DMARG'], phase_marginalization=True, distance_marginalization_lookup_table=ns['DMLOOKUP'])
    res['same_lookup_table'] = bool(np.array_equal(rb._dist_margd_loglikelihood_array, mb._dist_margd_loglikelihood_array)
                                    and np.array_equal(rb._dist_margd_loglikelihood_array, full._dist_margd_loglikelihood_array))
    keys = list(ns['RBKEYS'])
    fixed = {k: float(v) for k, v in priors.items() if isinstance(v, (float, int))}
    fixed.update({k: float(v.peak) for k, v in priors.items() if isinstance(v, bilby.core.prior.DeltaFunction)})
    isNS = ns['rec'] == 'NS'; rng = np.random.default_rng(seed); bilby.core.utils.random.seed(seed)
    pinj = {k: ns['FID0'][k] for k in keys}; pfid = {k: ns['FID'][k] for k in keys}
    S = priors.sample(P['prior']); cls = []; pts = []
    for j in range(P['prior']): pts.append({k: float(S[k][j]) for k in keys}); cls.append('prior')
    lnl_inj_mb = float(lnl_all(mb, [pinj], fixed)[0]); res['lnl_inj_mb'] = lnl_inj_mb
    sig = 2.5e-5*(pinj['chirp_mass']/0.335)**(5/3); scale = 1.0; tried = []
    for it in range(5):
        tr = ball(pinj, keys, priors, 30, rng, scale, sig); lt = lnl_all(mb, tr, fixed); frac = float(np.mean(lt > lnl_inj_mb - 10)); tried.append((scale, frac))
        if frac < 0.3: scale /= 2
        elif frac > 0.9 and it == 0: scale *= 1.5
        else: break
    near = ball(pinj, keys, priors, P['near'], rng, scale, sig); res['near_source'] = 'ball(scale %.4g, sigma_Mc/Mc %.3g, tries %s)' % (scale, sig, tried)
    pts += near; cls += ['near']*len(near)
    l_near = lnl_all(mb, near, fixed); pfit = dict(near[int(np.argmax(l_near))]) if ns['MATCHED'] else dict(pfid)
    if isNS:
        dp = displaced(ns, pfit, keys, priors, P['displaced'], rng); pts += dp; cls += ['disp']*len(dp)
    pts += [pinj, pfid, pfit]; cls += ['inj', 'fid', 'fit']; cls = np.array(cls)
    l_mb = lnl_all(mb, pts, fixed); l_rb = lnl_all(rb, pts, fixed); d = l_rb - l_mb
    ni = np.where(cls == 'near')[0]; top = ni[np.argsort(l_mb[ni])[::-1][:5]]; rest = rng.choice(np.setdiff1d(ni, top), size=min(3, len(ni) - len(top)), replace=False)
    di = np.where(cls == 'disp')[0]
    if len(di):
        fcd = np.array([fcut_of(ns, pts[i]) for i in di]); order = di[np.argsort(fcd)]; dsel = order[np.unique(np.linspace(0, len(order) - 1, 4).astype(int))]
    else:
        dsel = np.array([], int)
    fidx = np.concatenate([np.where(np.isin(cls, ['inj', 'fid', 'fit']))[0], top, rest, dsel, np.where(cls == 'prior')[0][:2]]).astype(int)
    t0 = time.process_time(); l_full = lnl_all(full, [pts[i] for i in fidx], fixed); cpu_full = (time.process_time() - t0)/len(fidx)
    c_mb, c_rb, w_mb, w_rb = timed_interleaved(mb, rb, near[:P['timing']], fixed)
    per = {c: stats(d[cls == c], G) for c in np.unique(cls)}
    g_mb = stats(d, G); g_full = stats(l_rb[fidx] - l_full, G); i_mbfull = stats(l_mb[fidx] - l_full, G)
    pass_mb = bool(g_mb['n_nonfinite'] == 0 and g_mb['max'] <= G); pass_full = bool(g_full['n_nonfinite'] == 0 and g_full['max'] <= G)
    res.update(cls=cls.tolist(), lnl_mb=l_mb.tolist(), lnl_rb=l_rb.tolist(), full_idx=fidx.tolist(), lnl_full=l_full.tolist(), stats_per_class=per,
               gate_rb_vs_mb=g_mb, gate_rb_vs_full=g_full, info_mb_vs_full=i_mbfull, pass_rb_vs_mb=pass_mb, pass_rb_vs_full=pass_full, pass_all=bool(pass_mb and pass_full),
               cpu_per_call_mb_s=c_mb, cpu_per_call_rb_s=c_rb, wall_per_call_mb_s=w_mb, wall_per_call_rb_s=w_rb, speedup_cpu=c_mb/c_rb, speedup_wall=w_mb/w_rb,
               cpu_full_s=cpu_full, load_at_end=open('/proc/loadavg').read().split()[0],
               fcut_fid=fcut_of(ns, ns['FID']) if isNS else None, maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, finished=stamp())
    del rb, mb, full, ns
    return res


def main():
    assert sha256_file(CODE) == CODE_SHA, 'v16rb checksum differs'
    os.chdir(HERE)
    for d in ('results', 'logs', 'claims'): os.makedirs(os.path.join('pointwise', d), exist_ok=True)
    C = configs()
    if sys.argv[1] == 'worker':
        import subprocess
        name = sys.argv[2]
        for i, e in enumerate(C):
            if os.path.exists(os.path.join('pointwise', 'results', e['tag'] + '.json')): continue
            try: os.mkdir(os.path.join('pointwise', 'claims', e['tag']))
            except FileExistsError: continue
            while True:
                avail = int([l for l in open('/proc/meminfo') if l.startswith('MemAvailable')][0].split()[1])//1024
                if avail >= 5000: break
                print('[%s] %s waiting before %s: MemAvailable %d MB' % (stamp(), name, e['tag'], avail), flush=True); time.sleep(20)
            print('[%s] %s start %d %s' % (stamp(), name, i, e['tag']), flush=True)
            env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', NUMBA_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg')
            r = subprocess.run(['systemd-run', '--user', '--scope', '-q', '-p', 'MemoryHigh=3500M', '-p', 'MemoryMax=5G', '-p', 'CPUQuota=100%', 'nice', '-n', '19',
                                sys.executable, '-I', os.path.abspath(__file__), 'one', e['tag']], env=env, stdin=subprocess.DEVNULL)
            print('[%s] %s exit %d %s' % (stamp(), name, r.returncode, e['tag']), flush=True)
        print('[%s] %s: nothing left to claim' % (stamp(), name), flush=True); return
    tag = sys.argv[2]; i = [k for k, e in enumerate(C) if e['tag'] == tag][0]; e = C[i]; name = 'one'
    out = os.path.join('pointwise', 'results', e['tag'] + '.json')
    if os.path.exists(out): return
    if True:
        rc = 0; res = None
        with open(os.path.join('pointwise', 'logs', e['tag'] + '.log'), 'w') as fh, contextlib.redirect_stdout(fh), contextlib.redirect_stderr(fh):
            try:
                res = run_entry(e, i)
            except SystemExit as ex:
                rc = ex.code if isinstance(ex.code, int) else 1; traceback.print_exc()
            except Exception:
                rc = 1; traceback.print_exc()
        if res is not None:
            with open(out, 'x') as fh: json.dump(res, fh, indent=1)
            print('[%s] %s end %d %s: %s; RB-MB max %.2e, RB-full max %.2e, MB-full max %.2e; cpu x%.2f wall x%.2f; bins %d' % (stamp(), name, i, e['tag'],
                  'PASS' if res['pass_all'] else 'FAIL', res['gate_rb_vs_mb'].get('max', float('nan')), res['gate_rb_vs_full'].get('max', float('nan')),
                  res['info_mb_vs_full'].get('max', float('nan')), res['speedup_cpu'], res['speedup_wall'], res['rb_bins']), flush=True)
        else:
            print('[%s] %s end %d %s: ERROR rc %s (see pointwise/logs/%s.log)' % (stamp(), name, i, e['tag'], rc, e['tag']), flush=True); sys.exit(1)


if __name__ == '__main__':
    main()
