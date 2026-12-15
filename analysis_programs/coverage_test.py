"""Coverage test: for each parameter, counts how often the 90 % credible interval contains the injected value and applies the two-sided binomial test against 0.90 (pass at p >= 0.01).
Usage: python coverage_test.py OUT_JSON RESULT_JSON [RESULT_JSON ...]       python coverage_test.py OUT_JSON --list FILE (one result path per line)
       python coverage_test.py selftest                                     python coverage_test.py calibrate OUT_JSON [--reps 200] [--sizes 100,1000]
                                                                              [--nsamp 2000] [--seed 20261211] [--extra-reps 50]
"""
import sys, os, json, math, re, hashlib, time
import numpy as np

PARAMS = ['chirp_mass', 'mass_ratio', 'chi_1', 'chi_2', 'luminosity_distance', 'theta_jn', 'ra', 'dec', 'psi', 'geocent_time']
CRED = 0.90
P0 = 0.90
ALPHA = 0.01
EDGE_GAP_FACTOR = 10.0
EDGE_FRACTION = 0.02
EDGE_MIN_SAMPLES = 5
MIN_SAMPLES = 200
MARG_FLAGS = {'distance_marginalization': ['luminosity_distance'], 'phase_marginalization': ['phase'], 'time_marginalization': ['geocent_time'],
              'calibration_marginalization': ['recalib_']}
RULE = ('coverage_v2: tested = parameters with a posterior (fixed: DeltaFunction prior; marginalised without reconstruction; single-valued column: not '
        'tested and listed); 90 % HPD interval from sorted samples, located on one half of the samples and read on the other half (no selection bias), '
        'shortest arc for periodic priors, closed at a finite prior bound when the density there is at least that at the interval\'s other end '
        '(decided on the first half; gap to the bound <= 10 outermost spacings); '
        'ln BF < 0 = miss; two-sided exact binomial test against 0.90 per tested parameter, pass p >= 0.01; '
        'equal-tailed interval reported for information')


class CoverageError(Exception):
    pass


def models_of(label):
    m = re.search(r'(NS|PBH)inj_(NS|PBH)(low)?rec', label)
    if not m: raise CoverageError('label %s does not name the injection and recovery models' % label)
    return m.group(1), m.group(2), m.group(2) + (m.group(3) or '')

def injected(ip, k):
    if k in ('chi_1', 'chi_2'):
        i = k[-1]
        if k in ip: return float(ip[k])
        return float(ip['a_' + i])*math.cos(float(ip['tilt_' + i]))
    if k not in ip: raise CoverageError('injection parameters have no %s' % k)
    return float(ip[k])

def _finite(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None

def prior_info(pr):
    if pr is None: return dict(kind='none', lo=None, hi=None, periodic=False, name=None)
    if isinstance(pr, bool): raise CoverageError('prior given as a boolean')
    if isinstance(pr, (int, float)): return dict(kind='delta', lo=None, hi=None, periodic=False, name='number')
    if isinstance(pr, dict):
        name = pr.get('__name__', ''); kw = pr.get('kwargs', {}) or {}
        if name == 'DeltaFunction': return dict(kind='delta', lo=None, hi=None, periodic=False, name=name)
        if name == 'Constraint': return dict(kind='constraint', lo=None, hi=None, periodic=False, name=name)
        return dict(kind='dist', lo=_finite(kw.get('minimum')), hi=_finite(kw.get('maximum')), periodic=(kw.get('boundary') == 'periodic'), name=name)
    if isinstance(pr, str):
        s = pr.strip()
        if _finite(s) is not None: return dict(kind='delta', lo=None, hi=None, periodic=False, name='number')
        name = s.split('(')[0].split('.')[-1]
        if name == 'DeltaFunction': return dict(kind='delta', lo=None, hi=None, periodic=False, name=name)
        if name == 'Constraint': return dict(kind='constraint', lo=None, hi=None, periodic=False, name=name)
        lo = re.search(r'minimum=([-+0-9.eE]+|-?inf)', s); hi = re.search(r'maximum=([-+0-9.eE]+|-?inf)', s)
        return dict(kind='dist', lo=_finite(lo.group(1)) if lo else None, hi=_finite(hi.group(1)) if hi else None,
                    periodic=bool(re.search(r"boundary=['\"]periodic['\"]", s)), name=name)
    raise CoverageError('prior of unknown form: %r' % (pr,))

def marginalised_names(meta):
    lk = (meta or {}).get('likelihood', {}) or {}
    out = []
    for flag, names in MARG_FLAGS.items():
        if lk.get(flag) is True: out += names
    return out

def is_marginalised(k, marg):
    return any(k == m or (m.endswith('_') and k.startswith(m)) for m in marg)

def noise_of(path, label, inj, rec_full):
    cfg = path[:-len('_result.json')] + '_config.json' if path.endswith('_result.json') else None
    if cfg and os.path.exists(cfg):
        c = json.load(open(cfg)); idt = c.get('identity', {}) or {}; g = idt.get('gwss', {}) or {}; argv = idt.get('argv', {}) or {}
        if argv and (argv.get('injection') != inj or argv.get('recovery') != rec_full):
            raise CoverageError('%s: config names injection %r / recovery %r, the label %s / %s' % (label, argv.get('injection'), argv.get('recovery'), inj, rec_full))
        return ('gaussian' if str(g.get('GWSS_NOISE_SEED', '')).strip() else 'zero'), 'config'
    if re.search(r'_n\d+(?=_|$)', label): return 'gaussian', 'label tag'
    if label.startswith('fast_'): return 'zero', 'label (no noise tag)'
    return 'unknown', 'no config, no label convention'

def label_seed(label):
    return int(hashlib.sha256(label.encode()).hexdigest()[:16], 16)


def k_of(h):
    return int(math.ceil(CRED*(h + 1) - 1e-9)) + 1

def _halves(X, perm):
    if perm is not None: X = np.take_along_axis(X, perm, axis=1)
    h = X.shape[1]//2
    return np.sort(X[:, :h], axis=1), np.sort(X[:, h:2*h], axis=1), h

def hpd_split(X, v, lo=None, hi=None, periodic=False, perm=None):
    X = np.asarray(X, float); v = np.broadcast_to(np.asarray(v, float), (X.shape[0],)).astype(float); R, n = X.shape; r = np.arange(R)
    if n < MIN_SAMPLES: raise CoverageError('%d posterior samples (at least %d needed)' % (n, MIN_SAMPLES))
    if periodic:
        if lo is None or hi is None or not hi > lo: raise CoverageError('periodic parameter without finite prior bounds')
        P = hi - lo; A, B, h = _halves(np.mod(X - lo, P), perm); k = k_of(h)
        Ae = np.concatenate([A, A[:, :k - 1] + P], axis=1)
        i = np.argmin(Ae[:, k - 1:k - 1 + h] - Ae[:, :h], axis=1); a0 = Ae[r, i]; a1 = Ae[r, i + k - 1]
        c = np.mod(0.5*(a0 + a1 + P), P)
        A2 = np.sort(np.mod(A - c[:, None], P), axis=1); B2 = np.sort(np.mod(B - c[:, None], P), axis=1)
        j = np.sum(A2 < np.mod(a0 - c, P)[:, None], axis=1)
        L2 = B2[r, j]; U2 = B2[r, j + k - 1]; v2 = np.mod(v - lo - c, P)
        L = lo + np.mod(L2 + c, P); return L, L + (U2 - L2), (v2 >= L2) & (v2 <= U2)
    ref = v.copy()
    A, B, h = _halves(X - ref[:, None], perm); k = k_of(h)
    i = np.argmin(A[:, k - 1:] - A[:, :h - k + 1], axis=1); L = B[r, i]; U = B[r, i + k - 1]
    lo_r = None if lo is None else lo - ref; hi_r = None if hi is None else hi - ref
    up, dn = _edge_decision(A, k - 1, lo_r, hi_r)
    if hi is not None: L = np.where(up, B[:, h - k + 1], L); U = np.where(up, hi_r, U)
    if lo is not None: L = np.where(dn, lo_r, L); U = np.where(dn, B[:, k - 2], U)
    return L + ref, U + ref, (L <= 0.0) & (U >= 0.0)

def _edge_decision(S, kk, lo_r, hi_r):
    R, h = S.shape; m = max(EDGE_MIN_SAMPLES, int(math.ceil(EDGE_FRACTION*h))); hm = max(1, m//2); tiny = 1e-300
    up = np.zeros(R, bool); dn = np.zeros(R, bool); ru = np.zeros(R); rd = np.zeros(R)
    if hi_r is not None:
        e = h - kk
        ru = (m/np.maximum(hi_r - S[:, h - m], tiny))/(2*hm/np.maximum(S[:, e + hm] - S[:, e - hm], tiny))
        up = (S[:, -1] <= hi_r) & (hi_r - S[:, -1] <= EDGE_GAP_FACTOR*(S[:, -1] - S[:, -1 - m])/m) & (ru >= 1.0)
    if lo_r is not None:
        e = kk - 1
        rd = (m/np.maximum(S[:, m - 1] - lo_r, tiny))/(2*hm/np.maximum(S[:, e + hm] - S[:, e - hm], tiny))
        dn = (S[:, 0] >= lo_r) & (S[:, 0] - lo_r <= EDGE_GAP_FACTOR*(S[:, m] - S[:, 0])/m) & (rd >= 1.0)
    both = up & dn
    return up & ~(both & (rd > ru)), dn & ~(both & (ru >= rd))

def hpd_plain(X, v, lo=None, hi=None):
    X = np.sort(np.asarray(X, float), axis=1); R, n = X.shape; r = np.arange(R); k = int(math.ceil(CRED*n - 1e-9))
    i = np.argmin(X[:, k - 1:] - X[:, :n - k + 1], axis=1); L = X[r, i]; U = X[r, i + k - 1]
    up, dn = _edge_decision(X, k, lo, hi)
    if hi is not None: L = np.where(up, X[:, n - k], L); U = np.where(up, hi, U)
    if lo is not None: L = np.where(dn, lo, L); U = np.where(dn, X[:, k - 1], U)
    return (np.asarray(v) >= L) & (np.asarray(v) <= U)

def central_inside(X, v):
    lo5, hi95 = np.percentile(np.asarray(X, float), [5, 95], axis=1); return (np.asarray(v) >= lo5) & (np.asarray(v) <= hi95)


def param_state(k, priors, post, marg):
    x = None if k not in post else np.asarray(post[k], float)
    nuniq = 0 if x is None else np.unique(x[np.isfinite(x)]).size
    if x is not None and not np.all(np.isfinite(x)): raise CoverageError('%s: non-finite posterior samples' % k)
    if is_marginalised(k, marg):
        if x is None or nuniq <= 1: return 'marginalised', None, None
        return 'tested (reconstructed)', x, dict(kind='none', lo=None, hi=None, periodic=False, name=None)
    pi = prior_info(priors.get(k))
    if pi['kind'] == 'delta':
        if x is not None and nuniq > 1: raise CoverageError('%s: DeltaFunction prior but %d different posterior values and no marginalisation flag' % (k, nuniq))
        return 'fixed', None, pi
    if x is None: return 'absent', None, pi
    if nuniq <= 1: return 'not sampled', None, pi
    return 'tested', x, pi

def coverage(paths):
    from scipy.stats import binomtest, binom
    rows, skipped = [], []
    for p in paths:
        r = json.load(open(p)); lab = r.get('label') or os.path.basename(p); inj, rec, rec_full = models_of(lab)
        noise, noise_src = noise_of(p, lab, inj, rec_full)
        if inj != rec: skipped.append(lab); continue
        post = r['posterior']; post = post.get('content', post); ip = r['injection_parameters']
        lbf = r.get('log_bayes_factor'); found = lbf is not None and math.isfinite(float(lbf)) and float(lbf) >= 0
        priors = {kk: vv for kk, vv in (r.get('priors') or {}).items() if not kk.startswith('__')}; marg = marginalised_names(r.get('meta_data'))
        row = dict(label=lab, path=p, injection=inj, recovery=rec_full, found=bool(found), log_bayes_factor=lbf, noise=noise, noise_source=noise_src,
                   n_samples=None, state={}, covered={}, covered_central={}, interval={})
        perm = None
        for k in PARAMS:
            try:
                state, x, pi = param_state(k, priors, post, marg)
            except CoverageError as e:
                raise CoverageError('%s: %s' % (lab, e))
            row['state'][k] = state
            if not state.startswith('tested'):
                row['covered'][k] = None; row['covered_central'][k] = None; continue
            if perm is None:
                row['n_samples'] = int(x.size); perm = np.random.default_rng(label_seed(lab)).permutation(x.size)[None, :]
            if x.size != row['n_samples']: raise CoverageError('%s: posterior columns of different lengths' % lab)
            v = injected(ip, k)
            L, U, ins = hpd_split(x[None, :], [v], pi['lo'], pi['hi'], pi['periodic'], perm)
            row['covered'][k] = bool(found and ins[0]); row['covered_central'][k] = bool(found and central_inside(x[None, :], [v])[0])
            row['interval'][k] = [float(L[0]), float(U[0])]
        rows.append(row)
    n_all = len(rows); res = {}; lists = dict(tested=[], fixed=[], marginalised=[], not_sampled=[], absent=[], mixed=[])
    for k in PARAMS:
        states = [rw['state'][k] for rw in rows]; tested = [rw for rw in rows if rw['state'][k].startswith('tested')]; n = len(tested)
        reasons = {s: sum(1 for t in states if t == s) for s in sorted(set(states)) if not s.startswith('tested')}
        if n == 0:
            status = (list(reasons)[0] if len(reasons) == 1 else 'not tested (mixed)') if reasons else 'no matched recoveries'
            res[k] = dict(status=status, reasons=reasons, covered=None, n=0, fraction=None, p_value=None, passed=None)
            {'fixed': lists['fixed'], 'marginalised': lists['marginalised'], 'not sampled': lists['not_sampled'], 'absent': lists['absent']}.get(status, lists['mixed']).append(k)
            continue
        c = sum(rw['covered'][k] for rw in tested); cc = sum(rw['covered_central'][k] for rw in tested)
        p = float(binomtest(c, n, P0, alternative='two-sided').pvalue); pc = float(binomtest(cc, n, P0, alternative='two-sided').pvalue)
        res[k] = dict(status='tested', reasons=reasons, covered=c, n=n, fraction=c/n, p_value=p, passed=bool(p >= ALPHA),
                      p_value_low_side=float(binom.cdf(c, n, P0)), reconstructed=sum(1 for t in states if t == 'tested (reconstructed)'),
                      not_tested_in=[rw['label'] for rw in rows if not rw['state'][k].startswith('tested')],
                      central=dict(covered=cc, fraction=cc/n, p_value=pc, passed=bool(pc >= ALPHA)))
        lists['tested'].append(k)
    nz = sum(rw['noise'] == 'zero' for rw in rows); ng = sum(rw['noise'] == 'gaussian' for rw in rows); nu = n_all - nz - ng
    notes = []
    if nz: notes.append('%d of %d matched recoveries are noise-free injections: for them the expected covered fraction is close to 1 for any credible '
                        'interval, so the two-sided test against 0.90 is not a calibration test of those recoveries (p_value_low_side: one-sided test '
                        'for too few covered, information only)' % (nz, n_all))
    if nu: notes.append('%d matched recoveries with unknown noise (no config file, no label convention)' % nu)
    for k in lists['tested']:
        if res[k]['reasons']: notes.append('%s is tested in %d recoveries and not tested in %d (%s)' % (k, res[k]['n'], n_all - res[k]['n'], res[k]['reasons']))
    tested_ok = [res[k]['passed'] for k in lists['tested']]
    return dict(rule=RULE, version='coverage_v2', n_matched=n_all, not_found=[rw['label'] for rw in rows if not rw['found']], skipped_unmatched=len(skipped),
                skipped_unmatched_labels=skipped, parameters=res, tested_parameters=lists['tested'], fixed_parameters=lists['fixed'],
                marginalised_parameters=lists['marginalised'], not_sampled_parameters=lists['not_sampled'], absent_parameters=lists['absent'],
                mixed_parameters=lists['mixed'], noise_free_matched=nz, gaussian_noise_matched=ng, unknown_noise_matched=nu, notes=notes,
                all_passed=bool(n_all and tested_ok and all(tested_ok)),
                settings=dict(cred=CRED, p0=P0, alpha=ALPHA, edge_gap_factor=EDGE_GAP_FACTOR, edge_fraction=EDGE_FRACTION, edge_min_samples=EDGE_MIN_SAMPLES,
                              min_samples=MIN_SAMPLES, params=PARAMS), rows=rows)

def summary_line(o):
    parts = []
    for k, v in o['parameters'].items():
        if v['status'] == 'tested': parts.append('%s %d/%d p=%.3g %s' % (k, v['covered'], v['n'], v['p_value'], 'pass' if v['passed'] else 'FAIL'))
        else: parts.append('%s %s' % (k, v['status']))
    return 'COVERAGE v2: %d matched recoveries (%d noise-free), %d without the signal, %d unmatched skipped; %s; all tested passed: %s' % (
        o['n_matched'], o['noise_free_matched'], len(o['not_found']), o['skipped_unmatched'], ', '.join(parts), o['all_passed'])


from math import pi as PI

def _tn(mu, sig, lo, hi, size, rng):
    from scipy.special import ndtr, ndtri
    mu = np.asarray(mu, float); sig = np.broadcast_to(np.asarray(sig, float), mu.shape)
    a = (lo - mu)/sig; b = (hi - mu)/sig; flip = a > 0
    a2 = np.where(flip, -b, a); b2 = np.where(flip, -a, b); Fa = ndtr(a2); Fb = ndtr(b2)
    z = ndtri(Fa[:, None] + rng.random((mu.size, size))*(Fb - Fa)[:, None]); z = np.clip(z, a2[:, None], b2[:, None])
    return mu[:, None] + sig[:, None]*np.where(flip[:, None], -z, z)

def _rejection_rows(propose, accept_prob, R, size, rng):
    out = np.empty((R, size)); filled = np.zeros(R, int); pending = np.arange(R)
    while pending.size:
        need = size - filled[pending]; M = int(need.max()*2.5) + 32
        x = propose(pending, M); acc = rng.random(x.shape) < accept_prob(x, pending)
        for j, row in enumerate(pending):
            t = x[j][acc[j]][:need[j]]; out[row, filled[row]:filled[row] + t.size] = t; filled[row] += t.size
        pending = pending[filled[pending] < size]
    return out

Q_LO, Q_HI = 0.125, 1.0
def _logw_q(q): return 0.4*np.log1p(q) - 1.2*np.log(q)

def _q_prior(N, rng):
    a, b = Q_LO**-0.2, Q_HI**-0.2; out = np.empty(0)
    while out.size < N:
        q = (a - rng.random(2*N)*(a - b))**-5.0
        out = np.concatenate([out, q[rng.random(2*N) < ((1 + q)/(1 + Q_HI))**0.4]])
    return out[:N]

def _q_post(d, sig, size, rng):
    slope = (_logw_q(Q_HI) - _logw_q(Q_LO))/(Q_HI - Q_LO); mu2 = d + sig**2*slope
    return _rejection_rows(lambda rows, M: _tn(mu2[rows], sig, Q_LO, Q_HI, M, rng),
                           lambda x, rows: np.exp(_logw_q(x) - (_logw_q(Q_LO) + (x - Q_LO)*slope)), d.size, size, rng)

TOY = dict(chirp_mass=((0.300, 0.302), False, 1e-4, 'UniformInComponentsChirpMass'),
           mass_ratio=((Q_LO, Q_HI), False, 0.15, 'UniformInComponentsMassRatio'),
           chi_1=((-0.05, 0.05), False, 0.03, 'Uniform'),
           chi_2=((-0.05, 0.05), False, 0.5, 'Uniform'),
           theta_jn=((0.0, PI), False, 0.4, 'Sine'),
           psi=((0.0, PI), True, 0.25, 'Uniform'),
           geocent_time=((-0.1, 0.1), False, 2e-4, 'Uniform'))
TOY_FIXED = dict(ra=4.0143, dec=1.0136)
TOY_DIST_REF = 757.3624650455948

def toy_draw(N, nsamp, rng, zero_noise=False, q_fixed=None):
    truth, post = {}, {}
    for k, ((lo, hi), periodic, s, _) in TOY.items():
        if k == 'mass_ratio': t = np.full(N, float(q_fixed)) if q_fixed is not None else _q_prior(N, rng)
        elif k == 'theta_jn': t = np.arccos(1 - 2*rng.random(N))
        else: t = lo + (hi - lo)*rng.random(N)
        if k == 'psi':
            comp = np.zeros(N) if zero_noise else (rng.random(N) < 0.5)*1.0
            d = np.mod(t + comp*PI/2 + (0.0 if zero_noise else s*rng.normal(size=N)), PI)
            pc = (rng.random((N, nsamp)) < 0.5)*1.0
            post[k] = np.mod(d[:, None] - pc*PI/2 + s*rng.normal(size=(N, nsamp)), PI)
        else:
            d = t if zero_noise else t + s*rng.normal(size=N)
            if k == 'mass_ratio': post[k] = _q_post(d, s, nsamp, rng)
            elif k == 'theta_jn': post[k] = _rejection_rows(lambda rows, M, d=d, s=s: _tn(d[rows], s, 0.0, PI, M, rng), lambda x, rows: np.sin(x), N, nsamp, rng)
            else: post[k] = _tn(d, s, lo, hi, nsamp, rng)
        truth[k] = t
    return truth, post

def _binom_nominal(N):
    from scipy.stats import binomtest, binom
    ks = np.arange(N + 1); pv = np.array([binomtest(int(c), N, P0).pvalue for c in ks]); return float(np.sum(binom.pmf(ks, N, P0)[pv >= ALPHA]))

def calibrate(out_path, reps=200, sizes=(100, 1000), nsamp=2000, seed=20261211, extra_reps=50):
    from scipy.stats import binomtest
    if os.path.exists(out_path): raise CoverageError('%s exists' % out_path)
    rng = np.random.default_rng(seed); t0 = time.time(); out = dict(version='coverage_v2 calibrate', seed=seed, reps=reps, sizes=list(sizes), nsamp=nsamp,
                                                                        toy={k: dict(prior=list(v[0]), periodic=v[1], likelihood_sd=v[2], prior_name=v[3]) for k, v in TOY.items()}, results={})
    def one_set(N, **kw):
        truth, post = toy_draw(N, nsamp, rng, **kw); res = {}
        for k, ((lo, hi), periodic, s, _) in TOY.items():
            ins = hpd_split(post[k], truth[k], lo, hi, periodic)[2]
            pl = hpd_plain(post[k], truth[k], lo, hi) if not periodic else None
            ce = central_inside(post[k], truth[k])
            res[k] = (int(ins.sum()), None if pl is None else int(pl.sum()), int(ce.sum()))
        return res
    for N in sizes:
        nom = _binom_nominal(N); acc = {k: dict(hpd=[], plain=[], central=[]) for k in TOY}
        for rep in range(reps):
            res = one_set(N)
            for k, (a, b, c) in res.items():
                acc[k]['hpd'].append(a); acc[k]['central'].append(c)
                if b is not None: acc[k]['plain'].append(b)
            if (rep + 1) % 20 == 0: print('calibrate N %d: %d of %d repetitions (%.0f s)' % (N, rep + 1, reps, time.time() - t0), flush=True)
        R = {}; allpass = np.ones(reps, bool)
        for k in TOY:
            row = {}
            for kind in ('hpd', 'plain', 'central'):
                cnt = np.array(acc[k][kind])
                if cnt.size == 0: continue
                passed = np.array([binomtest(int(c), N, P0).pvalue >= ALPHA for c in cnt]); tot = cnt.sum(); T = cnt.size*N
                row[kind] = dict(coverage=float(tot/T), coverage_se=math.sqrt(P0*(1 - P0)/T), z=float((tot/T - P0)/math.sqrt(P0*(1 - P0)/T)),
                                 pass_fraction=float(passed.mean()), pass_fraction_se=float(math.sqrt(max(passed.mean()*(1 - passed.mean()), 1e-12)/cnt.size)),
                                 mean_fraction_sd_over_reps=float(np.std(cnt/N)))
                if kind == 'hpd': allpass &= passed
            R[k] = row
        out['results']['N%d' % N] = dict(nominal_pass_rate=nom, nominal_all_7=nom**len(TOY), all_parameters_pass_fraction=float(allpass.mean()), parameters=R)
    for name, kw in (('zero_noise', dict(zero_noise=True)), ('q_fixed_at_edge_1', dict(q_fixed=1.0))):
        N = max(sizes); acc = {k: [0, 0] for k in TOY}; passes = {k: 0 for k in TOY}
        for rep in range(extra_reps):
            truth, post = toy_draw(N, nsamp, rng, **kw)
            for k, ((lo, hi), periodic, s, _) in TOY.items():
                a = int(hpd_split(post[k], truth[k], lo, hi, periodic)[2].sum()); c = int(central_inside(post[k], truth[k]).sum())
                acc[k][0] += a; acc[k][1] += c; passes[k] += binomtest(a, N, P0).pvalue >= ALPHA
        out['results'][name] = dict(N=N, reps=extra_reps, parameters={k: dict(hpd_coverage=acc[k][0]/(N*extra_reps), central_coverage=acc[k][1]/(N*extra_reps),
                                                                              hpd_pass_fraction=passes[k]/extra_reps) for k in TOY})
        print('calibrate %s done (%.0f s)' % (name, time.time() - t0), flush=True)
    out['seconds'] = time.time() - t0
    json.dump(out, open(out_path, 'x'), indent=1)
    for N in sizes:
        b = out['results']['N%d' % N]; print('N = %d injections, %d repetitions, %d posterior samples each: nominal pass rate %.4f; all 7 parameters pass in %.3f (nominal %.3f)'
                                              % (N, reps, nsamp, b['nominal_pass_rate'], b['all_parameters_pass_fraction'], b['nominal_all_7']))
        for k, v in b['parameters'].items():
            h = v['hpd']; s = ('plain %.4f (z %+.1f)' % (v['plain']['coverage'], v['plain']['z'])) if 'plain' in v else 'plain -'
            print('  %-13s HPD coverage %.4f +- %.4f (z %+.1f), passes %.3f +- %.3f | %s | central %.4f, passes %.3f'
                  % (k, h['coverage'], h['coverage_se'], h['z'], h['pass_fraction'], h['pass_fraction_se'], s, v['central']['coverage'], v['central']['pass_fraction']))
    for name in ('zero_noise', 'q_fixed_at_edge_1'):
        b = out['results'][name]; print('%s (N = %d, %d repetitions): %s' % (name, b['N'], b['reps'], ', '.join('%s HPD %.3f central %.3f passes %.2f' % (
            k, v['hpd_coverage'], v['central_coverage'], v['hpd_pass_fraction']) for k, v in b['parameters'].items())))
    return out


def _write_toy_result(d, label, truth_row, post_row, lnbf=10.0, noise_seed=None, write_config=True, extra_post=None, extra_priors=None, meta=None):
    priors = {k: dict(__prior__=True, __module__='bilby', __name__=TOY[k][3], kwargs=dict(minimum=TOY[k][0][0], maximum=TOY[k][0][1], name=k,
                                                                                         boundary='periodic' if TOY[k][1] else None)) for k in TOY}
    for k, val in TOY_FIXED.items(): priors[k] = dict(__prior__=True, __module__='bilby.core.prior.analytical', __name__='DeltaFunction', kwargs=dict(peak=val))
    priors['luminosity_distance'] = dict(__prior__=True, __module__='bilby.core.prior.analytical', __name__='DeltaFunction', kwargs=dict(peak=TOY_DIST_REF))
    priors['phase'] = dict(__prior__=True, __module__='bilby.core.prior.analytical', __name__='DeltaFunction', kwargs=dict(peak=0.0))
    priors.update(extra_priors or {}); n = post_row['chirp_mass'].size
    post = {k: list(map(float, post_row[k])) for k in TOY}
    post.update({k: [val]*n for k, val in TOY_FIXED.items()}); post['luminosity_distance'] = [TOY_DIST_REF]*n; post['phase'] = [0.0]*n
    post.update(extra_post or {})
    ip = dict(chirp_mass=truth_row['chirp_mass'], mass_ratio=truth_row['mass_ratio'], a_1=abs(truth_row['chi_1']), tilt_1=0.0 if truth_row['chi_1'] >= 0 else PI,
              a_2=abs(truth_row['chi_2']), tilt_2=0.0 if truth_row['chi_2'] >= 0 else PI, luminosity_distance=200.0, theta_jn=truth_row['theta_jn'],
              psi=truth_row['psi'], phase=1.0, geocent_time=truth_row['geocent_time'], **TOY_FIXED)
    md = meta if meta is not None else dict(likelihood=dict(distance_marginalization=True, phase_marginalization=True, time_marginalization=False, calibration_marginalization=False))
    p = os.path.join(d, label + '_result.json')
    json.dump(dict(label=label, log_bayes_factor=lnbf, priors=priors, posterior={'__dataframe__': True, 'content': post}, injection_parameters=ip, meta_data=md), open(p, 'x'))
    if write_config:
        inj, rec, rec_full = models_of(label)
        json.dump(dict(identity=dict(argv=dict(injection=inj, recovery=rec_full), gwss=dict(GWSS_NOISE_SEED=str(noise_seed) if noise_seed is not None else ''))),
                  open(p[:-len('_result.json')] + '_config.json', 'x'))
    return p

def selftest():
    import tempfile
    d = tempfile.mkdtemp(prefix='cov2_'); rng = np.random.default_rng(11); fails = []; t0 = time.time()
    def chk(ok, msg):
        print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
        if not ok: fails.append(msg)
    def lab(i, inj='NS', rec='NS', tag=''): return 'fast_%sinj_%srec_m0.4_0.3_chi0.0_snr9.0%s_nsamax0.05_ext_v14_%012d' % (inj, rec, tag, i)
    N = 200; truth, post = toy_draw(N, 2000, rng); paths = []
    for i in range(N):
        paths.append(_write_toy_result(d, lab(i), {k: float(truth[k][i]) for k in TOY}, {k: post[k][i] for k in TOY}, noise_seed=i + 1))
    o = coverage(paths)
    chk(o['tested_parameters'] == [k for k in PARAMS if k in TOY] and o['fixed_parameters'] == ['ra', 'dec'] and o['marginalised_parameters'] == ['luminosity_distance'],
        'statuses: tested %s, fixed %s, marginalised %s' % (o['tested_parameters'], o['fixed_parameters'], o['marginalised_parameters']))
    same = True
    for k in TOY:
        lo, hi = TOY[k][0]
        for i in range(N):
            L = o['rows'][i]; perm = np.random.default_rng(label_seed(L['label'])).permutation(2000)[None, :]
            a = bool(hpd_split(post[k][i][None, :], [truth[k][i]], lo, hi, TOY[k][1], perm)[2][0])
            v = injected(json.load(open(paths[i]))['injection_parameters'], k)
            same &= (a == L['covered'][k]) and abs(v - truth[k][i]) <= 1e-12
    chk(same, 'file path gives the same covered flags as the array path (same samples, same split)')
    fr = {k: o['parameters'][k]['fraction'] for k in o['tested_parameters']}
    chk(all(0.82 <= f <= 0.97 for f in fr.values()), 'exact posteriors in noise: covered fractions near 0.90 (%s)' % ', '.join('%s %.3f' % kv for kv in fr.items()))
    chk(o['noise_free_matched'] == 0 and o['gaussian_noise_matched'] == N and not o['notes'], 'noise read from the config files: %d Gaussian, no note' % o['gaussian_noise_matched'])
    tq, pq = toy_draw(40, 2000, rng, zero_noise=True, q_fixed=1.0); pe = []
    for i in range(40): pe.append(_write_toy_result(d, lab(1000 + i), {k: float(tq[k][i]) for k in TOY}, {k: pq[k][i] for k in TOY}))
    o2 = coverage(pe); q = o2['parameters']['mass_ratio']
    chk(q['covered'] == 40 and q['central']['covered'] == 0, 'q = 1 on the prior edge: HPD contains it in %d of 40, the equal-tailed interval in %d' % (q['covered'], q['central']['covered']))
    chk(o2['noise_free_matched'] == 40 and len(o2['notes']) == 1 and q['p_value_low_side'] > 0.5, 'noise-free set is marked (note; one-sided p %.2f)' % q['p_value_low_side'])
    bad = {k: pq[k][0].copy() for k in TOY}; bad['mass_ratio'] = 0.5 + 0.3*rng.random(2000)
    o3 = coverage([_write_toy_result(d, lab(2000), {k: float(tq[k][0]) for k in TOY}, bad)])
    chk(o3['rows'][0]['covered']['mass_ratio'] is False, 'posterior far below the edge: q = 1 not covered (interval %s)' % o3['rows'][0]['interval']['mass_ratio'])
    lowd = {k: pq[k][2].copy() for k in TOY}; xq = 0.85 + 0.05*rng.normal(size=6000); lowd['mass_ratio'] = xq[xq <= 1.0][:2000]
    xc = -0.05 + np.abs(0.02*rng.normal(size=6000)); lowd['chi_1'] = xc[xc <= 0.05][:2000]
    o3b = coverage([_write_toy_result(d, lab(2001), dict({k: float(tq[k][2]) for k in TOY}, chi_1=-0.05), lowd)])
    chk(o3b['rows'][0]['covered']['mass_ratio'] is False and o3b['rows'][0]['covered']['chi_1'] is True,
        'low density at q = 1: not covered %s; chi_1 piled at its lower bound: covered %s' % (o3b['rows'][0]['interval']['mass_ratio'], o3b['rows'][0]['interval']['chi_1']))
    pw = {k: pq[k][1].copy() for k in TOY}; pw['psi'] = np.mod(0.02 + 0.05*rng.normal(size=2000), PI); t4 = {k: float(tq[k][1]) for k in TOY}
    a = _write_toy_result(d, lab(3000), dict(t4, psi=3.12), pw); b = _write_toy_result(d, lab(3001), dict(t4, psi=1.5), pw); o4 = coverage([a, b])
    chk(o4['rows'][0]['covered']['psi'] is True and o4['rows'][1]['covered']['psi'] is False, 'periodic psi: arc across 0 = pi contains 3.12 %s, not 1.5 %s'
        % (o4['rows'][0]['interval']['psi'], o4['rows'][1]['interval']['psi']))
    miss = [_write_toy_result(d, lab(4000 + i), {k: float(truth[k][i]) for k in TOY}, {k: post[k][i] for k in TOY}, lnbf=-1.0, noise_seed=1) for i in range(10)]
    um = [_write_toy_result(d, lab(5000 + i, inj='PBH', rec='NS'), {k: float(truth[k][i]) for k in TOY}, {k: post[k][i] for k in TOY}, noise_seed=1) for i in range(5)]
    o5 = coverage(paths[:50] + miss + um); c50 = sum(rw['covered']['chirp_mass'] for rw in o5['rows'][:50])
    chk(len(o5['not_found']) == 10 and o5['parameters']['chirp_mass']['covered'] == c50 and o5['parameters']['chirp_mass']['n'] == 60 and o5['skipped_unmatched'] == 5,
        'ten misses listed and counted as not covered (%d/%d); five unmatched skipped' % (o5['parameters']['chirp_mass']['covered'], o5['parameters']['chirp_mass']['n']))
    sh = []
    for i in range(100):
        pp = {k: post[k][i] for k in TOY}; pp['chirp_mass'] = pp['chirp_mass'] + 3*TOY['chirp_mass'][2]
        sh.append(_write_toy_result(d, lab(6000 + i), {k: float(truth[k][i]) for k in TOY}, pp, noise_seed=1))
    o7 = coverage(sh); chk(not o7['parameters']['chirp_mass']['passed'] and not o7['all_passed'], 'chirp mass shifted by 3 sigma fails (%d/100, p = %.2g)'
                           % (o7['parameters']['chirp_mass']['covered'], o7['parameters']['chirp_mass']['p_value']))
    rec = _write_toy_result(d, lab(7000), {k: float(truth[k][0]) for k in TOY}, {k: post[k][0] for k in TOY}, noise_seed=1,
                            extra_post=dict(luminosity_distance=list(map(float, 200 + 30*rng.normal(size=2000)))))
    ns = _write_toy_result(d, lab(7001), {k: float(truth[k][0]) for k in TOY}, {k: post[k][0] for k in TOY}, noise_seed=1,
                           extra_post=dict(theta_jn=[0.4]*2000), meta=dict(likelihood=dict(distance_marginalization=True)))
    o8 = coverage([rec]); o8b = coverage([ns])
    chk(o8['rows'][0]['state']['luminosity_distance'] == 'tested (reconstructed)' and o8b['rows'][0]['state']['theta_jn'] == 'not sampled'
        and o8b['parameters']['theta_jn']['status'] == 'not sampled', 'reconstructed distance tested; single-valued theta_jn listed as not sampled')
    bad9 = _write_toy_result(d, lab(8000), {k: float(truth[k][0]) for k in TOY}, {k: post[k][0] for k in TOY}, noise_seed=1,
                             extra_post=dict(ra=list(map(float, 4.0 + 0.1*rng.normal(size=2000)))))
    try:
        coverage([bad9]); chk(False, 'contradictory fixed prior stops the program')
    except CoverageError as e:
        chk('DeltaFunction prior' in str(e), 'contradictory fixed prior stops the program (%s)' % str(e)[:90])
    nl = _write_toy_result(d, lab(9000, tag='_n7'), {k: float(truth[k][0]) for k in TOY}, {k: post[k][0] for k in TOY}, write_config=False)
    nz = _write_toy_result(d, lab(9001), {k: float(truth[k][0]) for k in TOY}, {k: post[k][0] for k in TOY}, write_config=False)
    o10 = coverage([nl, nz]); chk([rw['noise'] for rw in o10['rows']] == ['gaussian', 'zero'], 'noise from the label: _n7 -> Gaussian, no tag -> zero')
    outp = os.path.join(d, 'out.json'); open(outp, 'w').write('{}')
    try:
        main([outp, paths[0]]); chk(False, 'existing output file refused')
    except FileExistsError:
        chk(True, 'existing output file refused')
    print('RESULT coverage_v2 selftest: %s (%d failures, %.0f s)' % ('ALL PASS' if not fails else 'FAIL', len(fails), time.time() - t0))
    import shutil; shutil.rmtree(d, ignore_errors=True)
    return 0 if not fails else 1


def main(argv):
    if argv and argv[0] == 'selftest': return selftest()
    if argv and argv[0] == 'calibrate':
        a = argv[1:]; out = a[0]; kw = dict(reps=200, sizes='100,1000', nsamp=2000, seed=20261211, extra_reps=50); i = 1
        while i < len(a):
            key = a[i].lstrip('-').replace('-', '_')
            if key not in kw: raise SystemExit('unknown option %s' % a[i])
            kw[key] = a[i + 1]; i += 2
        calibrate(out, reps=int(kw['reps']), sizes=tuple(int(s) for s in str(kw['sizes']).split(',')), nsamp=int(kw['nsamp']), seed=int(kw['seed']),
                  extra_reps=int(kw['extra_reps']))
        return 0
    out, rest = argv[0], argv[1:]
    if os.path.exists(out): raise FileExistsError(out)
    if rest and rest[0] == '--list': paths = [ln.strip() for ln in open(rest[1]) if ln.strip()]
    else: paths = rest
    o = coverage(paths)
    with open(out, 'x') as f: json.dump(o, f, indent=1)
    print(summary_line(o))
    for nt in o['notes']: print('NOTE ' + nt)
    return 0

if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
