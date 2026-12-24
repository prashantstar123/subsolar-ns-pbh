"""Nested-prior evidence identity test, and the restricted-prior evidence from a wide run.

For two runs on the same data whose aligned-spin priors are nested (spin bounds a_wide > a_narrow), the evidence of the
narrow prior follows from the wide run: Z_narrow = Z_wide E_wide[pi_narrow/pi_wide], with the aligned-spin density
pi_a(chi) = ln(a/|chi|)/(2a) on |chi| < a. pair() computes the discrepancy
D = [ln Z_narrow - ln Z_wide] - ln E_wide[pi_narrow/pi_wide] of the two runs. Its error combines the narrow run's
error with the spread of the reweighted evidence over 2000 draws of dynesty's own jitter procedure on the wide run
(random prior volumes, trapezoid weights), which carries the covariance of the wide evidence and its reweighting.
A pair counts only if the reweighted wide samples inside the narrow bound have an effective size of at least 100.
gate(rows): a pair beyond the Sidak threshold (5 % family-wise over the N counted pairs) is flagged; the aggregate test
fails if the mean pull lies outside 3/sqrt(N), if the chi-square of the pulls has p < 0.01, or if
|mean D| - 2 sigma(mean D) > 0.1. Without a counted pair the identity is 'not testable', never 'passed'.
restricted(): the evidence of a run restricted to a narrower spin bound by the same reweighting, with the same jitter
error, and the error of ln E alone (for a Bayes factor between the two priors taken from one run).
Used by s251112cm/final_decision.py and ssm200308/ssm_decide.py.
Usage: python nested_identity.py PAIRS.tsv OUT.json   (tab-separated rows: wide_result.json, narrow_result.json,
       a_wide, a_narrow; OUT.json is never overwritten)
       python nested_identity.py selftest
"""
import sys, os, json, math, numpy as np
from scipy.special import logsumexp

ESS_MIN, B_JITTER, B_BOOT = 100.0, 2000, 400

def pri(chi, a):
    x = np.abs(np.asarray(chi, float)); out = np.zeros_like(x); m = (x < a) & (x > 0); out[m] = np.log(a/x[m])/(2*a); return out

def _data_key(r):
    md = r.get('meta_data', {}) or {}; lk = md.get('likelihood', {}) or {}
    keep = {k: lk.get(k) for k in sorted(lk) if k not in ('interferometers',) and not str(k).startswith('_')}
    ifo = lk.get('interferometers', {}) or {}
    return json.dumps(dict(likelihood=keep, ifos=sorted(ifo) if isinstance(ifo, dict) else str(ifo)), sort_keys=True, default=str)

def _load(path):
    r = json.load(open(path)); ns = r['nested_samples']; ns = ns.get('content', ns)
    nl = (r.get('sampler_kwargs') or {}).get('nlive')
    return dict(lnz=float(r['log_evidence']), err=float(r['log_evidence_err']), w=np.asarray(ns['weights'], float), c1=np.asarray(ns['chi_1'], float),
                c2=np.asarray(ns['chi_2'], float), logl=(np.asarray(ns['log_likelihood'], float) if 'log_likelihood' in ns else None), nlive=(int(nl) if nl else None),
                key=_data_key(r), label=r.get('label'))

def ratio(W, a_w, a_n):
    r = pri(W['c1'], a_n)*pri(W['c2'], a_n)/np.maximum(pri(W['c1'], a_w)*pri(W['c2'], a_w), 1e-300)
    r[(np.abs(W['c1']) >= a_n) | (np.abs(W['c2']) >= a_n)] = 0.0
    return r

def jitter(logl, nlive, r, B=B_JITTER, seed=11):
    import dynesty.utils as du
    N = len(logl); Nm = N - nlive
    if Nm <= 0: raise ValueError('fewer samples than live points')
    if not (np.all(np.diff(logl[:Nm]) >= -1e-9) and np.all(np.diff(logl[Nm:]) >= -1e-9)): raise ValueError('nested samples are not in sampling order')
    sn = np.concatenate([np.full(Nm, nlive), np.arange(nlive, 0, -1)]).astype(int)
    flag, nstart, bounds = du._find_decrease(sn)
    lr = np.full(N, -np.inf); pos = r > 0; lr[pos] = np.log(r[pos])
    rng = np.random.default_rng(seed); zw = np.empty(B); zn = np.empty(B)
    for b in range(B):
        t = np.zeros(N); t[flag] = rng.beta(a=sn[flag], b=1)
        for i in range(len(nstart)):
            ns, bd = nstart[i], bounds[i]; s_ = sn[bd[0]:bd[1]]; y = rng.exponential(scale=1.0, size=ns + 1).cumsum(); y /= y[-1]
            u = y[np.append(ns, s_ - 1)]; t[bd[0]:bd[1]] = u[1:]/u[:-1]
        logwt, logz, _, _ = du.compute_integrals(logl=np.asarray(logl, float), logvol=np.log(t).cumsum())
        zw[b] = float(logz[-1]); zn[b] = logsumexp(logwt + lr)
    return zw, zn

def pair(wide, narrow, a_w, a_n, seed=1):
    W, N = _load(wide), _load(narrow)
    if a_n >= a_w: raise ValueError('narrow bound must be inside the wide bound')
    w = W['w']/W['w'].sum(); r = ratio(W, a_w, a_n); wr = w*r; m = float(np.sum(wr))
    base = dict(wide=wide, narrow=narrow, same_data_key=(W['key'] == N['key']))
    if not m > 0: return dict(base, evaluable=False, reason='no wide-run weight inside the narrow box', ess_reweighted=0.0)
    q = wr/m; ess = float(1.0/np.sum(q**2))
    if abs(ess - ESS_MIN) <= 1e-9*ESS_MIN:
        # Only within the roundoff band around the cut: evaluate (sum w r)^2/sum (w r)^2 exactly (rational arithmetic on the float
        # inputs; the normalisation of w cancels). Outside the band ess is exactly the value computed above; nothing is relaxed.
        from fractions import Fraction
        ex = [Fraction(float(a_))*Fraction(float(b_)) for a_, b_ in zip(W['w'], r) if a_*b_ > 0]
        ess = float(sum(ex)**2/sum(x*x for x in ex))
        ess_ok = sum(ex)**2 >= Fraction(ESS_MIN)*sum(x*x for x in ex)
    else: ess_ok = ess >= ESS_MIN
    rng = np.random.default_rng(seed); nn = len(w); bs = []
    for _ in range(B_BOOT):
        i = rng.integers(0, nn, nn); ww = W['w'][i]; bs.append(math.log(max(float(np.sum(ww*r[i]))/float(ww.sum()), 1e-300)))
    eb = float(np.std(bs, ddof=1))
    if W['logl'] is None or not W['nlive']: return dict(base, evaluable=False, reason='wide run without log-likelihoods or nlive (joint error impossible)', ess_reweighted=ess)
    zw, zn = jitter(W['logl'], W['nlive'], r)
    sj, sjw, sje = float(np.std(zn, ddof=1)), float(np.std(zw, ddof=1)), float(np.std(zn - zw, ddof=1))
    D = (N['lnz'] - W['lnz']) - math.log(m); e = math.sqrt(N['err']**2 + sj**2)
    out = dict(base, evaluable=bool(ess_ok), D=D, err=e, pull=D/e, ln_identity=math.log(m), err_boot=eb, err_jitter_narrow_from_wide=sj, err_jitter_wide=sjw,
               err_jitter_lnE=sje, err_wide_dynesty=W['err'], err_narrow=N['err'], ess_reweighted=ess, max_weight_reweighted=float(q.max()), wide_weight_in_box=float(np.sum(w[r > 0])))
    if not out['evaluable']: out['reason'] = 'effective size %.0f of the reweighted wide samples < %g: this pair cannot test the identity' % (ess, ESS_MIN)
    return out

def restricted(wide, a_w, a_n, seed=3):
    W = _load(wide); w = W['w']/W['w'].sum(); r = ratio(W, a_w, a_n); wr = w*r; m = float(np.sum(wr))
    if not m > 0: return dict(ok=False, ess_ok=False, reason='no wide-run weight inside |chi_i| < %g' % a_n)
    q = wr/m; ess = float(1.0/np.sum(q**2)); qmax = float(q.max()); i1 = (np.arange(len(w)) % 2) == 0
    if abs(ess - ESS_MIN) <= 1e-9*ESS_MIN:
        # Only within the roundoff band around the cut: evaluate (sum w r)^2/sum (w r)^2 exactly (rational arithmetic on the float
        # inputs; the normalisation of w cancels). Outside the band ess is exactly the value computed above; nothing is relaxed.
        from fractions import Fraction
        ex = [Fraction(float(a_))*Fraction(float(b_)) for a_, b_ in zip(W['w'], r) if a_ > 0 and b_ > 0]
        s1 = sum(ex); s2 = sum(x*x for x in ex)
        ess = float(s1*s1/s2)
        ess_ok = s1*s1 >= Fraction(ESS_MIN)*s2
    else: ess_ok = ess >= ESS_MIN
    m1 = float(np.sum(W['w'][i1]*r[i1])/np.sum(W['w'][i1])); m2 = float(np.sum(W['w'][~i1]*r[~i1])/np.sum(W['w'][~i1]))
    halves = abs(math.log(m1) - math.log(m2)) if (m1 > 0 and m2 > 0) else float('inf')
    if W['logl'] is None or not W['nlive']: return dict(ok=False, ess_ok=bool(ess_ok), reason='wide run without log-likelihoods or nlive', ess=ess)
    zw, zn = jitter(W['logl'], W['nlive'], r, seed=seed); sj = float(np.std(zn, ddof=1))
    why = [x for x, c in (('effective size %.0f < 100' % ess if ess < ESS_MIN else 'effective size < 100 (below 100 before rounding)', not ess_ok),
                          ('largest normalised weight %.3f >= 0.05' % qmax, qmax >= 0.05), ('halves differ by %.3f >= 0.05' % halves, halves >= 0.05)) if c]
    sje = float(np.std(zn - zw, ddof=1))
    return dict(ok=not why, ess_ok=bool(ess_ok), reason='; '.join(why) if why else 'valid', ln_Z=W['lnz'] + math.log(m), err=sj, ln_E=math.log(m), err_lnE=sje, ess=ess, max_weight=qmax, halves_diff=halves, err_wide_dynesty=W['err'])

def gate(rows, alpha=0.05):
    from scipy.stats import norm, chi2
    ev = [x for x in rows if x.get('evaluable')]; Nn = len(ev)
    if Nn == 0: return dict(testable=False, passed=None, aggregate_passed=None, N=0, flagged=[], reason='no pair with effective size >= %g' % ESS_MIN)
    zS = float(norm.ppf(1 - (1 - (1 - alpha)**(1.0/Nn))/2)); pulls = np.array([x['pull'] for x in ev]); Ds = np.array([x['D'] for x in ev]); es = np.array([x['err'] for x in ev])
    flagged = [x['narrow'] for x in ev if abs(x['pull']) > zS]
    mp = float(pulls.mean()); c2 = float(np.sum(pulls**2)); pc = float(chi2.sf(c2, Nn)); mD = float(Ds.mean()); sD = float(np.sqrt(np.sum(es**2))/Nn)
    bad_key = [x['narrow'] for x in ev if not x['same_data_key']]
    cond = dict(mean_pull=abs(mp) <= 3/math.sqrt(Nn), chi2=pc >= 0.01, absolute=not (abs(mD) - 2*sD > 0.1), data_key=not bad_key)
    agg = all(cond.values())
    return dict(testable=True, passed=bool(agg and not flagged), aggregate_passed=bool(agg), conditions=cond, N=Nn, sidak_threshold=zS, flagged=flagged, mean_pull=mp,
                mean_pull_limit=3/math.sqrt(Nn), chi2=c2, chi2_p=pc, mean_D=mD, sigma_mean_D=sD, absolute_rule='fails if |mean D| - 2 sigma(mean D) > 0.1',
                pairs_with_different_data_key=bad_key)

def selftest():
    import tempfile; fails = []; d = tempfile.mkdtemp(prefix='nid2_')
    def chk(ok, msg):
        print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
        if not ok: fails.append(msg)
    rng = np.random.default_rng(7)
    def draw(a, n): return rng.uniform(0, a, n)*rng.uniform(-1, 1, n)
    def toy_run(nlive=6000, ntot=66000, dim=2, sigma=0.1):
        Nm = ntot - nlive; n = np.concatenate([np.full(Nm, float(nlive)), np.arange(nlive, 0, -1, dtype=float)])
        X = np.exp(np.cumsum(np.log(rng.beta(n, 1.0)))); vd = math.pi**(dim/2)/math.gamma(dim/2 + 1)
        rad = (X/vd)**(1.0/dim); logl = -0.5*(rad/sigma)**2
        Xe = np.exp(np.cumsum(-1.0/n)); Xep = np.concatenate([[1.0], Xe[:-1]]); lw = logl + np.log(Xep - Xe)
        return logl, np.exp(lw - lw.max()), float(logsumexp(lw)), nlive, lw
    def write(name, lnz, err, w, logl, c1, c2, nlive):
        p = os.path.join(d, name + '.json'); json.dump(dict(log_evidence=lnz, log_evidence_err=err, label=name, meta_data={'likelihood': {'x': 1}}, sampler_kwargs={'nlive': nlive},
            nested_samples={'weights': list(map(float, w)), 'log_likelihood': list(map(float, logl)), 'chi_1': list(map(float, c1)), 'chi_2': list(map(float, c2))}), open(p, 'w')); return p
    reps = [toy_run(nlive=1000, ntot=11000) for _ in range(60)]; true_sd = float(np.std([x[2] for x in reps], ddof=1))
    logl, w, lnz, nl, lw = reps[0]; H = float(np.sum(np.exp(lw - lnz)*(logl - lnz))); zw, _ = jitter(logl, nl, np.ones(len(logl)))
    chk(abs(np.std(zw)/true_sd - 1) < 0.3, 'jitter spread of ln Z %.4f vs spread over 60 independent runs %.4f (sqrt(H/nlive) %.4f, H %.2f)' % (np.std(zw), true_sd, math.sqrt(H/nl), H))
    logl, w, lnz, nl, lw = toy_run(); H = float(np.sum(np.exp(lw - lnz)*(logl - lnz)))
    rows_ok, paths = [], []
    for k in range(6):
        logl, w, lnz, nl, lw = toy_run(); c1, c2 = draw(0.9, len(w)), draw(0.9, len(w)); e = math.sqrt(H/nl)
        pw = write('w%d' % k, lnz, e, w, logl, c1, c2, nl); pn_ok = write('n%d' % k, lnz, e, w[:10], logl[:10], draw(0.05, 10), draw(0.05, 10), nl)
        rows_ok.append(pair(pw, pn_ok, 0.9, 0.05)); paths.append(pw)
    good = all(x['evaluable'] and abs(x['pull']) < 3.5 for x in rows_ok)
    chk(good, 'six correct pairs (spins independent of the likelihood): all evaluable, |pull| < 3.5: %s; ess %s' % (['%+.2f' % x['pull'] for x in rows_ok], ['%.0f' % x['ess_reweighted'] for x in rows_ok]))
    g = gate(rows_ok); chk(bool(g.get('passed')) and g['N'] == 6, 'gate passes for six correct pairs (N %d, mean D %s, sigma %s)' % (g['N'], g.get('mean_D'), g.get('sigma_mean_D')))
    W0 = _load(paths[0]); bad = write('nbad', W0['lnz'] + 0.8, W0['err'], W0['w'][:10], W0['logl'][:10], draw(0.05, 10), draw(0.05, 10), W0['nlive'])
    rb = pair(paths[0], bad, 0.9, 0.05); g1 = gate(rows_ok[1:] + [rb])
    chk(rb['D'] > 0.6 and (g1['flagged'] or not g1['aggregate_passed']), 'one pair offset by 0.8 is seen (D %.2f, pull %.1f; flagged %s, aggregate passed %s)' % (rb['D'], rb['pull'], bool(g1['flagged']), g1['aggregate_passed']))
    allbad = []
    for k, pw in enumerate(paths):
        Wk = _load(pw); pb = write('nall%d' % k, Wk['lnz'] + 0.4, Wk['err'], Wk['w'][:10], Wk['logl'][:10], draw(0.05, 10), draw(0.05, 10), Wk['nlive']); allbad.append(pair(pw, pb, 0.9, 0.05))
    g2 = gate(allbad); chk(not g2['aggregate_passed'], 'common offset 0.4 on six pairs: aggregate fails (mean D %.2f, sigma %.3f, conditions %s)' % (g2['mean_D'], g2['sigma_mean_D'], g2['conditions']))
    single = [dict(x) for x in rows_ok]; single[0] = dict(single[0], pull=3.2, D=3.2*single[0]['err'])
    g3 = gate(single); chk(g3['flagged'] and g3['aggregate_passed'] is True, 'one pull of 3.2 among six: flagged pair, aggregate still passes (Sidak %.2f, chi2 p %.3f)' % (g3['sidak_threshold'], g3['chi2_p']))
    hi = write('whi', W0['lnz'], W0['err'], W0['w'], W0['logl'], rng.uniform(0.3, 0.9, len(W0['w']))*rng.choice([-1, 1], len(W0['w'])), rng.uniform(0.3, 0.9, len(W0['w'])), W0['nlive'])
    rh = pair(hi, bad, 0.9, 0.05); chk(not rh['evaluable'] and gate([rh])['testable'] is False, 'wide samples outside the narrow box: not evaluable; gate not testable')
    chk(abs(pri(np.array([0.01]), 0.05)[0] - math.log(5)/0.1) < 1e-12, 'prior density')
    print('RESULT nested_identity selftest: %s (%d failures)' % ('ALL PASS' if not fails else 'FAIL', len(fails))); return 0 if not fails else 1

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest': sys.exit(selftest())
    rows = [pair(*(l.split('\t')[:2]), float(l.split('\t')[2]), float(l.split('\t')[3])) for l in open(sys.argv[1]) if l.strip() and not l.startswith('#')]
    out = dict(pairs=rows, gate=gate(rows)); json.dump(out, open(sys.argv[2], 'x'), indent=1, default=str); print(json.dumps(out['gate'], indent=1, default=str))
