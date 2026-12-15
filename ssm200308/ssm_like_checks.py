"""Likelihood checks of the SSM200308 runs: multibanded against full-grid likelihood, and L1 spectrum rescaled per band.

The run code named by the run identity (ssm200308_pe.py, or ssm200308_pe_changed.py with the run's change and its input
file) is executed with the run's own settings up to the start of sampling. The rebuilt identity must equal the saved
<label>_config.json in every field, and the rebuilt likelihood must equal the stored log-likelihoods at 50 posterior
samples within 1e-6; otherwise the program stops with exit status 2. The spectra must be the 128-s spectra of
make_psd.py.
Modes:
  mbfull   the multibanded likelihood with calibration against the full-grid likelihood at N posterior points
           (default 200); it passes if the largest |Delta ln L| < 0.05 and the mean |Delta ln L| < 0.01
  l1scale  the L1 spectrum rescaled band by band to the whitened power of the analysed segment (whiten_gate.py), and
           every H1 and Virgo band whose alarm width exceeds 0.10 likewise; the change of ln Z by reweighting all
           posterior samples, with its error, effective size, largest weight and halves difference
  merge    the check file read by ssm_decide.py --checks (tables 'L1 spectrum rescaled per band' and 'full-grid
           likelihood'); conflicting or foreign inputs are refused
Usage: python ssm_like_checks.py mbfull RESULT_JSON OUT_JSON [--n 200] [--other-spectra RUN_PSD_DIR]
       python ssm_like_checks.py l1scale RESULT_JSON OUT_JSON [--n N]
       python ssm_like_checks.py merge OUT_CHECKS_JSON IN_JSON [IN_JSON ...]
--other-spectra (mbfull only): a run made on other spectra is first rebuilt on its own spectra, then checked on the
128-s spectra. An existing output file is refused before any work.
"""
import os, sys, json, math, time, copy, hashlib, tempfile, argparse, gc
import numpy as np

G = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', '')
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '')
CODE = R + 'ssm200308_pe.py'
CODE_SHA256 = 'a0acacc181d0664956be55d31514a73b000166efdf265238b094c06cac36ba2a'
CODE_CHG = R + 'ssm200308_pe_changed.py'
CODE_CHG_SHA256 = '689a89789f144ce91d1da14934ba383dff3d26a5101891ea9f9f2edd7d46bd2c'
CHANGES_CHG = ('quadrupole', 'endsig_cut0.8', 'endsig_cut1.2', 'endsig_taper0.10', 'endsig_tidal6pn', 'endsig_fmax1024', 'l1scale', 'restricted_snr6')
KAPPA_HT_FILE = R + 'kappa_ht_ratio.json'
KAPPA_HT_SHA256 = 'e13e955374d895d0f90a00683de75b19d2e623efc0c8eca85d45f15244bc6331'
L1SCALE_FILES = dict(gated=(R + 'l1scale_factors_gated.json', '8d521de98990f7f1044ccc5431d57de619153c17555edff1ed4118efe24d2d30'),
                     ungated=(R + 'l1scale_factors_ungated.json', '2609f39f3761aed929091ab20d562f11a0f18c200281eb37b4d61e5609137e88'))
LIKE_SCRIPT, LIKE_SHA256 = 'an earlier program', 'eca17ab47008b64d86899e5f18095f378e3c8c0c20704a14a84d526cdae2da1c'
PSD_DIR = G + 'psd/psd_128s'
PSD_SHA256 = dict(H1='7d9d2e9aa1b9f71af54370bfa1cdbc102dd91db35a692aebf8c63a33428a5e4a', L1='0f9dd9110d020ffe4cab71966bf5f7774095b74dcdae9bf9f708d1aeacfead4c',
                  V1='4a0e61c1370e6b9bae88c46382e3d58e806e8d6ff086331f1875cb7fa250020e')
WG = R + 'whiten_gate.py'
WG_SHA256 = '8f6ce9152da6f380aa9015e22dd932798afc22f8a04477d8b210f1620ab075bb'
HELDOUT_SHA256 = dict(H1='268ff19d533ba21a85159452d8c40efdaec3cdf4a06b304b792d8dc792218e71', L1='97ee3d46d890740288c6a03b93c96359fa40a4e3087cabea82d82c3eeb578477',
                      V1='5c0875e263e425269900794e38c6049d86a84a6b6a36d8fb7899a942fdce501e')
PATHS = dict(SSM_DATA_DIR=G + 'ssm200308/raw', SSM_CODE_DIR=R[:-1], SSM_CAL_DIR=G + 'calibration',
             SSM_TABLE=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tables', 'lambda_table_nucleonic_stdcrust.npz'))
CHECK_NAME = 'L1 spectrum rescaled per band'
MB_CHECK_NAME = 'full-grid likelihood'
SCRIPT, SCHEMA = 'ssm_like_checks.py', 'ssm200308 calibrated run identity 1'
TOL, NSTORED, STORED_SEED = 1e-6, 50, 1
PSD_FIELDS = ('/inputs/psd_sha256/H1', '/inputs/psd_sha256/L1', '/inputs/psd_sha256/V1')
MB_MAX, MB_MEAN = 0.05, 0.01
L1_KEYS, MB_KEYS = ('delta_ln_Z', 'delta_err', 'ess', 'max_weight', 'halves_diff'), ('passed', 'max_abs_dlnl', 'mean_abs_dlnl', 'mean_dlnl')
SPLIT = ('\nconfig_check(False)', '\nlike = bilby.gw.likelihood.MBGravitationalWaveTransient(', '\nconfig_check(True)')


def refuse(msg):
    print('REFUSED (ssm_like_checks): ' + msg, flush=True); raise SystemExit(2)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def _pinned_text(path, sha):
    with open(path, 'rb') as fh: b = fh.read()
    h = hashlib.sha256(b).hexdigest()
    if h != sha: refuse('%s has sha256 %s, expected %s (pinned)' % (path, h, sha))
    return b.decode()


class _Missing:
    def __repr__(self): return '<missing>'


MISSING = _Missing()


def _leaf(x):
    return '<missing>' if x is MISSING else json.dumps(x, sort_keys=True, separators=(',', ':'))


def id_diff(run, rebuilt, p=''):
    if isinstance(run, dict) and isinstance(rebuilt, dict):
        return [x for k in sorted(set(run) | set(rebuilt)) for x in id_diff(run.get(k, MISSING), rebuilt.get(k, MISSING), p + '/' + str(k))]
    return [] if _leaf(run) == _leaf(rebuilt) else [(p or '/', run, rebuilt)]


def _fmt(d):
    def s(v): t = _leaf(v); return t if len(t) <= 200 else t[:197] + '...'
    return '; '.join('%s: run %s, rebuilt %s' % (p, s(a), s(b)) for p, a, b in d)


def _check_out(path):
    if os.path.exists(path): refuse('%s exists; not overwritten' % path)
    if not os.path.isdir(os.path.dirname(os.path.abspath(path))): refuse('the folder of %s does not exist' % path)


def _write(path, obj):
    text = json.dumps(obj, indent=1, allow_nan=False)
    with open(path, 'x') as fh: fh.write(text)


def read_run(result_path):
    if not os.path.isfile(result_path): refuse('%s: no such result file' % result_path)
    rsha = sha256_file(result_path)
    try:
        with open(result_path) as fh: r = json.load(fh)
    except Exception as e: refuse('%s: not a readable result (%r)' % (result_path, e))
    lab = r.get('label') if isinstance(r, dict) else None
    if not (isinstance(lab, str) and lab): refuse('%s: no label' % result_path)
    cp = os.path.join(os.path.dirname(os.path.abspath(result_path)), lab + '_config.json')
    if not os.path.isfile(cp): refuse('%s: no config file %s beside it' % (result_path, cp))
    with open(cp) as fh: text = fh.read()
    try: C = json.loads(text)
    except ValueError as e: refuse('%s: unreadable (%s)' % (cp, e))
    ident = C.get('identity') if isinstance(C, dict) else None
    if not (isinstance(ident, dict) and isinstance(ident.get('settings'), dict)): refuse('%s: no run identity with settings' % cp)
    if C.get('label') != lab: refuse('%s: label %r, the result has %r' % (cp, C.get('label'), lab))
    try: rid = hashlib.sha256(json.dumps(ident, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()[:12]
    except ValueError as e: refuse('%s: the identity is not canonical JSON (%s)' % (cp, e))
    if C.get('run_id') != rid or not lab.endswith('_id' + rid): refuse('%s: run ID %r and label %s do not belong to its identity (whose sha256 gives %s)' % (cp, C.get('run_id'), lab, rid))
    if r.get('use_ratio') is not True: refuse('%s: use_ratio %r; the stored log_likelihood must be the log-likelihood ratio the run sampled' % (result_path, r.get('use_ratio')))
    post = r.get('posterior'); post = post.get('content', post) if isinstance(post, dict) else None
    if not (isinstance(post, dict) and isinstance(post.get('log_likelihood'), list) and post['log_likelihood']): refuse('%s: no posterior log_likelihood' % result_path)
    return dict(result=r, result_path=os.path.abspath(result_path), result_sha256=rsha, config=cp, config_text=text, config_sha256=sha256_file(cp), cfg=C,
                identity=ident, label=lab, run_id=rid, post=post)


def run_code_of(run):
    ident = run['identity']; st = ident.get('settings') or {}; inp = ident.get('inputs') or {}
    cs, chg = inp.get('code_sha256'), st.get('change')
    if cs == CODE_SHA256:
        if chg is not None: refuse('%s: a run of %s names the change %r; runs with a change come from %s' % (run['config'], os.path.basename(CODE), chg, os.path.basename(CODE_CHG)))
        return CODE, CODE_SHA256, None, {}, {}
    if cs != CODE_CHG_SHA256:
        refuse('%s: the run code sha256 %s is neither the pinned %s (%s) nor the pinned %s (%s)' % (run['config'], cs, os.path.basename(CODE), CODE_SHA256, os.path.basename(CODE_CHG), CODE_CHG_SHA256))
    if chg is not None and chg not in CHANGES_CHG: refuse('%s: unknown change %r (the run code knows %s)' % (run['config'], chg, ', '.join(CHANGES_CHG)))
    env, used = dict(SSM_CHANGE=(chg or 'none')), {}
    if chg == 'quadrupole':
        if sha256_file(KAPPA_HT_FILE) != KAPPA_HT_SHA256: refuse('%s has sha256 %s, expected %s (pinned)' % (KAPPA_HT_FILE, sha256_file(KAPPA_HT_FILE), KAPPA_HT_SHA256))
        env['SSM_KAPPA_HT_FILE'] = KAPPA_HT_FILE; used['kappa_ht_ratio'] = dict(file=KAPPA_HT_FILE, sha256=KAPPA_HT_SHA256)
    if chg == 'l1scale':
        g = 'gated' if st.get('gates') else 'ungated'; f, h = L1SCALE_FILES[g]
        if sha256_file(f) != h: refuse('%s has sha256 %s, expected %s (pinned)' % (f, sha256_file(f), h))
        env['SSM_L1SCALE_FILE'] = f; used['l1scale_factors'] = dict(file=f, sha256=h, gate_setting=g)
    return CODE_CHG, CODE_CHG_SHA256, chg, env, used


def setup(run, psd_dir=PSD_DIR, allowed=(), own=False):
    code, code_sha, chg, chg_env, chg_inputs = run_code_of(run)
    src = _pinned_text(code, code_sha)
    if any(src.count(k) != 1 for k in SPLIT): refuse('%s: the lines %s are not each present once' % (code, list(SPLIT)))
    c, a, b = (src.index(k) for k in SPLIT)
    lab, ident = run['label'], run['identity']; st = ident['settings']; where = 'on the spectra %s' % psd_dir
    out = tempfile.mkdtemp(prefix='ssm_like_checks_', dir=os.environ.get('SCR') or None); argv0 = sys.argv
    try:
        try:
            model = st['model']
            env = dict(PATHS, SSM_PSD_DIR=psd_dir, SSM_OUTDIR=out, SSM_SEED=str(st['seed']), SSM_T0=str(st['t0']), SSM_TRIG=repr(float(st['trig'])), SSM_DUR=str(st['dur']),
                       SSM_FLO=repr(float(st['flo'])), SSM_MC_LO=repr(float(st['mc_lo'])), SSM_MC_HI=repr(float(st['mc_hi'])), SSM_FMAX=repr(float(st['fmax'])),
                       SSM_DMIN=repr(float(st['dmin'])), SSM_DMAX=repr(float(st['dmax'])), SSM_ROLLOFF=repr(float(st['rolloff'])))
            for k in ('SSM_GATES', 'SSM_GATE_HALF', 'SSM_GATE_TAPER', 'SSM_CHI_NS', 'SSM_CHI_PBH', 'SSM_KAPPA1', 'SSM_CHANGE', 'SSM_KAPPA_HT_FILE', 'SSM_L1SCALE_FILE'): os.environ.pop(k, None)
            if st.get('gates'):
                env['SSM_GATES'] = ';'.join('%s:%s' % (d, ','.join(repr(float(t)) for t in ts)) for d, ts in st['gates'].items())
                env['SSM_GATE_HALF'] = repr(float(st['gate_half_width'])); env['SSM_GATE_TAPER'] = repr(float(st['gate_taper']))
            if model == 'NS':
                env['SSM_CHI_NS'] = repr(float(st['spin_bound']))
                if st.get('kappa1'): env['SSM_KAPPA1'] = '1'
            if model == 'PBH': env['SSM_CHI_PBH'] = repr(float(st['spin_bound']))
            argv = [code, '-', '-', '-', model, str(int(st['nlive'])), str(int(st['npool']))]
            env.update(chg_env)
        except (KeyError, TypeError, ValueError, AttributeError) as e: refuse('%s: the run settings cannot be turned into the run code environment (%r)' % (run['config'], e))
        os.environ.update(env); sys.argv = argv
        ns = dict(__name__=('ssm_main_setup' if code == CODE else 'ssm_chg_setup'), __file__=code)

        def part(i, j, what):
            try: exec(compile('\n'*src[:i].count('\n') + src[i:j], code, 'exec'), ns)
            except SystemExit as e: refuse('the run code stopped while %s %s: %s' % (what, where, e))
        part(0, c, 'resolving its settings and identity')
        I = ns['IDENTITY']; d = id_diff(ident, I); dp = [x[0] for x in d]
        if [p for p in dp if p not in allowed]:
            only = set(dp) <= set(PSD_FIELDS)
            hint = ((' (--other-spectra: %s does not hold the spectra the run was made on)' % psd_dir) if (own and only) else
                    ' (only the spectra differ: for a run made on other spectra use mbfull with --other-spectra RUN_PSD_DIR)' if (not allowed and only) else '')
            refuse('the identity rebuilt %s differs from the run identity in %s at %d field%s: %s%s' % (where, run['config'], len(d), '' if len(d) == 1 else 's', _fmt(d), hint))
        if allowed and not d: refuse('--other-spectra: the run identity names the fixed spectra %s; run without --other-spectra' % PSD_DIR)
        psd = (I.get('inputs') or {}).get('psd_sha256')
        if os.path.realpath(psd_dir) == os.path.realpath(PSD_DIR) and psd != PSD_SHA256: refuse('the spectra in %s have sha256 %s, not the fixed values %s (pinned)' % (PSD_DIR, psd, PSD_SHA256))
        if not allowed:
            neq = [nm for nm, x, y in (('run ID', ns['RUN_ID'], run['cfg'].get('run_id')), ('label', ns['label'], lab), ('configuration text', ns['CFG_TEXT'], run['config_text'])) if x != y]
            if neq: refuse('the %s rebuilt %s differ%s from %s although the identity is equal' % (' and '.join(neq), where, 's' if len(neq) == 1 else '', run['config']))
        elif ns['label'][:-len(ns['RUN_ID'])] != lab[:-len(run['run_id'])]: refuse('the label rebuilt %s, %s, differs from the run label %s before the run ID' % (where, ns['label'], lab))
        print('IDENTITY (a) %s rebuilt %s: %s' % (lab, where, ('equal in every field; run ID %s, label and configuration text equal to %s' % (ns['RUN_ID'], run['config'])) if not d else
              ('differs only in the spectra, as --other-spectra allows: %s' % _fmt(d))), flush=True)
        part(c, a, 'reading the data and building the priors and the waveform model')
        wfg0, pri0 = copy.deepcopy(ns['wfg']), copy.deepcopy(ns['priors'])
        part(a, b, 'building the multibanded likelihood')
    finally:
        sys.argv = argv0
        try: os.rmdir(out)
        except OSError: pass
    dtxt = ['%s: run %s, rebuilt %s' % (p, _leaf(x), _leaf(y)) for p, x, y in d]
    print('REBUILT %s: model %s, gates %s, spectra %s, run code %s, change %s; identity fields differing from the run: %s' % (lab, model, st.get('gates'), psd_dir, os.path.basename(code), chg, dtxt if dtxt else 'none'), flush=True)
    return dict(ns=ns, wfg0=wfg0, pri0=pri0, result=run['result'], post=run['post'], label=lab, identity=ident, differing=dtxt, differing_fields=dp, model=model,
                gated=bool(st.get('gates')), spectra=psd_dir, code=code, code_sha256=code_sha, change=chg, change_inputs=chg_inputs)


def _fixed(pri):
    import bilby
    f = {}
    for k, v in pri.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool): f[k] = float(v)
        elif isinstance(v, bilby.core.prior.DeltaFunction): f[k] = float(v.peak)
    return f


def _sampled_keys(S):
    import bilby
    return [k for k, v in S['pri0'].items() if not isinstance(v, (int, float, bilby.core.prior.Constraint, bilby.core.prior.DeltaFunction)) and k != 'phase']


def _at(S, idx, seed):
    import bilby
    post = S['post']; m = len(post['log_likelihood'])
    pri = S['ns']['priors']; fixed = _fixed(pri); sampled = _sampled_keys(S)
    short = [k for k in sampled if k in post and len(post[k]) != m]
    if short: refuse('posterior columns %s do not have the %d rows of log_likelihood' % (short[:6], m))
    missing = [k for k in sampled if k not in post]; draw = {}
    if missing:
        if any(not k.startswith('recalib_') for k in missing): refuse('posterior lacks non-calibration parameters %s' % [k for k in missing if not k.startswith('recalib_')])
        bilby.core.utils.random.seed(seed); dr = S['pri0'].sample_subset(keys=missing, size=len(idx)); draw = {k: np.atleast_1d(dr[k]) for k in missing}
    pts = []
    for j, i in enumerate(idx):
        p = dict(fixed); p.update({k: float(post[k][i]) for k in sampled if k in post}); p.update({k: float(draw[k][j]) for k in missing}); pts.append(p)
    return pts, missing


def points(S, n, seed=20261211, all_if_fewer=True):
    m = len(S['post']['log_likelihood'])
    rng = np.random.default_rng(seed); idx = np.arange(m) if (n is None or (all_if_fewer and n >= m)) else np.sort(rng.choice(m, size=min(n, m), replace=False))
    return _at(S, idx, seed)


def lnl(like, p):
    like.parameters.update(p); return float(like.log_likelihood_ratio())


def stored_check(S):
    post = S['post']; ll = post['log_likelihood']; m = len(ll)
    idx = np.sort(np.random.default_rng(STORED_SEED).choice(m, size=min(NSTORED, m), replace=False))
    miss = [k for k in _sampled_keys(S) if k not in post]
    if miss: refuse('the posterior lacks the sampled parameters %s: its stored log-likelihood cannot be reproduced' % miss[:8])
    pts, _ = _at(S, idx, STORED_SEED)
    stored = np.array([float(ll[i]) for i in idx]); l0 = np.array([lnl(S['ns']['like'], p) for p in pts]); dd = l0 - stored
    mx = float(np.max(np.abs(dd))); ok = bool(np.all(np.isfinite(stored)) and np.all(np.isfinite(l0)) and mx < TOL)
    rec = dict(n=int(len(idx)), n_posterior=int(m), subset='numpy default_rng(%d).choice(%d, size=%d, replace=False), sorted' % (STORED_SEED, m, len(idx)), indices=[int(i) for i in idx],
               max_abs_diff=mx, mean_abs_diff=float(np.mean(np.abs(dd))), mean_diff=float(np.mean(dd)), tolerance=TOL, passed=ok, spectra=S['spectra'],
               lnl_stored_range=[float(np.min(stored)), float(np.max(stored))])
    print('CHECK (b) %s: rebuilt multibanded lnL against the stored posterior log_likelihood at %d of %d samples (spectra %s): largest |difference| %.3e, mean %.3e (tolerance %g) -> %s'
          % (S['label'], rec['n'], m, S['spectra'], mx, rec['mean_abs_diff'], TOL, 'PASS' if ok else 'FAIL'), flush=True)
    if not ok: refuse('the rebuilt log-likelihood differs from the stored posterior log_likelihood by up to %.3e (tolerance %g): the result is not the output of this '
                      'configuration (changed?); numbers: %s' % (mx, TOL, json.dumps({k: v for k, v in rec.items() if k != 'indices'})))
    return rec


def _common(S, run, mode, check, stored, other):
    return dict(code=SCRIPT, code_sha256=sha256_file(os.path.abspath(__file__)), mode=mode, check=check, label=S['label'], run_id=run['run_id'], result=run['result_path'],
                result_sha256=run['result_sha256'], config=run['config'], config_sha256=run['config_sha256'], run_code=S['code'], run_code_sha256=S['code_sha256'],
                change=S['change'], change_inputs=S['change_inputs'],
                spectra=PSD_DIR, spectra_psd_sha256=PSD_SHA256, other_spectra=other, identity_differences=S['differing'],
                identity_check=('equal in every field, run ID, label and configuration text equal' if not S['differing'] else 'differs in psd_sha256 alone (--other-spectra)'),
                stored_lnl_check=stored, n_posterior=len(run['post']['log_likelihood']), created=time.strftime('%Y-%m-%d %H:%M:%S %Z'))


def mbfull(a):
    import bilby
    T0 = time.time(); _check_out(a.out)
    if a.n < 1: refuse('--n must be at least 1')
    run = read_run(a.result); other = None
    if a.other_spectra:
        od = os.path.abspath(a.other_spectra)
        if not os.path.isdir(od): refuse('--other-spectra %s: no such folder' % od)
        if os.path.realpath(od) == os.path.realpath(PSD_DIR): refuse('--other-spectra %s is the fixed spectra folder; run without --other-spectra' % od)
        SA = setup(run, psd_dir=od, own=True)
        stored = stored_check(SA)
        del SA; gc.collect()
        S = setup(run, psd_dir=PSD_DIR, allowed=PSD_FIELDS)
        other = dict(run_spectra=od, run_psd_sha256=run['identity']['inputs']['psd_sha256'], identity_differs_at=S['differing_fields'],
                     note='the run was rebuilt on its own spectra (identity equal in every field) for the stored log-likelihood comparison; the check uses the fixed spectra')
    else:
        S = setup(run); stored = stored_check(S)
    ns = S['ns']; t0 = time.time()
    base_src = ns['src'] if S['model'] == 'NS' else ns['src_pbh']; FLO, FMAX = float(ns['FLO']), float(ns['FMAX'])
    if ns.get('_SRC_CHG') is not None: base_src = ns['_SRC_CHG']
    if ns['wfg'].frequency_domain_source_model is not base_src:
        refuse('the source model of the run\'s likelihood (%s) is not the one the full-grid likelihood would use (%s)' % (getattr(ns['wfg'].frequency_domain_source_model, '__name__', '?'), getattr(base_src, '__name__', '?')))
    OUTSIDE = float(np.nan_to_num(-np.inf))

    def _embed(frequency_array, call):
        f = np.asarray(frequency_array); m = (f >= FLO) & (f <= FMAX); h = call(f[m]); out = {}
        for k in h: z = np.zeros(len(f), complex); z[m] = h[k]; out[k] = z
        return out
    if S['model'] == 'NS':
        def src_full(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, eos_index=None, **kw):
            return _embed(frequency_array, lambda fm: base_src(fm, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, eos_index=eos_index, **dict(kw, frequencies=fm)))
    else:
        def src_full(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, **kw):
            return _embed(frequency_array, lambda fm: base_src(fm, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, **dict(kw, frequencies=fm)))
    w0 = S['wfg0']; wa = {k: v for k, v in w0.waveform_arguments.items() if k != 'frequencies'}
    wfg_full = bilby.gw.waveform_generator.WaveformGenerator(duration=w0.duration, sampling_frequency=w0.sampling_frequency, start_time=w0.start_time,
                                                             frequency_domain_source_model=src_full, parameter_conversion=w0.parameter_conversion, waveform_arguments=wa)
    full = bilby.gw.likelihood.GravitationalWaveTransient(interferometers=ns['ifos'], waveform_generator=wfg_full, priors=S['pri0'], phase_marginalization=True)
    pts, missing = points(S, a.n)
    rows = []
    for k, p in enumerate(pts):
        x = lnl(ns['like'], p)
        if S['change'] == 'restricted_snr6' and x == OUTSIDE: refuse('check point %d lies outside the restricted prior of the run (optimal network SNR < 6 under its own likelihood): not a sample of this run' % k)
        y = lnl(full, p); rows.append((x, y))
        if k == 0: print('first point: multibanded %.4f, full %.4f (%.1f s per full call)' % (x, y, time.time() - t0), flush=True)
    A = np.array(rows)
    if not np.all(np.isfinite(A)): refuse('%d non-finite likelihood values among the %d check points' % (int(np.sum(~np.isfinite(A))), len(pts)))
    dl = A[:, 0] - A[:, 1]; mx, ma, md = float(np.max(np.abs(dl))), float(np.mean(np.abs(dl))), float(np.mean(dl)); passed = bool(mx < MB_MAX and ma < MB_MEAN)
    if sha256_file(run['result_path']) != run['result_sha256']: refuse('%s changed during the check' % run['result_path'])
    res = dict(_common(S, run, 'mbfull', MB_CHECK_NAME, stored, other), n=len(pts), calibration_nodes_drawn_from_prior=bool(missing),
               max_abs_delta=mx, mean_abs_delta=ma, mean_delta=md, lnL_full_median=float(np.median(A[:, 1])), passed=passed,
               rule='largest |Delta ln L| < 0.05 and mean |Delta ln L| < 0.01',
               entry=dict(passed=passed, max_abs_dlnl=mx, mean_abs_dlnl=ma, mean_dlnl=md, n=len(pts)), seconds=time.time() - t0, seconds_total=time.time() - T0)
    _write(a.out, res)
    print('MBFULL %s: n %d, largest |dlnL| %.4f, mean |dlnL| %.4f, mean dlnL %+.4f -> %s' % (S['label'], res['n'], mx, ma, md, 'PASS' if passed else 'FAIL: use the full likelihood'), flush=True)
    print('WROTE %s (%.0f s)' % (a.out, time.time() - T0), flush=True)
    return res


def band_factors(gated, ns):
    src = _pinned_text(WG, WG_SHA256); g = dict(__name__='wg_funcs', __file__=WG); exec(compile(src[:src.index('\nbands = ')], WG, 'exec'), g)
    bands = [(25, 40), (40, 60), (60, 100), (100, 200), (200, 500), (500, 1000), (1000, 1600)]
    HO = {d: json.loads(_pinned_text(os.path.join(os.path.dirname(WG), 'heldout', d + '.json'), HELDOUT_SHA256[d]))['summary']['E'] for d in ('H1', 'L1', 'V1')}
    start = int(ns['START']); gates = ({'H1': [514.0], 'L1': [174.0, 632.7]} if gated else {})
    if gated and {k: [float(t) for t in v] for k, v in ns['GATES'].items()} != gates: refuse('gate times of the run differ from whiten_gate: %s' % ns['GATES'])
    F = {}
    for det in ('H1', 'L1', 'V1'):
        x = g['series'](det, start, gates.get(det, [])); f, rr = g['ratio'](x, os.path.join(PSD_DIR, det + '_offsource_psd.txt'))
        vals = [float(rr[(f >= a) & (f < b)].mean()) for a, b in bands]; wid = [max(0.05, 3*s) for s in HO[det]['sd']]
        F[det] = [(a, b, v, w) for (a, b), v, w in zip(bands, vals, wid) if det == 'L1' or w > 0.10]
    return F


def l1scale(a, B=400):
    import bilby
    T0 = time.time(); _check_out(a.out)
    if a.other_spectra: refuse('l1scale does not take --other-spectra: it reweights the run\'s posterior with lnL\' - lnL, which is valid only when lnL is the run\'s own '
                               'likelihood, i.e. for a run on the fixed spectra')
    if a.n is not None and a.n < 2: refuse('--n must be at least 2 (each of the two halves needs a sample)')
    run = read_run(a.result)
    if (run['identity'].get('settings') or {}).get('change') is not None or (run['identity'].get('inputs') or {}).get('code_sha256') != CODE_SHA256:
        refuse('%s: l1scale reweights the deciding runs (run code %s); a run repeated with a change, or made by another run code, replaces a reweighting and needs only its full-grid check (mbfull)' % (run['config'], os.path.basename(CODE)))
    S = setup(run); stored = stored_check(S); ns = S['ns']; t0 = time.time()
    F = band_factors(S['gated'], ns)
    ifos2 = copy.deepcopy(ns['ifos'])
    for ifo in ifos2:
        if not F.get(ifo.name): continue
        P = np.loadtxt(os.path.join(PSD_DIR, ifo.name + '_offsource_psd.txt')); c = np.ones(len(P))
        for lo, hi, v, w in F[ifo.name]: c[(P[:, 0] >= lo) & (P[:, 0] < hi)] = v
        ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(frequency_array=P[:, 0], psd_array=P[:, 1]*c)
    like2 = bilby.gw.likelihood.MBGravitationalWaveTransient(interferometers=ifos2, waveform_generator=copy.deepcopy(S['wfg0']), reference_chirp_mass=ns['MC_LO'],
                                                            priors=copy.deepcopy(S['pri0']), phase_marginalization=True)
    pts, missing = points(S, a.n)
    if missing: refuse('l1scale needs the fitted calibration of the run (missing %d calibration parameters)' % len(missing))
    if len(pts) < 2: refuse('the posterior has %d sample(s); the two halves need at least 2' % len(pts))
    L = np.array([(lnl(like2, p), lnl(ns['like'], p)) for p in pts])
    if not np.all(np.isfinite(L)): refuse('%d non-finite likelihood values among the %d samples' % (int(np.sum(~np.isfinite(L))), len(pts)))
    d = L[:, 0] - L[:, 1]; mx = float(d.max()); w = np.exp(d - mx)
    lnE = mx + math.log(float(w.mean())); q = w/w.sum(); ess = float(1/np.sum(q**2)); qmax = float(q.max())
    i1 = (np.arange(len(d)) % 2) == 0; h = abs(math.log(float(w[i1].mean())) - math.log(float(w[~i1].mean())))
    rng = np.random.default_rng(7); bs = [mx + math.log(float(w[rng.integers(0, len(w), len(w))].mean())) for _ in range(B)]; eb = float(np.std(bs, ddof=1))
    if sha256_file(run['result_path']) != run['result_sha256']: refuse('%s changed during the check' % run['result_path'])
    m = len(run['post']['log_likelihood'])
    res = dict(_common(S, run, 'l1scale', CHECK_NAME, stored, None), n=len(pts),
               samples=('all %d posterior samples' % m) if len(pts) == m else ('numpy default_rng(20261211).choice(%d, size=%d, replace=False), sorted (--n)' % (m, len(pts))),
               factors={k: [dict(band='%d-%d Hz' % (lo, hi), factor=v, alarm_width=wd) for lo, hi, v, wd in F[k]] for k in F},
               band_factor_inputs=dict(whiten_gate=WG, whiten_gate_sha256=WG_SHA256, heldout_sha256=HELDOUT_SHA256),
               dlnl_mean=float(np.mean(d)), dlnl_sd=float(np.std(d)), dlnl_min=float(np.min(d)), dlnl_max=mx,
               entry=dict(delta_ln_Z=lnE, delta_err=eb, ess=ess, max_weight=qmax, halves_diff=h, n=len(pts)), seconds=time.time() - t0, seconds_total=time.time() - T0)
    _write(a.out, res)
    print('L1SCALE %s: n %d, delta ln Z %+.4f +- %.4f, ess %.0f, largest weight %.4f, halves %.4f; factors %s' % (S['label'], len(pts), lnE, eb, ess, qmax, h,
          {k: ['%s %.3f' % (x['band'], x['factor']) for x in v] for k, v in res['factors'].items()}), flush=True)
    print('WROTE %s (%.0f s)' % (a.out, time.time() - T0), flush=True)
    return res


def _hex(s, n):
    return isinstance(s, str) and len(s) == n and all(ch in '0123456789abcdef' for ch in s)


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _nonfinite(x, p=''):
    if isinstance(x, dict): return [q for k, v in x.items() for q in _nonfinite(v, p + '/' + str(k))]
    if isinstance(x, list): return [q for i, v in enumerate(x) for q in _nonfinite(v, '%s[%d]' % (p, i))]
    if isinstance(x, float) and not math.isfinite(x): return [p]
    return []


def merge_entry(j, me):
    if not isinstance(j, dict): return None, 'not a JSON object'
    v2_ok = j.get('code') == LIKE_SCRIPT and j.get('code_sha256') == LIKE_SHA256 and j.get('run_code_sha256') == CODE_SHA256
    if not v2_ok and (j.get('code') != SCRIPT or j.get('code_sha256') != me):
        return None, 'not an output of this program (code %r, sha256 %r; this program is %s, sha256 %s; outputs of %s, sha256 %s, are accepted for unchanged runs)' % (j.get('code'), j.get('code_sha256'), SCRIPT, me, LIKE_SCRIPT, LIKE_SHA256)
    mode = j.get('mode')
    if mode not in ('mbfull', 'l1scale'): return None, 'mode %r: only mbfull and l1scale outputs are merged' % (mode,)
    cname, keys = (MB_CHECK_NAME, MB_KEYS) if mode == 'mbfull' else (CHECK_NAME, L1_KEYS)
    if j.get('check') != cname: return None, 'check %r, expected %r for mode %s' % (j.get('check'), cname, mode)
    lab, rid, rp, rsha = j.get('label'), j.get('run_id'), j.get('result'), j.get('result_sha256')
    if not (isinstance(lab, str) and lab): return None, 'no label'
    if not (_hex(rid, 12) and lab.endswith('_id' + rid)): return None, 'run ID %r is missing or not the one the label %s ends with' % (rid, lab)
    if not (isinstance(rp, str) and rp): return None, 'no result file'
    if not _hex(rsha, 64): return None, 'no sha256 of the result file it used (result_sha256 %r)' % (rsha,)
    bad = _nonfinite(j)
    if bad: return None, 'non-finite numbers at %s' % ', '.join(bad[:10])
    e = j.get('entry')
    if not isinstance(e, dict): return None, 'no entry'
    miss = [k for k in keys + ('n',) if k not in e]
    if miss: return None, 'the entry lacks %s' % ', '.join(miss)
    n = e['n']
    if not (isinstance(n, int) and not isinstance(n, bool) and n > 0 and j.get('n') == n): return None, 'n %r is not a positive integer equal to the n of the output (%r)' % (n, j.get('n'))
    nums = [k for k in keys if k != 'passed']
    if not all(_num(e[k]) for k in nums): return None, 'entry values not finite numbers: %s' % {k: e[k] for k in nums}
    if mode == 'mbfull':
        if not isinstance(e['passed'], bool): return None, 'passed %r is not true or false' % (e['passed'],)
        if e['passed'] != bool(e['max_abs_dlnl'] < MB_MAX and e['mean_abs_dlnl'] < MB_MEAN):
            return None, 'passed %r does not follow from largest |dlnL| %r and mean |dlnL| %r (rule < %g and < %g)' % (e['passed'], e['max_abs_dlnl'], e['mean_abs_dlnl'], MB_MAX, MB_MEAN)
        if not (0 <= e['mean_abs_dlnl'] <= e['max_abs_dlnl'] and abs(e['mean_dlnl']) <= e['mean_abs_dlnl'] + 1e-12): return None, 'inconsistent numbers %s' % {k: e[k] for k in nums}
    elif not (1 - 1e-9 <= e['ess'] <= n*(1 + 1e-9) and 0 < e['max_weight'] <= 1 and e['delta_err'] >= 0 and e['halves_diff'] >= 0):
        return None, 'entry values out of their ranges (ess in [1, n], max_weight in (0, 1], errors >= 0): %s' % {k: e[k] for k in nums}
    sc = j.get('stored_lnl_check')
    if not (isinstance(sc, dict) and sc.get('passed') is True and _num(sc.get('max_abs_diff')) and sc['max_abs_diff'] < TOL and isinstance(sc.get('n'), int) and sc['n'] > 0):
        return None, 'the stored log-likelihood comparison is missing or did not pass: %s' % ({k: sc.get(k) for k in ('passed', 'max_abs_diff', 'n')} if isinstance(sc, dict) else sc)
    if not os.path.isfile(rp): return None, 'its result %s is missing' % rp
    h = sha256_file(rp)
    if h != rsha: return None, 'the result %s changed after the check (sha256 now %s, recorded %s)' % (rp, h, rsha)
    out = {k: e[k] for k in keys + ('n',)}; out.update(run_id=rid, result_sha256=rsha)
    return dict(mode=mode, check=cname, label=lab, entry=out, result=rp, stored_max_abs_diff=sc['max_abs_diff']), None


def do_merge(out_path, ins):
    _check_out(out_path)
    me = sha256_file(os.path.abspath(__file__)); tables = {CHECK_NAME: {}, MB_CHECK_NAME: {}}; first, res_of = {}, {}; mf, dup = [], []
    for p in ins:
        if not os.path.isfile(p): refuse('%s: no such file' % p)
        try:
            with open(p) as fh: j = json.load(fh)
        except Exception as e: refuse('%s: not a readable JSON (%r)' % (p, e))
        x, why = merge_entry(j, me)
        if why: refuse('%s: %s' % (p, why))
        t = tables[x['check']]; key = (x['mode'], x['label']); rs = x['entry']['result_sha256']
        if x['label'] in res_of and res_of[x['label']][0] != rs:
            refuse('%s: the run %s was checked on another result file (sha256 %s) than in %s (sha256 %s)' % (p, x['label'], rs, res_of[x['label']][1], res_of[x['label']][0]))
        res_of.setdefault(x['label'], (rs, os.path.abspath(p)))
        if x['label'] in t:
            if t[x['label']] == x['entry']:
                dup.append(dict(file=os.path.abspath(p), same_as=first[key])); print('DUPLICATE %s: identical %s entry of %s; collapsed' % (p, x['mode'], x['label']), flush=True); continue
            refuse('%s: conflicting duplicate: the %s entry of %s differs from that of %s: %s against %s' % (p, x['mode'], x['label'], first[key], json.dumps(x['entry']), json.dumps(t[x['label']])))
        t[x['label']] = x['entry']; first[key] = os.path.abspath(p)
        mf.append(dict(file=os.path.abspath(p), sha256=sha256_file(p), mode=x['mode'], label=x['label'], run_id=x['entry']['run_id'], result=x['result'],
                       result_sha256=x['entry']['result_sha256'], n=x['entry']['n'], stored_lnl_max_abs_diff=x['stored_max_abs_diff']))
    checks = {c: t for c, t in tables.items() if t}
    M = dict(checks=checks, format='{"checks": {"%s": {label: {delta_ln_Z, delta_err, ess, max_weight, halves_diff, n, run_id, result_sha256}}, "%s": {label: {passed, '
             'max_abs_dlnl, mean_abs_dlnl, mean_dlnl, n, run_id, result_sha256}}}}; a table only when an input of its mode was given' % (CHECK_NAME, MB_CHECK_NAME),
             script=SCRIPT, mode='merge', script_sha256=me, created=time.strftime('%Y-%m-%d %H:%M:%S %Z'), merged_from=mf, duplicates_collapsed=dup)
    _write(out_path, M)
    for c in checks:
        for lab, e in checks[c].items():
            print('MERGED %s | %s: %s' % (c, lab, ', '.join('%s %s' % (k, e[k]) for k in e if k not in ('run_id', 'result_sha256'))), flush=True)
    print('WROTE %s (%d tables, %d entries, %d duplicates collapsed)' % (out_path, len(checks), sum(len(t) for t in checks.values()), len(dup)), flush=True)


def main():
    ap = argparse.ArgumentParser(description='SSM200308 likelihood checks of the deciding runs (see the header)'); sp = ap.add_subparsers(dest='mode', required=True)
    p1 = sp.add_parser('mbfull'); p1.add_argument('result'); p1.add_argument('out'); p1.add_argument('--n', type=int, default=200)
    p1.add_argument('--other-spectra', dest='other_spectra', default=None, metavar='RUN_PSD_DIR')
    p2 = sp.add_parser('l1scale'); p2.add_argument('result'); p2.add_argument('out'); p2.add_argument('--n', type=int, default=None)
    p2.add_argument('--other-spectra', dest='other_spectra', default=None, metavar='RUN_PSD_DIR')
    p3 = sp.add_parser('merge'); p3.add_argument('out_checks'); p3.add_argument('inputs', nargs='+')
    a = ap.parse_args()
    if a.mode == 'mbfull': mbfull(a)
    elif a.mode == 'l1scale': l1scale(a)
    else: do_merge(a.out_checks, a.inputs)


if __name__ == '__main__':
    main()
