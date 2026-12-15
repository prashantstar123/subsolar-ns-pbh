"""Reweighting checks of the SSM200308 runs: signal end, spin-induced quadrupole, Earth rotation, SNR-restricted prior.

run: the run is rebuilt by rebuild_run.py from its <label>_config.json (the rebuilt configuration must equal the saved
one), and its rebuilt log-likelihood must equal the stored posterior values within 1e-6. For each check the likelihood
is changed and the change of the evidence is estimated by reweighting the posterior samples: Delta ln Z = ln mean
exp(dl), its error, the Kish effective size, the largest normalised weight and the difference of the two halves
(alternate samples).
  quadrupole        kappa of each NS times the Hartle-Thorne/fit ratio of kappa_ht_ratio.json in ssm200308/ (NS runs)
  endsig_cut0.8, endsig_cut1.2   NS signal-end frequency times 0.8 or 1.2
  endsig_taper0.10  NS taper width 0.10 fc instead of 0.02 fc
  endsig_tidal6pn   NS tidal phase truncated at 6PN
  endsig_fmax1024   likelihood band ending at 1024 Hz (all runs)
  rotation          antenna patterns following the Earth's rotation during the signal (800 samples; the time grid is
                    doubled, and an entry that changes by 0.02 or more is not valid)
  restricted_snr6   both priors restricted to optimal network SNR >= 6 (posterior part and prior part given apart)
Each change must alter the likelihood, else the run is refused. Checks that do not apply (NS-only checks on black-hole
runs) get zero entries. Writes PREFIX.json and PREFIX.npz with the run ID and the checksum of the result file; never
overwrites.
merge: writes the check file read by ssm_decide.py --checks; it refuses a missing check, two inputs for one run, or an
input whose result file has changed.
Usage: python ssm_side_checks.py run RESULT_JSON --out PREFIX [--npost N] [--checks LIST] [--nrot 800] [--nprior 20000]
       python ssm_side_checks.py merge OUT_CHECKS_JSON IN_JSON [IN_JSON ...]
--npost defaults to all posterior samples, --checks to all eight checks.
"""
import os, sys, re, json, time, math, ast, hashlib, argparse, inspect, importlib.util
import numpy as np

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE_FILE, ENGINE_SHA256 = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rebuild_run.py'), '10e3190147b4a70afaf070b31563878dc4c897fb83c7ca4cb6395b2016545270'
KAPPA_FILE, KAPPA_SHA256 = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kappa_ht_ratio.json'), 'e13e955374d895d0f90a00683de75b19d2e623efc0c8eca85d45f15244bc6331'
SCHEMA = 'ssm200308 calibrated run identity 1'
CHECKS = ('quadrupole', 'endsig_cut0.8', 'endsig_cut1.2', 'endsig_taper0.10', 'endsig_tidal6pn', 'endsig_fmax1024', 'rotation', 'restricted_snr6')
NS_ONLY = ('quadrupole', 'endsig_cut0.8', 'endsig_cut1.2', 'endsig_taper0.10', 'endsig_tidal6pn')
CUT = {'endsig_cut0.8': 0.8, 'endsig_cut1.2': 1.2}
TOL, NRESTORE, FMAX_VARIANT = 1e-6, 10, '1024.0'
VALID_KEYS = ('delta_ln_Z', 'delta_err', 'ess', 'max_weight', 'halves_diff')
SCRIPT = 'ssm_side_checks.py'
NROT_DEFAULT, GRID_POINTS, GRID_TOL, MB_FULL_MAX, MB_FULL_MEAN = 800, (200, 400), 0.02, 0.05, 0.01
MTSUN = 4.925490947641267e-06
RESTRICT_SNR, NPRIOR_DEFAULT, PRIOR_SEED, NBOOT, BOOT_SEED = 6.0, 20000, 7, 1000, 20261211
BH_NOTE = 'black-hole run: its waveform (Lambda = 0, kappa = 1, ISCO taper) is unchanged by this neutron-star variant, so Delta ln Z = 0 exactly'
K1_NOTE = 'NS run with kappa = 1 (no Love-Q quadrupole): its waveform is unchanged by the quadrupole variant, so Delta ln Z = 0 exactly'
ROT_INVALID_NOTE = ('NOT VALID: doubling the time grid changes the Earth-rotation correction by %r (0.02 or more; the analysis plan). Written without the five '
                    'decision fields, so an earlier program finds no valid entry for this run and the verdicts that use it are inconclusive')
HEX12, HEX64 = re.compile(r'^[0-9a-f]{12}$'), re.compile(r'^[0-9a-f]{64}$')
SPLIT_KEYS = ('delta_ln_Z_post', 'delta_err_post', 'ln_prior_fraction', 'err_ln_prior_fraction')
PRIOR_TERM_KEYS = ('prior_draws_seed', 'nprior', 'threshold', 'prior_count', 'prior_identity', 'prior_identity_sha256', 'prior_term_id', 'prior_draws_sha256',
                   'prior_rho_sha256')
SAMPLER_ONLY = ('seed', 'npool', 'nlive', 'naccept', 'maxmcmc', 'sample', 'sampler', 'check_point_delta_t', 'check_point_plot')


def canon(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False)
COMMON = 'Delta ln Z = ln E_post[exp(lnL_variant - lnL_run)] over the fixed posterior subset (numpy default_rng(1)); '
METHOD = {
    'quadrupole': COMMON + 'kappa of each NS times the Hartle-Thorne/fit ratio at its Lambda (kappa_ht_ratio.json: mean of the five injected EOSs, linear in '
                  'ln Lambda, end values outside the table), by replacing the run namespace function kappa (ssm_side_checks kappa check)',
    'endsig_cut0.8': COMMON + 'NS signal-end frequency (contact or Roche-lobe overflow, source frame, redshifted) times 0.8: run namespace function f_contact_or_rl '
                     'wrapped; the 2 % tanh taper follows the moved end frequency',
    'endsig_cut1.2': COMMON + 'NS signal-end frequency (contact or Roche-lobe overflow, source frame, redshifted) times 1.2: run namespace function f_contact_or_rl '
                     'wrapped; the 2 % tanh taper follows the moved end frequency',
    'endsig_taper0.10': COMMON + 'tanh taper at the NS signal end with width 0.10 fc instead of 0.02 fc: a copy of the run\'s src() with that one replacement, '
                        'set as the waveform generator\'s source model',
    'endsig_tidal6pn': COMMON + 'TaylorF2 tidal phase truncated at 6PN (LAL PNTidalOrder 12; the run uses all orders, -1): a copy of the run\'s src() with '
                       'kw[\'pn_tidal_order\'] = 12 before the bilby call, set as the waveform generator\'s source model',
    'endsig_fmax1024': COMMON + 'likelihood rebuilt with SSM_FMAX = 1024 Hz (data, spectra, gates, waveform and every other setting those of the run), with the '
                       'run\'s own calibration curve (spline nodes from 25 Hz to the run\'s f_max) on the band 25-1024 Hz; as_rebuilt: the same with the '
                       'calibration nodes of the rebuilt code (25-1024 Hz), i.e. the sampled node values placed at other frequencies',
    'rotation': 'Delta ln Z = ln E_post[exp(lnL_rotating - lnL_static)] over NROT posterior samples (numpy default_rng(1), the rotation subset); '
                'post_checks do_rotation (an earlier program): phase-marginalised likelihood on the full frequency grid with the sample\'s '
                'calibration factor, antenna patterns and delay at t(f) = t_c - tau(f) (rotating) or at t_c (static); time grid 400 points (quoted) and 200 '
                'points (kept), linear interpolation; valid only if the grid doubling changes the correction by less than 0.02',
    'restricted_snr6': 'Delta ln Z = ln P_post(rho >= 6) - ln P_prior(rho >= 6) (both priors restricted to optimal network SNR >= 6; post_checks '
                       'do_restricted at threshold 6): rho from the run\'s multibanded likelihood with each sample\'s calibration factor, at the posterior samples '
                       'of the common subset and at NPRIOR prior draws (bilby seed 7); error = bootstrap of the posterior term and binomial Monte Carlo error of '
                       'the prior term in quadrature; ess, max_weight and halves_diff of the indicator weights'}


def refuse(msg):
    print('REFUSED (ssm_side_checks): ' + msg, flush=True); raise SystemExit(2)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def _load(path, sha, name):
    h = sha256_file(path)
    if h != sha: refuse('%s has sha256 %s, expected %s (pinned)' % (path, h, sha))
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m


def lnmeanexp(x):
    x = np.asarray(x, float); m = float(np.max(x)); return m + math.log(float(np.mean(np.exp(x - m))))


def stats(dl):
    dl = np.asarray(dl, float); n = len(dl); m = float(np.max(dl)); w = np.exp(dl - m)
    return dict(delta_ln_Z=m + math.log(float(np.mean(w))), delta_err=float(np.std(w)/math.sqrt(n)/np.mean(w)), ess=float(np.sum(w)**2/np.sum(w**2)),
                max_weight=float(np.max(w)/np.sum(w)), halves_diff=float(abs(lnmeanexp(dl[0::2]) - lnmeanexp(dl[1::2]))), n=int(n),
                dlnl_mean=float(np.mean(dl)), dlnl_sd=float(np.std(dl)), dlnl_min=float(np.min(dl)), dlnl_max=float(np.max(dl)))


def lnl(like, p):
    like.waveform_generator._cache['parameters'] = None; like.parameters.update(p); return float(like.log_likelihood_ratio())


def run_variant(c, like_v, P, l0, install, restore):
    l1 = np.empty(len(P))
    try:
        install()
        for j, p in enumerate(P):
            l1[j] = lnl(like_v, p)
            if j == 0 and l1[0] == l0[0]: refuse('%s: the variant does not change the likelihood at the first subset sample (%.6f): it does not reach the waveform' % (c, l1[0]))
    finally:
        restore()
    return l1


def restore_check(c, like, P, stored):
    k = min(NRESTORE, len(P)); d = max(abs(lnl(like, P[j]) - stored[j]) for j in range(k))
    if not d < TOL: refuse('%s: after the variant the run likelihood differs from the stored values by %.3e (restore failed)' % (c, d))
    return float(d)


def src_copy(E, ns, edits, name):
    if sha256_file(E.CODE) != ns['_code_sha256']: refuse('the run code %s changed after the rebuild' % E.CODE)
    text = E._source(); fd = [x for x in ast.parse(text).body if isinstance(x, ast.FunctionDef) and x.name == 'src']
    if len(fd) != 1: refuse('%d module-level definitions of src() in %s' % (len(fd), E.CODE))
    body = '\n'.join(text.split('\n')[fd[0].lineno - 1:fd[0].end_lineno]) + '\n'
    for old, new in list(edits) + [('def src(', 'def %s(' % name)]:
        if body.count(old) != 1: refuse('%r occurs %d times in src() of %s (exactly once expected)' % (old, body.count(old), E.CODE))
        body = body.replace(old, new)
    if name in ns: refuse('the name %s is already in the run namespace' % name)
    exec(compile(body, '<%s: copy of src() of %s>' % (name, os.path.basename(E.CODE)), 'exec'), ns); f = ns[name]
    if inspect.signature(f) != inspect.signature(ns['src']): refuse('the copy of src() has another signature')
    return f, body


def v_quadrupole(ns, like, P, l0):
    if sha256_file(KAPPA_FILE) != KAPPA_SHA256: refuse('%s has sha256 %s, expected %s (pinned)' % (KAPPA_FILE, sha256_file(KAPPA_FILE), KAPPA_SHA256))
    K = json.load(open(KAPPA_FILE)); cv = K['curve']; xl = np.log(np.asarray(cv['lambda_'], float)); rr = np.asarray(cv['ratio'], float); orig = ns['kappa']; SEEN = []
    def kht(L): SEEN.append(float(L)); return orig(L)*(float(np.interp(np.log(L), xl, rr, left=rr[0], right=rr[-1])) if L > 0 else 1.0)
    try:
        ns['kappa'] = (lambda L: 2.0*orig(L)); q2 = lnl(like, P[0])
    finally:
        ns['kappa'] = orig; like.waveform_generator._cache['parameters'] = None
    if q2 == l0[0]: refuse('quadrupole: a scale of 2 does not change the likelihood at the first sample; the replacement does not reach the waveform')
    l1 = np.empty(len(P)); big = 0
    try:
        ns['kappa'] = kht
        for j, p in enumerate(P):
            SEEN.clear(); l1[j] = lnl(like, p); big += int(bool(SEEN) and max(SEEN) > 1e8)
    finally:
        ns['kappa'] = orig; like.waveform_generator._cache['parameters'] = None
    return dict(method=METHOD['quadrupole'], change_test=dict(kind='kappa times 2 at the first subset sample', lnl=float(l0[0]), lnl_variant=q2,
                variant_itself_changes_first_sample=bool(l1[0] != l0[0])), ratio=K.get('used'), ratio_file=KAPPA_FILE, ratio_file_sha256=KAPPA_SHA256,
                share_lambda_above_1e8=big/len(P)), l1


def v_cut(c, ns, like, P, l0):
    fac = CUT[c]; orig = ns['f_contact_or_rl']
    def wrapped(m1, m2, R1, R2): return fac*orig(m1, m2, R1, R2)
    def install(): ns['f_contact_or_rl'] = wrapped
    def restore(): ns['f_contact_or_rl'] = orig; like.waveform_generator._cache['parameters'] = None
    l1 = run_variant(c, like, P, l0, install, restore)
    if ns['f_contact_or_rl'] is not orig: refuse('%s: f_contact_or_rl was not restored' % c)
    return dict(method=METHOD[c], factor=fac, change_test=dict(kind='the variant at the first subset sample', lnl=float(l0[0]), lnl_variant=float(l1[0]))), l1


def tidal_route(ns):
    import bilby
    S = bilby.gw.source
    s1, s2, s3 = (inspect.getsource(f) for f in (S.binary_neutron_star_frequency_sequence, S._base_waveform_frequency_sequence, S.set_waveform_dictionary))
    static = dict(bns_defaults_then_kwargs=('pn_tidal_order=-1' in s1 and 'waveform_kwargs.update(kwargs)' in s1 and '_base_waveform_frequency_sequence(' in s1),
                  base_calls_set_waveform_dictionary=('set_waveform_dictionary(waveform_kwargs' in s2),
                  dictionary_inserts_pn_orders_into_lal=('"pn_tidal_order"' in s3 and 'SimInspiralWaveformParamsInsert' in s3))
    rec = dict(bilby=bilby.__version__, source_file=inspect.getsourcefile(S), static=static)
    if not all(static.values()): return None, rec
    flo = float(ns['FLO']); f = np.arange(flo, 1000.0, 0.25); i = int(np.searchsorted(f, 600.0))
    def wf(order, lam):
        dq = ns['dquadmon'](lam, False)
        h = S.binary_neutron_star_frequency_sequence(f, mass_1=0.6, mass_2=0.3, luminosity_distance=100., a_1=0.3, tilt_1=0., phi_12=0., a_2=0.3, tilt_2=0., phi_jl=0.,
                                                     lambda_1=lam, lambda_2=lam, theta_jn=0., phase=0., frequencies=f, waveform_approximant='TaylorF2',
                                                     reference_frequency=flo, dQuadMon1=dq, dQuadMon2=dq, pn_tidal_order=order)
        return np.unwrap(np.angle(h['plus'])), h['plus']
    (a5, _), (b5, _), (_, h0), (_, g0) = wf(-1, 5000.0), wf(12, 5000.0), wf(-1, 0.0), wf(12, 0.0)
    rec['waveform_test'] = dict(setting='TaylorF2, 0.6 + 0.3 Msun, chi 0.3, Love-Q kappa; phase of all tidal orders minus 6PN, 600 Hz relative to f_low',
                                dphase_rad_lambda5000=float((a5 - b5)[i] - (a5 - b5)[0]), max_abs_dh_lambda0=float(np.max(np.abs(h0 - g0))))
    return bool(abs(rec['waveform_test']['dphase_rad_lambda5000']) > 1e-3 and rec['waveform_test']['max_abs_dh_lambda0'] == 0.0), rec


def v_src(c, E, ns, like, P, l0, edits, name, extra):
    wg = like.waveform_generator; orig = wg.frequency_domain_source_model
    if orig is not ns['src']: refuse('%s: the waveform generator does not use the run\'s src()' % c)
    f, body = src_copy(E, ns, edits, name)
    def install(): wg.frequency_domain_source_model = f
    def restore(): wg.frequency_domain_source_model = orig; wg._cache['parameters'] = None
    l1 = run_variant(c, like, P, l0, install, restore)
    if wg.frequency_domain_source_model is not ns['src']: refuse('%s: the source model was not restored' % c)
    return dict(method=METHOD[c], source_edits=[dict(old=o, new=nw) for o, nw in edits], src_copy_sha256=hashlib.sha256(body.encode()).hexdigest(),
                change_test=dict(kind='the variant at the first subset sample', lnl=float(l0[0]), lnl_variant=float(l1[0])), **extra), l1


def rebuild_override(E, result_json, override, outdir):
    if 'override_env' in inspect.signature(E.rebuild_from_result).parameters: return E.rebuild_from_result(result_json, override_env=override, outdir=outdir)
    if os.path.realpath(outdir) == os.path.realpath(os.path.dirname(os.path.abspath(result_json))): refuse('the scratch folder must not be the result folder')
    r, cfg, cp = E.config_of(result_json); st = cfg['identity']['settings']; env = E.settings_to_env(st); env.update(override)
    ns = E.rebuild_settings(st['model'], env, nlive=st['nlive'], npool=st['npool'], outdir=outdir)
    ns['_result'] = r; ns['_config'] = cfg; ns['_config_path'] = cp; ns['_override_env'] = dict(override); return ns


def snr2_drop_test(c, E, ns, ns1, p, is_ns):
    o0, o1 = ns['f_contact_or_rl'], ns1['f_contact_or_rl']
    def s2(n_): n_['like'].waveform_generator._cache['parameters'] = None; return float(E.snrs(n_, p)[1])
    try:
        if is_ns:
            ns['f_contact_or_rl'] = (lambda m1, m2, R1, R2: 10.0*o0(m1, m2, R1, R2)); ns1['f_contact_or_rl'] = (lambda m1, m2, R1, R2: 10.0*o1(m1, m2, R1, R2))
        a_, b_ = s2(ns), s2(ns1)
    finally:
        ns['f_contact_or_rl'] = o0; ns1['f_contact_or_rl'] = o1
        for n_ in (ns, ns1): n_['like'].waveform_generator._cache['parameters'] = None
    rec = dict(kind=('optimal network SNR^2 at the first subset sample with the NS signal end moved above the band (f_contact_or_rl times 10 in both likelihoods)' if is_ns else
                     'optimal network SNR^2 at the first subset sample (the black-hole waveform reaches f_max)') + ': run likelihood against the 1024-Hz likelihood', snr2_run=a_, snr2_variant=b_)
    if not (a_ - b_) > 1e-4*a_: refuse('%s: the optimal SNR^2 at the first sample does not lose its part above 1024 Hz (%.6f -> %.6f): the band is not cut' % (c, a_, b_))
    return rec


def v_fmax(c, E, ns, a, P, l0, is_ns):
    scratch = os.path.abspath(a.out) + '_scratch_fmax1024'; made = not os.path.exists(scratch); os.makedirs(scratch, exist_ok=True)
    try: ns1 = rebuild_override(E, a.result, {'SSM_FMAX': FMAX_VARIANT}, scratch)
    except (RuntimeError, SystemExit) as e: refuse('%s: rebuild with SSM_FMAX = %s: %s' % (c, FMAX_VARIANT, e))
    d = ns1['_diff'](ns['_config']['identity'], ns1['IDENTITY'])
    if sorted(d) != ['/settings/calibration/fmax', '/settings/fmax']: refuse('%s: the rebuilt identity differs from the run at %s; expected the two f_max settings only' % (c, d))
    like1 = ns1['like']
    if float(ns1['FMAX']) != float(FMAX_VARIANT) or any(float(i.maximum_frequency) != float(FMAX_VARIANT) for i in like1.interferometers): refuse('%s: f_max of the rebuilt likelihood is not %s Hz' % (c, FMAX_VARIANT))
    rebuilt = {i.name: i.calibration_model for i in like1.interferometers}; run_models = {i.name: i.calibration_model for i in ns['like'].interferometers}; runcal = {}
    for i in like1.interferometers:
        m = run_models[i.name]; mm = ns1['FastCubicSpline'](prefix=m.prefix, minimum_frequency=m.minimum_frequency, maximum_frequency=m.maximum_frequency, n_points=m.n_points)
        if not (type(m).__name__ == type(mm).__name__ == 'FastCubicSpline' and mm.prefix == m.prefix and np.array_equal(mm.log_spline_points, m.log_spline_points)):
            refuse('%s: the run calibration model of %s could not be reproduced' % (c, i.name))
        runcal[i.name] = mm
    try:
        for i in like1.interferometers: i.calibration_model = runcal[i.name]
        ct = snr2_drop_test(c, E, ns, ns1, P[0], is_ns); l1 = np.array([lnl(like1, p) for p in P])
    finally:
        for i in like1.interferometers: i.calibration_model = rebuilt[i.name]
    ct.update(lnl=float(l0[0]), lnl_variant=float(l1[0]))
    lb = np.array([lnl(like1, p) for p in P]); sb = stats(lb - l0)
    nodes = lambda m: [float(10**m.log_spline_points[0]), float(10**m.log_spline_points[-1])]
    res = dict(method=METHOD[c], change_test=ct,
               fmax_run=float(ns['FMAX']), fmax_variant=float(ns1['FMAX']), override_label=ns1['label'], override_run_id=ns1['RUN_ID'], identity_differs_at=sorted(d),
               calibration_nodes_hz_main=nodes(runcal[like1.interferometers[0].name]), calibration_nodes_hz_as_rebuilt=nodes(rebuilt[like1.interferometers[0].name]),
               as_rebuilt={k: sb[k] for k in VALID_KEYS + ('dlnl_mean', 'dlnl_sd', 'dlnl_min', 'dlnl_max')}, scratch_outdir=scratch)
    del ns1, like1, rebuilt, runcal
    if made and not os.listdir(scratch): os.rmdir(scratch); res['scratch_outdir_removed_empty'] = True
    return res, l1, lb


def v_rotation(c, E, ns, a, post, keys, N):
    import bilby
    from bilby.gw.likelihood import base as BL
    like = ns['like']; ifos = like.interferometers; M0 = ifos[0].frequency_mask; FR = ifos[0].frequency_array[M0]
    if not all(np.array_equal(i.frequency_mask, M0) for i in ifos): refuse('%s: detectors with different frequency masks' % c)
    w = like.waveform_generator; wa = {k: v for k, v in w.waveform_arguments.items() if k != 'frequencies'}; wa['frequencies'] = FR
    wg = bilby.gw.waveform_generator.WaveformGenerator(duration=w.duration, sampling_frequency=w.sampling_frequency, start_time=w.start_time, frequency_domain_source_model=w.frequency_domain_source_model,
                                                       parameter_conversion=w.parameter_conversion, waveform_arguments=wa)
    cal, fixed = {}, {}
    for ifo in ifos:
        m = ifo.calibration_model; mm = ns['FastCubicSpline'](prefix=m.prefix, minimum_frequency=m.minimum_frequency, maximum_frequency=m.maximum_frequency, n_points=m.n_points)
        if not (type(m).__name__ == type(mm).__name__ == 'FastCubicSpline' and mm.prefix == m.prefix and np.array_equal(mm.log_spline_points, m.log_spline_points)):
            refuse('%s: the run calibration model of %s could not be reproduced' % (c, ifo.name))
        cal[ifo.name] = mm; fixed[ifo.name] = (ifo.power_spectral_density_array[M0], ifo.frequency_domain_strain[M0], ifo.strain_data.duration, ifo.strain_data.start_time)
    idx = np.random.default_rng(1).choice(N, size=min(a.nrot, N), replace=False)
    if len(idx) < 2: refuse('%s: at least 2 posterior samples are needed' % c)
    out = []; g1, g2 = GRID_POINTS
    for i in idx:
        p = E.point(post, keys, i); lmb = lnl(like, p); wg._cache['parameters'] = None; pol = wg.frequency_domain_strain(p)
        tc = p['geocent_time']; tau = 5/256*(MTSUN*p['chirp_mass'])**(-5/3)*(np.pi*FR)**(-8/3); dh = {'s': 0j, 'r': 0j, 'q': 0j}; hh = {'s': 0.0, 'r': 0.0, 'q': 0.0}
        for ifo in ifos:
            S, d, T, t0 = fixed[ifo.name]; Kf = cal[ifo.name].get_calibration_factor(FR, **p)
            for mode in ('s', 'r', 'q'):
                if mode == 's':
                    Fp = ifo.antenna_response(p['ra'], p['dec'], tc, p['psi'], 'plus'); Fx = ifo.antenna_response(p['ra'], p['dec'], tc, p['psi'], 'cross'); dt = ifo.time_delay_from_geocenter(p['ra'], p['dec'], tc)
                else:
                    tt = tc - tau; grid = np.linspace(tt.min(), tt.max(), g1 if mode == 'r' else g2)
                    Fp = np.interp(tt, grid, [ifo.antenna_response(p['ra'], p['dec'], t, p['psi'], 'plus') for t in grid])
                    Fx = np.interp(tt, grid, [ifo.antenna_response(p['ra'], p['dec'], t, p['psi'], 'cross') for t in grid])
                    dt = np.interp(tt, grid, [ifo.time_delay_from_geocenter(p['ra'], p['dec'], t) for t in grid])
                h = (Fp*pol['plus'] + Fx*pol['cross'])*np.exp(-2j*np.pi*FR*(tc - t0 + dt))*Kf
                dh[mode] += 4/T*np.sum(np.conj(d)*h/S); hh[mode] += 4/T*np.sum(np.abs(h)**2/S)
        out.append((float(post['log_likelihood'][i]), lmb) + tuple(float(BL.ln_i0(abs(dh[m]))) - hh[m]/2 for m in ('s', 'r', 'q')))
    o = np.array(out); st_, mb_, s_, r_, q_ = (o[:, k] for k in range(5)); dstore = float(np.max(np.abs(mb_ - st_)))
    if not dstore < TOL: refuse('%s: the rebuilt likelihood differs from the stored posterior log_likelihood by up to %.3e at the rotation samples (tolerance %g)' % (c, dstore, TOL))
    if q_[0] == s_[0]: refuse('%s: the rotating likelihood equals the static one at the first rotation sample: the time dependence does not reach the likelihood' % c)
    dmb = s_ - mb_; smb = float(np.max(np.abs(dmb))); amb = float(np.mean(np.abs(dmb))); s200 = stats(r_ - s_); s400 = stats(q_ - s_)
    gchg = abs(s400['delta_ln_Z'] - s200['delta_ln_Z'])
    why = [x for x, cond in (('effective size %.1f < 100' % s400['ess'], not s400['ess'] >= 100), ('largest normalised weight %.4f >= 0.05' % s400['max_weight'], not s400['max_weight'] < 0.05),
                             ('halves differ by %.4f >= 0.05' % s400['halves_diff'], not s400['halves_diff'] < 0.05), ('grid doubling changes the correction by %.4g >= 0.02' % gchg, not gchg < GRID_TOL)) if cond]
    res = dict(s400, method=METHOD[c], time_grid_points=g2, delta_ln_Z_200=s200['delta_ln_Z'], delta_err_200=s200['delta_err'], grid_doubling_change=gchg, grid_rule_pass=bool(gchg < GRID_TOL),
               valid_items_13_18=not why, invalid_reasons=why, nrot=int(len(idx)), subset='numpy default_rng(1).choice(%d, size=%d, replace=False) (the rotation subset)' % (N, len(idx)),
               change_test=dict(kind='rotating (400-point grid) against static full-grid likelihood at the first rotation sample', lnl_static=float(s_[0]), lnl_variant=float(q_[0])),
               stored_lnl_check_max_abs=dstore, mb_full_max_abs=smb, mb_full_mean_abs=amb, mb_full_pass=bool(smb < MB_FULL_MAX and amb < MB_FULL_MEAN), full_grid_points=int(len(FR)),
               in_band_duration_s_first_sample=float(5/256*(MTSUN*float(post['chirp_mass'][idx[0]]))**(-5/3)*(np.pi*float(FR[0]))**(-8/3)))
    return res, dict(rot_idx=idx, rot_lnl_stored=st_, rot_lnl_mb=mb_, rot_lnl_static=s_, rot_lnl_rot200=r_, rot_lnl_rot400=q_)


def prior_identity_of(cfg):
    ident = cfg['identity']; st = ident.get('settings') or {}; inp = ident.get('inputs') or {}
    core = dict(ident, settings={k: v for k, v in st.items() if k not in SAMPLER_ONLY})
    return dict(model=st.get('model'), spin_bound=st.get('spin_bound'), kappa1=st.get('kappa1'), data_strain_sha256=inp.get('strain_sha256'), psd_sha256=inp.get('psd_sha256'),
                calibration_envelope_sha256=inp.get('calibration_envelope_sha256'), run_code_sha256=inp.get('code_sha256'), table_sha256=inp.get('table_sha256'),
                identity_schema=ident.get('schema'), sampler_only_settings_left_out=list(SAMPLER_ONLY), identity_without_sampler_settings_sha256=hashlib.sha256(canon(core).encode()).hexdigest())


def prior_term_id(pid_sha, seed, nprior, threshold):
    return hashlib.sha256(canon(dict(prior_identity_sha256=pid_sha, prior_draws_seed=int(seed), nprior=int(nprior), threshold=float(threshold))).encode()).hexdigest()


def v_restricted(c, E, ns, a, P, l0, cfg):
    from bilby.core.utils import random as brandom
    from bilby.gw.likelihood import base as BL
    from scipy.stats import norm
    like = ns['like']; pri = ns['priors']; th = RESTRICT_SNR
    def snr_terms(p): like.waveform_generator._cache['parameters'] = None; return E.snrs(ns, p)
    def lnf(x): return math.log(x) if x > 0 else float('nan')
    dh0, s20 = snr_terms(P[0]); lchk = float(BL.ln_i0(abs(dh0))) - s20/2
    if not abs(lchk - l0[0]) < TOL: refuse('%s: the likelihood from the SNR terms at the first sample (%.8f) differs from the run likelihood (%.8f): the SNR is not that of the run' % (c, lchk, l0[0]))
    rp = np.sqrt(np.array([snr_terms(p)[1] for p in P])); n = len(rp)
    brandom.seed(PRIOR_SEED); rq = np.empty(a.nprior); dq = np.empty(a.nprior); hd = hashlib.sha256(); tpr = time.time()
    for k in range(a.nprior):
        s = pri.sample(); p = {kk: float(v) for kk, v in s.items()}; p.setdefault('phase', 0.0); rq[k] = math.sqrt(snr_terms(p)[1]); dq[k] = p['luminosity_distance']
        hd.update(json.dumps(p, sort_keys=True, separators=(',', ':')).encode())
    tpr = time.time() - tpr
    ip, iq = rp >= th, rq >= th; kp, kq = int(ip.sum()), int(iq.sum()); fp, fq = kp/n, kq/a.nprior
    rng = np.random.default_rng(BOOT_SEED); bp = np.array([np.mean(ip[rng.integers(0, n, n)]) for _ in range(NBOOT)])
    ep = float(np.std(np.log(bp), ddof=1)) if np.all(bp > 0) else float('nan'); eq = math.sqrt((1 - fq)/(a.nprior*fq)) if fq > 0 else float('nan')
    w = ip.astype(float); sp, sq = float(np.mean(norm.cdf(rp - th))), float(np.mean(norm.cdf(rq - th)))
    dmin, dmax = float(ns['DMIN']), float(ns['DMAX']); outer = dq > dmax - 0.1*(dmax - dmin)
    lp, lq = lnf(fp), lnf(fq); pid = prior_identity_of(cfg); pid_sha = hashlib.sha256(canon(pid).encode()).hexdigest()
    res = dict(delta_ln_Z=lp - lq, delta_err=math.hypot(ep, eq), ess=(float(w.sum()**2/np.sum(w**2)) if kp > 0 else 0.0), max_weight=(1.0/kp if kp > 0 else float('nan')),
               halves_diff=abs(lnf(float(np.mean(ip[0::2]))) - lnf(float(np.mean(ip[1::2])))), n=int(n), method=METHOD[c], threshold=th,
               post_fraction=fp, post_count=kp, post_fraction_err_binomial=math.sqrt(fp*(1 - fp)/n), post_ln_err_bootstrap=ep,
               prior_fraction=fq, prior_count=kq, nprior=int(a.nprior), prior_fraction_err_mc=math.sqrt(fq*(1 - fq)/a.nprior), prior_ln_err_mc=eq,
               prior_draws='bilby.core.utils.random.seed(%d), one draw at a time from the run priors (post_checks)' % PRIOR_SEED, bootstrap=dict(resamples=NBOOT, seed='numpy default_rng(%d)' % BOOT_SEED),
               smooth_delta_ln_Z=lnf(sp) - lnf(sq), posterior_rho_median=float(np.median(rp)), max_prior_rho_outer10pc=(float(rq[outer].max()) if outer.any() else None),
               consistency_test=dict(kind='ln I0(|<d|h>|) - rho^2/2 from the SNR terms at the first subset sample against the run likelihood', lnl_from_snr_terms=lchk, lnl_run=float(l0[0])),
               delta_ln_Z_post=lp, delta_err_post=ep, ln_prior_fraction=lq, err_ln_prior_fraction=eq, prior_draws_seed=PRIOR_SEED, prior_identity=pid,
               prior_identity_sha256=pid_sha, prior_term_id=prior_term_id(pid_sha, PRIOR_SEED, a.nprior, th), prior_draws_sha256=hd.hexdigest(),
               prior_rho_sha256=hashlib.sha256(np.ascontiguousarray(rq, dtype='<f8').tobytes()).hexdigest(), prior_draw_seconds=tpr, seconds_per_prior_draw=tpr/a.nprior)
    return res, dict(restricted_rho_post=rp, restricted_rho_prior=rq, restricted_dist_prior=dq)


def do_run(a):
    t0 = time.time(); checks = [c.strip() for c in a.checks.split(',') if c.strip()]
    if not checks or len(set(checks)) != len(checks) or [c for c in checks if c not in CHECKS]: refuse('--checks %r: give distinct names from %s' % (a.checks, ','.join(CHECKS)))
    if a.npost is not None and a.npost < 2: refuse('--npost must be at least 2')
    if a.nrot < 2 or a.nprior < 1: refuse('--nrot must be at least 2 and --nprior at least 1')
    for ext in ('.json', '.npz'):
        if os.path.exists(a.out + ext): refuse('%s exists; not overwritten' % (a.out + ext))
    if not os.path.isdir(os.path.dirname(os.path.abspath(a.out))): refuse('the folder of --out %s does not exist' % a.out)
    if not os.path.isfile(a.result): refuse('%s: no such result file' % a.result)
    rsha = sha256_file(a.result)
    try: label = json.load(open(a.result))['label']
    except Exception as e: refuse('%s: not a readable result (%r)' % (a.result, e))
    cp = os.path.join(os.path.dirname(os.path.abspath(a.result)), label + '_config.json')
    if not os.path.isfile(cp): refuse('%s: no config file %s' % (a.result, cp))
    cfg = json.load(open(cp)); ident = cfg.get('identity') or {}; st = ident.get('settings') or {}
    if ident.get('schema') != SCHEMA: refuse('%s: identity schema %r; this tool checks runs of ssm200308_pe_earlier.py and .py' % (cp, ident.get('schema')))
    if (st.get('calibration') or {}).get('boundary') != 'none': refuse('%s: calibration priors with the reflective boundary (a run of ssm200308 calibrated.py)' % cp)
    mm = st.get('maxmcmc')
    if not (isinstance(mm, int) and mm >= 100000): refuse('%s: longest acceptance walk %r (a run of an earlier program or older)' % (cp, mm))
    rid = cfg.get('run_id')
    if not (isinstance(rid, str) and HEX12.match(rid)): refuse('%s: run_id %r is not a run ID of 12 hexadecimal digits' % (cp, rid))
    if hashlib.sha256(canon(ident).encode()).hexdigest()[:12] != rid: refuse('%s: run_id %s is not the checksum of the identity in the config (changed?)' % (cp, rid))
    if not str(label).endswith('_id' + rid): refuse('%s: the label %s does not end with _id%s, the run ID of its config' % (a.result, label, rid))
    REBUILD = _load(ENGINE_FILE, ENGINE_SHA256, 'rebuild_run')
    try: dec = REBUILD.engine_decision(a.result); E = REBUILD.engine_for(a.result)
    except (RuntimeError, SystemExit) as e: refuse('engine: %s' % e)
    try: ns = E.rebuild_from_result(a.result)
    except (RuntimeError, SystemExit) as e: refuse('rebuild: %s' % e)
    engine = '%s (%s, sha256 %s)' % (os.path.basename(dec['code_file'])[:-3], os.path.basename(dec['engine_file']), dec['engine_sha256'])
    like = ns['like']; r, post = E.load_posterior(a.result); keys = E.param_keys(ns, post); N = len(post['log_likelihood'])
    idx = np.random.default_rng(1).choice(N, size=(N if a.npost is None else min(a.npost, N)), replace=False); n = len(idx)
    if n < 2: refuse('the posterior has %d sample(s); at least 2 are needed' % N)
    P = [E.point(post, keys, i) for i in idx]; stored = np.array([float(post['log_likelihood'][i]) for i in idx])
    l0 = np.array([lnl(like, p) for p in P]); d0 = float(np.max(np.abs(l0 - stored)))
    print('CHECK rebuilt lnL against the stored posterior log_likelihood at all %d subset samples: max |difference| %.3e' % (n, d0), flush=True)
    if not d0 < TOL: refuse('the rebuilt log-likelihood differs from the stored posterior log_likelihood by up to %.3e (tolerance %g): the result is not the output of this configuration (changed?)' % (d0, TOL))
    model = st['model']; is_ns = model == 'NS'; kappa1 = bool(st.get('kappa1')) if is_ns else None
    print('INPUT %s | engine %s | run ID %s | model %s | %d posterior samples, subset %d | checks %s' % (a.result, engine, cfg['run_id'], model, N, n, ','.join(checks)), flush=True)
    out = {}; arr = dict(idx=idx, lnl_stored=stored, lnl_run=l0)
    for c in checks:
        tc = time.time(); note = BH_NOTE if (c in NS_ONLY and not is_ns) else K1_NOTE if (c == 'quadrupole' and kappa1) else None
        if note:
            out[c] = dict(applicable=False, n=n, note=note); print('NOT APPLICABLE %s %s: %s' % (c, label, note), flush=True); continue
        if c == 'rotation':
            s, ra = v_rotation(c, E, ns, a, post, keys, N); s['restore_check_max_abs'] = restore_check(c, like, P, stored); s['seconds'] = time.time() - tc; out[c] = s; arr.update(ra)
            print('RESULT %-16s %s: n %d | Delta ln Z %+.5f +- %.5f | ess %.1f | max weight %.4f | halves %.4f | lnL change mean %+.5f, sd %.5f, range %+.5f..%+.5f | restore %.1e'
                  ' | 200-point grid %+.6f, grid-doubling change %.3g -> %s | multibanded against full grid: largest %.3g, mean %.3g (%s)'
                  % (c, label, s['n'], s['delta_ln_Z'], s['delta_err'], s['ess'], s['max_weight'], s['halves_diff'], s['dlnl_mean'], s['dlnl_sd'], s['dlnl_min'], s['dlnl_max'],
                     s['restore_check_max_abs'], s['delta_ln_Z_200'], s['grid_doubling_change'], 'grid rule passed' if s['grid_rule_pass'] else 'NOT VALID (>= 0.02)',
                     s['mb_full_max_abs'], s['mb_full_mean_abs'], 'pass' if s['mb_full_pass'] else 'FAIL'), flush=True)
            continue
        if c == 'restricted_snr6':
            s, ra = v_restricted(c, E, ns, a, P, l0, cfg); s['restore_check_max_abs'] = restore_check(c, like, P, stored); s['seconds'] = time.time() - tc; out[c] = s; arr.update(ra)
            print('RESULT %-16s %s: n %d | Delta ln Z %+.5f +- %.5f | ess %.1f | max weight %.4g | halves %.4g | posterior fraction %.4f (%d of %d; bootstrap error of its log %.4f) | '
                  'prior fraction %.5f (%d of %d; Monte Carlo error of its log %.4f) | smooth %+.4f | posterior rho median %.2f | restore %.1e'
                  % (c, label, s['n'], s['delta_ln_Z'], s['delta_err'], s['ess'], s['max_weight'], s['halves_diff'], s['post_fraction'], s['post_count'], s['n'], s['post_ln_err_bootstrap'],
                     s['prior_fraction'], s['prior_count'], s['nprior'], s['prior_ln_err_mc'], s['smooth_delta_ln_Z'], s['posterior_rho_median'], s['restore_check_max_abs']), flush=True)
            print('PARTS  %-16s %s: posterior part ln P_post %+.6f +- %.6f | prior part ln P_prior %+.6f +- %.6f (%d of %d draws, seed %d; prior term %s, the same '
                  'number in every run with this prior identity) | prior draws %.1f s, %.5f s per draw' % (c, label, s['delta_ln_Z_post'], s['delta_err_post'], s['ln_prior_fraction'],
                  s['err_ln_prior_fraction'], s['prior_count'], s['nprior'], s['prior_draws_seed'], s['prior_term_id'][:16], s['prior_draw_seconds'], s['seconds_per_prior_draw']), flush=True)
            continue
        lb = None
        if c == 'quadrupole': res, l1 = v_quadrupole(ns, like, P, l0)
        elif c in CUT: res, l1 = v_cut(c, ns, like, P, l0)
        elif c == 'endsig_taper0.10': res, l1 = v_src(c, E, ns, like, P, l0, [('0.02*fc', '0.10*fc')], 'src_side_taper010', {})
        elif c == 'endsig_tidal6pn':
            ok, rec = tidal_route(ns)
            if ok is None:
                out[c] = dict(skipped=True, n=n, reason='the installed bilby does not forward pn_tidal_order to LAL (source check); the variant is not computed', route=rec)
                print('SKIPPED %s: %s' % (c, out[c]['reason']), flush=True); continue
            if not ok: refuse('%s: pn_tidal_order = 12 does not act on the TaylorF2 tidal phase as expected: %s' % (c, rec.get('waveform_test')))
            anchor = '    h = bilby.gw.source.binary_neutron_star_frequency_sequence('
            res, l1 = v_src(c, E, ns, like, P, l0, [(anchor, "    kw['pn_tidal_order'] = 12\n" + anchor)], 'src_side_tidal6pn', dict(route=rec))
        else: res, l1, lb = v_fmax(c, E, ns, a, P, l0, is_ns)
        res['restore_check_max_abs'] = restore_check(c, like, P, stored); s = stats(l1 - l0); s.update(res); s['seconds'] = time.time() - tc; out[c] = s; arr['lnl_' + c] = l1
        if lb is not None: arr['lnl_' + c + '_as_rebuilt'] = lb
        print('RESULT %-16s %s: n %d | Delta ln Z %+.5f +- %.5f | ess %.1f | max weight %.4f | halves %.4f | lnL change mean %+.4f, sd %.4f, range %+.4f..%+.4f | restore %.1e%s'
              % (c, label, n, s['delta_ln_Z'], s['delta_err'], s['ess'], s['max_weight'], s['halves_diff'], s['dlnl_mean'], s['dlnl_sd'], s['dlnl_min'], s['dlnl_max'],
                 s['restore_check_max_abs'], (' | as rebuilt (calibration nodes 25-1024 Hz): Delta ln Z %+.5f, ess %.1f' % (s['as_rebuilt']['delta_ln_Z'], s['as_rebuilt']['ess'])) if lb is not None else ''), flush=True)
    for e in out.values(): e.update(run_id=rid, result_sha256=rsha)
    if sha256_file(a.result) != rsha: refuse('%s changed during the checks' % a.result)
    summ = dict(script=SCRIPT, mode='run', script_sha256=sha256_file(os.path.abspath(__file__)), engine=engine, engine_decision=dec, engine_selector=dict(file=ENGINE_FILE, sha256=ENGINE_SHA256),
                result=os.path.abspath(a.result), result_sha256=rsha, config=cp, config_sha256=sha256_file(cp), label=label, run_id=cfg['run_id'], model=model, kappa1=kappa1,
                log_evidence=float(r['log_evidence']), n_posterior=int(N), n=int(n), npost=(int(a.npost) if a.npost is not None else 'all'), nprior=int(a.nprior), subset='numpy default_rng(1).choice(%d, size=%d, replace=False)' % (N, n),
                stored_lnl_check_max_abs=d0, tolerance=TOL, nrot=int(a.nrot), checks=out, seconds=time.time() - t0, created=time.strftime('%Y-%m-%d %H:%M:%S %Z'))
    with open(a.out + '.json', 'x') as fh: json.dump(summ, fh, indent=1, default=float)
    with open(a.out + '.npz', 'xb') as fh: np.savez(fh, **arr)
    print('WROTE %s.json and .npz (%.0f s)' % (a.out, time.time() - t0), flush=True)


def restricted_parts_problem(e):
    miss = [k for k in SPLIT_KEYS if not isinstance(e.get(k), (int, float))] + [k for k in PRIOR_TERM_KEYS if k not in e]
    if miss: return 'lacks ' + ', '.join(miss)
    if not (all(isinstance(e[k], int) and not isinstance(e[k], bool) for k in ('prior_draws_seed', 'nprior', 'prior_count')) and isinstance(e['threshold'], (int, float))
            and isinstance(e['prior_identity'], dict) and all(isinstance(e[k], str) and HEX64.match(e[k]) for k in ('prior_identity_sha256', 'prior_term_id', 'prior_draws_sha256', 'prior_rho_sha256'))):
        return 'malformed prior-term fields'
    if hashlib.sha256(canon(e['prior_identity']).encode()).hexdigest() != e['prior_identity_sha256']: return 'prior_identity_sha256 is not the checksum of prior_identity'
    if prior_term_id(e['prior_identity_sha256'], e['prior_draws_seed'], e['nprior'], e['threshold']) != e['prior_term_id']: return 'prior_term_id does not match the prior identity, seed, draws and threshold'
    if not (e['nprior'] > 0 and 0 <= e['prior_count'] <= e['nprior']): return 'prior count %r of %r draws' % (e['prior_count'], e['nprior'])
    same = lambda x, y: (math.isnan(x) and math.isnan(y)) or abs(x - y) <= 1e-12*max(1.0, abs(y))
    lq = math.log(e['prior_count']/e['nprior']) if e['prior_count'] > 0 else float('nan')
    if not same(float(e['ln_prior_fraction']), lq): return 'ln_prior_fraction %r is not ln(%d/%d)' % (e['ln_prior_fraction'], e['prior_count'], e['nprior'])
    v = [float(e[k]) for k in ('delta_ln_Z', 'delta_ln_Z_post', 'ln_prior_fraction', 'delta_err', 'delta_err_post', 'err_ln_prior_fraction')]
    if all(math.isfinite(x) for x in v) and not (same(v[0], v[1] - v[2]) and same(v[3], math.hypot(v[4], v[5]))): return 'the two parts do not add up to delta_ln_Z and delta_err'
    return ''


def do_merge(out_path, ins):
    if os.path.exists(out_path): refuse('%s exists; not overwritten' % out_path)
    if not os.path.isdir(os.path.dirname(os.path.abspath(out_path))): refuse('the folder of %s does not exist' % out_path)
    J = []
    for p in ins:
        if not os.path.isfile(p): refuse('%s: no such file' % p)
        j = json.load(open(p))
        if j.get('script') != SCRIPT or j.get('mode') != 'run' or not isinstance(j.get('checks'), dict): refuse('%s is not an output of %s run' % (p, SCRIPT))
        rid, rsh = j.get('run_id'), j.get('result_sha256')
        if not (isinstance(rid, str) and HEX12.match(rid) and isinstance(rsh, str) and HEX64.match(rsh)):
            refuse('%s: the run identifiers are missing or malformed (run_id %r, result_sha256 %r)' % (p, rid, rsh))
        for c, e in sorted(j['checks'].items()):
            er, es = (e.get('run_id'), e.get('result_sha256')) if isinstance(e, dict) else (None, None)
            if er != rid or es != rsh: refuse('%s: its %s entry does not name the run (run_id %r, result_sha256 %r; the input names %s, %s)' % (p, c, er, es, rid, rsh))
        if not (isinstance(j.get('result'), str) and os.path.isfile(j['result'])): refuse('%s: its result %s is missing' % (p, j.get('result')))
        h = sha256_file(j['result'])
        if h != rsh: refuse('%s: the result %s changed after the check (sha256 now %s, recorded %s)' % (p, j['result'], h, rsh))
        try: flab = json.load(open(j['result'])).get('label')
        except Exception as e: refuse('%s: its result %s is not readable (%r)' % (p, j['result'], e))
        if flab != j.get('label') or not str(flab).endswith('_id' + rid): refuse('%s: label %r, but its result file has the label %r (run ID %s)' % (p, j.get('label'), flab, rid))
        cfp = j.get('config')
        if not (isinstance(cfp, str) and os.path.isfile(cfp)): refuse('%s: its config %r is missing' % (p, cfp))
        if sha256_file(cfp) != j.get('config_sha256'): refuse('%s: the config %s changed after the check' % (p, cfp))
        cj = json.load(open(cfp))
        if cj.get('run_id') != rid or hashlib.sha256(canon(cj.get('identity') or {}).encode()).hexdigest()[:12] != rid:
            refuse('%s: the config %s does not have the run ID %s as the checksum of its identity' % (p, cfp, rid))
        for x in J:
            if x['label'] == j['label']:
                if x['result_sha256'] != rsh or os.path.realpath(x['result']) != os.path.realpath(j['result']):
                    refuse('one label with two different result files: %s is checked on %s (sha256 %s; input %s) and on %s (sha256 %s; input %s)'
                           % (j['label'], x['result'], x['result_sha256'], x['_file'], j['result'], rsh, os.path.abspath(p)))
                refuse('two inputs for the run %s' % j['label'])
        J.append(dict(j, _file=os.path.abspath(p)))
    tables = {c: {} for c in CHECKS}; missing = []; terms = {}
    for c in CHECKS:
        for j in J:
            e = j['checks'].get(c); n = int(j['n']); lab = j['label']; idk = dict(run_id=j['run_id'], result_sha256=j['result_sha256'])
            if e is not None and e.get('skipped'): missing.append('%s: %s (skipped: %s)' % (lab, c, e.get('reason'))); continue
            if e is None or e.get('applicable') is False:
                note = BH_NOTE if (c in NS_ONLY and j['model'] != 'NS') else K1_NOTE if (c == 'quadrupole' and j['model'] == 'NS' and j.get('kappa1')) else None
                if note is None: missing.append('%s: %s (%s)' % (lab, c, 'not computed' if e is None else 'marked not applicable')); continue
                tables[c][lab] = dict(delta_ln_Z=0.0, delta_err=0.0, ess=float(n), max_weight=1.0/n, halves_diff=0.0, n=n, note=note, **idk); continue
            if not all(isinstance(e.get(k), (int, float)) for k in VALID_KEYS): missing.append('%s: %s (lacks %s)' % (lab, c, ', '.join(VALID_KEYS))); continue
            if c == 'rotation':
                g = e.get('grid_doubling_change')
                if not (isinstance(g, (int, float)) and g < GRID_TOL):
                    tables[c][lab] = dict(valid=False, n=int(e['n']), grid_doubling_change=g, note=ROT_INVALID_NOTE % (g,), reason=ROT_INVALID_NOTE % (g,),
                                          **{k + '_not_valid': e[k] for k in VALID_KEYS}, **idk); continue
                tables[c][lab] = dict({k: e[k] for k in VALID_KEYS}, n=int(e['n']), grid_doubling_change=g, delta_ln_Z_200=e.get('delta_ln_Z_200'), **idk); continue
            if c == 'restricted_snr6':
                why = restricted_parts_problem(e)
                if why: missing.append('%s: %s (%s)' % (lab, c, why)); continue
                tables[c][lab] = dict({k: e[k] for k in VALID_KEYS + SPLIT_KEYS + PRIOR_TERM_KEYS}, n=int(e['n']), **idk); terms.setdefault(e['prior_term_id'], []).append((lab, e)); continue
            tables[c][lab] = dict({k: e[k] for k in VALID_KEYS}, n=int(e['n']), **idk)
    if missing: refuse('incomplete: every input run needs every check of the required set (%s); missing (%d): %s' % (', '.join(CHECKS), len(missing), '; '.join(missing)))
    prior_terms = {}
    for tid, rows in sorted(terms.items()):
        e0 = rows[0][1]
        if any((e['prior_count'], e['nprior']) != (e0['prior_count'], e0['nprior']) for _, e in rows):
            refuse('runs with the same prior term %s (same prior identity, seed %d, %d draws, threshold %g) have different prior counts: %s'
                   % (tid, e0['prior_draws_seed'], e0['nprior'], e0['threshold'], '; '.join('%s: %d of %d' % (lab, e['prior_count'], e['nprior']) for lab, e in rows)))
        prior_terms[tid] = dict({k: e0[k] for k in ('prior_identity', 'prior_identity_sha256', 'prior_draws_seed', 'nprior', 'threshold', 'prior_count', 'ln_prior_fraction', 'err_ln_prior_fraction')},
                                labels=[lab for lab, _ in rows], same_prior_draws=len({e['prior_draws_sha256'] for _, e in rows}) == 1, same_prior_rho=len({e['prior_rho_sha256'] for _, e in rows}) == 1)
    M = dict(checks=tables, prior_terms=prior_terms,
             format='an earlier program --checks: {"checks": {check: {label: {delta_ln_Z, delta_err, ess, max_weight, halves_diff, n, run_id, result_sha256}}}}; every entry names '
             'its run (run_id; result_sha256 = sha256 of the result file the check used); a check that does not apply to a run: delta_ln_Z 0, delta_err 0, ess n, '
             'max_weight 1/n, halves_diff 0, with a note; a rotation entry whose grid-doubling change is 0.02 or more: valid false, without the five decision fields, its reason under reason and note; '
             'restricted_snr6 entries also carry the posterior part (delta_ln_Z_post, delta_err_post), the prior part (ln_prior_fraction, err_ln_prior_fraction) and the '
             'prior term (prior_term_id, prior_identity, prior_identity_sha256, prior_draws_seed, nprior, threshold, prior_count, prior_draws_sha256, prior_rho_sha256): '
             'entries with one prior_term_id share one prior term, whose Monte Carlo error is common to them: combine their posterior parts, then subtract '
             'ln_prior_fraction once and add err_ln_prior_fraction once in quadrature; prior_terms lists every prior term with its runs',
             required_checks=list(CHECKS), script=SCRIPT, mode='merge',
             script_sha256=sha256_file(os.path.abspath(__file__)), created=time.strftime('%Y-%m-%d %H:%M:%S %Z'),
             merged_from=[dict(file=j['_file'], sha256=sha256_file(j['_file']), label=j['label'], run_id=j['run_id'], model=j['model'], engine=j['engine'], result=j['result'],
                               result_sha256=j['result_sha256'], config=j['config'], config_sha256=j['config_sha256'], n=j['n'], tool_sha256=j.get('script_sha256')) for j in J])
    with open(out_path, 'x') as fh: json.dump(M, fh, indent=1)
    for c in tables:
        for lab, e in tables[c].items():
            ids = ' | run ID %s, result sha256 %s...' % (e['run_id'], e['result_sha256'][:16])
            if e.get('valid') is False:
                print('MERGED %-16s %s: NOT VALID (grid-doubling change %r >= 0.02): written without the decision fields%s' % (c, lab, e['grid_doubling_change'], ids), flush=True); continue
            print('MERGED %-16s %s: Delta ln Z %+.5f +- %.5f | ess %.1f | max weight %.4f | halves %.4f%s%s%s' % (c, lab, e['delta_ln_Z'], e['delta_err'], e['ess'], e['max_weight'], e['halves_diff'],
                  ' | not applicable (zero entry)' if 'note' in e else '', (' | posterior part %+.5f +- %.5f, prior part %+.5f +- %.5f (prior term %s)' % (e['delta_ln_Z_post'], e['delta_err_post'],
                  e['ln_prior_fraction'], e['err_ln_prior_fraction'], e['prior_term_id'][:16])) if c == 'restricted_snr6' else '', ids), flush=True)
    for tid, x in prior_terms.items():
        print('PRIOR TERM %s: ln P_prior(rho >= %g) %+.5f +- %.5f (%d of %d draws, seed %d; model %s, spin bound %s) shared by %d run(s); same draws %s, same rho values %s'
              % (tid[:16], x['threshold'], x['ln_prior_fraction'], x['err_ln_prior_fraction'], x['prior_count'], x['nprior'], x['prior_draws_seed'], x['prior_identity']['model'],
                 x['prior_identity']['spin_bound'], len(x['labels']), x['same_prior_draws'], x['same_prior_rho']), flush=True)
    print('WROTE %s (%d checks, %d runs, %d prior terms)' % (out_path, len(tables), len(J), len(prior_terms)), flush=True)


def main():
    ap = argparse.ArgumentParser(description='SSM200308 reweighting checks of the signal end, the quadrupole and the Earth rotation (see the header)'); sp = ap.add_subparsers(dest='mode', required=True)
    p1 = sp.add_parser('run'); p1.add_argument('result'); p1.add_argument('--out', required=True); p1.add_argument('--npost', type=int, default=None); p1.add_argument('--checks', default=','.join(CHECKS))
    p1.add_argument('--nrot', type=int, default=NROT_DEFAULT)
    p1.add_argument('--nprior', type=int, default=NPRIOR_DEFAULT)
    p2 = sp.add_parser('merge'); p2.add_argument('out_checks'); p2.add_argument('inputs', nargs='+')
    a = ap.parse_args()
    if a.mode == 'run': do_run(a)
    else: do_merge(a.out_checks, a.inputs)


if __name__ == '__main__':
    main()
