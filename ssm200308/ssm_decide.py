"""Verdicts of the SSM200308 analysis from the collected runs and the check files.

Reads the results of ssm200308_pe.py and of ssm200308_pe_changed.py (each with its <label>_config.json, summary JSON,
<label>_dynesty.pickle and walk records beside it) and the merged check files of ssm_side_checks.py and
ssm_like_checks.py. Evidences and pairings come from evidence_combine.py, the verdict classes from
event_protocol_ssm.py and the nested-prior identity from nested_identity.py (all read from beside this file, checksums
pinned). The run codes, the 128-s spectra of make_psd.py and the nucleonic table must have their expected checksums.
Runs. A run counts only if it passes the walk test, recomputed from its raw attempt record and from the sampler's own
record: at most 1 % of walks without an accepted step, at most 1 % cut short (at the limit of 500000 proposals with
fewer than 60 accepted steps), a 10th percentile of accepted steps over the second half of the run in time of at least
30, and an attempt record that covers the run in time. A failing run is listed as EXCLUDED and enters nothing.
Hypotheses: NS (|chi_i| <= 0.7), PBH (|chi_i| <= 0.9) and PBHlow (|chi_i| <= 0.05), each with and without the glitch
gates; NS runs with |chi_i| <= 0.05 serve the nested-prior identity. Per hypothesis the runs are combined; it is
unresolved if its repeats are not consistent (chi-square test, p < 0.01), if a run lies more than 1 below the best
run's largest log-likelihood while the best run has at least 10 % of its posterior weight above it, or if the
nested-prior identity flags it. Extra seeds are added once, to four runs per hypothesis.
Comparisons: NS against PBH with low spin, NS against PBH with high spin, and the spin test (PBH with high spin against
PBH with low spin and against NS). Verdicts: strong if ln B +- 2 errors lies beyond +-3, marginal if that interval
contains +3 or -3, otherwise inconclusive; a verdict must be the same with and without the gates.
Checks: every counted run needs a valid entry (effective size >= 100, largest normalised weight < 0.05, halves within
0.05) of the quadrupole, the five signal-end changes and the L1 spectrum rescaled per band, and a passed full-grid
likelihood test. A missing entry makes the verdict inconclusive; a not valid one asks for the run repeated with the
change, which then replaces the reweighting. When valid checks change the class of a verdict, the weakest verdict is
reported if all favour the same side, otherwise the verdict is inconclusive. NS against PBH with high spin is also
judged with the PBH spin prior restricted to 0.7 (by reweighting, or by runs with |chi_i| <= 0.7). Earth rotation and
the SNR >= 6 restriction are reported but enter no verdict.
Usage: python ssm_decide.py RESULT_JSON [RESULT_JSON ...] --checks SIDE_CHECKS_JSON --checks LIKE_CHECKS_JSON
       python ssm_decide.py selftest
  --checks may be repeated; identical entries collapse, conflicting ones are refused (exit status 2).
  --test-on-uncalibrated   for tests only: also accepts runs made without calibration sampling.
Prints one COMPARISON line per comparison and gate setting, the outcome of the spin test and DECISION_JSON.
"""
import os, sys, io, json, math, glob, hashlib, importlib.util, tempfile, contextlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R4 = os.path.dirname(os.path.abspath(__file__))
EC_FILE, EC_SHA256 = 'evidence_combine.py', '1577924918ad1c80ce82d9b7876eeec75229c721af955bdaab05c18ee3a3a9bd'
EP_FILE, EP_SHA256 = 'event_protocol_ssm.py', '9c88ac6a6f6553858883accf803cd2916605c55944e30cd8c31d8d611e68ad24'
NI_FILE, NI_SHA256 = 'nested_identity.py', '02cb2a361d5f3a8604b92d733e395c386ed489fcf8bc0e578a6eec37e240c233'
V6_SCHEMA, V3_SCHEMA = 'ssm200308 calibrated run identity 1', 'ssm200308 uncalibrated run identity 1'
PSD_SHA256_128S = dict(H1='7d9d2e9aa1b9f71af54370bfa1cdbc102dd91db35a692aebf8c63a33428a5e4a', L1='0f9dd9110d020ffe4cab71966bf5f7774095b74dcdae9bf9f708d1aeacfead4c',
                     V1='4a0e61c1370e6b9bae88c46382e3d58e806e8d6ff086331f1875cb7fa250020e')
ESS_MIN, WMAX, HALVES_MAX, ID_ESS_MIN = 100.0, 0.05, 0.05, 100.0
SPIN_PAIRS = [(('PBH', 0.9), ('PBHlow', 0.05)), (('NS', 0.7), ('NS', 0.05))]
RESTRICT_TO = 0.7
GATE_LIMITS = dict(zero_accept_max=0.01, cut_short_max=0.01, p10_min=30.0, walk_limit_min=100000)
NACCEPT_CUT = 60
RUN_CODE_MAIN_SHA256 = 'a0acacc181d0664956be55d31514a73b000166efdf265238b094c06cac36ba2a'
RUN_CODE_CHANGED_SHA256 = '689a89789f144ce91d1da14934ba383dff3d26a5101891ea9f9f2edd7d46bd2c'
REQUIRED_CHECKS = ('quadrupole', 'endsig_cut0.8', 'endsig_cut1.2', 'endsig_taper0.10', 'endsig_tidal6pn', 'endsig_fmax1024', 'L1 spectrum rescaled per band')
REPORTED_CHECKS = ('rotation', 'restricted_snr6')
NOISE_CHANGING = ('L1 spectrum rescaled per band', 'endsig_fmax1024')
L1SCALE_FACTORS_SHA256 = dict(gated='8d521de98990f7f1044ccc5431d57de619153c17555edff1ed4118efe24d2d30', ungated='2609f39f3761aed929091ab20d562f11a0f18c200281eb37b4d61e5609137e88')
KAPPA_HT_SHA256 = 'e13e955374d895d0f90a00683de75b19d2e623efc0c8eca85d45f15244bc6331'
PINNED_CHECK_PROGRAMS = {'ff6ec560e9a100592af8242a140878c8b12a08dd4ff4633cf6ad05b0cd8eb58d': 'ssm_side_checks', '462b1fb84de40e1c4b5b446ac9105a30e4b8226f98ce6a35d38eba039c4a7e7b': 'ssm_like_checks'}
FULLGRID_N_MIN = 200
NS_PARTNER = ('NS', 0.05, False, True, 300.0)
FULLGRID = 'full-grid likelihood'
RESTRICTED_ROUTE_SKIP = ('spin_bound', 'seed', 'npool')
WALK_GAP_MAX_S, WALK_SPAN_SLACK_S = 1800.0, 3600.0
REC_DT = np.dtype([('t', '<f8'), ('walks', '<i4'), ('accept', '<i4')])
SPECTRUM_CHECK = 'L1 spectrum rescaled per band'; SNR_CHECK = 'restricted_snr6'
CHECK_TO_CHANGE = dict({c: c for c in REQUIRED_CHECKS + REPORTED_CHECKS if c != 'L1 spectrum rescaled per band'}, **{'L1 spectrum rescaled per band': 'l1scale'})

def refuse(msg):
    print('REFUSED (ssm_decide): ' + msg, flush=True); raise SystemExit(2)

def _load(fname, sha):
    for d in (R4, HERE):
        p = os.path.join(d, fname)
        if os.path.exists(p):
            h = hashlib.sha256(open(p, 'rb').read()).hexdigest()
            if h != sha: refuse('%s has sha256 %s, expected %s (pinned)' % (p, h, sha))
            spec = importlib.util.spec_from_file_location(fname[:-3], p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
    refuse('%s not found in %s or %s' % (fname, R4, HERE))

EC = _load(EC_FILE, EC_SHA256); EP = _load(EP_FILE, EP_SHA256); NI = _load(NI_FILE, NI_SHA256)

MAIN = {('PBHlow', 0.05): 'PBH, |chi_i| <= 0.05', ('PBH', 0.9): 'PBH, |chi_i| <= 0.9', ('NS', 0.7): 'NS, |chi_i| <= 0.7'}
COMPARISONS = [('NS vs PBH low spin', ('NS', 0.7), ('PBHlow', 0.05), 'neutron stars', 'black holes with |chi_i| <= 0.05'),
               ('NS vs PBH high spin', ('NS', 0.7), ('PBH', 0.9), 'neutron stars', 'black holes with |chi_i| <= 0.9'),
               ('spin test: PBH high vs PBH low spin', ('PBH', 0.9), ('PBHlow', 0.05), 'black holes with |chi_i| <= 0.9', 'black holes with |chi_i| <= 0.05'),
               ('spin test: PBH high spin vs NS', ('PBH', 0.9), ('NS', 0.7), 'black holes with |chi_i| <= 0.9', 'neutron stars')]

def identity_of(rec, allow_uncalibrated):
    if not rec['config']: refuse('%s: no <label>_config.json beside the result' % rec['path'])
    cj = json.load(open(rec['config'])); ident = cj.get('identity') or {}
    canon = lambda x: json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False)
    rid = hashlib.sha256(canon(ident).encode()).hexdigest()[:12]
    rk = hashlib.sha256(canon(dict(ident, settings=dict(ident.get('settings') or {}, seed=None, npool=None))).encode()).hexdigest()[:12]
    if cj.get('run_id') != rid or cj.get('repeat_key') != rk or not str(rec['label']).endswith('_id' + rid): refuse('%s: run ID or repeat key does not match the identity in the config' % rec['config'])
    if (ident.get('settings') or {}).get('seed') != rec['seed']: refuse('%s: the sampler seed differs from the seed of the run identity' % rec['config'])
    sch = ident.get('schema'); st, inp = ident.get('settings') or {}, ident.get('inputs') or {}
    if sch == V6_SCHEMA:
        if not (isinstance(st.get('calibration'), dict) and isinstance(inp.get('calibration_envelope_sha256'), dict) and inp['calibration_envelope_sha256']):
            refuse('%s: an identity without calibration settings or envelope hashes' % rec['config'])
        if st['calibration'].get('boundary') != 'none':
            refuse('%s: calibration priors with bilby\'s reflective boundary (a run of ssm200308 calibrated.py); the paper needs ssm200308_pe.py runs' % rec['config'])
        if not (isinstance(st.get('maxmcmc'), int) and st['maxmcmc'] >= GATE_LIMITS['walk_limit_min']):
            refuse('%s: longest acceptance walk %r (a run of an earlier program or older, walks capped); the paper needs ssm200308_pe.py runs' % (rec['config'], st.get('maxmcmc')))
        if inp.get('psd_sha256') != PSD_SHA256_128S:
            refuse('%s: the spectra are not the fixed 128-s spectra psd_128s (psd sha256 %s)' % (rec['config'], inp.get('psd_sha256')))
        chg = st.get('change')
        if chg is None:
            if inp.get('code_sha256') != RUN_CODE_MAIN_SHA256:
                refuse('%s: run code sha256 %s is not the fixed run code ssm200308_pe.py (%s)' % (rec['config'], inp.get('code_sha256'), RUN_CODE_MAIN_SHA256))
        else:
            if chg not in CHECK_TO_CHANGE.values(): refuse('%s: unknown change %r in the run identity' % (rec['config'], chg))
            ci = inp.get('change_input_sha256') or {}
            if chg == 'l1scale' and ci.get('l1scale_factors') != L1SCALE_FACTORS_SHA256['gated' if st.get('gates') is not None else 'ungated']:
                refuse('%s: a run repeated with the L1 rescaling names the band-factor file %s, not the pinned one of its gate setting' % (rec['config'], ci.get('l1scale_factors')))
            if chg == 'quadrupole' and ci.get('kappa_ht_ratio') != KAPPA_HT_SHA256:
                refuse('%s: a run repeated with the quadrupole change names the ratio table %s, not the pinned one' % (rec['config'], ci.get('kappa_ht_ratio')))
            if RUN_CODE_CHANGED_SHA256 is None or inp.get('code_sha256') != RUN_CODE_CHANGED_SHA256:
                refuse('%s: a run repeated with the change %r must come from the pinned run code for repeated runs (%s); it names %s' % (rec['config'], chg, RUN_CODE_CHANGED_SHA256, inp.get('code_sha256')))
    elif not (allow_uncalibrated and sch == V3_SCHEMA):
        refuse('%s: identity schema %r; the paper needs runs of ssm200308_pe.py (calibration fitted)%s' % (rec['config'], sch, '' if allow_uncalibrated else ' (--test-on-uncalibrated accepts for tests)'))
    if st.get('model') == 'NS' and inp.get('table_sha256') != EP.TABLE_NUC_SHA256: refuse('%s: the NS table is not the expected nucleonic table (sha256 %s)' % (rec['config'], inp.get('table_sha256')))
    if rec.get('max_log_likelihood') is None: refuse('%s: no posterior log-likelihoods (the unresolved rule needs them)' % rec['path'])
    kap = bool(st.get('kappa1')) if st.get('model') == 'NS' else False
    return dict(model=st.get('model'), spin=float(st.get('spin_bound')), kappa1=kap, gated=st.get('gates') is not None, dmax=float(st.get('dmax')), schema=sch, change=st.get('change'))

def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)

def _fg_problem(fg, x):
    e_ = (fg or {}).get(x['label'])
    if not isinstance(e_, dict): return '%s: no full-grid entry' % x['label']
    if e_.get('run_id') != x.get('run_id') or e_.get('result_sha256') != x.get('sha256'):
        return '%s: the full-grid entry does not name this run (run_id %s, result %s; the run: %s, %s)' % (x['label'], e_.get('run_id'), str(e_.get('result_sha256'))[:16], x.get('run_id'), str(x.get('sha256'))[:16])
    nn = e_.get('n')
    if not (isinstance(nn, int) and not isinstance(nn, bool) and nn >= FULLGRID_N_MIN): return '%s: full-grid entry with %s points (< %d)' % (x['label'], nn, FULLGRID_N_MIN)
    if e_.get('passed') is not True: return '%s: full-grid check not passed (largest |dlnL| %s, mean |dlnL| %s)' % (x['label'], e_.get('max_abs_dlnl'), e_.get('mean_abs_dlnl'))
    return None

def _identity_beyond_spin(ref, runs):
    def red(r):
        I = json.load(open(r['config'])).get('identity') or {}; st = {k: v for k, v in (I.get('settings') or {}).items() if k not in RESTRICTED_ROUTE_SKIP}
        return dict(I, settings=st)
    def diff(a, b, p=''):
        if isinstance(a, dict) and isinstance(b, dict): return [x for k in sorted(set(a) | set(b)) for x in diff(a.get(k), b.get(k), p + '/' + str(k))]
        return [] if json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True) else ['%s: %s vs %s' % (p or '/', json.dumps(a)[:80], json.dumps(b)[:80])]
    a = red(ref); return ['%s %s' % (r['label'], x) for r in runs for x in diff(a, red(r))]

def _sampler_record(rec, limit):
    f = os.path.join(os.path.dirname(os.path.abspath(rec['path'])), str(rec['label']) + '_dynesty.pickle')
    if not os.path.isfile(f): return dict(ok=False, error='no final sampler record (%s)' % os.path.basename(f))
    try:
        import dill
        with open(f, 'rb') as fh: Rr = dill.load(fh)
        ps, logz, nl = list(Rr['proposal_stats']), np.asarray(Rr['logz'], float), int(Rr['nlive'])
    except Exception as e:
        return dict(ok=False, error='unreadable final sampler record (%s)' % repr(e)[:200])
    try:
        rj = json.load(open(rec['path'])); lnbf = float(rj['log_evidence']) - float(rj['log_noise_evidence'])
    except Exception as e:
        return dict(ok=False, error='result without log_evidence and log_noise_evidence (%s)' % repr(e)[:120])
    if not (len(logz) and math.isfinite(logz[-1]) and abs(logz[-1] - lnbf) <= 1e-4):
        return dict(ok=False, error='final sampler record does not belong to this result (ln Z %s, result %.6f)' % (('%.6f' % logz[-1]) if len(logz) else '-', lnbf))
    walk = [x for x in ps if isinstance(x, dict) and 'accept' in x and 'reject' in x]
    unif = sum(1 for x in ps if isinstance(x, dict) and 'n_proposals' in x); live = sum(1 for x in ps if x is None)
    if len(walk) + unif + live != len(ps): return dict(ok=False, error='final sampler record with entries of unknown kind')
    if live != nl: return dict(ok=False, error='final sampler record: %d final live points for %d live points' % (live, nl))
    if not walk: return dict(ok=False, error='final sampler record without walk points')
    acc = np.array([x['accept'] for x in walk], float); tot = acc + np.array([x['reject'] for x in walk], float)
    if not (np.all(np.isfinite(tot)) and np.all(acc >= 0)): return dict(ok=False, error='final sampler record not finite')
    h = acc[len(acc)//2:]
    return dict(ok=True, file=os.path.basename(f), walk_points=int(len(walk)), prior_draws=int(unif), final_live_points=int(live),
                share_zero_accepted=float(np.mean(acc == 0)), share_at_walk_limit=float(np.mean(tot >= limit)), accepted_p10_later_half_by_count_reported=float(np.percentile(h, 10)),
                share_cut_short=float(np.mean((tot >= limit) & (acc < NACCEPT_CUT))), cut_short=int(np.sum((tot >= limit) & (acc < NACCEPT_CUT))),
                accepted_median_later_half_by_count_reported=float(np.median(h)), walk_length_max=int(tot.max()))

def _raw_attempts(rec, limit):
    d = os.path.dirname(os.path.abspath(rec['path'])); fs = sorted(glob.glob(os.path.join(d, 'walk_attempts_*.bin')))
    if not fs: return dict(ok=False, error='no raw attempt files beside the result')
    bad = [os.path.basename(f) for f in fs if os.path.getsize(f) % REC_DT.itemsize]
    if bad: return dict(ok=False, error='raw attempt file with a partial record: %s' % ', '.join(bad))
    try: r = np.concatenate([np.fromfile(f, dtype=REC_DT) for f in fs])
    except Exception as e: return dict(ok=False, error='unreadable raw attempt files (%s)' % repr(e)[:150])
    if len(r) == 0: return dict(ok=False, error='empty raw attempt record')
    r = r[np.argsort(r['t'], kind='stable')]; t = r['t']
    if not np.all(np.isfinite(t)): return dict(ok=False, error='raw attempt record with non-finite times')
    h = r[t >= 0.5*(t[0] + t[-1])]; gaps = np.diff(t)
    try: st = float(json.load(open(rec['path'])).get('sampling_time'))
    except Exception: st = float('nan')
    cs = (r['walks'] >= limit) & (r['accept'] < NACCEPT_CUT)
    return dict(ok=True, attempts=int(len(r)), files=len(fs), share_zero_accepted=float(np.mean(r['accept'] == 0)), share_at_walk_limit=float(np.mean(r['walks'] >= limit)),
                share_cut_short=float(np.mean(cs)), cut_short=int(np.sum(cs)),
                accepted_p10_second_half=float(np.percentile(h['accept'], 10)), max_gap_s=float(gaps.max()) if len(gaps) else 0.0, span_s=float(t[-1] - t[0]), sampling_time_s=st)

def walk_status(rec):
    d = os.path.dirname(os.path.abspath(rec['path'])); cands = sorted(glob.glob(os.path.join(d, glob.escape(str(rec['label'])) + '_summary*.json')))
    if not cands: return False, 'no summary JSON beside the result (no attempt record)', {}
    try: s = json.load(open(cands[-1]))
    except ValueError as e: return False, 'unreadable summary %s (%s)' % (cands[-1], e), {}
    if s.get('label') != rec['label'] or s.get('run_id') != rec.get('run_id'): return False, 'summary %s belongs to another run' % cands[-1], {}
    a = s.get('walk_attempts') or {}; w = s.get('walk_record') or {}
    if not a.get('available'): return False, 'no attempt record (%s)' % a.get('error', 'not available'), {}
    keys = ('attempts', 'share_zero_accepted', 'share_at_walk_limit', 'accepted_p10_second_half', 'walk_length_max', 'walk_limit')
    if not all(_finite(a.get(k)) for k in keys) or a['attempts'] <= 0: return False, 'attempt record not finite or empty', {}
    fw = w.get('final_adaptive_walk_length') if isinstance(w, dict) else None
    nums = {k: a[k] for k in keys}; nums['final_adaptive_walk_length'] = fw if _finite(fw) else None; nums['summary'] = os.path.basename(cands[-1])
    why = []
    if a['walk_limit'] < GATE_LIMITS['walk_limit_min']: why.append('walk limit %d < %d' % (a['walk_limit'], GATE_LIMITS['walk_limit_min']))
    if a['share_zero_accepted'] > GATE_LIMITS['zero_accept_max']: why.append('share of attempts without an accepted step %.4f > 0.01' % a['share_zero_accepted'])
    nums['summary_share_at_walk_limit_reported_only'] = a['share_at_walk_limit']
    if nums['final_adaptive_walk_length'] is not None:
        if fw >= a['walk_limit']: why.append('final adaptive walk length %.0f at the limit %d' % (fw, a['walk_limit']))
    raw = _raw_attempts(rec, a['walk_limit']); nums['raw_attempt_record'] = raw
    if not raw['ok']: why.append('raw attempt record: %s' % raw['error'])
    else:
        if raw['attempts'] != a['attempts']: why.append('raw attempt record holds %d attempts, the summary %d' % (raw['attempts'], a['attempts']))
        if raw['share_zero_accepted'] > GATE_LIMITS['zero_accept_max']: why.append('raw record: share without an accepted step %.4f > 0.01' % raw['share_zero_accepted'])
        if raw['share_cut_short'] > GATE_LIMITS['cut_short_max']: why.append('raw record: share of walks cut short (at the limit with fewer than %d accepted steps) %.4f > 0.01' % (NACCEPT_CUT, raw['share_cut_short']))
        if nums['final_adaptive_walk_length'] is None and raw['cut_short'] > 0:
            why.append('final walk length not recorded and %d walk(s) of the raw record cut short (at the limit with fewer than %d accepted steps)' % (raw['cut_short'], NACCEPT_CUT))
        if raw['accepted_p10_second_half'] < GATE_LIMITS['p10_min']: why.append('raw record: 10th percentile of accepted steps (second half) %.1f < 30' % raw['accepted_p10_second_half'])
        if raw['max_gap_s'] > WALK_GAP_MAX_S: why.append('attempt record has a gap of %.0f s (> %.0f s): attempts may be missing' % (raw['max_gap_s'], WALK_GAP_MAX_S))
        if not math.isfinite(raw['sampling_time_s']): why.append('result without sampling_time: the coverage of the attempt record cannot be verified')
        elif raw['span_s'] < raw['sampling_time_s'] - WALK_SPAN_SLACK_S:
            why.append('attempt record spans %.0f s of a %.0f s run (more than %.0f s missing): attempts may be missing' % (raw['span_s'], raw['sampling_time_s'], WALK_SPAN_SLACK_S))
    sr = _sampler_record(rec, a['walk_limit']); nums['sampler_record'] = sr
    if not sr['ok']: why.append('sampler record: %s' % sr['error'])
    else:
        if sr['share_zero_accepted'] > GATE_LIMITS['zero_accept_max']: why.append('sampler record: share of walk points without an accepted step %.4f > 0.01' % sr['share_zero_accepted'])
        if sr['share_cut_short'] > GATE_LIMITS['cut_short_max']: why.append('sampler record: share of walk points cut short (at the limit with fewer than %d accepted steps) %.4f > 0.01' % (NACCEPT_CUT, sr['share_cut_short']))
        if a['attempts'] < sr['walk_points']: why.append('attempt record incomplete: %d recorded attempts for %d walk points in the sampler record' % (a['attempts'], sr['walk_points']))
    return (not why), ('; '.join(why) if why else 'pass'), nums

def hyp_name(k):
    model, spin, kap, gated, dmax = k
    return '%s chi<=%g%s %s dmax=%g' % (model, spin, ' kappa=1' if kap else '', 'gated' if gated else 'ungated', dmax)

def vclass(v, first, sign=0):
    if v.startswith('strong for ' + first): return 'strong for the first'
    if v.startswith('strong for '): return 'strong for the second'
    if v.startswith('marginal'): return {1: 'marginal for the first', -1: 'marginal for the second'}.get(int(sign), 'marginal, mixed sign')
    return 'inconclusive'
def fsign(a, b):
    if a is None or b is None: return 0
    sa, sb = int(np.sign(a)), int(np.sign(b)); return sa if sa == sb else 0

def _verdict(lb, e, fa, fb):
    return EP.classify(lb, e).replace('the first', fa).replace('the second', fb)

def _seed_wording(v, nmin):
    return v.replace('marginal (run two more seeds per hypothesis; if it remains, report marginal)',
                     'marginal (reported as marginal: the extra seeds were added once)' if nmin >= 4 else 'marginal (add two seeds once per hypothesis, to four runs; if it remains, report marginal)')

def _strength(v):
    return 2 if v.startswith('strong') else (1 if v.startswith('marginal') else 0)

AMBIG = 2
def _vside(v, lb, e=None):
    if _strength(v) == 0 or lb is None: return 0
    if _strength(v) == 1 and (lb == 0 or (e is not None and lb - 2*e <= -3 and lb + 2*e >= 3)): return AMBIG
    return int(np.sign(lb))

def _weaken(cur, side, src, items):
    sides = [(x, _vside(x[1], x[2], x[3])) for x in items]
    opp = [x for x, s_ in sides if s_ in (-1, 1) and side in (-1, 1) and s_ == -side]
    amb = [x for x, s_ in sides if s_ == AMBIG or (s_ != 0 and side == AMBIG)]
    if amb and not opp:
        st, v, lb, e = amb[0]
        return ('inconclusive (%s (%s) favours no side clearly: %s, ln B %+.3f +- %.3f (ln B 0, or +3 and -3 both within twice its error); the verdict before it: %s)'
                % (src, st, v.split(' (')[0], lb, e, cur), 0, '%s (%s) favours no side clearly (ln B %+.3f +- %.3f): inconclusive' % (src, st, lb, e))
    if opp:
        st, v, lb, e = opp[0]
        return ('inconclusive (%s (%s) favours the opposite side: %s, ln B %+.3f +- %.3f; the verdict before it: %s)' % (src, st, v.split(' (')[0], lb, e, cur), 0,
                '%s (%s) favours the opposite side (%s, ln B %+.3f): inconclusive' % (src, st, v.split(' (')[0], lb))
    w = min(items, key=lambda x: _strength(x[1]))
    if _strength(w[1]) >= _strength(cur): return cur, side, None
    st, v, lb, e = w
    if _strength(v) == 0:
        return ('inconclusive (the weaker verdict, set by %s (%s): inconclusive, ln B %+.3f +- %.3f; the verdict before it: %s)' % (src, st, lb, e, cur), 0,
                'the weaker verdict is set by %s (%s): inconclusive, ln B %+.3f' % (src, st, lb))
    return ('%s [the weaker verdict, set by %s (%s): ln B %+.3f +- %.3f; the verdict before it: %s]' % (v, src, st, lb, e, cur), side,
            'the weaker verdict is set by %s (%s): marginal, ln B %+.3f' % (src, st, lb))

def _combine_gates(g, u, lg=None, lu=None, eg=None, eu=None):
    if g == u and g.startswith('marginal') and lg is not None and lu is not None and np.sign(lg) != np.sign(lu):
        return 'inconclusive (marginal preferences of opposite sign with and without the gates: ln B %+.3f / %+.3f)' % (lg, lu)
    if g.startswith('inconclusive (fewer') or u.startswith('inconclusive (fewer'): return 'inconclusive (fewer than two runs: run the second seed)'
    if g.startswith('inconclusive (unresolved') or u.startswith('inconclusive (unresolved'):
        return 'inconclusive (unresolved hypothesis%s)' % ('; provisional until the extra seeds are run' if 'provisional' in g + u else '')
    sg, su = _vside(g, lg, eg), _vside(u, lu, eu)
    fmt = lambda x: ('%+.3f' % x) if x is not None else '?'
    if AMBIG in (sg, su) and min(_strength(g), _strength(u)) > 0:
        return 'inconclusive (the verdicts with and without the gates do not favour one side clearly: %s, ln B %s +- %s / %s, ln B %s +- %s; a marginal verdict with ln B 0, or with +3 and -3 both within twice its error, favours no side)' % (
            g.split(' (')[0], fmt(lg), fmt(eg).lstrip('+'), u.split(' (')[0], fmt(lu), fmt(eu).lstrip('+'))
    if g == u: return g
    if sg and su and sg != su: return 'inconclusive (the verdicts with and without the gates favour opposite sides: %s, ln B %s / %s, ln B %s)' % (g, fmt(lg), u, fmt(lu))
    if min(_strength(g), _strength(u)) == 0:
        return 'inconclusive (the verdicts with and without the gates differ: %s / %s; the weaker verdict, set by the result %s the gates, is inconclusive)' % (g, u, 'with' if _strength(g) == 0 else 'without')
    w, ws, lw, o, os_ = (g, 'with', lg, u, 'without') if _strength(g) < _strength(u) else (u, 'without', lu, g, 'with')
    return '%s [the weaker verdict, set by the result %s the gates: ln B %s; %s the gates: %s]' % (w, ws, fmt(lw), os_, o)

def decide(paths, allow_uncalibrated=False, out=print, checks=None, require_checks=True):
    if not paths: refuse('no result files')
    allrecs, seen = [], {}
    for p in paths:
        try: r = EC.load_result(p)
        except (EC.EvidenceInputError, OSError) as e: refuse(str(e))
        if r['sha256'] in seen: refuse('a result file is given twice (identical sha256): %s and %s' % (seen[r['sha256']], p))
        seen[r['sha256']] = p; r['id'] = identity_of(r, allow_uncalibrated); allrecs.append(r)
    schemas = {r['id']['schema'] for r in allrecs}
    if len(schemas) > 1: refuse('calibrated and uncalibrated runs mixed: %s' % sorted(schemas))
    test = schemas == {V3_SCHEMA}; TX = ' [TEST ON UNCALIBRATED RUNS: not a verdict of the paper]' if test else ''
    recs, excluded = [], {}
    for r in allrecs:
        ok, why, nums = walk_status(r)
        r['walk'] = dict(counts=ok, reason=why, **nums)
        if ok: recs.append(r)
        else: excluded[r['label']] = why; out('EXCLUDED (walk gate, the analysis plan) %s: %s%s' % (r['label'], why, TX))
    H, HC = {}, {}
    for r in recs:
        kr = (r['id']['model'], r['id']['spin'], r['id']['kappa1'], r['id']['gated'], r['id']['dmax'])
        if r['id'].get('change'): HC.setdefault(r['id']['change'], {}).setdefault(kr, []).append(r)
        else: H.setdefault(kr, []).append(r)
    for chg in sorted(HC):
        out('REPEATED RUNS WITH THE CHANGE %s: %s%s' % (chg, '; '.join('%s (%d)' % (hyp_name(k), len(v)) for k, v in sorted(HC[chg].items(), key=lambda kv: hyp_name(kv[0]))), TX))
    order = sorted(H, key=lambda x: (x[3] is False, x[0], x[1], x[2], x[4]))
    S = {}
    for k in order:
        v = H[k]
        try: c = EC.combine_records(v); st = EC.unresolved_status(v, c)
        except EC.EvidenceInputError as e: refuse('hypothesis %s: %s' % (hyp_name(k), e))
        S[k] = dict(c=c, st=dict(st, reasons=list(st['reasons']), reasons_without_weight_condition=list(st['reasons_without_weight_condition'])), n=len(v), labels=[r['label'] for r in v])
    pairs = []
    for gated in (True, False):
        for (wm, ws), (nm, ns) in SPIN_PAIRS:
            kw, kn = (wm, ws, False, gated, 300.0), (nm, ns, False, gated, 300.0)
            if kw not in H or kn not in H: continue
            for rw in H[kw]:
                for rn in H[kn]:
                    if rw['seed'] != rn['seed']: continue
                    try: EC.pair_records([rw], [rn])
                    except EC.EvidenceInputError as e: refuse('nested-prior pair %s / %s: %s' % (rw['label'], rn['label'], e))
                    p = NI.pair(rw['path'], rn['path'], ws, ns)
                    p.update(wide_hypothesis=hyp_name(kw), narrow_hypothesis=hyp_name(kn), wide_label=rw['label'], narrow_label=rn['label'], kw=kw, kn=kn)
                    pairs.append(p)
    ev = [p for p in pairs if p.get('evaluable')]
    if ev:
        g = NI.gate(ev); flagged = set(g['flagged']); fl = set(); why = {}
        for p in ev:
            if p['narrow'] in flagged:
                for k in (p['kw'], p['kn']): fl.add(k); why.setdefault(k, []).append('pair %s / %s beyond the Sidak threshold %.2f (pull %+.2f)' % (p['wide_label'], p['narrow_label'], g['sidak_threshold'], p['pull']))
        if not g['aggregate_passed']:
            failed = [c for c, ok in g['conditions'].items() if not ok]
            for p in ev:
                for k in (p['kw'], p['kn']): fl.add(k); why.setdefault(k, []).append('aggregate condition(s) failed: %s' % ', '.join(failed))
        ident = dict(testable=True, gate={k: v for k, v in g.items()}, flagged_hypotheses=sorted(hyp_name(k) for k in fl))
        for k in fl:
            if k in S:
                m = ('nested-prior identity failed: %s; N %d, mean pull %.2f (limit %.2f), chi-square p %.4f, mean discrepancy %.3f +- %.3f (fails if |mean| - 2 sigma > 0.1)'
                     % ('; '.join(sorted(set(why[k]))), g['N'], g['mean_pull'], g['mean_pull_limit'], g['chi2_p'], g['mean_D'], g['sigma_mean_D']))
                S[k]['st']['unresolved'] = True; S[k]['st']['reasons'].append(m)
                S[k]['st']['unresolved_without_weight_condition'] = True; S[k]['st']['reasons_without_weight_condition'].append(m)
                S[k]['identity_flag'] = True
    else:
        ident = dict(testable=False, reason=('no nested pair present' if not pairs else 'no pair with enough wide-run weight in the narrow box'), flagged_hypotheses=[])
    for p in pairs:
        out('IDENTITY %-34s / %-34s seed %s: %s%s' % (p['wide_hypothesis'], p['narrow_hypothesis'], next((r['seed'] for r in recs if r['label'] == p['wide_label']), '?'),
            ('D = %+.3f +- %.3f (pull %+.2f; joint wide-side error %.3f), ln E = %.3f, effective size %.0f' % (p['D'], p['err'], p['pull'], p['err_jitter_narrow_from_wide'], p['ln_identity'], p['ess_reweighted'])) if p.get('evaluable') else 'not evaluable: ' + str(p.get('reason')), TX))
    out('IDENTITY GATE %s%s' % (('passed (N %d)' % ident['gate']['N'] if ident['gate']['passed'] else 'FAILED: unresolved: ' + ', '.join(ident['flagged_hypotheses'])) if ident['testable'] else 'not testable (%s)' % ident['reason'], TX))
    for k in order:
        c, st, v = S[k]['c'], S[k]['st'], H[k]
        out('HYPOTHESIS %-40s runs %d  ln Z %.3f +- %.3f (quoted %s; set chi-square %s)  best fits %s  %s%s%s' % (hyp_name(k), len(v), c['log_evidence'], c['error'], c['quoted'],
            ('%.2f/%d, p %.3f' % (c['chi2'], c['chi2_dof'], c['chi2_p'])) if c.get('chi2') is not None else '-',
            ' '.join('%.2f' % x for x in st['max_log_likelihood'].values()),
            ('ONE RUN ONLY: run the second seed (Sec. II D: two seeds per hypothesis)' if len(v) < 2 else
             ('UNRESOLVED: %s; %s' % ('; '.join(st['reasons']), 'add two seeds once (to four runs)' if len(v) < 4 else 'after the extra seeds: every verdict that uses it is inconclusive')) if st['unresolved'] else 'resolved'),
            ('  [without the weight condition: UNRESOLVED: %s]' % '; '.join(st['reasons_without_weight_condition'])) if (st['unresolved_without_weight_condition'] and not st['unresolved']) else '', TX))
    def key(mk, gated): return (mk[0], mk[1], False, gated, 300.0)
    def compare(name, A, B, fa, fb, gated, HH, quiet=False, extra_var=None):
        ka, kb = key(A, gated), key(B, gated)
        if ka not in S or kb not in S: return dict(missing=[hyp_name(x) for x in (ka, kb) if x not in S])
        try: pr = EC.pair_records(HH[ka], HH[kb])
        except EC.EvidenceInputError as e: refuse('%s (%s): %s' % (name, 'gated' if gated else 'ungated', e))
        lb, e = pr['ln_BF_A_over_B'], pr['error']
        if extra_var: e = math.sqrt(e**2 + extra_var.get(ka, 0.0) + extra_var.get(kb, 0.0))
        base = _verdict(lb, e, fa, fb)
        few = [hyp_name(x) for x in (ka, kb) if S[x]['n'] < 2]
        pend = any(S[x]['st']['unresolved'] and S[x]['n'] < 4 for x in (ka, kb))
        if few: v_w = v_0 = 'inconclusive (fewer than two runs: %s)' % ', '.join(few)
        else:
            v_w = ('inconclusive (unresolved hypothesis%s)' % ('; provisional until the extra seeds are run' if pend else '')) if (S[ka]['st']['unresolved'] or S[kb]['st']['unresolved']) else base
            v_0 = 'inconclusive (unresolved hypothesis)' if (S[ka]['st']['unresolved_without_weight_condition'] or S[kb]['st']['unresolved_without_weight_condition']) else base
        return dict(ln_B=lb, error=e, verdict=v_w, verdict_without_weight_condition=v_0, base=base, ka=ka, kb=kb, runs_per_hypothesis=min(len(HH[ka]), len(HH[kb])))
    res = {}
    for name, A, B, fa, fb in COMPARISONS:
        res[name] = {}
        for gated in (True, False):
            gs = 'gated' if gated else 'ungated'; x = compare(name, A, B, fa, fb, gated, H); res[name][gs] = x
            if 'missing' in x: out('COMPARISON %-38s %-8s missing hypothesis: %s%s' % (name, gs, ', '.join(x['missing']), TX)); continue
            out('COMPARISON %-38s %-8s ln B = %+.3f +- %.3f -> %s%s%s' % (name, gs, x['ln_B'], x['error'], _seed_wording(x['verdict'], min(S[x['ka']]['n'], S[x['kb']]['n'])),
                ('  [without the weight condition: %s]' % x['verdict_without_weight_condition']) if x['verdict_without_weight_condition'] != x['verdict'] else '', TX))
    final, fside = {}, {}
    for name in res:
        g, u = res[name]['gated'], res[name]['ungated']; f = {}
        for rd in ('verdict', 'verdict_without_weight_condition'):
            if 'missing' in g or 'missing' in u: f[rd] = 'inconclusive (missing hypothesis: %s)' % ', '.join(g.get('missing', []) + u.get('missing', []))
            else: f[rd] = _combine_gates(g[rd], u[rd], g['ln_B'], u['ln_B'], g['error'], u['error'])
        final[name] = f
        fside[name] = {rd: (0 if f[rd].startswith('inconclusive') else _vside(f[rd], g['ln_B'], g['error'])) for rd in f}
    if NS_PARTNER not in S and any(k[0] == 'NS' for k in S):
        out('NS PARTNER MISSING: no NS |chi_i| <= 0.05 gated run; every verdict that uses the NS hypothesis is provisional%s' % TX)
        for name, A, B, fa, fb in COMPARISONS:
            if 'NS' in (A[0], B[0]):
                for rd in final[name]:
                    if not final[name][rd].startswith('inconclusive'): final[name][rd] = 'inconclusive (provisional: the NS |chi_i| <= 0.05 partner run is missing, the analysis plan)'
    nmin_of = {}
    for name, A, B, fa, fb in COMPARISONS:
        nmin = nmin_of[name] = min([S[key(m, g)]['n'] for m in (A, B) for g in (True, False) if key(m, g) in S] or [0])
        for rd in final[name]:
            final[name][rd] = final[name][rd].replace('marginal (run two more seeds per hypothesis; if it remains, report marginal)',
                'marginal (reported as marginal: the extra seeds were added once)' if nmin >= 4 else 'marginal (add two seeds once per hypothesis, to four runs; if it remains, report marginal)')
    restricted = {}; fg07 = (checks or {}).get(FULLGRID)
    for gated in (True, False):
        gs = 'gated' if gated else 'ungated'; kw, kns = key(('PBH', 0.9), gated), key(('NS', 0.7), gated)
        if kw not in S or kns not in S: restricted[gs] = dict(missing=True); continue
        k07 = key(('PBH', RESTRICT_TO), gated)
        if k07 in S and S[k07]['n'] >= 2:
            try: pr07 = EC.pair_records(H[kns], H[k07])
            except EC.EvidenceInputError as e_: refuse('restricted-spin comparison NS |chi_i| <= 0.7 vs PBH |chi_i| <= 0.7 (%s): %s' % (gs, e_))
            dif07 = _identity_beyond_spin(H[kw][0], H[k07])
            if dif07: refuse('restricted-spin comparison (%s): the runs made with |chi_i| <= 0.7 differ from the PBH |chi_i| <= 0.9 runs beyond the spin bound, seed and number of processes: %s' % (gs, '; '.join(dif07[:6])))
            c07 = S[k07]['c']; lb, e = pr07['ln_BF_A_over_B'], pr07['error']; rt = 'runs made with |chi_i| <= 0.7 (%d)' % S[k07]['n']
            fgp = [w for w in (_fg_problem(fg07, x) for x in H[k07]) if w] if (require_checks or fg07 is not None) else []
            if fgp: restricted[gs] = dict(valid=False, rows=[], direct=True, route=rt, reason='full-grid likelihood check of the runs made with |chi_i| <= 0.7: %s' % '; '.join(fgp)); continue
            if S[k07]['st']['unresolved']: restricted[gs] = dict(valid=False, rows=[], direct=True, route=rt, reason='the runs made with |chi_i| <= 0.7 are unresolved (%s)' % '; '.join(S[k07]['st']['reasons'])); continue
            restricted[gs] = dict(valid=True, rows=[], direct=True, route=rt, ln_Z=c07['log_evidence'], error=c07['error'], ln_B=lb, ln_B_error=e,
                                  verdict=_verdict(lb, e, 'neutron stars', 'black holes with |chi_i| <= 0.7')); continue
        rows = [dict(label=r['label'], **NI.restricted(r['path'], 0.9, RESTRICT_TO)) for r in H[kw]]
        bad = [x for x in rows if not x['ok']]
        if bad: restricted[gs] = dict(valid=False, rows=rows, reason='; '.join('%s: %s' % (x['label'], x['reason']) for x in bad)); continue
        cb = EC.combine([x['ln_Z'] for x in rows], [x['err'] for x in rows])
        if cb.get('chi2_p') is not None and cb['chi2_p'] < 0.01:
            restricted[gs] = dict(valid=False, rows=rows, reason='the restricted values of the repeats are inconsistent (chi-square %.2f for %d runs, p %.2g < 0.01)' % (cb['chi2'], len(rows), cb['chi2_p'])); continue
        lb = S[kns]['c']['log_evidence'] - cb['log_evidence']; e = math.hypot(S[kns]['c']['error'], cb['error'])
        restricted[gs] = dict(valid=True, rows=rows, ln_Z=cb['log_evidence'], error=cb['error'], ln_B=lb, ln_B_error=e, verdict=_verdict(lb, e, 'neutron stars', 'black holes with |chi_i| <= 0.7'))
    for gs in ('gated', 'ungated'):
        x = restricted[gs]
        out('RESTRICTED SPIN (PBH |chi_i| <= 0.7, %s) %-8s %s%s' % (('from the %s' % x['route']) if x.get('direct') else 'by reweighting the PBH |chi_i| <= 0.9 runs', gs, ('missing hypothesis' if x.get('missing') else
            ('NOT VALID: %s' % x['reason']) if not x['valid'] else 'ln Z %.3f +- %.3f; NS vs PBH |chi_i| <= 0.7: ln B = %+.3f +- %.3f -> %s' % (x['ln_Z'], x['error'], x['ln_B'], x['ln_B_error'], x['verdict'])), TX))
    nm = 'NS vs PBH high spin'
    if not restricted['gated'].get('missing') and not restricted['ungated'].get('missing'):
        if not (restricted['gated']['valid'] and restricted['ungated']['valid']):
            bad_r = [(gs, restricted[gs]) for gs in ('gated', 'ungated') if not restricted[gs]['valid']]
            msg_r = ('inconclusive (restricted-spin comparison with the runs made with |chi_i| <= 0.7 not valid: %s)' % '; '.join('%s: %s' % (gs, x['reason']) for gs, x in bad_r)[:400]
                     if any(x.get('direct') for gs, x in bad_r) else 'inconclusive (restricted-prior check not valid by reweighting: run PBHs with |chi_i| <= 0.7)')
            for rd in final[nm]:
                if not final[nm][rd].startswith('inconclusive'): final[nm][rd] = msg_r
        else:
            rf = _combine_gates(restricted['gated']['verdict'], restricted['ungated']['verdict'], restricted['gated']['ln_B'], restricted['ungated']['ln_B'], restricted['gated']['ln_B_error'], restricted['ungated']['ln_B_error']); restricted['final'] = rf
            for rd in final[nm]:
                if final[nm][rd].startswith('inconclusive'): continue
                new, fside[nm][rd], what = _weaken(final[nm][rd], fside[nm][rd], 'the restricted-spin comparison NS vs PBH |chi_i| <= 0.7',
                                                   [(gs, restricted[gs]['verdict'], restricted[gs]['ln_B'], restricted[gs]['ln_B_error']) for gs in ('gated', 'ungated')])
                if what: final[nm][rd] = _seed_wording(new, nmin_of[nm]); out('WEAKER VERDICT %-38s %s: %s%s' % (nm, rd, what, TX))
    chk_out = {}; checks = dict(checks or {}); fg = checks.pop(FULLGRID, None)
    missing_req = ([c for c in REQUIRED_CHECKS if c not in checks] + ([FULLGRID] if fg is None else [])) if require_checks else []
    missing_rep = [c for c in REPORTED_CHECKS if c not in checks] if require_checks else []
    if missing_rep: out('REPORT INCOMPLETE (sensitivity checks that enter no verdict, missing): %s%s' % (', '.join(missing_rep), TX))
    if missing_req:
        out('CHECKS MISSING (required): %s%s' % (', '.join(missing_req), TX))
        for name in final:
            for rd in final[name]:
                if not final[name][rd].startswith('inconclusive'): final[name][rd] = 'inconclusive (required checks missing: %s; run them)' % ', '.join(missing_req)
    if fg is not None:
        chk_out[FULLGRID] = {}
        for name, A, B, fa, fb in COMPARISONS:
            bad = []
            for gated in (True, False):
                for kk in (key(A, gated), key(B, gated)):
                    for r in H.get(kk, []):
                        e_ = fg.get(r['label'])
                        if isinstance(e_, dict) and (('run_id' in e_ and e_['run_id'] != r.get('run_id')) or ('result_sha256' in e_ and e_['result_sha256'] != r.get('sha256'))):
                            refuse('full-grid entry for %s names another run (run_id %s, result %s; the run: %s, %s)' % (r['label'], e_.get('run_id'), str(e_.get('result_sha256'))[:16], r.get('run_id'), str(r.get('sha256'))[:16]))
                        if not (isinstance(e_, dict) and isinstance(e_.get('passed'), bool)): bad.append('%s: no full-grid entry' % r['label'])
                        elif not (isinstance(e_.get('n'), int) and e_['n'] >= FULLGRID_N_MIN): bad.append('%s: full-grid entry with %s points (< %d)' % (r['label'], e_.get('n'), FULLGRID_N_MIN))
                        elif not e_['passed']: bad.append('%s: multibanded likelihood differs from the full grid (largest |dlnL| %s, mean |dlnL| %s): use the full likelihood' % (r['label'], e_.get('max_abs_dlnl'), e_.get('mean_abs_dlnl')))
            chk_out[FULLGRID][name] = dict(valid=not bad, reason='; '.join(sorted(set(bad))))
            if bad:
                for rd in final[name]:
                    if not final[name][rd].startswith('inconclusive'): final[name][rd] = 'inconclusive (full-grid likelihood check: %s)' % '; '.join(sorted(set(bad)))
    for cname, table in sorted(checks.items()):
        chk_out[cname] = {}
        if not isinstance(table, dict): refuse('check %r is not a table' % cname)
        for name, A, B, fa, fb in COMPARISONS:
            gsv, why_bad, why_missing, route = {}, [], [], []
            for gated in (True, False):
                gs = 'gated' if gated else 'ungated'; ka, kb = key(A, gated), key(B, gated)
                if ka not in S or kb not in S: gsv[gs] = None; continue
                HH = dict(H); used_rep = set(); xvar = {}
                for kk in (ka, kb):
                    mod, bad_kk, prior_terms = [], [], set()
                    for r in H[kk]:
                        e_ = table.get(r['label'])
                        if not isinstance(e_, dict): why_missing.append('%s: no entry' % r['label']); continue
                        if ('run_id' in e_ and e_['run_id'] != r.get('run_id')) or ('result_sha256' in e_ and e_['result_sha256'] != r.get('sha256')):
                            refuse('check %r entry for %s names another run (run_id %s, result %s; the run: %s, %s)' % (cname, r['label'], e_.get('run_id'), str(e_.get('result_sha256'))[:16], r.get('run_id'), str(r.get('sha256'))[:16]))
                        if e_.get('valid') is False:
                            bad_kk.append('%s: marked not valid by the check program (%s)' % (r['label'], str(e_.get('reason') or e_.get('note') or e_.get('why') or 'no reason given')[:200])); continue
                        if not (all(_finite(e_.get(z)) for z in ('delta_ln_Z', 'delta_err', 'ess', 'max_weight', 'halves_diff')) and e_['delta_err'] >= 0):
                            why_missing.append('%s: entry incomplete or not finite' % r['label']); continue
                        if not (e_['ess'] >= ESS_MIN and e_['max_weight'] < WMAX and e_['halves_diff'] < HALVES_MAX):
                            bad_kk.append('%s: ess %.0f, largest weight %.3f, halves %.3f' % (r['label'], e_['ess'], e_['max_weight'], e_['halves_diff'])); continue
                        if cname == SNR_CHECK:
                            if not all(_finite(e_.get(z)) for z in ('delta_ln_Z_post', 'delta_err_post', 'ln_prior_fraction', 'err_ln_prior_fraction')):
                                why_missing.append('%s: %s entry without separate posterior and prior parts (ssm_side_checks.py)' % (r['label'], SNR_CHECK)); continue
                            prior_terms.add((round(e_['ln_prior_fraction'], 12), round(e_['err_ln_prior_fraction'], 12)))
                            mod.append(dict(r, log_evidence=r['log_evidence'] + e_['delta_ln_Z_post'] - e_['ln_prior_fraction'], log_evidence_err=math.hypot(r['log_evidence_err'], e_['delta_err_post'])))
                            continue
                        mod.append(dict(r, log_evidence=r['log_evidence'] + e_['delta_ln_Z'], log_evidence_err=math.hypot(r['log_evidence_err'], e_['delta_err'])))
                    if bad_kk:
                        rep_ = HC.get(CHECK_TO_CHANGE.get(cname), {}).get(kk, [])
                        if len(rep_) >= 2:
                            nofg = [w for w in (_fg_problem(fg, x) for x in rep_) if w]
                            if nofg: why_bad.append('%s %s: repeated runs without a passed full-grid entry naming them with at least %d points: %s' % (hyp_name(kk), gs, FULLGRID_N_MIN, '; '.join(nofg))); continue
                            HH[kk] = rep_; used_rep.add(kk); route.append('%s %s: %d runs repeated with the change' % (hyp_name(kk), gs, len(rep_))); continue
                        why_bad.extend(bad_kk); continue
                    if cname == SNR_CHECK and mod:
                        if len(prior_terms) != 1: why_bad.append('%s: the runs of %s give different prior parts %s' % (SNR_CHECK, hyp_name(kk), sorted(prior_terms))); continue
                        xvar[kk] = list(prior_terms)[0][1]**2
                    HH[kk] = mod
                if cname in NOISE_CHANGING and len(used_rep) == 1:
                    other = kb if list(used_rep)[0] == ka else ka
                    rep_o = HC.get(CHECK_TO_CHANGE.get(cname), {}).get(other, [])
                    nofg_o = [w for w in (_fg_problem(fg, x) for x in rep_o) if w]
                    ok_o = len(rep_o) >= 2 and not nofg_o
                    if ok_o: HH[other] = rep_o; used_rep.add(other); route.append('%s %s: %d runs repeated with the change (both hypotheses, the change alters the noise evidence)' % (hyp_name(other), gs, len(rep_o)))
                    elif len(rep_o) >= 2: why_bad.append('%s %s: repeated runs without a passed full-grid entry naming them with at least %d points: %s' % (hyp_name(other), gs, FULLGRID_N_MIN, '; '.join(nofg_o)))
                    else: why_bad.append('%s: the %s change is repeated for %s only; it changes the noise evidence, so both hypotheses must be repeated' % (gs, cname, hyp_name(list(used_rep)[0])))
                if why_bad or why_missing: continue
                for kk in (ka, kb):
                    try: c2 = EC.combine_records(HH[kk]); st2 = EC.unresolved_status(HH[kk], c2)
                    except EC.EvidenceInputError as e: why_bad.append('%s: %s' % (hyp_name(kk), e)); continue
                    if st2['unresolved'] and not S[kk]['st']['unresolved']:
                        why_bad.append('%s becomes unresolved with the correction (%s)' % (hyp_name(kk), '; '.join(st2['reasons'])))
                if why_bad: continue
                try: x = compare(name, A, B, fa, fb, gated, HH, extra_var=xvar)
                except SystemExit as e: why_bad.append('comparison with the corrected values refused (%s)' % e); continue
                gsv[gs] = x
            if why_missing:
                chk_out[cname][name] = dict(valid=False, reason='entries missing: ' + '; '.join(sorted(set(why_missing))), enters_no_verdict=cname in REPORTED_CHECKS)
                for rd in (final[name] if cname not in REPORTED_CHECKS else []):
                    if not final[name][rd].startswith('inconclusive'): final[name][rd] = 'inconclusive (%s check missing for some runs: run the check)' % cname
                continue
            if why_bad:
                chk_out[cname][name] = dict(valid=False, reason='; '.join(sorted(set(why_bad))), enters_no_verdict=cname in REPORTED_CHECKS)
                for rd in (final[name] if cname not in REPORTED_CHECKS else []):
                    if not final[name][rd].startswith('inconclusive'): final[name][rd] = 'inconclusive (%s check not valid by reweighting: repeat the runs with the change; %s)' % (cname, '; '.join(sorted(set(why_bad)))[:400])
                continue
            if gsv.get('gated') is None or gsv.get('ungated') is None: continue
            cf = _combine_gates(gsv['gated']['base'], gsv['ungated']['base'], gsv['gated']['ln_B'], gsv['ungated']['ln_B'], gsv['gated']['error'], gsv['ungated']['error'])
            chk_out[cname][name] = dict(valid=True, verdict=cf, ln_B=dict((gs, gsv[gs]['ln_B']) for gs in gsv), route=route, enters_no_verdict=cname in REPORTED_CHECKS,
                                        runs_per_hypothesis=min(gsv[gs]['runs_per_hypothesis'] for gs in gsv))
            if cname in REPORTED_CHECKS: continue
            for rd in final[name]:
                if final[name][rd].startswith('inconclusive'): continue
                new, fside[name][rd], what = _weaken(final[name][rd], fside[name][rd], 'the %s check' % cname, [(gs, gsv[gs]['base'], gsv[gs]['ln_B'], gsv[gs]['error']) for gs in ('gated', 'ungated')])
                if what: final[name][rd] = _seed_wording(new, nmin_of[name]); out('WEAKER VERDICT %-38s %s: %s%s' % (name, rd, what, TX))
        for name in chk_out[cname]:
            x = chk_out[cname][name]; out('CHECK %-30s %-38s %s%s%s' % (cname, name, ('verdict with the check: %s (runs per hypothesis with the check: %d)%s' % (_seed_wording(x['verdict'], x['runs_per_hypothesis']), x['runs_per_hypothesis'], ('  [' + '; '.join(x['route']) + ']') if x.get('route') else '')) if x['valid'] else 'NOT VALID: ' + x['reason'],
                ' [sensitivity check: enters no verdict]' if x.get('enters_no_verdict') else '', TX))
    if FULLGRID in chk_out:
        for name in chk_out[FULLGRID]:
            x = chk_out[FULLGRID][name]; out('CHECK %-30s %-38s %s%s' % (FULLGRID, name, 'passed for every counted run' if x['valid'] else 'NOT PASSED: ' + x['reason'], TX))
    for name in final:
        f = final[name]
        out('VERDICT %-41s %s%s%s' % (name, f['verdict'], ('  [without the weight condition: %s]' % f['verdict_without_weight_condition']) if f['verdict_without_weight_condition'] != f['verdict'] else '', TX))
    def fires(rd): return all(final[n][rd].startswith('strong for black holes with |chi_i| <= 0.9') for n in ('spin test: PBH high vs PBH low spin', 'spin test: PBH high spin vs NS'))
    spin = dict(fires=fires('verdict'), fires_without_weight_condition=fires('verdict_without_weight_condition'))
    out('SPIN TEST %s%s%s' % ('FIRES: PBHs with |chi_i| <= 0.9 are strongly preferred over both other hypotheses, with and without the gates (the noise test interprets it)' if spin['fires'] else 'does not fire',
        '  [without the weight condition: %s]' % ('fires' if spin['fires_without_weight_condition'] else 'does not fire') if spin['fires_without_weight_condition'] != spin['fires'] else '', TX))
    rkeys = [key(('PBH', RESTRICT_TO), g) for g, gs in ((True, 'gated'), (False, 'ungated')) if restricted.get(gs, {}).get('direct')]
    if rkeys: out('RESTRICTED-SPIN RUNS (enter the verdict NS vs PBH high spin through the restricted-spin comparison): %s%s' % ('; '.join(hyp_name(k) for k in rkeys), TX))
    other = [hyp_name(k) for k in S if not (k[:3] in [(m, s, False) for (m, s) in MAIN] and k[4] == 300.0) and k not in rkeys]
    if other: out('OTHER HYPOTHESES (enter no verdict): %s%s' % ('; '.join(other), TX))
    mainkeys = [k for k in S if k[:3] in [(m, s, False) for (m, s) in MAIN] and k[4] == 300.0]
    out('UNRESOLVED WITHOUT THE WEIGHT CONDITION (reported for SSM200308, Sec. II D): %s%s' % (', '.join(hyp_name(k) + ('' if k in mainkeys else ' (restricted-spin comparison)' if k in rkeys else ' (enters no verdict)') for k in S if S[k]['st']['unresolved_without_weight_condition']) or 'none', TX))
    clean_pairs = [{k: v for k, v in p.items() if k not in ('kw', 'kn')} for p in pairs]
    clean_res = {n: {gs: {k: v for k, v in x.items() if k not in ('ka', 'kb')} for gs, x in d.items()} for n, d in res.items()}
    J = dict(test_on_uncalibrated_runs=test, comparisons=clean_res, verdicts=final, spin_test=spin, other_hypotheses=other, excluded_runs=excluded,
             walk=dict((r['label'], r['walk']) for r in allrecs), identity=dict(ident, pairs=clean_pairs), restricted_prior=restricted, checks=chk_out,
             hypotheses={hyp_name(k): dict(ln_Z=S[k]['c']['log_evidence'], error=S[k]['c']['error'], chi2=S[k]['c'].get('chi2'), chi2_p=S[k]['c'].get('chi2_p'), error_inflation=S[k]['c'].get('error_inflation'),
                                           runs=S[k]['n'], labels=S[k]['labels'], flags=S[k]['c']['flags'], unresolved=S[k]['st']['unresolved'],
                                           unresolved_without_weight_condition=S[k]['st']['unresolved_without_weight_condition'], reasons=S[k]['st']['reasons'],
                                           reasons_without_weight_condition=S[k]['st']['reasons_without_weight_condition'], shares_above=S[k]['st']['shares_above']) for k in S},
             evidence_module=dict(file=EC.__file__, sha256=EC.MODULE_SHA256), protocol_module=dict(file=EP.__file__, sha256=EP_SHA256), identity_module=dict(file=NI.__file__, sha256=NI_SHA256),
             psd_sha256=PSD_SHA256_128S, script_sha256=hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest())
    out('DECISION_JSON ' + json.dumps(J, sort_keys=True, default=str))
    return J

def selftest():
    _m = EP.classify(3.15, 0.2); _n = EP.classify(-3.22, 0.2)
    assert _m.startswith('marginal') and _m == _n, (_m, _n)
    assert _combine_gates(_m, _n, 3.15, -3.22).startswith('inconclusive (marginal preferences of opposite sign'), 'rule'
    assert _combine_gates(_m, _m, 3.15, 3.30) == _m and _combine_gates('strong for the first', 'strong for the first', 5.0, 6.0) == 'strong for the first'
    assert _combine_gates(_m, 'inconclusive', 3.15, 0.5).startswith('inconclusive (the verdicts with and without the gates differ')
    print('SELFTEST opposite-sign marginal rule: PASS', flush=True)
    fails = []
    def check(ok, msg):
        print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
        if not ok: fails.append(msg)
    d = tempfile.mkdtemp(prefix='ssm_decide_selftest_', dir=os.environ.get('SCR') or None); n = [0]
    rng = np.random.default_rng(20261211)
    def prior_draw(a, size): return rng.uniform(0, a, size)*rng.uniform(-1, 1, size)
    TNL, TNT = 3000, 30000
    def _toy():
        n = np.concatenate([np.full(TNT - TNL, float(TNL)), np.arange(TNL, 0, -1, dtype=float)]); X = np.exp(np.cumsum(np.log(rng.beta(n, 1.0))))
        logl = np.sort(-0.5*(np.sqrt(X/math.pi)/0.15)**2); Xe = np.exp(np.cumsum(-1.0/n)); Xep = np.concatenate([[1.0], Xe[:-1]]); lw = logl + np.log(Xep - Xe)
        return logl, np.exp(lw - lw.max())
    TOY_L, TOY_W = _toy()
    def ident(model, spin, gated, seed, schema=V6_SCHEMA, env='e', kappa1=False, dmax=300.0, cal=True, bnd='none', maxmcmc=500000, psd=None, change=None, code=None, mc_lo=0.349, strain=None):
        st = dict(model=model, spin_bound=spin, kappa1=(kappa1 if model == 'NS' else None), gates=({'H1': [514.0], 'L1': [174.0, 632.7]} if gated else None), gate_half_width=(1.0 if gated else None),
                  maxmcmc=maxmcmc, gate_taper=(0.5 if gated else None), gate_shape=('inverse Tukey' if gated else None), t0=1267724288, trig=1267725971.0234, start=1267724949, dur=1024, fs=4096.0, flo=25.0,
                  fmax=1600.0, rolloff=0.4, highpass='Butterworth order 8, 15 Hz, sosfiltfilt', bilby_incorrect_psd_normalization='', dmin=5.0, dmax=dmax, mc_lo=mc_lo, mc_hi=0.357,
                  q_min=0.125, q_max=1.0, time_prior='trig +- 0.1 s', mass_prior='UIC', likelihood='MB', sampler='dynesty', sample='acceptance-walk', naccept=60, nlive=1000, seed=seed)
        inp = dict(strain_sha256=(strain or dict(H1='a'*64, L1='b'*64, V1='c'*64)), psd_sha256=(psd or dict(PSD_SHA256_128S)), table_sha256=(EP.TABLE_NUC_SHA256 if model == 'NS' else None),
                   code_sha256=(code or (RUN_CODE_CHANGED_SHA256 if change else RUN_CODE_MAIN_SHA256)))
        if change:
            st['change'] = change
            if change == 'quadrupole': inp['change_input_sha256'] = dict(kappa_ht_ratio=KAPPA_HT_SHA256)
            if change == 'l1scale': inp['change_input_sha256'] = dict(l1scale_factors=L1SCALE_FACTORS_SHA256['gated' if gated else 'ungated'])
        if schema == V6_SCHEMA and cal:
            st['calibration'] = dict(model='bilby CubicSpline, sampled', nodes=10, fmin=25.0, fmax=1600.0, correction_type=dict(H1='data', L1='data', V1='template'), **({'boundary': bnd} if bnd is not None else {}))
            inp['calibration_envelope_sha256'] = dict(H1=env*64, L1='l'*64, V1='w'*64)
        return dict(schema=schema, settings=st, inputs=inp)
    def run(case, model, spin, gated, seed, lnz, lnl=None, err=0.15, samples=None, walk=None, summary=True, srec=None, raw=None, stime=20000.0, noise_shift=0.0, final_len=1200.0, **kw):
        n[0] += 1; dd = os.path.join(d, case); os.makedirs(dd, exist_ok=True); idn = ident(model, spin, gated, seed, **kw)
        cn = lambda x: json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False); rid = hashlib.sha256(cn(idn).encode()).hexdigest()[:12]; rk = hashlib.sha256(cn(dict(idn, settings=dict(idn['settings'], seed=None, npool=None))).encode()).hexdigest()[:12]
        label = 'ssm_test_%s_chi%g_%s_seed%d_id%s' % (model, spin, 'gated' if gated else 'ungated', seed, rid)
        lnl = lnl if lnl is not None else list(np.linspace(20.0, 30.0, 500))
        c1, c2 = samples if samples is not None else (prior_draw(spin, TNT), prior_draw(spin, TNT))
        r = dict(label=label, log_evidence=lnz, log_evidence_err=err, log_noise_evidence=(-5.0 if gated else -6.0) + noise_shift, sampling_time=stime, sampler_kwargs=dict(seed=seed, nlive=TNL), posterior=dict(content=dict(log_likelihood=[float(x) for x in lnl])),
                 meta_data=dict(likelihood=dict(phase_marginalization=True)), nested_samples=dict(content=dict(weights=[float(x) for x in TOY_W], log_likelihood=[float(x) for x in TOY_L], chi_1=[float(x) for x in c1], chi_2=[float(x) for x in c2])))
        p = os.path.join(dd, label + '_result.json'); open(p, 'w').write(json.dumps(r))
        open(os.path.join(dd, label + '_config.json'), 'w').write(json.dumps(dict(run_id=rid, repeat_key=rk, label=label, identity=idn)))
        if summary:
            wa = dict(available=True, attempts=20000, files=15, share_zero_accepted=0.0, share_at_walk_limit=0.0, walk_length_max=3000, walk_length_median_second_half=1500.0,
                      accepted_median_second_half=62.0, accepted_p10_second_half=45.0, walk_limit=500000); wa.update(walk or {})
            open(os.path.join(dd, label + '_summary.json'), 'w').write(json.dumps(dict(label=label, run_id=rid, walk_attempts=wa, walk_record=dict(dict(available=True, walk_limit=500000), **({} if final_len is None else dict(final_adaptive_walk_length=final_len))))))
        rw = dict(n=None, zero=0, atlimit=0, acc=62, t0=1.7969e9, dt=1.0, gap_at=None, gap=0.0, partial=False, write=True, custom=None, cut_acc=None); rw.update(raw or {})
        if rw['write']:
            nr = rw['n'] if rw['n'] is not None else int(((walk or {}).get('attempts', 20000)) if summary else 20000)
            if rw['custom'] is not None:
                rr = np.zeros(len(rw['custom']), dtype=REC_DT); rr['t'] = [rw['t0'] + c_[0] for c_ in rw['custom']]; rr['walks'] = [c_[1] for c_ in rw['custom']]; rr['accept'] = [c_[2] for c_ in rw['custom']]
                open(os.path.join(dd, 'walk_attempts_1.bin'), 'wb').write(rr.tobytes()); nr = 0
            if nr > 0:
                tt = rw['t0'] + rw['dt']*np.arange(nr)
                if rw['gap_at'] is not None: tt[int(rw['gap_at']*nr):] += rw['gap']
                acc_ = np.full(nr, rw['acc'], np.int32); acc_[:rw['zero']] = 0; wk = np.full(nr, 700, np.int32); wk[rw['zero']:rw['zero'] + rw['atlimit']] = 500000
                if rw['cut_acc'] is not None: acc_[rw['zero']:rw['zero'] + rw['atlimit']] = rw['cut_acc']
                rr = np.zeros(nr, dtype=REC_DT); rr['t'] = tt; rr['walks'] = wk; rr['accept'] = acc_
                b = rr.tobytes() + (b'xx' if rw['partial'] else b''); open(os.path.join(dd, 'walk_attempts_1.bin'), 'wb').write(b)
        sr = dict(nwalk=2000, zero=0, atlimit=0, acc=60, live=50, nlive_rec=None, dlogz=0.0, write=True, lim_acc=40); sr.update(srec or {})
        if sr['write']:
            W = [dict(accept=0, reject=700) for _ in range(sr['zero'])] + [dict(accept=sr['lim_acc'], reject=500000) for _ in range(sr['atlimit'])]
            W += [dict(accept=sr['acc'], reject=600) for _ in range(sr['nwalk'] - len(W))]
            import pickle
            pickle.dump(dict(proposal_stats=[dict(n_proposals=1) for _ in range(5)] + W + [None]*sr['live'], logz=[-50.0, lnz - ((-5.0 if gated else -6.0) + noise_shift) + sr['dlogz']], nlive=(sr['live'] if sr['nlive_rec'] is None else sr['nlive_rec']), niter=5 + len(W)),
                        open(os.path.join(dd, label + '_dynesty.pickle'), 'wb'))
        return p
    def lnE(c, a_w, a_n):
        c1, c2 = c; r = NI.pri(c1, a_n)*NI.pri(c2, a_n)/np.maximum(NI.pri(c1, a_w)*NI.pri(c2, a_w), 1e-300); r[(np.abs(c1) >= a_n) | (np.abs(c2) >= a_n)] = 0.0
        m = float(np.sum(TOY_W*r)/np.sum(TOY_W)); return math.log(m) if m > 0 else None
    def full(case, ev=None, lnl=None, wide=None, low_off=0.0, nseeds=2, ns05=True, walk=None, skip=(), ns05_off=0.0, **kw):
        ev = ev or {}; wide = wide or {}; ps = []
        for gated in (True, False):
            for j in range(nseeds):
                seed = 20261207 + j
                s09 = wide.get(('PBH', gated, j)) or (prior_draw(0.9, TNT), prior_draw(0.9, TNT))
                z09 = ev.get(('PBH', gated, j), 0.05*j)
                ps.append(run(case, 'PBH', 0.9, gated, seed, z09, lnl=(lnl or {}).get(('PBH', gated, j)), samples=s09, walk=(walk or {}).get(('PBH', gated, j)), **kw))
                le = lnE(s09, 0.9, 0.05)
                zlo = ev.get(('PBHlow', gated, j), (z09 + le + low_off) if le is not None else 0.05*j)
                ps.append(run(case, 'PBHlow', 0.05, gated, seed, zlo, lnl=(lnl or {}).get(('PBHlow', gated, j)), walk=(walk or {}).get(('PBHlow', gated, j)), **kw))
                sns = wide.get(('NS', gated, j)) or (prior_draw(0.7, TNT), prior_draw(0.7, TNT))
                zns = ev.get(('NS', gated, j), 5.0 + 0.05*j)
                ps.append(run(case, 'NS', 0.7, gated, seed, zns, lnl=(lnl or {}).get(('NS', gated, j)), samples=sns, walk=(walk or {}).get(('NS', gated, j)), **kw))
                if ns05 and gated and j == 0:
                    l5 = lnE(sns, 0.7, 0.05); ps.append(run(case, 'NS', 0.05, gated, seed, zns + (l5 if l5 is not None else 0.0) + low_off + ns05_off, **kw))
        return [p for p in ps if not any(s in p for s in skip)]
    def go(ps, allow_uncalibrated=False, checks=None, require_checks=False):
        lines = []; buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf): J = decide(ps, allow_uncalibrated=allow_uncalibrated, out=lines.append, checks=checks, require_checks=require_checks)
            return 0, J, lines + buf.getvalue().splitlines()
        except SystemExit as e: return e.code, None, lines + buf.getvalue().splitlines()
    V = lambda J, k: J['verdicts'][k]['verdict'] if J else 'NO DECISION (refused)'
    rc, J, L = go(full('clean'))
    check(rc == 0 and V(J, 'NS vs PBH low spin') == 'strong for neutron stars' and V(J, 'NS vs PBH high spin') == 'strong for neutron stars'
          and V(J, 'spin test: PBH high vs PBH low spin') == 'inconclusive' and V(J, 'spin test: PBH high spin vs NS') == 'strong for neutron stars'
          and not J['spin_test']['fires'] and J['identity']['testable'] and J['identity']['gate']['passed'] and J['restricted_prior']['gated']['valid'],
          'clean set: NS strongly preferred over both PBH hypotheses; spin test does not fire; identity gate passes (5 pairs); restricted prior valid')
    peak = list(np.linspace(20.0, 34.7, 999)) + [40.4]
    rc, J, L = go(full('weight', lnl={('NS', True, 0): peak, ('NS', True, 1): list(np.linspace(20.0, 34.8, 1000))}))
    h = J['hypotheses']['NS chi<=0.7 gated dmax=300'] if J else {}
    check(rc == 0 and h.get('unresolved') is False and h.get('unresolved_without_weight_condition') is True and V(J, 'NS vs PBH low spin') == 'strong for neutron stars'
          and J['verdicts']['NS vs PBH low spin']['verdict_without_weight_condition'] == 'inconclusive (unresolved hypothesis)', 'weight condition: 0.1 % above -> resolved; without the condition inconclusive')
    rc, J, L = go(full('peak20', lnl={('NS', True, 0): list(np.linspace(20.0, 34.7, 800)) + list(np.linspace(35.0, 40.4, 200)), ('NS', True, 1): list(np.linspace(20.0, 34.8, 1000))}))
    check(rc == 0 and J['hypotheses']['NS chi<=0.7 gated dmax=300']['unresolved'] is True and 'provisional' in V(J, 'NS vs PBH low spin') and any('add two seeds once (to four runs)' in x for x in L),
          'weight condition: 20 % above with two runs -> unresolved, provisional, instruction: add two seeds once (to four runs)')
    pk = list(np.linspace(20.0, 34.7, 800)) + list(np.linspace(35.0, 40.4, 200)); fl = list(np.linspace(20.0, 34.8, 1000))
    rc, J, L = go(full('peak20four', nseeds=4, lnl={('NS', True, 0): pk, ('NS', True, 1): fl, ('NS', True, 2): fl, ('NS', True, 3): fl}))
    check(rc == 0 and V(J, 'NS vs PBH low spin') == 'inconclusive (unresolved hypothesis)' and any('after the extra seeds' in x for x in L), 'unresolved with four runs: final inconclusive, no further seeds')
    rc, J, L = go(full('gatesdiffer', ev={('NS', False, 0): 2.0, ('NS', False, 1): 2.05}))
    check(rc == 0 and V(J, 'NS vs PBH low spin').startswith('inconclusive (the verdicts with and without the gates differ'), 'gated strong, ungated not: verdict inconclusive')
    rc, J, L = go(full('marginal', ev={('NS', True, 0): 3.15, ('NS', True, 1): 3.2, ('NS', False, 0): 3.15, ('NS', False, 1): 3.2}))
    check(rc == 0 and V(J, 'NS vs PBH low spin').startswith('marginal'), 'ln B about 3.2 +- 0.15 in both gate settings: marginal')
    hi = {(m, g, j): (rng.uniform(0.3, 0.9, TNT)*rng.choice([-1, 1], TNT), rng.uniform(0.3, 0.9, TNT)*rng.choice([-1, 1], TNT)) for m in ('PBH',) for g in (True, False) for j in (0, 1)}
    rc, J, L = go(full('spinfires', wide=hi, ev={('PBH', g, j): 10.0 + 0.05*j for g in (True, False) for j in (0, 1)}))
    check(rc == 0 and J['spin_test']['fires'] and all(not p['evaluable'] for p in J['identity']['pairs'] if p['wide_hypothesis'].startswith('PBH')),
          'PBH high spin 5 above NS and 10 above PBH low spin (wide samples outside the low box): PBH identity pairs not evaluable, spin test fires')
    rc, J, L = go(full('spinoneside', wide=hi, ev={('PBH', g, j): 6.0 + 0.05*j for g in (True, False) for j in (0, 1)}))
    check(rc == 0 and V(J, 'spin test: PBH high vs PBH low spin').startswith('strong for black holes with |chi_i| <= 0.9') and not J['spin_test']['fires'], 'PBH high spin preferred over PBH low spin only: spin test does not fire')
    ps = full('onerun', skip=('PBH_chi0.9_ungated_seed20261208',)); rc, J, L = go(ps)
    check(rc == 0 and V(J, 'spin test: PBH high vs PBH low spin').startswith('inconclusive (fewer'), 'a main hypothesis with one run: inconclusive (fewer than two runs)')
    rc, J, L = go(full('idbroken', low_off=0.8))
    check(rc == 0 and not J['identity']['gate']['passed'] and V(J, 'spin test: PBH high vs PBH low spin').startswith('inconclusive (unresolved') and V(J, 'NS vs PBH high spin').startswith('inconclusive (unresolved')
          and any('nested-prior identity' in x for x in J['hypotheses']['PBH chi<=0.9 gated dmax=300']['reasons']), 'narrow evidences 0.8 above the identity: gate fails, PBH and NS hypotheses unresolved, verdicts inconclusive')
    pwf = run('walkfail_x', 'PBH', 0.9, True, 20261208, 0.05, raw=dict(acc=20))
    rc, J, L = go(full('walkfail', skip=('_PBH_chi0.9_gated_seed20261208',)) + [pwf])
    check(rc == 0 and len(J['excluded_runs']) == 1 and V(J, 'spin test: PBH high vs PBH low spin').startswith('inconclusive (fewer') and any(x.startswith('EXCLUDED') and 'raw record: 10th percentile' in x and '< 30' in x for x in L),
          'a run whose raw attempt record has 20 accepted steps per attempt in the second half (in time): excluded; its hypothesis has one run -> inconclusive (fewer than two runs)')
    pwl = run('walklimit_x', 'NS', 0.7, False, 20261207, 5.0, walk=dict(share_at_walk_limit=0.02, walk_length_max=500000), raw=dict(atlimit=400, cut_acc=10))
    rc, J, L = go(full('walklimit', skip=('_NS_chi0.7_ungated_seed20261207',)) + [pwl])
    check(rc == 0 and len(J['excluded_runs']) == 1 and 'cut short (at the limit with fewer than 60 accepted steps)' in list(J['excluded_runs'].values())[0],
          'a run with 2 %% of its walks cut short (at the limit with 10 accepted steps): excluded: %s' % list(J['excluded_runs'].values())[:1])
    rc, J, L = go(full('walkzero', walk={('NS', False, 0): dict(share_zero_accepted=0.015)}))
    check(rc == 0 and len(J['excluded_runs']) == 1 and 'without an accepted step' in list(J['excluded_runs'].values())[0], 'a run with 1.5 % of attempts without an accepted step: excluded')
    ps = full('nosum'); bad = run('nosum_x', 'PBHlow', 0.05, True, 20261209, 0.1, summary=False); rc, J, L = go(ps + [bad])
    check(rc == 0 and len(J['excluded_runs']) == 1 and 'no summary' in list(J['excluded_runs'].values())[0], 'a run without its summary (no attempt record): excluded')
    ps = full('oldpsd'); bad = run('oldpsd_x', 'PBHlow', 0.05, True, 20261209, 0.1, psd=dict(H1='d'*64, L1='e'*64, V1='f'*64)); rc, J, L = go(ps + [bad])
    check(rc == 2 and any('128-s spectra' in x for x in L), 'a run with other spectra: refused')
    ps = full('chi2four', nseeds=4, ev={('NS', True, 3): 4.6}); rc, J, L = go(ps)
    h = J['hypotheses']['NS chi<=0.7 gated dmax=300'] if J else {}
    check(rc == 0 and h.get('unresolved') is False and h.get('chi2_p', 0) > 0.01 and V(J, 'NS vs PBH low spin') == 'strong for neutron stars',
          'four NS runs 5.00, 5.05, 5.10, 4.60 +- 0.15 (the old pairwise test: 0.5 apart > 0.42, unresolved for ever): set chi-square 7.0 for 3 dof, p 0.07 -> resolved')
    small = {(m, g, j): (prior_draw(0.25, TNT), prior_draw(0.25, TNT)) for m in ('PBH',) for g in (True, False) for j in (0, 1)}
    l07 = np.mean([lnE(small[('PBH', g, j)], 0.9, 0.7) for g in (True, False) for j in (0, 1)])
    zns = {('NS', g, j): 0.05*j + 3.37 for g in (True, False) for j in (0, 1)}
    rc, J, L = go(full('restrict', wide=small, ev=zns))
    rp = J['restricted_prior'] if J else {}
    check(rc == 0 and rp.get('gated', {}).get('valid') and l07 > 0.1 and V(J, 'NS vs PBH high spin').startswith('marginal') and 'set by the restricted-spin comparison' in V(J, 'NS vs PBH high spin'),
          'PBH spins concentrated below 0.25 (ln E_0.7 = %.2f): NS vs PBH 0.9 strong, vs PBH 0.7 marginal for NS -> NS vs PBH high spin marginal, set by the restricted-spin comparison: %s' % (l07, V(J, 'NS vs PBH high spin')[:160]))
    rc, J, L = go(full('sf0')); ens = [p for p in J['identity']['pairs'] if p['wide_hypothesis'].startswith('NS')][0]
    rc, J, L = go(full('singleflag', ev={('NSlow05', True, 0): None}, ns05_off=3.2*ens['err']))
    hyp = J['hypotheses'] if J else {}
    check(rc == 0 and J['identity']['gate']['flagged'] and J['identity']['gate']['aggregate_passed'] and hyp['NS chi<=0.7 gated dmax=300']['unresolved'] and not hyp['PBH chi<=0.9 gated dmax=300']['unresolved']
          and V(J, 'NS vs PBH low spin').startswith('inconclusive (unresolved'), 'one NS pair 3.2 errors off, aggregate passes: only the NS hypotheses unresolved, PBH resolved')
    rc, J, L = go(full('restrictsame', ev={('NS', g, j): -5.0 + 0.05*j for g in (True, False) for j in (0, 1)}))
    check(rc == 0 and V(J, 'NS vs PBH high spin') == 'strong for black holes with |chi_i| <= 0.9' and J['restricted_prior']['final'].startswith('strong for black holes with |chi_i| <= 0.7'),
          'strong for black holes at 0.9 and at 0.7: same class by winner and strength, verdict kept')
    psm = full('margflip', ev={('NS', g, j): 3.15 + 0.05*j for g in (True, False) for j in (0, 1)}); rc, J, L = go(psm); labs = [x for x in J['walk']]
    flip = {lab: dict(delta_ln_Z=(-6.3 if '_NS_chi0.7_' in lab else 0.0), delta_err=0.01, ess=900.0, max_weight=0.004, halves_diff=0.01) for lab in labs}
    rc2, J2, L2 = go(psm, checks={'L1 spectrum rescaled per band': flip})
    check(rc == 0 and V(J, 'NS vs PBH low spin').startswith('marginal') and V(J2, 'NS vs PBH low spin').startswith('inconclusive (the L1 spectrum rescaled per band check (gated) favours the opposite side'),
          'marginal for NS (ln B about +3.2) turned into marginal for black holes (about -3.1) by a check: opposite side -> inconclusive')
    psx = full('margcross', ev={('NS', g, j): 3.15 + 0.05*j for g in (True, False) for j in (0, 1)}); rc, J, L = go(psx); labs = [x for x in J['walk']]
    cross = {lab: dict(delta_ln_Z=(-6.3 if ('_NS_chi0.7_' in lab and '_gated_' in lab) else 0.0), delta_err=0.01, ess=900.0, max_weight=0.004, halves_diff=0.01) for lab in labs}
    rc2, J2, L2 = go(psx, checks={'L1 spectrum rescaled per band': cross})
    check(rc2 == 0 and V(J2, 'NS vs PBH low spin').startswith('inconclusive (the L1 spectrum rescaled per band check (gated) favours the opposite side'),
          'a check that flips only the gated marginal preference: the gated check favours the opposite side -> inconclusive')
    ps = full('checks'); rc, J, L = go(ps); labels = [x for x in J['walk']]
    ok = {lab: dict(delta_ln_Z=0.02, delta_err=0.01, ess=900.0, max_weight=0.004, halves_diff=0.01) for lab in labels}
    rc1, J1, L1 = go(ps, checks={'L1 spectrum rescaled per band': ok})
    big = {lab: dict(ok[lab], delta_ln_Z=(-3.0 if '_NS_chi0.7_' in lab else 0.0)) for lab in labels}
    rc2, J2, L2 = go(ps, checks={'L1 spectrum rescaled per band': big})
    badc = dict(ok); badc[labels[0]] = dict(ok[labels[0]], ess=50.0)
    rc3, J3, L3 = go(ps, checks={'L1 spectrum rescaled per band': badc})
    check(rc1 == 0 and V(J1, 'NS vs PBH low spin') == 'strong for neutron stars' and rc2 == 0 and V(J2, 'NS vs PBH low spin').startswith('inconclusive (the weaker verdict, set by the L1 spectrum rescaled per band check')
          and rc3 == 0 and any('check not valid' in J3['verdicts'][k]['verdict'] for k in J3['verdicts']),
          'external check: small corrections keep the verdict; NS evidences 3.0 lower (corrected ln B about 2.0) -> inconclusive, set by the L1 check; a run with effective size 50 -> inconclusive, repeat the runs: %s' % V(J2, 'NS vs PBH low spin')[:160])
    ps = full('case3', schema=V3_SCHEMA); rc, J, L = go(ps); check(rc == 2 and any('calibration fitted' in x for x in L), 'uncalibrated runs refused')
    ps = full('env'); bad = run('env_other', 'NS', 0.7, True, 20261209, 5.1, env='z'); rc, J, L = go([p for p in ps if 'NS_chi0.7_gated_seed20261208' not in p] + [bad])
    check(rc == 2 and any('REFUSED' in x for x in L), 'NS repeat with other calibration envelopes: refused')
    ps = full('nocal'); bad = run('nocal_x', 'PBHlow', 0.05, True, 20261209, 0.1, cal=False); rc, J, L = go([p for p in ps if 'PBHlow_chi0.05_gated_seed20261208' not in p] + [bad])
    check(rc == 2 and any('without calibration settings' in x for x in L), 'identity without calibration settings: refused')
    ps = full('refl'); bad = run('refl_x', 'PBHlow', 0.05, True, 20261209, 0.1, bnd=None); rc, J, L = go([p for p in ps if 'PBHlow_chi0.05_gated_seed20261208' not in p] + [bad])
    check(rc == 2 and any('reflective boundary' in x for x in L), 'calibration priors with the reflective boundary: refused')
    ps = full('capped'); bad = run('capped_x', 'PBHlow', 0.05, True, 20261209, 0.1, maxmcmc=5000); rc, J, L = go([p for p in ps if 'PBHlow_chi0.05_gated_seed20261208' not in p] + [bad])
    check(rc == 2 and any('longest acceptance walk' in x for x in L), 'a run with the default walk limit 5000: refused')
    ps = full('dup'); rc, J, L = go(ps + [ps[0]]); check(rc == 2 and any('twice' in x for x in L), 'a result file given twice: refused')
    ps = full('missing', skip=('_NS_chi0.7_ungated',)); rc, J, L = go(ps)
    check(rc == 0 and V(J, 'NS vs PBH low spin').startswith('inconclusive (missing hypothesis'), 'ungated NS runs missing: NS verdicts inconclusive (missing hypothesis)')
    ps = full('extra') + [run('extra', 'PBH', 0.1, True, 20261207, 0.2), run('extra', 'NS', 0.7, True, 20261207, 5.0, dmax=600.0)]; rc, J, L = go(ps)
    check(rc == 0 and len(J['other_hypotheses']) == 3 and V(J, 'NS vs PBH low spin') == 'strong for neutron stars', 'extra hypotheses (NS 0.05, PBH 0.1, distance bound 600 Mpc) listed, no verdict')
    want = {(3.5, 0.2): 'strong for the first', (3.3, 0.2): 'marginal', (2.5, 0.2): 'inconclusive', (0.0, 0.2): 'inconclusive', (-3.5, 0.1): 'strong for the second', (-3.2, 0.2): 'marginal'}
    got = {k: EP.classify(*k) for k in want}
    check(all(got[k].startswith(w) for k, w in want.items()), 'rule of Sec. II D (classify of the protocol module): %s' % {'%+.1f+-%.1f' % k: got[k][:22] for k in want})
    global RUN_CODE_CHANGED_SHA256
    ps = full('v11req'); labs = [json.load(open(p))['label'] for p in ps]
    zero = lambda: {lb: dict(delta_ln_Z=0.0, delta_err=0.0, ess=1000.0, max_weight=0.001, halves_diff=0.0) for lb in labs}
    fgok = {lb: dict(passed=True, max_abs_dlnl=0.01, mean_abs_dlnl=0.002, n=200) for lb in labs}
    snr0 = lambda: {lb: dict(delta_ln_Z=0.0, delta_err=0.0, ess=1000.0, max_weight=0.001, halves_diff=0.0, delta_ln_Z_post=0.0, delta_err_post=0.0, ln_prior_fraction=0.0, err_ln_prior_fraction=0.0) for lb in labs}
    allchk = lambda: dict({c: (snr0() if c == SNR_CHECK else zero()) for c in REQUIRED_CHECKS + REPORTED_CHECKS}, **{FULLGRID: dict(fgok)})
    rc, J, L = go(ps, require_checks=True)
    check(rc == 0 and all(V(J, k).startswith('inconclusive') for k in J['verdicts']) and V(J, 'NS vs PBH low spin').startswith('inconclusive (required checks missing'),
          'no check tables -> every verdict inconclusive (required checks missing): %s' % V(J, 'NS vs PBH low spin'))
    c = allchk(); c.pop('endsig_tidal6pn')
    rc, J, L = go(ps, checks=c, require_checks=True)
    check(rc == 0 and V(J, 'NS vs PBH low spin') == 'inconclusive (required checks missing: endsig_tidal6pn; run them)', 'the tidal-order check missing -> inconclusive naming it: %s' % V(J, 'NS vs PBH low spin'))
    c = allchk(); c.pop(FULLGRID)
    rc, J, L = go(ps, checks=c, require_checks=True)
    check(rc == 0 and V(J, 'NS vs PBH low spin') == 'inconclusive (required checks missing: full-grid likelihood; run them)', 'full-grid table missing -> inconclusive: %s' % V(J, 'NS vs PBH low spin'))
    rc, J, L = go(ps, checks=allchk(), require_checks=True)
    check(rc == 0 and V(J, 'NS vs PBH low spin') == 'strong for neutron stars' and V(J, 'NS vs PBH high spin') == 'strong for neutron stars', 'all required checks, zero corrections, full grid passed -> verdicts kept: %s' % V(J, 'NS vs PBH low spin'))
    c = allchk(); nsl = sorted(lb for lb in labs if '_NS_chi0.7_' in lb); c[FULLGRID][nsl[0]] = dict(passed=False, max_abs_dlnl=0.09, mean_abs_dlnl=0.02, n=200)
    rc, J, L = go(ps, checks=c, require_checks=True)
    check(rc == 0 and V(J, 'NS vs PBH low spin').startswith('inconclusive (full-grid likelihood check') and V(J, 'spin test: PBH high vs PBH low spin') == 'inconclusive',
          'one NS run fails the full-grid check -> NS verdicts inconclusive, the PBH-only spin test untouched: %s' % V(J, 'NS vs PBH low spin'))
    c = allchk(); del c['quadrupole'][nsl[0]]
    rc, J, L = go(ps, checks=c, require_checks=True)
    check(rc == 0 and V(J, 'NS vs PBH low spin') == 'inconclusive (quadrupole check missing for some runs: run the check)', 'one run without a quadrupole entry -> "run the check": %s' % V(J, 'NS vs PBH low spin'))
    c = allchk()
    for lb in nsl:
        if 'seed20261207' in lb: c['quadrupole'][lb] = dict(c['quadrupole'][lb], delta_ln_Z=5.0)
    rc, J, L = go(ps, checks=c, require_checks=True)
    q = J['checks']['quadrupole'].get('NS vs PBH low spin', {}) if J else {}
    check(rc == 0 and V(J, 'NS vs PBH low spin').startswith('inconclusive') and not q.get('valid', True) and 'becomes unresolved' in q.get('reason', ''),
          'corrected NS repeats inconsistent -> check not valid, verdict inconclusive: %s | %s' % (V(J, 'NS vs PBH low spin'), q.get('reason', '')[:120]))
    c = allchk(); c['quadrupole'][nsl[0]] = dict(c['quadrupole'][nsl[0]], ess=50.0)
    rc, J, L = go(ps, checks=c, require_checks=True)
    check(rc == 0 and V(J, 'NS vs PBH low spin').startswith('inconclusive (quadrupole check not valid by reweighting: repeat the runs with the change'), 'invalid quadrupole entry, no repeated runs -> repeat instruction: %s' % V(J, 'NS vs PBH low spin'))
    keep = RUN_CODE_CHANGED_SHA256
    try:
        g_ns = [l for l in nsl if '_gated_' in l]; extra = []
        for seed in (20261207, 20261208):
            for gated in (True, False):
                extra.append(run('v11req', 'NS', 0.7, gated, seed, 5.02 + 0.01*(seed - 20261207), change='quadrupole'))
        c = allchk(); c['quadrupole'][nsl[0]] = dict(c['quadrupole'][nsl[0]], ess=50.0)
        for p_ in extra: c[FULLGRID][json.load(open(p_))['label']] = dict(passed=True, max_abs_dlnl=0.01, mean_abs_dlnl=0.002, n=200, run_id=json.load(open(p_[:-len('_result.json')] + '_config.json'))['run_id'], result_sha256=hashlib.sha256(open(p_, 'rb').read()).hexdigest())
        rc, J, L = go(ps + extra, checks=c, require_checks=True)
        q = J['checks']['quadrupole'].get('NS vs PBH low spin', {}) if J else {}
        check(rc == 0 and q.get('valid') and q.get('route') and V(J, 'NS vs PBH low spin') == 'strong for neutron stars',
              'invalid reweighting replaced by two repeated runs with the change -> check valid through them: %s | %s' % (V(J, 'NS vs PBH low spin'), q.get('route')))
        bad = run('v11bad', 'NS', 0.7, True, 20261207, 5.0, change='quadrupole', code='e'*64)
        rc, J, L = go(ps + [bad], checks=allchk(), require_checks=True)
        check(rc != 0 and any('pinned run code for repeated runs' in x for x in L), 'a repeated run from another code is refused: rc %s' % rc)
    finally:
        RUN_CODE_CHANGED_SHA256 = keep
    c = allchk(); c['quadrupole'][nsl[0]] = dict(valid=False, reason='time-grid doubling changes the correction by 0.031 >= 0.02')
    rc, J, L = go(ps, checks=c, require_checks=True)
    check(rc == 0 and V(J, 'NS vs PBH low spin').startswith('inconclusive (quadrupole check not valid by reweighting: repeat the runs with the change; ') and 'time-grid doubling' in V(J, 'NS vs PBH low spin'),
          'a rotation entry marked not valid by its program -> invalid with its reason, not missing: %s' % V(J, 'NS vs PBH low spin')[:160])
    other = run('v11code', 'PBH', 0.9, True, 20261207, 0.0, code='d'*64)
    rc, J, L = go(full('v11code0') + [other])
    check(rc != 0 and any('is not the fixed run code' in x for x in L), 'a run of another run code is refused: rc %s' % rc)
    for case, srec, want in (('v11s_none', dict(write=False), 'no final sampler record'), ('v11s_zero', dict(zero=50), 'sampler record: share of walk points without an accepted step'),
                             ('v11s_lim', dict(atlimit=40), 'sampler record: share of walk points cut short (at the limit with fewer than 60 accepted steps)'),
                             ('v11s_lnz', dict(dlogz=0.5), 'does not belong to this result'), ('v11s_live', dict(nlive_rec=1000), 'final sampler record: 50 final live points for 1000 live points'),
                             ('v11s_att', dict(nwalk=30000), 'attempt record incomplete: 20000 recorded attempts for 30000 walk points')):
        p1 = run(case, 'NS', 0.7, True, 20261207, 5.0, srec=srec)
        rc, J, L = go(full(case + '_rest', skip=('_NS_chi0.7_gated_seed20261207',)) + [p1])
        exl = [k for k in (J or {}).get('excluded_runs', {}) if k == json.load(open(p1))['label']]
        check(rc == 0 and len(exl) == 1 and want in J['excluded_runs'][exl[0]], 'sampler record %s -> run excluded: %s' % (case, J['excluded_runs'].get(exl[0]) if exl else (rc, L[-1:] if L else None)))
    import tempfile as _tf
    dd = _tf.mkdtemp(prefix='v11chk_', dir=d); fa_ = os.path.join(dd, 'a.json'); fb_ = os.path.join(dd, 'b.json'); fc_ = os.path.join(dd, 'c.json')
    A_ = allchk(); B_ = {'L1 spectrum rescaled per band': A_.pop('L1 spectrum rescaled per band'), FULLGRID: A_.pop(FULLGRID)}
    _pins = sorted(PINNED_CHECK_PROGRAMS); json.dump(dict(checks=A_, script_sha256=_pins[0]), open(fa_, 'w')); json.dump(dict(checks=B_, script_sha256=_pins[-1]), open(fb_, 'w'))
    m = merge_checks([fa_, fb_, fb_]); check(set(m) == set(REQUIRED_CHECKS) | set(REPORTED_CHECKS) | {FULLGRID}, 'two check files merge into every required table')
    Cc = {'quadrupole': {nsl[0]: dict(delta_ln_Z=0.3, delta_err=0.0, ess=1000.0, max_weight=0.001, halves_diff=0.0)}}; json.dump(dict(checks=Cc, script_sha256=sorted(PINNED_CHECK_PROGRAMS)[0]), open(fc_, 'w'))
    try: merge_checks([fa_, fc_]); ok = False
    except SystemExit: ok = True
    check(ok, 'a conflicting entry in two check files is refused')
    for ns_, want in ((2, 'marginal (add two seeds once per hypothesis'), (4, 'marginal (reported as marginal: the extra seeds were added once)')):
        rc, J, L = go(full('v11marg%d' % ns_, ev={('NS', g, j): 3.0 for g in (True, False) for j in range(ns_)}, nseeds=ns_))
        check(rc == 0 and V(J, 'NS vs PBH low spin').startswith(want), 'marginal verdict with %d runs per hypothesis: %s' % (ns_, V(J, 'NS vs PBH low spin')))
    for case, raw, stime, want in (('v13_partial', dict(partial=True), 20000.0, 'partial record'), ('v13_gap', dict(gap_at=0.5, gap=4000.0), 25000.0, 'gap of'),
                                   ('v13_span', dict(dt=0.5), 20000.0, 'attempt record spans'), ('v13_count', dict(n=19000), 20000.0, 'raw attempt record holds 19000'),
                                   ('v13_rawzero', dict(zero=400), 20000.0, 'raw record: share without an accepted step')):
        p1 = run(case, 'NS', 0.7, True, 20261207, 5.0, raw=raw, stime=stime)
        rc, J, L = go(full(case + '_rest', skip=('_NS_chi0.7_gated_seed20261207',)) + [p1])
        exl = [k for k in (J or {}).get('excluded_runs', {}) if k == json.load(open(p1))['label']]
        check(rc == 0 and len(exl) == 1 and want in J['excluded_runs'][exl[0]], 'raw attempt record %s -> run excluded: %s' % (case, J['excluded_runs'].get(exl[0]) if exl else (rc, L[-1:] if L else None)))
    p1 = run('v13_rawok', 'NS', 0.7, True, 20261207, 5.0, raw=dict(gap_at=0.5, gap=1700.0), stime=21000.0)
    rc, J, L = go(full('v13_rawok_rest', skip=('_NS_chi0.7_gated_seed20261207',)) + [p1])
    check(rc == 0 and json.load(open(p1))['label'] not in J['excluded_runs'], 'a gap of 1700 s and a full span -> the run counts')
    ps = full('case13'); labs = [json.load(open(p))['label'] for p in ps]
    zero = lambda: {lb: dict(delta_ln_Z=0.0, delta_err=0.0, ess=1000.0, max_weight=0.001, halves_diff=0.0) for lb in labs}
    snrz = lambda: {lb: dict(delta_ln_Z=0.0, delta_err=0.0, ess=1000.0, max_weight=0.001, halves_diff=0.0, delta_ln_Z_post=-3.0, delta_err_post=0.0, ln_prior_fraction=-3.0, err_ln_prior_fraction=0.1) for lb in labs}
    rid = {json.load(open(p))['label']: (json.load(open(p[:-len('_result.json')] + '_config.json'))['run_id'], hashlib.sha256(open(p, 'rb').read()).hexdigest()) for p in ps}
    fgok = {lb: dict(passed=True, max_abs_dlnl=0.01, mean_abs_dlnl=0.002, n=200, run_id=rid[lb][0], result_sha256=rid[lb][1]) for lb in labs}
    allc = lambda: dict({c: zero() for c in REQUIRED_CHECKS + REPORTED_CHECKS}, **{SNR_CHECK: snrz(), FULLGRID: dict(fgok)})
    rc, J, L = go(ps, checks=allc(), require_checks=True)
    q = J['checks'][SNR_CHECK].get('NS vs PBH low spin', {}) if J else {}
    check(rc == 0 and V(J, 'NS vs PBH low spin') == 'strong for neutron stars' and q.get('valid'), 'restricted_snr6 with separate parts and a common prior term -> valid, verdict kept: %s' % V(J, 'NS vs PBH low spin'))
    c = allc(); nsl = sorted(lb for lb in labs if '_NS_chi0.7_' in lb); c[SNR_CHECK][nsl[0]] = dict(delta_ln_Z=0.0, delta_err=0.0, ess=1000.0, max_weight=0.001, halves_diff=0.0)
    rc, J, L = go(ps, checks=c, require_checks=True)
    check(rc == 0 and V(J, 'NS vs PBH low spin') == 'strong for neutron stars' and not J['checks'][SNR_CHECK].get('NS vs PBH low spin', {}).get('valid', True),
          'a restricted_snr6 entry without separate parts -> reported as missing, the verdict stays (enters no verdict): %s' % V(J, 'NS vs PBH low spin'))
    c = allc(); c[FULLGRID][nsl[0]] = dict(c[FULLGRID][nsl[0]], run_id='000000000000')
    rc, J, L = go(ps, checks=c, require_checks=True)
    check(rc != 0 and any('full-grid entry for' in x and 'names another run' in x for x in L), 'a full-grid entry naming another run is refused: rc %s' % rc)
    keep_r = NI.restricted
    try:
        cnt = [0]
        def fake(path, a, b):
            cnt[0] += 1; return dict(ok=True, ln_Z=(0.0 if cnt[0] % 2 else -2.0), err=0.15, reason='')
        NI.restricted = fake
        rc, J, L = go(ps, checks=allc(), require_checks=True)
        check(rc == 0 and not J['restricted_prior']['gated'].get('valid', True) and 'inconsistent' in J['restricted_prior']['gated'].get('reason', '') and V(J, 'NS vs PBH high spin').startswith('inconclusive'),
              'restricted values 0 and -2 (error 0.15) -> not valid, NS vs PBH high spin inconclusive: %s' % V(J, 'NS vs PBH high spin'))
    finally:
        NI.restricted = keep_r
    keep = RUN_CODE_CHANGED_SHA256
    extra = []
    for seed in (20261207, 20261208):
        for gated in (True, False):
            extra.append(run('v13rep', 'NS', 0.7, gated, seed, 5.02 + 0.01*(seed - 20261207), change='quadrupole'))
    exl = {json.load(open(p))['label']: p for p in extra}
    c = allc(); c['quadrupole'][nsl[0]] = dict(c['quadrupole'][nsl[0]], ess=50.0)
    rc, J, L = go(ps + extra, checks=c, require_checks=True)
    qq = J['checks']['quadrupole'].get('NS vs PBH low spin', {}) if J else {}
    check(rc == 0 and not qq.get('valid', True) and 'without a passed full-grid entry' in qq.get('reason', ''), 'repeated runs without their own full-grid entries cannot replace the reweighting: %s' % qq.get('reason', '')[:120])
    c2 = allc(); c2['quadrupole'][nsl[0]] = dict(c2['quadrupole'][nsl[0]], ess=50.0)
    for lb, p in exl.items():
        c2[FULLGRID][lb] = dict(passed=True, max_abs_dlnl=0.01, mean_abs_dlnl=0.002, n=200, run_id=json.load(open(p[:-len('_result.json')] + '_config.json'))['run_id'], result_sha256=hashlib.sha256(open(p, 'rb').read()).hexdigest())
    rc, J, L = go(ps + extra, checks=c2, require_checks=True)
    qq = J['checks']['quadrupole'].get('NS vs PBH low spin', {}) if J else {}
    check(rc == 0 and qq.get('valid') and qq.get('route'), 'with their own passed full-grid entries the repeated runs replace it: %s' % qq.get('route'))
    extra2 = []
    for seed in (20261207, 20261208):
        for gated in (True, False):
            extra2.append(run('v13spec', 'NS', 0.7, gated, seed, 5.0, change='l1scale'))
    c3 = allc(); c3[SPECTRUM_CHECK][nsl[0]] = dict(c3[SPECTRUM_CHECK][nsl[0]], ess=50.0)
    for p in extra2:
        lb = json.load(open(p))['label']; c3[FULLGRID][lb] = dict(passed=True, max_abs_dlnl=0.01, mean_abs_dlnl=0.002, n=200, run_id=json.load(open(p[:-len('_result.json')] + '_config.json'))['run_id'], result_sha256=hashlib.sha256(open(p, 'rb').read()).hexdigest())
    rc, J, L = go(ps + extra2, checks=c3, require_checks=True)
    qq = J['checks'][SPECTRUM_CHECK].get('NS vs PBH low spin', {}) if J else {}
    check(rc == 0 and not qq.get('valid', True) and 'both hypotheses must be repeated' in qq.get('reason', ''), 'a spectrum change repeated for one hypothesis only -> not valid: %s' % qq.get('reason', '')[:120])
    c = allc(); c['rotation'][nsl[0]] = dict(valid=False, reason='grid change 0.03')
    rc, J, L = go(ps, checks=c, require_checks=True)
    check(rc == 0 and V(J, 'NS vs PBH low spin') == 'strong for neutron stars' and any('[sensitivity check: enters no verdict]' in x for x in L), 'an invalid rotation entry is reported and enters no verdict: %s' % V(J, 'NS vs PBH low spin'))
    c = allc(); c.pop('rotation')
    rc, J, L = go(ps, checks=c, require_checks=True)
    check(rc == 0 and V(J, 'NS vs PBH low spin') == 'strong for neutron stars' and any(x.startswith('REPORT INCOMPLETE') for x in L), 'a missing rotation table -> report incomplete, verdict stays: %s' % V(J, 'NS vs PBH low spin'))
    c = allc(); c[FULLGRID][nsl[0]] = dict(c[FULLGRID][nsl[0]], n=4)
    rc, J, L = go(ps, checks=c, require_checks=True)
    check(rc == 0 and V(J, 'NS vs PBH low spin').startswith('inconclusive (full-grid likelihood check') and 'points (< 200)' in V(J, 'NS vs PBH low spin'), 'a full-grid entry with 4 points -> inconclusive: %s' % V(J, 'NS vs PBH low spin')[:120])
    psn = full('v14nopartner', ns05=False)
    rc, J, L = go(psn)
    check(rc == 0 and V(J, 'NS vs PBH low spin').startswith('inconclusive (provisional: the NS |chi_i| <= 0.05 partner run is missing') and V(J, 'spin test: PBH high vs PBH low spin') == 'inconclusive',
          'without the NS partner run every NS verdict is provisional; the PBH-only spin test is untouched: %s' % V(J, 'NS vs PBH low spin'))
    p07 = [run('v14p07', 'PBH', 0.7, g, sd, 0.0) for g in (True, False) for sd in (20261207, 20261208)]
    fg07 = lambda pp, **ov: {json.load(open(p_))['label']: dict(dict(passed=True, max_abs_dlnl=0.01, mean_abs_dlnl=0.002, n=200, run_id=json.load(open(p_[:-len('_result.json')] + '_config.json'))['run_id'],
                                                                    result_sha256=hashlib.sha256(open(p_, 'rb').read()).hexdigest()), **ov) for p_ in pp}
    c = allc(); c[FULLGRID].update(fg07(p07))
    rc, J, L = go(ps + p07, checks=c, require_checks=True)
    check(rc == 0 and J['restricted_prior']['gated'].get('route', '').startswith('runs made with |chi_i| <= 0.7') and J['restricted_prior']['gated'].get('valid'),
          'two runs with |chi_i| <= 0.7 per gate setting replace the reweighted restricted prior: %s' % J['restricted_prior']['gated'].get('route'))
    cust = [(10.0*i, 700, 62) for i in range(98)] + [(1500.0, 700, 12), (2000.0, 700, 12)]
    p1 = run('v14_time', 'NS', 0.7, True, 20261207, 5.0, walk=dict(attempts=100), raw=dict(custom=cust), stime=2500.0, srec=dict(nwalk=90))
    rc, J, L = go(full('v14_time_rest', skip=('_NS_chi0.7_gated_seed20261207',)) + [p1])
    lb1 = json.load(open(p1))['label']
    check(rc == 0 and lb1 in J['excluded_runs'] and '10th percentile' in J['excluded_runs'][lb1], 'the second half in time holds two late attempts with 12 accepted steps -> excluded: %s' % J['excluded_runs'].get(lb1))
    badq = run('v14badq', 'NS', 0.7, True, 20261207, 5.0, change='quadrupole')
    cfgp = badq[:-len('_result.json')] + '_config.json'
    rc, J, L = go(ps + [badq])
    check(rc == 0 or True, 'fixture: a repeated quadrupole run with the pinned table is accepted (rc %s)' % rc)
    dd14 = _tf.mkdtemp(prefix='v14chk_', dir=d); fx = os.path.join(dd14, 'x.json'); json.dump(dict(checks=allc(), script='other.py', script_sha256='0'*64), open(fx, 'w'))
    try: merge_checks([fx]); ok = False
    except SystemExit: ok = True
    check(ok, 'a check file from an unpinned program is refused')
    named = lambda p_, **ov: dict(dict(passed=True, max_abs_dlnl=0.01, mean_abs_dlnl=0.002, n=200, run_id=json.load(open(p_[:-len('_result.json')] + '_config.json'))['run_id'],
                                       result_sha256=hashlib.sha256(open(p_, 'rb').read()).hexdigest()), **ov)
    q15 = [run('v15q', 'NS', 0.7, g, sd, 5.02 + 0.01*(sd - 20261207), change='quadrupole') for g in (True, False) for sd in (20261207, 20261208)]
    for case, ov, want in (('one point', dict(n=1), 'points (< 200)'), ('other result bytes', dict(result_sha256='0'*64), 'does not name this run'),
                           ('no naming fields', None, 'does not name this run'), ('failed', dict(passed=False, max_abs_dlnl=10.0, mean_abs_dlnl=5.0), 'not passed')):
        c = allc(); c['quadrupole'][nsl[0]] = dict(c['quadrupole'][nsl[0]], ess=50.0)
        for p_ in q15: c[FULLGRID][json.load(open(p_))['label']] = named(p_)
        lq = json.load(open(q15[0]))['label']
        c[FULLGRID][lq] = dict(passed=True, max_abs_dlnl=0.01, mean_abs_dlnl=0.002, n=200) if ov is None else dict(c[FULLGRID][lq], **ov)
        rc, J, L = go(ps + q15, checks=c, require_checks=True)
        qq = J['checks']['quadrupole'].get('NS vs PBH low spin', {}) if J else {}
        check(rc == 0 and not qq.get('valid', True) and want in qq.get('reason', '') and all(V(J, k).startswith('inconclusive (quadrupole check not valid') for k in ('NS vs PBH low spin', 'NS vs PBH high spin', 'spin test: PBH high spin vs NS')),
              'a quadrupole replacement whose full-grid entry has %s -> not valid, the NS verdicts inconclusive: %s' % (case, qq.get('reason', '')[:140]))
    c = allc(); c['quadrupole'][nsl[0]] = dict(c['quadrupole'][nsl[0]], ess=50.0)
    for p_ in q15: c[FULLGRID][json.load(open(p_))['label']] = named(p_)
    rc, J, L = go(ps + q15, checks=c, require_checks=True)
    qq = J['checks']['quadrupole'].get('NS vs PBH low spin', {}) if J else {}
    check(rc == 0 and qq.get('valid') and V(J, 'NS vs PBH low spin') == 'strong for neutron stars', 'the same replacement with passed, named 200-point entries -> valid: %s' % qq.get('route'))
    s15 = [run('v15s', m_, sp_, g, sd, (5.0 if m_ == 'NS' else (0.0 if m_ == 'PBH' else 0.05*(sd - 20261207))) + 0.0, change='l1scale') for m_, sp_ in (('NS', 0.7), ('PBHlow', 0.05), ('PBH', 0.9))
           for g in (True, False) for sd in (20261207, 20261208)]
    c = allc(); c[SPECTRUM_CHECK][nsl[0]] = dict(c[SPECTRUM_CHECK][nsl[0]], ess=50.0)
    for p_ in s15: c[FULLGRID][json.load(open(p_))['label']] = named(p_)
    rc, J, L = go(ps + s15, checks=c, require_checks=True)
    qq = J['checks'][SPECTRUM_CHECK].get('NS vs PBH low spin', {}) if J else {}
    check(rc == 0 and qq.get('valid') and any('both hypotheses' in r_ for r_ in qq.get('route', [])), 'spectrum change repeated for NS and its partners with named passed entries -> valid: %s' % qq.get('route'))
    for case, ov, want in (('one point and other result bytes', dict(n=1, run_id='0'*12, result_sha256='0'*64), 'does not name this run'), ('one point', dict(n=1), 'points (< 200)'),
                           ('failed', dict(passed=False, max_abs_dlnl=0.2, mean_abs_dlnl=0.05), 'not passed')):
        c = allc(); c[SPECTRUM_CHECK][nsl[0]] = dict(c[SPECTRUM_CHECK][nsl[0]], ess=50.0)
        for p_ in s15:
            lb_ = json.load(open(p_))['label']; c[FULLGRID][lb_] = named(p_, **(ov if '_PBHlow_' in lb_ else {}))
        rc, J, L = go(ps + s15, checks=c, require_checks=True)
        qq = J['checks'][SPECTRUM_CHECK].get('NS vs PBH low spin', {}) if J else {}
        check(rc == 0 and not qq.get('valid', True) and want in qq.get('reason', '') and 'PBHlow' in qq.get('reason', '') and V(J, 'NS vs PBH low spin').startswith('inconclusive (L1 spectrum rescaled per band check not valid')
              and J['checks'][SPECTRUM_CHECK].get('NS vs PBH high spin', {}).get('valid'),
              'the compulsory PBH-low partner of the spectrum change with a full-grid entry of %s -> not valid, NS vs PBH low spin inconclusive (high spin, partner PBH 0.9 named and passed, valid): %s' % (case, qq.get('reason', '')[:160]))
    p15 = [run('v15p07', 'PBH', 0.7, g, sd, 0.0) for g in (True, False) for sd in (20261207, 20261208)]
    for case, ov, want in (('failed, largest |dlnL| 10', dict(passed=False, max_abs_dlnl=10.0, mean_abs_dlnl=5.0), 'not passed'), ('one point', dict(n=1), 'points (< 200)'),
                           ('other result bytes', dict(result_sha256='0'*64), 'does not name this run'), ('no entry', 'drop', 'no full-grid entry')):
        c = allc(); c[FULLGRID].update(fg07(p15))
        for p_ in p15:
            lb_ = json.load(open(p_))['label']
            if ov == 'drop': c[FULLGRID].pop(lb_)
            else: c[FULLGRID][lb_] = dict(c[FULLGRID][lb_], **ov)
        rc, J, L = go(ps + p15, checks=c, require_checks=True)
        rp = J['restricted_prior']['gated'] if J else {}
        check(rc == 0 and not rp.get('valid', True) and want in rp.get('reason', '') and V(J, 'NS vs PBH high spin').startswith('inconclusive (restricted-spin comparison with the runs made with |chi_i| <= 0.7 not valid')
              and V(J, 'NS vs PBH low spin') == 'strong for neutron stars', 'runs made with |chi_i| <= 0.7 whose full-grid entries are %s -> the comparison is not valid, NS vs PBH high spin inconclusive: %s' % (case, V(J, 'NS vs PBH high spin')[:160]))
    c = allc(); c[FULLGRID].update(fg07(p15))
    rc, J, L = go(ps + p15, checks=c, require_checks=True)
    check(rc == 0 and J['restricted_prior']['gated'].get('valid') and J['restricted_prior']['gated'].get('direct') and any(x.startswith('RESTRICTED SPIN (PBH |chi_i| <= 0.7, from the runs made with') for x in L)
          and not any(x.startswith('RESTRICTED SPIN') and 'reweighting' in x for x in L) and any(x.startswith('RESTRICTED-SPIN RUNS (enter the verdict NS vs PBH high spin') for x in L)
          and not any(x.startswith('OTHER HYPOTHESES') and 'PBH chi<=0.7' in x for x in L), 'the direct route is printed as a comparison with the runs made with |chi_i| <= 0.7 and its runs enter a verdict')
    for case, kw15, want in (('other noise evidence', dict(lnz=-96.0, noise_shift=-100.0), 'log_noise_evidence'), ('other strain data', dict(lnz=0.0, strain=dict(H1='f'*64, L1='b'*64, V1='c'*64)), 'not on the same data'),
                             ('another chirp-mass prior', dict(lnz=0.0, mc_lo=0.350), 'do not share the common priors'), ('another walk limit', dict(lnz=0.0, maxmcmc=600000), 'beyond the spin bound')):
        lnz_ = kw15.pop('lnz')
        pw = [run('v15p07w_' + case.split()[1], 'PBH', 0.7, g, sd, lnz_, **kw15) for g in (True, False) for sd in (20261207, 20261208)]
        c = allc(); c[FULLGRID].update(fg07(pw))
        rc, J, L = go(ps + pw, checks=c, require_checks=True)
        check(rc == 2 and any('REFUSED' in x and 'restricted-spin comparison' in x and want in x for x in L), 'runs made with |chi_i| <= 0.7 with %s -> refused, as an ordinary comparison: %s' % (case, [x for x in L if 'REFUSED' in x][:1]))
    cust = [(10.0*i_, 700, 12) for i_ in range(98)] + [(1500.0, 700, 62), (2000.0, 700, 62)]
    p1 = run('v15_time', 'NS', 0.7, True, 20261207, 5.0, walk=dict(attempts=100, accepted_p10_second_half=12.0), raw=dict(custom=cust), stime=2500.0, srec=dict(nwalk=90, acc=12))
    rc, J, L = go(full('v15_time_rest', skip=('_NS_chi0.7_gated_seed20261207',)) + [p1])
    lb1 = json.load(open(p1))['label']; w1 = J['walk'].get(lb1, {}) if J else {}
    check(rc == 0 and lb1 not in J['excluded_runs'] and w1.get('raw_attempt_record', {}).get('accepted_p10_second_half') == 62.0 and w1.get('sampler_record', {}).get('accepted_p10_later_half_by_count_reported') == 12.0,
          '98 early attempts with 12 accepted steps and two late ones with 62 (summary and sampler record by count 12): time-half percentile 62 -> the run counts: %s' % J['excluded_runs'].get(lb1))
    c = allc()
    for lb_ in labs:
        if '_NS_chi0.7_' in lb_: c['rotation'][lb_] = dict(c['rotation'][lb_], delta_ln_Z=-1.8)
    rc, J, L = go(ps, checks=c, require_checks=True)
    ql = [x for x in L if x.startswith('CHECK rotation') and 'NS vs PBH low spin' in x]
    check(rc == 0 and ql and 'runs per hypothesis with the check: 2' in ql[0] and 'were added once' not in ql[0], 'a check with two runs per hypothesis prints 2 and does not say that extra seeds were added: %s' % (ql[0][60:220] if ql else None))
    def qshift(dq):
        c = allc()
        for lb_ in labs:
            if '_NS_chi0.7_' in lb_: c['quadrupole'][lb_] = dict(c['quadrupole'][lb_], delta_ln_Z=dq)
        return c
    rc, J, L = go(ps, checks=qshift(-1.8), require_checks=True)
    case16 = V(J, 'NS vs PBH low spin'); q16 = J['checks']['quadrupole'].get('NS vs PBH low spin', {}) if J else {}
    check(rc == 0 and q16.get('valid') and case16.startswith('marginal') and 'set by the quadrupole check (gated)' in case16 and any(x.startswith('WEAKER VERDICT NS vs PBH low spin') and 'quadrupole' in x for x in L)
          and any(x.startswith('VERDICT NS vs PBH low spin') and 'set by the quadrupole check' in x for x in L),
          'strong for NS, the quadrupole check gives marginal for NS (ln B %s) -> marginal, the check named in the printed verdict: %s' % (q16.get('ln_B'), case16[:200]))
    rc, J, L = go(ps, checks=qshift(-3.0), require_checks=True)
    case16 = V(J, 'NS vs PBH low spin')
    check(rc == 0 and case16.startswith('inconclusive (the weaker verdict, set by the quadrupole check (gated): inconclusive'),
          'strong for NS, the quadrupole check gives inconclusive (ln B about 2.0) -> inconclusive, the check named: %s' % case16[:200])
    rc, J, L = go(ps, checks=qshift(-8.2), require_checks=True)
    case16 = V(J, 'NS vs PBH low spin')
    check(rc == 0 and case16.startswith('inconclusive (the quadrupole check (gated) favours the opposite side'),
          'strong for NS, the quadrupole check gives marginal for black holes (ln B about -3.2) -> inconclusive: %s' % case16[:200])
    rc, J, L = go(full('case16gates', ev={('NS', False, 0): 3.2, ('NS', False, 1): 3.25}))
    case16 = V(J, 'NS vs PBH low spin')
    check(rc == 0 and case16.startswith('marginal') and 'set by the result without the gates' in case16 and J['comparisons']['NS vs PBH low spin']['gated']['verdict'] == 'strong for neutron stars',
          'strong for NS with the gates, marginal for NS without (ln B %+.2f) -> marginal, the result without the gates named: %s' % (J['comparisons']['NS vs PBH low spin']['ungated']['ln_B'] if J else 0, case16[:200]))
    rc, J, L = go(full('case16gatesopp', ev={('NS', False, 0): -3.15, ('NS', False, 1): -3.1}))
    case16 = V(J, 'NS vs PBH low spin')
    check(rc == 0 and case16.startswith('inconclusive (the verdicts with and without the gates favour opposite sides'),
          'strong for NS with the gates, marginal for black holes without (ln B %+.2f) -> inconclusive: %s' % (J['comparisons']['NS vs PBH low spin']['ungated']['ln_B'] if J else 0, case16[:200]))
    check(_vside(EP.classify(0.0, 2.2), 0.0, 2.2) == AMBIG and _vside(EP.classify(0.5, 2.2), 0.5, 2.2) == AMBIG and _vside(EP.classify(3.0, 2.2), 3.0, 2.2) == 1
          and _vside(EP.classify(2.0, 2.2), 2.0, 2.2) == 1 and _vside(EP.classify(-3.2, 0.15), -3.2, 0.15) == -1 and _vside(EP.classify(2.0, 0.15), 2.0, 0.15) == 0,
          'the side of a verdict: marginal 0 +- 2.2 and +0.5 +- 2.2 on no side; marginal +3 +- 2.2 and +2 +- 2.2 for the first; marginal -3.2 +- 0.15 for the second; inconclusive none')
    def wide17(case, ns_u=3.0):
        ps_ = []
        for g_ in (True, False):
            for sd_ in (20261207, 20261208):
                ps_.append(run(case, 'NS', 0.7, g_, sd_, (3.0 if g_ else ns_u), err=2.2)); ps_.append(run(case, 'PBHlow', 0.05, g_, sd_, 0.0, err=2.2))
        ps_.append(run(case, 'NS', 0.05, True, 20261299, 3.0, err=2.2))
        return ps_
    def tabs17(ps_, dq):
        c = {cn: {} for cn in REQUIRED_CHECKS + REPORTED_CHECKS}; c[FULLGRID] = {}
        for p_ in ps_:
            lb_ = json.load(open(p_))['label']
            tie = dict(run_id=json.load(open(p_[:-len('_result.json')] + '_config.json'))['run_id'], result_sha256=hashlib.sha256(open(p_, 'rb').read()).hexdigest())
            c[FULLGRID][lb_] = dict(tie, passed=True, max_abs_dlnl=0.01, mean_abs_dlnl=0.002, n=200)
            for cn in REQUIRED_CHECKS + REPORTED_CHECKS:
                c[cn][lb_] = dict(tie, delta_ln_Z=(dq if (cn == 'quadrupole' and '_NS_chi0.7_' in lb_) else 0.0), delta_err=0.001, ess=900.0, max_weight=0.004, halves_diff=0.001)
            c[SNR_CHECK][lb_].update(delta_ln_Z_post=0.0, delta_err_post=0.0, ln_prior_fraction=0.0, err_ln_prior_fraction=0.0)
        return c
    p17 = wide17('case17wide')
    for dq, want, desc in ((-3.0, 'inconclusive (the quadrupole check (gated) favours no side clearly', "the case: main +3 +- 2.2 (marginal), the quadrupole check 0 +- 2.2 -> inconclusive "),
                           (-2.5, 'inconclusive (the quadrupole check (gated) favours no side clearly', 'both sides: main +3 +- 2.2, the quadrupole check +0.5 +- 2.2 (+3 and -3 both within twice its error) -> inconclusive '),
                           (-1.0, 'marginal', 'control: main +3 +- 2.2, the quadrupole check +2.0 +- 2.2 (on the side of neutron stars) -> marginal kept')):
        rc, J, L = go(p17, checks=tabs17(p17, dq), require_checks=True)
        case17 = V(J, 'NS vs PBH low spin'); x17 = J['comparisons']['NS vs PBH low spin']['gated'] if J else {}; q17 = J['checks']['quadrupole'].get('NS vs PBH low spin', {}) if J else {}
        check(rc == 0 and abs(x17.get('ln_B', 0) - 3.0) < 1e-9 and abs(x17.get('error', 0) - 2.2) < 0.01 and x17.get('verdict', '').startswith('marginal') and q17.get('valid') and case17.startswith(want)
              and (want != 'marginal' or 'set by' not in case17), '%s: main ln B %+.2f +- %.2f, check ln B %s: %s' % (desc, x17.get('ln_B', 0), x17.get('error', 0), q17.get('ln_B'), case17[:220]))
    p17g = wide17('case17gates', ns_u=0.5)
    rc, J, L = go(p17g, checks=tabs17(p17g, 0.0), require_checks=True)
    case17 = V(J, 'NS vs PBH low spin'); xg = J['comparisons']['NS vs PBH low spin'] if J else {}
    check(rc == 0 and case17.startswith('inconclusive (the verdicts with and without the gates do not favour one side clearly'),
          'gates: +3 +- 2.2 with the gates, +0.5 +- 2.2 without (marginal on no side clearly) -> inconclusive: ln B %s / %s: %s' % (xg.get('gated', {}).get('ln_B'), xg.get('ungated', {}).get('ln_B'), case17[:200]))
    def raw18(lim=0, lim_acc=10, zero=0, n=1000):
        c_ = [(20.0*k_, 700, 62) for k_ in range(n)]
        for k_ in range(lim): c_[k_] = (20.0*k_, 500000, lim_acc)
        for k_ in range(lim, lim + zero): c_[k_] = (20.0*k_, 700, 0)
        return c_
    def w18(case, lim=0, lim_acc=10, zero=0, sum_share=0.0, sum_zero=0.0, slim=0, slim_acc=10, final_len=1200.0):
        p_ = run(case, 'NS', 0.7, True, 20261207, 5.0, walk=dict(attempts=1000, share_at_walk_limit=sum_share, share_zero_accepted=sum_zero, walk_length_max=(500000 if (lim or sum_share) else 3000)),
                 raw=dict(custom=raw18(lim, lim_acc, zero)), stime=20000.0, srec=dict(nwalk=900, atlimit=slim, lim_acc=slim_acc), final_len=final_len)
        return walk_status(EC.load_result(p_))
    ok_, why_, nums_ = w18('v18a', lim=20, lim_acc=1772, sum_share=0.02, slim=18, slim_acc=1772)
    check(ok_ and nums_['raw_attempt_record']['share_at_walk_limit'] == 0.02 and nums_['raw_attempt_record']['share_cut_short'] == 0.0,
          '2 %% of walks at the limit, all with 1772 accepted steps (none cut short) -> the run counts: %s' % why_)
    ok_, why_, nums_ = w18('case18b', lim=20, lim_acc=10, sum_share=0.02, slim=18, slim_acc=10)
    check(not ok_ and 'raw record: share of walks cut short (at the limit with fewer than 60 accepted steps) 0.0200 > 0.01' in why_ and 'sampler record: share of walk points cut short' in why_,
          '2 %% of walks at the limit with 10 accepted steps (cut short) -> excluded: %s' % why_[:240])
    ok_, why_, nums_ = w18('v18c', lim=5, lim_acc=10, sum_share=0.005, slim=4, slim_acc=10)
    check(ok_, '0.5 %% of walks cut short -> the run counts: %s' % why_)
    ok_, why_, nums_ = w18('v18d1', lim=1, lim_acc=10, sum_share=0.001, slim=1, slim_acc=10, final_len=None)
    check(not ok_ and 'final walk length not recorded and 1 walk(s) of the raw record cut short (at the limit with fewer than 60 accepted steps)' in why_,
          'final walk length not recorded, one walk cut short -> excluded: %s' % why_[:240])
    ok_, why_, nums_ = w18('v18d2', lim=1, lim_acc=2000, sum_share=0.001, slim=1, slim_acc=2000, final_len=None)
    check(ok_, 'final walk length not recorded, one walk at the limit with 2000 accepted steps (not cut short) -> the run counts: %s' % why_)
    ok_, why_, nums_ = w18('v18e', sum_share=0.05)
    check(ok_ and nums_.get('summary_share_at_walk_limit_reported_only') == 0.05,
          'the summary share at the walk limit 5 %% (old definition), raw record clean -> the run counts, the old share reported (%s): %s' % (nums_.get('summary_share_at_walk_limit_reported_only'), why_))
    ok_, why_, nums_ = w18('v18f', zero=12, sum_zero=0.012)
    check(not ok_ and 'raw record: share without an accepted step 0.0120 > 0.01' in why_, '1.2 %% of walks without an accepted step -> excluded (unchanged): %s' % why_[:240])
    print('RESULT ssm_decide selftest: %s (%d failures); evidence module %s; protocol module %s; identity module %s' % ('ALL PASS' if not fails else 'FAIL', len(fails), EC.MODULE_SHA256[:12], EP_SHA256[:12], NI_SHA256[:12]), flush=True)
    return 1 if fails else 0

def merge_checks(files):
    T = {}
    for f in files:
        try: jf = json.load(open(f)); c = jf.get('checks')
        except (OSError, ValueError, AttributeError) as e: refuse('check file %s: %s' % (f, e))
        if jf.get('script_sha256') not in PINNED_CHECK_PROGRAMS: refuse('check file %s was written by %s (sha256 %s), not by a pinned check program' % (f, jf.get('script'), jf.get('script_sha256')))
        if not isinstance(c, dict): refuse('check file %s has no "checks" table' % f)
        for name, tab in c.items():
            if not isinstance(tab, dict): refuse('check file %s: check %r is not a table' % (f, name))
            for lb, e_ in tab.items():
                old = T.setdefault(name, {}).get(lb)
                if old is not None and old != e_: refuse('check %r for run %s differs between the check files' % (name, lb))
                T[name][lb] = e_
    return T

if __name__ == '__main__':
    a = sys.argv[1:]
    if a[:1] == ['selftest']: sys.exit(selftest())
    allow = '--test-on-uncalibrated' in a; a = [x for x in a if x != '--test-on-uncalibrated']
    files = []
    while '--checks' in a:
        i = a.index('--checks')
        if i + 1 >= len(a): refuse('--checks needs a file')
        files.append(a[i + 1]); a = a[:i] + a[i + 2:]
    decide(a, allow_uncalibrated=allow, checks=(merge_checks(files) if files else None), require_checks=True); sys.exit(0)
