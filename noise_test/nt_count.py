"""Count of the SSM200308 noise test: walk test of every run, the repeats, and the p-value of the observed statistic.

Runs: one nested run per realisation and prior, made by ssm200308_noise_test.py (checksum pinned): the wide prior (PBH,
|chi_i| <= 0.9) and the narrow prior (PBHlow, |chi_i| <= 0.05), 250 live points, 60 accepted steps, walk limit 500000;
50 Gaussian realisations, 9 real-noise windows, the noise-free realisation and the event's own runs (two sampler
seeds). Each run folder holds the run's result, summary, configuration and raw walk record; a repeat lies in
<run>_repeat/.
Walk test of every run from its raw record: at most 1 % of walks without an accepted step, at most 1 % cut short (at
the limit with fewer than 60 accepted steps), a 10th percentile of accepted steps over the second half of the run in
time of at least 30, no gap above 1800 s, and a record that spans the sampling time less 3600 s. A run that fails needs
its one repeat with the seed + 100, which replaces it; a repeat that fails too leaves the run unresolved. The identity
of every run (run ID, settings, realisation, and the same data and common priors for the two priors through
evidence_combine.py) is checked; an identity error refuses the count.
Modes:
  retry-list     identity and walk test only; no evidence value is read (evidence keys are dropped while the files are
                 parsed). Lists the runs that need their repeat and the runs left unresolved.
  count --final  T = ln Z(wide) - ln Z(narrow) per realisation; c Gaussian realisations with T at or above the observed
                 value and m without a valid T give p from (c+1)/51 to (c+m+1)/51, quoted at the largest end over the
                 four combinations of the event's runs, with the one-sided 95 % Clopper-Pearson upper limit for c+m
                 exceedances out of 50; the real-noise windows and the noise-free value are reported separately.
Usage: python nt_count.py retry-list --wide WIDE_DIR --narrow NARROW_DIR [--orders DIR] [--jobs auto|FILE]
                [--json OUT]
       python nt_count.py count --final --wide WIDE_DIR --narrow NARROW_DIR [--orders DIR] [--jobs auto|FILE]
                [--json OUT]
  WIDE_DIR and NARROW_DIR hold out/<run>/ for every run; --orders: the folder with the run lists and the job scripts
  that record each run's expected run ID (--jobs auto), or --jobs FILE, a JSON file of the same records; --json OUT
  writes the result as JSON (never overwritten).
"""
import os, sys, re, json, math, glob, hashlib, argparse, importlib.util
import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '')
ORDERS_DEFAULT = R + 'nt_runs'
EC_PATH, EC_SHA256 = R + 'evidence_combine.py', '1577924918ad1c80ce82d9b7876eeec75229c721af955bdaab05c18ee3a3a9bd'
RUN_CODE_SHA256 = 'f86d5524baa3363ee605850cd69c30f509e511b14111b2d92f6a7b2077873a6c'
SCHEMA = 'ssm200308 uncalibrated run identity 1'
PRIORS = dict(wide=dict(model='PBH', spin=0.9, suffix='_p09'), narrow=dict(model='PBHlow', spin=0.05, suffix='_plo'))
NLIVE, NACCEPT, WALK_LIMIT, SAMPLE = 250, 60, 500000, 'acceptance-walk'
EVENT_SEEDS = dict(a=20261207, b=20261208)
REPEAT_OFFSET, REPEAT_SUFFIX = 100, '_repeat'
N_GAUSS, DENOM = 50, 51
GATE = dict(zero_accept_max=0.01, cut_short_max=0.01, p10_min=30.0, naccept_cut=60, gap_max_s=1800.0, span_slack_s=3600.0)
REC_DT = np.dtype([('t', '<f8'), ('walks', '<i4'), ('accept', '<i4')])
EVIDENCE_KEY = re.compile(r'(evidence|bayes|lnz|logz|lnb|logb)')
EVIDENCE_EXACT = ('z', 'b', 'bf', 't', 'tobs')


def is_evidence_key(k):
    n = re.sub(r'[^a-z0-9]', '', str(k).lower())
    return bool(EVIDENCE_KEY.search(n)) or n in EVIDENCE_EXACT


def refuse(msg):
    print('REFUSED (nt_count): ' + msg, flush=True); raise SystemExit(2)


def _ec():
    b = open(EC_PATH, 'rb').read()
    if hashlib.sha256(b).hexdigest() != EC_SHA256: refuse('%s is not the pinned evidence_combine.py' % EC_PATH)
    spec = importlib.util.spec_from_file_location('evidence_combine', EC_PATH); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def _drop_evidence(pairs):
    return {k: v for k, v in pairs if not is_evidence_key(k)}


class RawNumber(str):
    """A number kept as the text written in the result file."""


def _raw_token(tok):
    return RawNumber(tok)


def to_number(x, kind=float):
    if isinstance(x, RawNumber):
        try: return int(x) if kind is int else float(x)
        except ValueError: return None
    if kind is int: return x if (isinstance(x, int) and not isinstance(x, bool)) else None
    return x


def read_json(path, safe):
    with open(path) as fh:
        if safe: return json.load(fh, object_pairs_hook=_drop_evidence, parse_float=_raw_token, parse_int=_raw_token, parse_constant=_raw_token)
        return json.load(fh)


def canon(x): return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False)


def run_names(orders):
    out = {}
    for prior, pat in (('wide', 'order_nt6w_*.txt'), ('narrow', 'order_nt6n_*.txt')):
        names = []
        for f in sorted(glob.glob(os.path.join(orders, pat))): names += [l.strip() for l in open(f) if l.strip()]
        if len(names) != len(set(names)): refuse('a run is named twice in the %s order files' % prior)
        out[prior] = sorted(names)
    return out


def realisation_of(name, prior):
    suf = PRIORS[prior]['suffix']; m = re.fullmatch(r'nt_obs%s_([ab])' % suf, name)
    if m: return 'obs_' + m.group(1), 'event', m.group(1)
    if not name.endswith(suf): refuse('run %s does not end with %s (%s prior)' % (name, suf, prior))
    core = name[:-len(suf)]
    if re.fullmatch(r'nt_g\d{3}', core): return core, 'gauss', int(core[4:])
    if re.fullmatch(r'nt_r\d+', core): return core, 'real', int(core[4:])
    if core == 'nt_zero': return core, 'zero', None
    refuse('run name %s is not a known realisation' % name)


def job_record(text):
    g = lambda pat: (lambda m: m.group(1) if m else None)(re.search(pat, text, re.M))
    call = re.search(r'ssm200308_noise_test\.py" - - - (\w+) (\d+) (\d+)', text)
    return dict(run=g(r'^RUN=(\S+)$'), run_id=g(r'^EXPECTED_RUN_ID=([0-9a-f]{12})$'), nt_mode=g(r'\bSSM_NT_MODE=(\w+)'), nt_seed=g(r'\bSSM_NT_SEED=(\d+)'),
                nt_t0=g(r'\bSSM_NT_T0=(\d+)'), seed=g(r'\bSSM_SEED=(\d+)'), model=call.group(1) if call else None, nlive=call.group(2) if call else None)


def job_records(spec, orders):
    if spec != 'auto':
        recs = json.load(open(spec))
        return {k: dict(v, run=k) for k, v in recs.items()}
    recs = {}
    for f in sorted(glob.glob(os.path.join(orders, 'pbs6[wn]_*', 'nt_*.pbs'))):
        r = job_record(open(f).read())
        if not r['run']: continue
        if r['run'] in recs and recs[r['run']] != r: refuse('two job scripts describe run %s differently: %s / %s' % (r['run'], recs[r['run']], r))
        recs[r['run']] = r
    return recs


def expected_noise_test(name, prior, kind, value, job):
    if not (isinstance(job, dict) and isinstance(job.get('run_id'), str) and re.fullmatch(r'[0-9a-f]{12}', job['run_id'])):
        refuse('run %s has no job script recording its run ID' % name)
    if job.get('model') != PRIORS[prior]['model']: refuse('the job script of %s runs model %r, the %s prior is %r' % (name, job.get('model'), prior, PRIORS[prior]['model']))
    mode = job.get('nt_mode')
    if kind == 'event':
        if mode is not None or str(job.get('seed')) != str(EVENT_SEEDS[value]): refuse('the job script of %s is not the event run with seed %d (mode %r, seed %r)' % (name, EVENT_SEEDS[value], mode, job.get('seed')))
        return None
    if mode != kind: refuse('the job script of %s has noise-test mode %r, the run name says %s' % (name, mode, kind))
    if kind == 'gauss':
        if not (job.get('nt_seed') and int(job['nt_seed']) == value): refuse('the job script of %s has Gaussian seed %r, the run name says %d' % (name, job.get('nt_seed'), value))
        return {'kind': 'gauss', 'seed': int(job['nt_seed'])}
    if kind == 'real':
        t0 = job.get('nt_t0')
        if not (t0 and t0.endswith('%06d' % value)): refuse('the job script of %s has GPS time %r, which does not end with the six digits %06d of the run name' % (name, t0, value))
        return {'kind': 'real', 'gps': int(t0)}
    return {'kind': 'zero'}


def walk_test(folder, n_summary, final_len, sampling_time):
    fs = sorted(glob.glob(os.path.join(folder, 'walk_attempts_*.bin')))
    if not fs: return False, ['no raw walk record'], {}
    bad = [os.path.basename(f) for f in fs if os.path.getsize(f) % REC_DT.itemsize]
    if bad: return False, ['raw walk record with a partial record: %s' % ', '.join(bad)], {}
    r = np.concatenate([np.fromfile(f, dtype=REC_DT) for f in fs])
    if len(r) == 0: return False, ['empty raw walk record'], {}
    r = r[np.argsort(r['t'], kind='stable')]; t = r['t']
    if not np.all(np.isfinite(t)): return False, ['raw walk record with non-finite times'], {}
    h = r[t >= 0.5*(t[0] + t[-1])]; gaps = np.diff(t)
    cut = (r['walks'] >= WALK_LIMIT) & (r['accept'] < GATE['naccept_cut'])
    nums = dict(walks=int(len(r)), files=len(fs), share_zero_accepted=float(np.mean(r['accept'] == 0)), share_cut_short=float(np.mean(cut)), cut_short=int(cut.sum()),
                share_at_walk_limit_reported=float(np.mean(r['walks'] >= WALK_LIMIT)), accepted_p10_second_half_in_time=float(np.percentile(h['accept'], 10)),
                max_gap_s=float(gaps.max()) if len(gaps) else 0.0, span_s=float(t[-1] - t[0]), sampling_time_s=sampling_time, final_adaptive_walk_length=final_len)
    why = []
    if n_summary is None: why.append('the run summary gives no attempt count')
    elif nums['walks'] != n_summary: why.append('raw walk record holds %d walks, the summary %d' % (nums['walks'], n_summary))
    if nums['share_zero_accepted'] > GATE['zero_accept_max']: why.append('share of walks without an accepted step %.4f > 0.01' % nums['share_zero_accepted'])
    if nums['share_cut_short'] > GATE['cut_short_max']: why.append('share of walks cut short (at the limit with fewer than 60 accepted steps) %.4f > 0.01' % nums['share_cut_short'])
    if nums['accepted_p10_second_half_in_time'] < GATE['p10_min']: why.append('10th percentile of accepted steps (second half in time) %.1f < 30' % nums['accepted_p10_second_half_in_time'])
    if nums['max_gap_s'] > GATE['gap_max_s']: why.append('the walk record has a gap of %.0f s (> 1800 s)' % nums['max_gap_s'])
    if not (isinstance(sampling_time, (int, float)) and math.isfinite(sampling_time)): why.append('no sampling time: the coverage of the walk record cannot be checked')
    elif nums['span_s'] < sampling_time - GATE['span_slack_s']: why.append('the walk record spans %.0f s of a %.0f s run (more than 3600 s missing)' % (nums['span_s'], sampling_time))
    if isinstance(final_len, (int, float)) and math.isfinite(final_len):
        if final_len >= WALK_LIMIT: why.append('final adaptive walk length %.0f at the limit' % final_len)
    elif nums['cut_short'] > 0: why.append('final walk length not recorded and %d walk(s) cut short (at the limit with fewer than 60 accepted steps)' % nums['cut_short'])
    return (not why), why, nums


def attempt(folder, name, prior, kind, value, safe, first=None, job=None, exp_nt=None):
    if not os.path.isdir(folder): return dict(state='missing', folder=folder)
    cfgs = sorted(glob.glob(os.path.join(folder, '*_config.json')))
    if not cfgs: return dict(state='not started', folder=folder)
    if len(cfgs) > 1: return dict(state='identity error', folder=folder, errors=['%d config files' % len(cfgs)])
    C = read_json(cfgs[0], False); I = C.get('identity') or {}; st = I.get('settings') or {}; inp = I.get('inputs') or {}; err = []
    rid = hashlib.sha256(canon(I).encode()).hexdigest()[:12]
    rk = hashlib.sha256(canon(dict(I, settings=dict(st, seed=None, npool=None))).encode()).hexdigest()[:12]
    lab = C.get('label', '')
    if C.get('run_id') != rid or C.get('repeat_key') != rk or not str(lab).endswith('_id' + rid) or os.path.basename(cfgs[0]) != '%s_config.json' % lab:
        err.append('run ID, repeat key or label do not belong to the identity')
    want = dict(schema=(I.get('schema'), SCHEMA), model=(st.get('model'), PRIORS[prior]['model']), spin_bound=(st.get('spin_bound'), PRIORS[prior]['spin']),
                nlive=(st.get('nlive'), NLIVE), naccept=(st.get('naccept'), NACCEPT), maxmcmc=(st.get('maxmcmc'), WALK_LIMIT), sample=(st.get('sample'), SAMPLE),
                code_sha256=(inp.get('code_sha256'), RUN_CODE_SHA256))
    err += ['%s %r, expected %r' % (k, a, b) for k, (a, b) in want.items() if a != b]
    nt = st.get('noise_test')
    if nt != exp_nt: err.append('noise-test realisation %r, the run name %s needs %r' % (nt, name, exp_nt))
    seed = st.get('seed')
    if first is None:
        if kind == 'event' and seed != EVENT_SEEDS[value]: err.append('event run seed %r, expected %d' % (seed, EVENT_SEEDS[value]))
        if job['run_id'] != rid: err.append('run ID %s, the job was generated for %s' % (rid, job['run_id']))
    else:
        if first.get('repeat_key') != rk: err.append('the repeat differs from its first run beyond the seed and the number of processes')
        if not (isinstance(first.get('seed'), int) and seed == first['seed'] + REPEAT_OFFSET): err.append('repeat seed %r, expected the first seed %r plus 100' % (seed, first.get('seed')))
    out = dict(folder=folder, label=lab, run_id=rid, repeat_key=rk, seed=seed, identity=I)
    if err: return dict(out, state='identity error', errors=err)
    sums = sorted(glob.glob(os.path.join(folder, glob.escape(lab) + '_summary*.json')))
    res = os.path.join(folder, lab + '_result.json')
    if not sums or not os.path.isfile(res): return dict(out, state='running')
    S = read_json(sums[-1], safe)
    if S.get('label') != lab or S.get('run_id') != rid: return dict(out, state='identity error', errors=['summary %s belongs to another run' % os.path.basename(sums[-1])])
    Rj = read_json(res, safe)
    if Rj.get('label') != lab: return dict(out, state='identity error', errors=['result %s belongs to another run' % os.path.basename(res)])
    wa, wr = S.get('walk_attempts') or {}, S.get('walk_record') or {}
    n_sum = to_number(wa.get('attempts'), int)
    ok, why, nums = walk_test(folder, n_sum, to_number(wr.get('final_adaptive_walk_length')), to_number(Rj.get('sampling_time')))
    nums['summary_share_at_walk_limit_reported_only'] = to_number(wa.get('share_at_walk_limit'))
    out.update(walk=nums, walk_reasons=why, summary=sums[-1], result=res, state='pass' if ok else 'fail')
    if not safe:
        out['ln_Z'] = S.get('ln_Z_bilby'); out['ln_Z_err'] = S.get('ln_Z_err')
    return out


def run_state(root, name, prior, safe, jobs):
    key, kind, value = realisation_of(name, prior)
    job = jobs.get(name); exp_nt = expected_noise_test(name, prior, kind, value, job)
    a1 = attempt(os.path.join(root, 'out', name), name, prior, kind, value, safe, job=job, exp_nt=exp_nt)
    rep = os.path.join(root, 'out', name + REPEAT_SUFFIX)
    base = dict(name=name, prior=prior, key=key, kind=kind, first=a1)
    if a1['state'] == 'identity error': return dict(base, state='identity error', errors=['first run: ' + e for e in a1['errors']])
    if a1['state'] in ('missing', 'not started'):
        if os.path.isdir(rep): return dict(base, state='identity error', errors=['a repeat exists but no first run'])
        return dict(base, state='missing')
    if a1['state'] == 'running': return dict(base, state='running')
    if a1['state'] == 'pass':
        return dict(base, state='valid', use=a1, note=('a repeat exists although the first run passed: the first run is used' if os.path.isdir(rep) else None))
    a2 = attempt(rep, name, prior, kind, value, safe, first=a1, job=job, exp_nt=exp_nt)
    base.update(repeat=a2, repeat_seed=(a1['seed'] + REPEAT_OFFSET) if isinstance(a1.get('seed'), int) else None, repeat_folder=rep)
    if a2['state'] == 'identity error': return dict(base, state='identity error', errors=['repeat: ' + e for e in a2['errors']])
    if a2['state'] in ('missing', 'not started'): return dict(base, state='repeat needed')
    if a2['state'] == 'running': return dict(base, state='repeat running')
    if a2['state'] == 'pass': return dict(base, state='valid', use=a2, note='the repeat replaces the first run (walk test failed: %s)' % '; '.join(a1['walk_reasons']))
    return dict(base, state='failed twice')


def collect(wide, narrow, orders, safe, jobs):
    names = run_names(orders); runs = {}
    for prior, root in (('wide', wide), ('narrow', narrow)):
        for n in names[prior]: runs[(prior, n)] = run_state(root, n, prior, safe, jobs)
    keys = {}
    for (prior, n), x in runs.items(): keys.setdefault(x['key'], {})[prior] = x
    for k, d in keys.items():
        if set(d) != {'wide', 'narrow'}: refuse('realisation %s has runs for %s only' % (k, sorted(d)))
    return runs, keys


def pairing_errors(keys):
    EC = _ec(); bad = []
    for k, d in sorted(keys.items()):
        a, b = d['wide'].get('use'), d['narrow'].get('use')
        if not (a and b): continue
        dka, dkb = EC.data_key_from_identity(a['identity'])[0], EC.data_key_from_identity(b['identity'])[0]
        pka, pkb = EC.prior_key_from_identity(a['identity'])[0], EC.prior_key_from_identity(b['identity'])[0]
        if not (dka and dka == dkb): bad.append('%s: the wide and narrow runs are not on the same data (data keys %s, %s)' % (k, dka, dkb))
        if not (pka and pka == pkb): bad.append('%s: the wide and narrow runs do not share the common priors (prior keys %s, %s)' % (k, pka, pkb))
    return bad


def retry_list(a):
    runs, keys = collect(a.wide, a.narrow, a.orders, True, job_records(a.jobs, a.orders))
    need = [x for x in runs.values() if x['state'] == 'repeat needed']; twice = [x for x in runs.values() if x['state'] == 'failed twice']
    idx = [x for x in runs.values() if x['state'] == 'identity error']; pair = pairing_errors(keys)
    count = {}
    for x in runs.values(): count[x['state']] = count.get(x['state'], 0) + 1
    print('RETRY LIST (identity and walk test only; no evidence value is read, kept or printed)', flush=True)
    print('RUN STATES %s' % json.dumps(dict(sorted(count.items()))), flush=True)
    used = {}
    for x in runs.values():
        for att in (x.get('first'), x.get('repeat')):
            if att and isinstance(att.get('seed'), int): used.setdefault(x['prior'], set()).add(att['seed'])
    clash = [x for x in need if x['repeat_seed'] in used.get(x['prior'], set())]
    for x in clash: print('REPEAT SEED CLASH %-7s %-18s repeat seed %s is already used by another run of this prior: choose the plan\'s rule by hand' % (x['prior'], x['name'], x['repeat_seed']), flush=True)
    for x in sorted(need, key=lambda z: (z['prior'], z['name'])):
        print('REPEAT NEEDED %-7s %-18s seed %s -> repeat seed %s, folder out/%s; walk test failed: %s' % (x['prior'], x['name'], x['first']['seed'], x['repeat_seed'],
              x['name'] + REPEAT_SUFFIX, '; '.join(x['first']['walk_reasons'])), flush=True)
    for x in sorted(twice, key=lambda z: (z['prior'], z['name'])):
        print('FAILED TWICE (unresolved) %-7s %-18s first: %s | repeat: %s' % (x['prior'], x['name'], '; '.join(x['first']['walk_reasons']), '; '.join(x['repeat']['walk_reasons'])), flush=True)
    for x in sorted(idx, key=lambda z: (z['prior'], z['name'])): print('IDENTITY ERROR %-7s %-18s %s' % (x['prior'], x['name'], '; '.join(x['errors'])), flush=True)
    for e in pair: print('PAIRING ERROR %s' % e, flush=True)
    for x in sorted(runs.values(), key=lambda z: (z['prior'], z['name'])):
        if x.get('note'): print('NOTE %-7s %-18s %s' % (x['prior'], x['name'], x['note']), flush=True)
    J = dict(mode='retry-list', repeat_needed=[dict(prior=x['prior'], run=x['name'], seed=x['first']['seed'], repeat_seed=x['repeat_seed'], repeat_folder='out/' + x['name'] + REPEAT_SUFFIX,
                                                   walk_reasons=x['first']['walk_reasons']) for x in sorted(need, key=lambda z: (z['prior'], z['name']))],
             failed_twice=[dict(prior=x['prior'], run=x['name']) for x in sorted(twice, key=lambda z: (z['prior'], z['name']))],
             identity_errors=[dict(prior=x['prior'], run=x['name'], errors=x['errors']) for x in sorted(idx, key=lambda z: (z['prior'], z['name']))],
             pairing_errors=pair, states=dict(sorted(count.items())), repeat_seed_clashes=[dict(prior=x['prior'], run=x['name'], repeat_seed=x['repeat_seed']) for x in clash])
    if a.json: _write(a.json, J)
    return J


def clopper_pearson_upper(k, n, cl=0.95):
    if k >= n: return 1.0
    cdf = lambda p: sum(math.comb(n, i)*p**i*(1 - p)**(n - i) for i in range(k + 1))
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5*(lo + hi)
        if cdf(mid) > 1 - cl: lo = mid
        else: hi = mid
    return 0.5*(lo + hi)


def count(a):
    if not a.final: refuse('count needs --final (the numbers are taken once, at the end of the campaign)')
    runs, keys = collect(a.wide, a.narrow, a.orders, False, job_records(a.jobs, a.orders))
    idx = [x for x in runs.values() if x['state'] == 'identity error']
    if idx: refuse('identity errors: %s' % '; '.join('%s %s: %s' % (x['prior'], x['name'], ', '.join(x['errors'])) for x in idx))
    pair = pairing_errors(keys)
    if pair: refuse('pairing errors: %s' % '; '.join(pair))
    fin = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
    def T(k):
        d = keys[k]; w, n = d['wide'], d['narrow']
        if w['state'] != 'valid' or n['state'] != 'valid': return None, 'no valid value (wide %s, narrow %s)' % (w['state'], n['state'])
        if not (fin(w['use']['ln_Z']) and fin(n['use']['ln_Z'])): return None, 'no valid value (ln Z not a finite number)'
        return float(w['use']['ln_Z']) - float(n['use']['ln_Z']), 'valid'
    gk = sorted(k for k, d in keys.items() if d['wide']['kind'] == 'gauss'); rk_ = sorted(k for k, d in keys.items() if d['wide']['kind'] == 'real')
    if len(gk) != N_GAUSS: refuse('%d Gaussian realisations, the plan has %d' % (len(gk), N_GAUSS))
    G = {k: T(k) for k in gk}; RN = {k: T(k) for k in rk_}; Z = T('nt_zero') if 'nt_zero' in keys else (None, 'no noise-free realisation')
    m = sum(1 for v in G.values() if v[0] is None)
    ev = {}
    for side in ('wide', 'narrow'):
        for ab in ('a', 'b'):
            x = keys['obs_' + ab][side]; ev[(side, ab)] = (float(x['use']['ln_Z']), x['state']) if (x['state'] == 'valid' and fin(x['use'].get('ln_Z'))) else (None, x['state'])
    combos = []
    for wa in ('a', 'b'):
        for nb in ('a', 'b'):
            lw, ln_ = ev[('wide', wa)][0], ev[('narrow', nb)][0]; name = 'wide %s with narrow %s' % (wa, nb)
            if lw is None or ln_ is None:
                combos.append(dict(combination=name, known=False, T_obs=None, c=None, m=None, p_low=1.0/DENOM, p_high=1.0, cp95_upper=1.0, mixed=(wa != nb),
                                   reason='event run without a valid value (wide %s: %s; narrow %s: %s)' % (wa, ev[('wide', wa)][1], nb, ev[('narrow', nb)][1]),
                                   real_noise_at_or_above=None)); continue
            t = lw - ln_; c = sum(1 for v in G.values() if v[0] is not None and v[0] >= t)
            rn = dict(at_or_above=sum(1 for v in RN.values() if v[0] is not None and v[0] >= t), without_value=sum(1 for v in RN.values() if v[0] is None), stretches=len(RN))
            combos.append(dict(combination=name, known=True, T_obs=t, c=c, m=m, p_low=(c + 1)/DENOM, p_high=(c + m + 1)/DENOM, cp95_upper=clopper_pearson_upper(c + m, N_GAUSS),
                               mixed=(wa != nb), real_noise_at_or_above=rn))
    q = max(combos, key=lambda x: x['p_high'])
    J = dict(mode='count --final', gaussian=dict((k, dict(T=v[0], status=v[1])) for k, v in G.items()), unresolved_or_without_value=m,
             real_noise=dict((k, dict(T=v[0], status=v[1])) for k, v in RN.items()), noise_free=dict(T=Z[0], status=Z[1]), combinations=combos,
             quoted=dict(p=q['p_high'], combination=q['combination'], cp95_upper=q['cp95_upper'], c_plus_m=(q['c'] + q['m']) if q['known'] else None),
             spread=dict(p_high_min=min(x['p_high'] for x in combos), p_high_max=max(x['p_high'] for x in combos), p_low_min=min(x['p_low'] for x in combos)),
             run_notes={'%s %s' % (x['prior'], x['name']): x['note'] for x in runs.values() if x.get('note')})
    print('NOISE TEST COUNT (final): %d Gaussian realisations, %d without a valid value (counted both ways), denominator %d' % (N_GAUSS, m, DENOM), flush=True)
    for x in combos:
        if x['known']:
            print('EVENT %-22s T_obs %+.4f  c %d  m %d  p %.4f to %.4f  Clopper-Pearson 95 %% upper limit (c+m of 50) %.4f%s  real-noise stretches with T >= T_obs: %d of %d (%d without a value)'
                  % (x['combination'], x['T_obs'], x['c'], x['m'], x['p_low'], x['p_high'], x['cp95_upper'], '' if x['mixed'] else ' [same-letter pair, never quoted alone]',
                     x['real_noise_at_or_above']['at_or_above'], x['real_noise_at_or_above']['stretches'], x['real_noise_at_or_above']['without_value']), flush=True)
        else:
            print('EVENT %-22s unknown: %s; p from %.4f to 1' % (x['combination'], x['reason'], 1.0/DENOM), flush=True)
    print('QUOTED p = %.4f (largest upper end, %s); spread of the four upper ends %.4f to %.4f; Clopper-Pearson 95 %% upper limit %.4f'
          % (J['quoted']['p'], J['quoted']['combination'], J['spread']['p_high_min'], J['spread']['p_high_max'], J['quoted']['cp95_upper']), flush=True)
    print('NOISE-FREE REALISATION: T = %s (%s)' % (('%+.4f' % Z[0]) if Z[0] is not None else '-', Z[1]), flush=True)
    for k, v in sorted(RN.items()): print('REAL-NOISE STRETCH %s: T = %s (%s)' % (k, ('%+.4f' % v[0]) if v[0] is not None else '-', v[1]), flush=True)
    if a.json: _write(a.json, J)
    return J


def _write(path, obj):
    if os.path.exists(path): refuse('%s exists; not overwritten' % path)
    with open(path, 'x') as fh: fh.write(json.dumps(obj, indent=1, sort_keys=True, default=str))


def main(argv=None):
    ap = argparse.ArgumentParser(description='noise-test count (see the header)'); sp = ap.add_subparsers(dest='mode', required=True)
    for m in ('retry-list', 'count'):
        p = sp.add_parser(m); p.add_argument('--wide', required=True); p.add_argument('--narrow', required=True); p.add_argument('--orders', default=ORDERS_DEFAULT)
        p.add_argument('--jobs', default='auto'); p.add_argument('--json', default=None)
        if m == 'count': p.add_argument('--final', action='store_true')
    a = ap.parse_args(argv)
    return retry_list(a) if a.mode == 'retry-list' else count(a)


if __name__ == '__main__':
    main(); sys.exit(0)
