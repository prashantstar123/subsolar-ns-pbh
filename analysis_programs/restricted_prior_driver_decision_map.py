"""Runs the restricted-prior computation over the decision-map runs (Table IV).
Usage (PY = python3.11):
  PY -I -B restricted_prior_driver_decision_map.py select --out OUT --a-collection DIR [--extra-sim-dir DIR ...]
  PY -I -B restricted_prior_driver_decision_map.py run --out OUT --selection SEL [--list-only] [--jobs 2] [--only RUN_ID ...] [--expect 122] [--min-avail-gb 12]
                                       [--gwss-root R/runs_main/root] [--old-dir R/restricted_inputs_decisionmap_v1]
"""
import os, sys, json, glob, math, time, fcntl, hashlib, argparse, subprocess, threading, importlib.util, concurrent.futures as cf
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
R = 'ANALYSIS_ROOT/analysis/'
PY = 'python3.11'
COLLECTOR = (R + 'codes/collector/collect_results_for_restricted_prior.py', '3071a89501f09fb41b41fcf269d108cc2d4455dd44dd27099ae82a86cefdd27d')
TOOLS = {'post': R + 'codes/restricted/restricted_prior_lines_decision_map.py', 'prior': R + 'codes/restricted/restricted_prior_reweight_decision_map.py'}
TOOL_SHA = {'post': 'd933f3a94b8a8bb87cb42c12c04eea66f7764f04480c269e8ec4725ee1e94ad1', 'prior': 'e72a12cf9f38cfeee0272aad2eb295fca46edbc2088898d63f8c9e13e05c092e'}
POST_TOOLS = {'a199dcefda4f29db3ee2ff3e62f94e817a856ebac2baa3947f9b15f63522343b', TOOL_SHA['post']}
PRIOR_TOOLS = {'2d0820212ae83a9816c05cf703abdef33afb163ccfc19d00dd552f3346f8cf18', TOOL_SHA['prior']}
RUN_CODES = {'8511c8b70ec83000d630c329fc98bc5a82f867100a8197e49722bb1d3f53519e': 'v14b', '318d35dff277bbaa7eec1da9a6fc1c63e0ff17c2f6d1f44bcbbaf67065c59a4e': 'v15'}
OLD_DIR = R + 'restricted_inputs_decisionmap_v1'
GWSS_ROOT = R + 'runs_main/root'
TH = ('6', '7', '8')
PRIOR_SEED, NPRI = 7, 20000


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def canon(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'))


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S %Z')


def avail_gb():
    for l in open('/proc/meminfo'):
        if l.startswith('MemAvailable:'):
            return int(l.split()[1]) / 1048576.0
    return 0.0


def pinned(path, want, what):
    if not os.path.isfile(path):
        raise SystemExit('REFUSED: %s %s does not exist' % (what, path))
    s = sha256(path)
    if s != want:
        raise SystemExit('REFUSED: %s %s has sha256 %s, pinned %s' % (what, path, s, want))


def load_module(path, want, name):
    pinned(path, want, name)
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def prior_tool():
    return load_module(TOOLS['prior'], TOOL_SHA['prior'], 'post_restricted_prior_v2')


def isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def cmd_select(A):
    out = os.path.abspath(A.out); stamp = time.strftime('%Y%m%dT%H%M%S')
    a_out = os.path.join(os.path.abspath(A.a_collection), 'runs', 'out')
    sim_dirs = [R + 'runs_main/out', a_out] + [os.path.abspath(x) for x in (A.extra_sim_dir or [])]
    for d in sim_dirs:
        if not os.path.isdir(d):
            raise SystemExit('REFUSED: simulation folder %s does not exist' % d)
    sel_path = os.path.join(out, 'selection', 't4_selection_%s.json' % stamp)
    if os.path.exists(sel_path):
        raise SystemExit('REFUSED: %s exists' % sel_path)
    work = os.path.join(out, 'work', 'select_%s' % stamp)
    os.makedirs(os.path.join(work, 'ssm')); os.makedirs(os.path.join(work, 'nt')); os.makedirs(os.path.dirname(sel_path), exist_ok=True)
    rs = os.path.join(work, 'restricted_empty.json')
    with open(rs, 'x') as f:
        json.dump(dict(kind='restricted_noisemap_summary_v2', rows=[], code_sha256={}), f)
    P = prior_tool()
    C = load_module(COLLECTOR[0], COLLECTOR[1], 'c16')
    print('%s Table IV collector %s (sha256 %s...)\nsimulation folders given to the collector: %s' % (now(), COLLECTOR[0], COLLECTOR[1][:8], ', '.join(sim_dirs)), flush=True)
    t0 = time.time()
    T = C.collect(sim_dirs, [os.path.join(work, 'ssm')], [os.path.join(work, 'nt')], nlive=1000, restricted_path=rs, expected_seeds='1-4,17-20',
                  allow_incomplete_nm=True, nt_gauss_seeds='1-50')
    used = [r for r in T['runs'] if r.get('kind') == 'simulation' and r.get('used_in') == 'Table IV']
    runs, byres = [], {}
    for r in used:
        res = os.path.abspath(r['result']); d = os.path.dirname(res); cfgp = os.path.join(d, r['label'] + '_config.json'); cfg = json.load(open(cfgp))
        if cfg.get('run_id') != r['run_id'] or cfg.get('label') != r['label'] or cfg['identity']['inputs']['code_sha256'] != r['code_sha256']:
            raise SystemExit('REFUSED: config %s does not name the collector run %s' % (cfgp, r['run_id']))
        e = dict(run_id=r['run_id'], label=r['label'], dir=d, config=cfgp, config_sha256=sha256(cfgp), result=res, result_sha256=sha256(res),
                 code=r['code'], code_sha256=r['code_sha256'], era=RUN_CODES.get(r['code_sha256'], 'other'), likelihood=r['likelihood'], m1=r['m1'], m2=r['m2'],
                 injection=r['injection'], eos_row=r['eos_row'], injected_draw=r['injected_draw'], recovery=r['recovery'], noise_seed=r['noise_seed'],
                 npool=r['npool'], sampler_seed=r['sampler_seed'], repeat_key=r['repeat_key'], lnZ=r['lnZ'], lnZ_err=r['lnZ_err'],
                 validity=r['validity'], validity_reason=r['validity_reason'], setup_key=P.setup_key(cfg['identity']))
        runs.append(e); byres[res] = e
    comps = []
    for x in T['decision_map']:
        c = dict(id='%s %s %s %s/%s' % (x['pair'], x['inj'], x['inj_row'], x['rec'], x['rec_den']), pair=x['pair'], m1=x['m1'], m2=x['m2'], inj=x['inj'],
                 inj_row=x['inj_row'], rec=x['rec'], rec_den=x['rec_den'], draw=x['draw'], lnB=x['lnB'], err=x['err'], missing=x.get('missing') or [],
                 num_run_id=None, den_run_id=None)
        if x['lnB'] is not None:
            f = [os.path.abspath(p) for p in x['files']]
            if len(f) != 2 or f[0] not in byres or f[1] not in byres:
                raise SystemExit('REFUSED: comparison %s: its result files %s are not two selected Table IV runs' % (c['id'], f))
            a, b = byres[f[0]], byres[f[1]]
            if (a['m1'], a['m2'], a['injection'], a['eos_row'], C.REC_OLD[a['recovery']]) != (x['m1'], x['m2'], x['inj'], x['inj_row'], x['rec']) or \
               (b['m1'], b['m2'], b['injection'], b['eos_row'], C.REC_OLD[b['recovery']]) != (x['m1'], x['m2'], x['inj'], x['inj_row'], x['rec_den']):
                raise SystemExit('REFUSED: comparison %s: run keys %s / %s do not match it' % (c['id'], (a['m1'], a['m2'], a['injection'], a['eos_row'], a['recovery']),
                                                                                             (b['m1'], b['m2'], b['injection'], b['eos_row'], b['recovery'])))
            c.update(num_run_id=a['run_id'], den_run_id=b['run_id'], lnZ_num=x['lnZ_num'], lnZ_den=x['lnZ_den'], err_num=x['err_num'], err_den=x['err_den'])
        comps.append(c)
    inpair = {c[k] for c in comps for k in ('num_run_id', 'den_run_id') if c[k]}
    if inpair != {r['run_id'] for r in runs}:
        raise SystemExit('REFUSED: selected runs outside every comparison: %s; comparison runs not selected: %s'
                         % (sorted({r['run_id'] for r in runs} - inpair), sorted(inpair - {r['run_id'] for r in runs})))
    n_old = sum(r['era'] == 'v14b' for r in runs); n_cur = sum(r['era'] == 'v15' for r in runs)
    S = dict(kind='restricted_t4_selection_v1', created=now(), driver=os.path.abspath(__file__), driver_sha256=sha256(os.path.abspath(__file__)),
             collector=COLLECTOR[0], collector_sha256=COLLECTOR[1], collector_reported_sha256=T.get('tool_sha256'),
             evidence_module=T.get('evidence_module'), evidence_module_sha256=T.get('evidence_module_sha256'), prior_tool_sha256=TOOL_SHA['prior'],
             sim_dirs=sim_dirs, a_collection=os.path.abspath(A.a_collection), extra_sim_dirs=[os.path.abspath(x) for x in (A.extra_sim_dir or [])],
             collect_arguments=dict(nlive=1000, expected_seeds='1-4,17-20', allow_incomplete_nm=True, nt_gauss_seeds='1-50', ssm_dirs='empty', nt_dirs='empty',
                                    restricted_summary='empty', equals='account_table4_v7.py (sha256 967624af...)'),
             counts=dict(runs=len(runs), old_code_v14b=n_old, current_code_v15=n_cur, comparisons=len(comps), comparisons_with_value=sum(c['lnB'] is not None for c in comps),
                         collector_table_IV_runs_selected=T['counts']['table_IV_runs_selected'], collector_table_IV_runs_expected=T['counts']['table_IV_runs_expected']),
             collector_missing_decision_map=T['missing']['decision_map'], runs=runs, comparisons=comps, collect_seconds=round(time.time() - t0, 1))
    with open(sel_path, 'x') as f:
        json.dump(S, f, indent=1)
    print('Table IV: %d of %d lines have their one valid run (old code %d, current code %d); %d comparisons, %d with a value; collect() %.0f s'
          % (len(runs), T['counts']['table_IV_runs_expected'], n_old, n_cur, len(comps), S['counts']['comparisons_with_value'], S['collect_seconds']), flush=True)
    print('selection written: %s (sha256 %s)' % (sel_path, sha256(sel_path)), flush=True)
    return 0


def load_selection(path, expect):
    S = json.load(open(path)); ssha = sha256(path)
    if S.get('kind') != 'restricted_t4_selection_v1':
        raise SystemExit('REFUSED: %s is not a restricted_t4_selection_v1 file' % path)
    runs = {}
    for r in S['runs']:
        if r['run_id'] in runs:
            raise SystemExit('REFUSED: run ID %s twice in the selection (%s, %s)' % (r['run_id'], runs[r['run_id']]['dir'], r['dir']))
        runs[r['run_id']] = r
    if len(runs) != expect:
        raise SystemExit('REFUSED: the selection holds %d runs, %d expected' % (len(runs), expect))
    return S, ssha, runs


def read_old(old_dir):
    lp = os.path.join(old_dir, 'posterior_lines.jsonl'); raw = open(lp, 'rb').read(); lines, bad = {}, []
    for n, text in enumerate(raw.decode().split('\n'), 1):
        if not text.strip():
            continue
        try:
            d = json.loads(text)
        except ValueError:
            bad.append(n); continue
        if isinstance(d, dict):
            lines.setdefault(d.get('run_id'), []).append(dict(n=n, text=text, d=d))
    priors = {}
    for p in sorted(glob.glob(os.path.join(old_dir, 'priors', 'prior_*_s%d.json' % PRIOR_SEED))):
        b = open(p, 'rb').read()
        try:
            d = json.loads(b)
        except ValueError:
            continue
        if isinstance(d, dict):
            priors.setdefault(d.get('setup_key'), []).append(dict(path=p, sha256=sha256_bytes(b), d=d))
    return dict(lines_path=lp, lines_sha256=sha256_bytes(raw), lines=lines, unreadable_lines=bad, priors=priors,
                n_lines=sum(len(v) for v in lines.values()), n_priors=sum(len(v) for v in priors.values()))


def line_problems(d, r):
    bad = []
    if d.get('kind') != 'restricted_posterior_fraction_v2': bad.append('kind %r' % d.get('kind'))
    if d.get('config_sha256') != r['config_sha256']: bad.append('config sha256 differs')
    if d.get('check_ok') is not True: bad.append('likelihood check not passed (check_ok %r)' % d.get('check_ok'))
    if d.get('noise_seed') is not None: bad.append('noise seed %r' % d.get('noise_seed'))
    if d.get('label') != r['label']: bad.append('label differs')
    if d.get('pinned_code_sha256') != r['code_sha256']: bad.append('rebuilt with code %s, the run has %s' % (str(d.get('pinned_code_sha256'))[:8], r['code_sha256'][:8]))
    if d.get('code_sha256') not in POST_TOOLS: bad.append('posterior tool %s not pinned' % str(d.get('code_sha256'))[:8])
    if d.get('setup_key') != r['setup_key']: bad.append('setup_key %r, the selected config gives %r' % (d.get('setup_key'), r['setup_key']))
    if (d.get('injection'), d.get('recovery'), d.get('m1'), d.get('m2')) != (r['injection'], r['recovery'], r['m1'], r['m2']): bad.append('injection/recovery/masses differ')
    if not isnum(d.get('lnBF')) or not isnum(d.get('lnZ')): bad.append('lnBF / lnZ not numbers')
    th = d.get('th') if isinstance(d.get('th'), dict) else {}
    for t in TH:
        f = (th.get(t) or {}).get('post_fraction') if isinstance(th.get(t), dict) else None
        if not (isnum(f) and 0.0 <= f <= 1.0): bad.append('posterior fraction %s = %r' % (t, f))
    return bad


def prior_problems(q, r):
    d = q['d']; bad = []
    if d.get('kind') != 'restricted_prior_fraction_v1': bad.append('kind %r' % d.get('kind'))
    if d.get('seed') != PRIOR_SEED or d.get('npri') != NPRI: bad.append('seed %r / draws %r (need %d / %d)' % (d.get('seed'), d.get('npri'), PRIOR_SEED, NPRI))
    if (d.get('injection'), d.get('recovery'), d.get('m1'), d.get('m2')) != (r['injection'], r['recovery'], r['m1'], r['m2']): bad.append('injection/recovery/masses differ')
    if d.get('pinned_code_sha256') != r['code_sha256']: bad.append('made with code %s, the run has %s' % (str(d.get('pinned_code_sha256'))[:8], r['code_sha256'][:8]))
    if d.get('code_sha256') not in PRIOR_TOOLS: bad.append('prior tool %s not pinned' % str(d.get('code_sha256'))[:8])
    if not d.get('npz') or not os.path.isfile(os.path.join(os.path.dirname(q['path']), str(d.get('npz')))): bad.append('.npz missing')
    th = d.get('th') if isinstance(d.get('th'), dict) else {}
    for t in TH:
        f = (th.get(t) or {}).get('prior_fraction') if isinstance(th.get(t), dict) else None
        if not (isnum(f) and 0.0 <= f <= 1.0): bad.append('prior fraction %s = %r' % (t, f))
    return bad


def reuse_check(r, old):
    L = old['lines'].get(r['run_id'], [])
    if not L:
        return False, 'no line of this run ID in the old folder', None
    same = [x for x in L if x['d'].get('result_sha256') == r['result_sha256']]
    if not same:
        return False, 'the old line(s) of this run ID name another result (sha256 %s; selected %s)' % (sorted({str(x['d'].get('result_sha256'))[:12] for x in L}), r['result_sha256'][:12]), None
    good, whys = [], []
    for x in same:
        b = line_problems(x['d'], r)
        (whys.append('line %d: %s' % (x['n'], '; '.join(b))) if b else good.append(x))
    if not good:
        return False, 'old line not usable: %s' % ' | '.join(whys), None
    if len({canon([x['d']['th'], x['d']['lnBF'], x['d']['lnZ']]) for x in good}) > 1:
        return False, 'two old lines of this run differ', None
    Q = old['priors'].get(r['setup_key'], [])
    if not Q:
        return False, 'no old prior file with the setup_key %s of this run' % r['setup_key'], None
    goodq, whyq = [], []
    for q in Q:
        b = prior_problems(q, r)
        (whyq.append('%s: %s' % (os.path.basename(q['path']), '; '.join(b))) if b else goodq.append(q))
    if not goodq:
        return False, 'old prior file not usable: %s' % ' | '.join(whyq), None
    if len({canon(q['d']['th']) for q in goodq}) > 1:
        return False, 'old prior files of this setup differ', None
    return True, 'reuse', dict(line=good[0], prior=goodq[0])


def check_record(path, r, kind):
    try:
        d = json.load(open(path))
    except (OSError, ValueError) as e:
        raise SystemExit('REFUSED: record %s unreadable (%s)' % (path, e))
    if (d.get('run_id'), d.get('result_sha256'), d.get('config_sha256')) != (r['run_id'], r['result_sha256'], r['config_sha256']):
        raise SystemExit('REFUSED: inputs of %s changed since its record %s' % (r['run_id'], path))
    if kind == 'reuse':
        for c in d.get('prior_copies', []):
            if not os.path.isfile(c['copy']) or sha256(c['copy']) != c['copy_sha256']:
                raise SystemExit('REFUSED: reused copy %s missing or changed since its record %s' % (c['copy'], path))
    return d


def do_reuse(r, info, out, old, sel_path, sel_sha):
    rd = os.path.join(out, 'reused'); pd = os.path.join(rd, 'priors'); os.makedirs(pd, exist_ok=True)
    q = info['prior']; srcs = [q['path'], os.path.join(os.path.dirname(q['path']), q['d']['npz'])]; copies = []
    for k, src in enumerate(srcs):
        b = open(src, 'rb').read()
        if k == 0 and sha256_bytes(b) != q['sha256']:
            raise SystemExit('REFUSED: old prior file %s changed since it was read' % src)
        dst = os.path.join(pd, os.path.basename(src))
        if os.path.exists(dst):
            if sha256(dst) != sha256_bytes(b):
                raise SystemExit('REFUSED: %s exists with other bytes' % dst)
        else:
            with open(dst, 'xb') as f:
                f.write(b)
        copies.append(dict(source=src, source_sha256=sha256_bytes(b), copy=dst, copy_sha256=sha256(dst)))
    text = info['line']['text']; lj = os.path.join(rd, 'posterior_lines_reused.jsonl')
    with open(lj, 'a+') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX); fh.seek(0); present = text in fh.read().split('\n')
        if not present:
            fh.write(text + '\n'); fh.flush()
        fcntl.flock(fh, fcntl.LOCK_UN)
    rec = dict(task='reuse', run_id=r['run_id'], run_dir=r['dir'], label=r['label'], result_sha256=r['result_sha256'], config_sha256=r['config_sha256'],
               setup_key=r['setup_key'], source_lines=old['lines_path'], source_lines_sha256_when_read=old['lines_sha256'], source_line_number=info['line']['n'],
               line_sha256=sha256_bytes(text.encode()), line_copy=lj, line_was_present=present, prior_copies=copies, rc=0, selection=sel_path,
               selection_sha256=sel_sha, driver_sha256=sha256(os.path.abspath(__file__)), time=now())
    with open(os.path.join(out, 'done', 'reuse_%s.json' % r['run_id']), 'x') as f:
        json.dump(rec, f, indent=1)


def cmd_run(A):
    for k, p in TOOLS.items():
        pinned(p, TOOL_SHA[k], k + ' tool')
    out = os.path.abspath(A.out); sel_path = os.path.abspath(A.selection)
    S, sel_sha, runs = load_selection(sel_path, A.expect)
    P = prior_tool()
    for rid, r in sorted(runs.items()):
        if r.get('era') not in ('v14b', 'v15') or r.get('noise_seed') is not None:
            raise SystemExit('REFUSED: selected run %s has era %r / noise seed %r (Table IV: zero-noise v14b or v15 runs)' % (rid, r.get('era'), r.get('noise_seed')))
        if sha256(r['result']) != r['result_sha256'] or sha256(r['config']) != r['config_sha256']:
            raise SystemExit('REFUSED: result or config of %s changed since the selection (%s)' % (rid, r['dir']))
        if P.setup_key(json.load(open(r['config']))['identity']) != r['setup_key']:
            raise SystemExit('REFUSED: setup_key of %s differs from the selection' % rid)
    only = list(A.only or [])
    unknown = [x for x in only if x not in runs]
    if unknown:
        raise SystemExit('REFUSED: --only names run IDs that are not selected: %s' % unknown)
    old = read_old(os.path.abspath(A.old_dir))
    print('%s selection %s (sha256 %s...): %d runs (v14b %d, v15 %d), %d comparisons'
          % (now(), sel_path, sel_sha[:12], len(runs), sum(r['era'] == 'v14b' for r in runs.values()), sum(r['era'] == 'v15' for r in runs.values()), len(S['comparisons'])), flush=True)
    print('old folder %s: %d lines (sha256 %s... when read), %d prior files' % (old['lines_path'], old['n_lines'], old['lines_sha256'][:12], old['n_priors']), flush=True)
    plan = {}
    for rid in sorted(runs):
        r = runs[rid]; dd = os.path.join(out, 'done')
        if os.path.isfile(os.path.join(dd, 'reuse_%s.json' % rid)):
            check_record(os.path.join(dd, 'reuse_%s.json' % rid), r, 'reuse'); plan[rid] = ('reuse', 'reused before (record exists)', None)
        elif any(os.path.isfile(os.path.join(dd, '%s_%s.json' % (k, rid))) for k in ('post', 'prior')):
            plan[rid] = ('compute', 'task record(s) exist', None)
        else:
            ok, why, info = reuse_check(r, old)
            plan[rid] = ('reuse', why, info) if ok else ('compute', why, None)
    nre = [rid for rid in plan if plan[rid][0] == 'reuse']; nco = [rid for rid in plan if plan[rid][0] == 'compute']
    print('DECISION: reuse %d (v14b %d, v15 %d); compute %d (v14b %d, v15 %d) = %d posterior + %d prior tasks'
          % (len(nre), sum(runs[x]['era'] == 'v14b' for x in nre), sum(runs[x]['era'] == 'v15' for x in nre),
             len(nco), sum(runs[x]['era'] == 'v14b' for x in nco), sum(runs[x]['era'] == 'v15' for x in nco), len(nco), len(nco)), flush=True)
    for rid in nco:
        r = runs[rid]
        print('  compute %s %-4s %s+%s %s %s %s: %s' % (rid, r['era'], r['m1'], r['m2'], r['injection'], r['eos_row'], r['recovery'], plan[rid][1]), flush=True)
    if A.list_only:
        return 0
    scope = only or sorted(plan)
    for sub in ('done', 'logs', 'priors', 'work', os.path.join('reused', 'priors')):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    nre_new = 0
    for rid in scope:
        if plan[rid][0] == 'reuse' and plan[rid][2] is not None:
            do_reuse(runs[rid], plan[rid][2], out, old, sel_path, sel_sha); nre_new += 1
    tasks = [(k, rid) for rid in scope if plan[rid][0] == 'compute' for k in ('post', 'prior')]
    pending = []
    for kind, rid in tasks:
        dp = os.path.join(out, 'done', '%s_%s.json' % (kind, rid))
        if os.path.isfile(dp):
            d = check_record(dp, runs[rid], kind)
            if d.get('rc') == 0:
                continue
            raise SystemExit('REFUSED: %s %s failed before (rc %s, %s); not retried' % (kind, rid, d.get('rc'), dp))
        pending.append((kind, rid))
    print('%s in scope: %d runs; reuse copies made now %d; tasks %d in all, %d to run, %d done before'
          % (now(), len(scope), nre_new, len(tasks), len(pending), len(tasks) - len(pending)), flush=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(('GWSS_', 'SSM_', 'BILBY_'))}
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', MPLBACKEND='Agg', NUMPY_MADVISE_HUGEPAGE='0')
    mutex, start_mutex, fails, last = threading.Lock(), threading.Lock(), [], [0.0]
    drv = sha256(os.path.abspath(__file__))

    def one(kind, rid):
        r = runs[rid]
        with start_mutex:
            while avail_gb() < A.min_avail_gb or time.time() - last[0] < 20:
                time.sleep(5)
            last[0] = time.time()
        dst = os.path.join(out, 'posterior_lines.jsonl') if kind == 'post' else os.path.join(out, 'priors')
        cmd = ['nice', '-n', '19', 'ionice', '-c3', PY, '-I', '-B', TOOLS[kind], r['dir'], os.path.abspath(A.gwss_root), dst]
        t0 = time.time(); st = now()
        with open(os.path.join(out, 'logs', '%s_%s.log' % (kind, rid)), 'w') as lf:
            try:
                rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=os.path.join(out, 'work'), timeout=1800).returncode
            except subprocess.TimeoutExpired:
                rc = 124
        rec = dict(task=kind, run_id=rid, run_dir=r['dir'], label=r['label'], era=r['era'], result_sha256=sha256(r['result']), config_sha256=sha256(r['config']),
                   tool=TOOLS[kind], tool_sha256=TOOL_SHA[kind], python=PY, command=cmd, rc=rc, wall_s=round(time.time() - t0, 1), started=st, finished=now(),
                   selection=sel_path, selection_sha256=sel_sha, driver_sha256=drv)
        with open(os.path.join(out, 'done', '%s_%s.json' % (kind, rid)), 'x') as f:
            json.dump(rec, f, indent=1)
        with mutex:
            print('%s %s %s (%s) rc %d (%.0f s)' % (time.strftime('%T'), kind, rid, r['era'], rc, rec['wall_s']), flush=True)
            if rc != 0:
                fails.append((kind, rid, rc))

    with cf.ThreadPoolExecutor(max_workers=max(1, A.jobs)) as ex:
        list(ex.map(lambda t: one(*t), pending))
    missing = [rid for rid in scope if not (os.path.isfile(os.path.join(out, 'done', 'reuse_%s.json' % rid)) or
                                            all(os.path.isfile(os.path.join(out, 'done', '%s_%s.json' % (k, rid))) for k in ('post', 'prior')))]
    print('%s END: %d tasks run, %d failed %s; runs in scope without their inputs: %d' % (now(), len(pending), len(fails), fails, len(missing)), flush=True)
    return 1 if (fails or missing) else 0


def selftest(scratch):
    import tempfile
    os.makedirs(scratch, exist_ok=True); d = tempfile.mkdtemp(prefix='t4drv_selftest_', dir=scratch); fails = []

    def chk(ok, msg):
        print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
        if not ok:
            fails.append(msg)
    old = os.path.join(d, 'old'); os.makedirs(os.path.join(old, 'priors'))
    V14 = '8511c8b70ec83000d630c329fc98bc5a82f867100a8197e49722bb1d3f53519e'

    def run(rid, rec='NSlow', inj='NS', sk=None):
        return dict(run_id=rid, label='lab_v14_' + rid, dir='/x/' + rid, result='/x/%s/r.json' % rid, config='/x/%s/c.json' % rid, result_sha256='R' + rid,
                    config_sha256='C' + rid, code_sha256=V14, era='v14b', injection=inj, recovery=rec, m1=0.5, m2=0.3, eos_row='median', setup_key=sk or ('K' + rid))

    def line(r, **kw):
        x = dict(kind='restricted_posterior_fraction_v2', run_id=r['run_id'], label=r['label'], result_sha256=r['result_sha256'], config_sha256=r['config_sha256'],
                 check_ok=True, noise_seed=None, pinned_code_sha256=V14, code_sha256=sorted(POST_TOOLS)[0], setup_key=r['setup_key'], injection=r['injection'],
                 recovery=r['recovery'], m1=0.5, m2=0.3, lnBF=10.0, lnZ=-30.0, th={t: dict(post_fraction=0.9, post_ln_err=0.001) for t in TH})
        x.update(kw); return x

    def prior(r, name, **kw):
        x = dict(kind='restricted_prior_fraction_v1', run_id=r['run_id'], setup_key=r['setup_key'], seed=7, npri=20000, injection=r['injection'], recovery=r['recovery'],
                 m1=0.5, m2=0.3, pinned_code_sha256=V14, code_sha256=sorted(PRIOR_TOOLS)[0], npz=name + '.npz', th={t: dict(prior_fraction=0.01, ln_err=0.006) for t in TH})
        x.update(kw)
        json.dump(x, open(os.path.join(old, 'priors', name + '.json'), 'w')); open(os.path.join(old, 'priors', name + '.npz'), 'wb').write(b'npz-' + name.encode())
    ra, rb, rc_, rd, re, rf, rg, rh = run('aaa'), run('bbb'), run('ccc'), run('ddd'), run('eee'), run('fff'), run('ggg'), run('hhh')
    sup = run('sup')
    L = [line(ra), line(rb, result_sha256='Rother'), line(sup), line(rd), line(re, check_ok=False), line(rf, setup_key='Kwrong'), line(rg), line(rh), line(rh)]
    open(os.path.join(old, 'posterior_lines.jsonl'), 'w').write(''.join(json.dumps(x) + '\n' for x in L))
    prior(ra, 'prior_aaa_s7'); prior(rb, 'prior_bbb_s7'); prior(rc_, 'prior_ccc_s7'); prior(re, 'prior_eee_s7'); prior(rf, 'prior_fff_s7')
    prior(rg, 'prior_ggg_s7'); prior(rg, 'prior_ggg2_s7', th={t: dict(prior_fraction=0.02, ln_err=0.006) for t in TH}); prior(rh, 'prior_hhh_s7')
    O = read_old(old)
    ok, why, info = reuse_check(ra, O); chk(ok, 'equal run ID, result sha256, config sha256 and a prior of the same setup_key: REUSE')
    ok, why, _ = reuse_check(rb, O); chk(not ok and 'another result' in why, 'a line of the same run ID naming another result is not reused (%s)' % why[:70])
    ok, why, _ = reuse_check(rc_, O); chk(not ok and 'no line of this run ID' in why, 'a line of a superseded run of the same line (other run ID) is not reused (%s)' % why[:60])
    ok, why, _ = reuse_check(rd, O); chk(not ok and 'no old prior file' in why, 'a missing prior file means compute (%s)' % why[:60])
    ok, why, _ = reuse_check(re, O); chk(not ok and 'check not passed' in why, 'a line with check_ok false is not reused')
    ok, why, _ = reuse_check(rf, O); chk(not ok and 'setup_key' in why, 'a line whose setup_key differs from the selected config is not reused')
    ok, why, _ = reuse_check(rg, O); chk(not ok and 'differ' in why, 'two old prior files of one setup that differ: not reused')
    ok, why, info_h = reuse_check(rh, O); chk(ok, 'two identical old lines of one run: reused once')
    rx = dict(ra, code_sha256='318d35dff277bbaa7eec1da9a6fc1c63e0ff17c2f6d1f44bcbbaf67065c59a4e', era='v15')
    ok, why, _ = reuse_check(rx, O); chk(not ok and 'rebuilt with code' in why, 'an old v14b line is never reused for a v15 run of the same run ID (%s)' % why[:60])
    out = os.path.join(d, 'out'); os.makedirs(os.path.join(out, 'done'))
    ok, why, info = reuse_check(ra, O); do_reuse(ra, info, out, O, '/x/sel.json', 'S')
    cp = json.load(open(os.path.join(out, 'done', 'reuse_aaa.json')))
    lj = open(os.path.join(out, 'reused', 'posterior_lines_reused.jsonl')).read().split('\n')
    chk(lj[0] == json.dumps(L[0]) and all(c['copy_sha256'] == c['source_sha256'] for c in cp['prior_copies']) and len(cp['prior_copies']) == 2,
        'reuse copy: line text and prior .json/.npz bytes unchanged, record written')
    try:
        do_reuse(ra, info, out, O, '/x/sel.json', 'S'); chk(False, 'a second reuse record of one run is refused')
    except FileExistsError:
        chk(True, 'a second reuse record of one run is refused (mode x)')
    chk(open(os.path.join(out, 'reused', 'posterior_lines_reused.jsonl')).read().count('\n') == 1, 'the reused line is written once')
    check_record(os.path.join(out, 'done', 'reuse_aaa.json'), ra, 'reuse'); chk(True, 'reuse record accepted for unchanged inputs')
    try:
        check_record(os.path.join(out, 'done', 'reuse_aaa.json'), dict(ra, result_sha256='Rnew'), 'reuse'); chk(False, 'changed inputs refused')
    except SystemExit as e:
        chk('changed since its record' in str(e), 'a record whose inputs changed stops the driver (REFUSED)')
    open(cp['prior_copies'][1]['copy'], 'ab').write(b'x')
    try:
        check_record(os.path.join(out, 'done', 'reuse_aaa.json'), ra, 'reuse'); chk(False, 'changed copy refused')
    except SystemExit as e:
        chk('missing or changed' in str(e), 'a reused copy that changed stops the driver (REFUSED)')
    print('SELFTEST %s: %d failure(s); files in %s' % ('ALL PASS' if not fails else 'FAILED', len(fails), d), flush=True)
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); sp = ap.add_subparsers(dest='mode', required=True)
    s = sp.add_parser('select'); s.add_argument('--out', required=True); s.add_argument('--a-collection', required=True); s.add_argument('--extra-sim-dir', action='append')
    r = sp.add_parser('run'); r.add_argument('--out', required=True); r.add_argument('--selection', required=True); r.add_argument('--list-only', action='store_true')
    r.add_argument('--jobs', type=int, default=2); r.add_argument('--only', action='append'); r.add_argument('--expect', type=int, default=122)
    r.add_argument('--min-avail-gb', type=float, default=12.0); r.add_argument('--gwss-root', default=GWSS_ROOT); r.add_argument('--old-dir', default=OLD_DIR)
    t = sp.add_parser('selftest'); t.add_argument('scratch')
    A = ap.parse_args()
    if A.mode == 'select':
        return cmd_select(A)
    if A.mode == 'run':
        return cmd_run(A)
    return selftest(A.scratch)


if __name__ == '__main__':
    sys.exit(main())
