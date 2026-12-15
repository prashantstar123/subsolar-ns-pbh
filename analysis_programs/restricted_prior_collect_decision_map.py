"""Collects the restricted-prior values of the decision-map runs into one summary (the changes of ln B at SNR thresholds 6, 7 and 8 discussed with Figure 1).
Usage (PY = python3.11):
  PY -I -B restricted_prior_collect_decision_map.py --selection SEL.json --lines L.jsonl [L2.jsonl ...] --priors DIR [DIR2 ...] --outdir OUTDIR [--expect-runs 122]
  PY -I -B restricted_prior_collect_decision_map.py selftest SCRATCH_DIR      (synthetic files only)
"""
import os, sys, re, json, glob, math, hashlib, argparse, datetime, importlib.util
import numpy as np
sys.dont_write_bytecode = True
R = 'ANALYSIS_ROOT/analysis/'
PRIOR_TOOL = (R + 'codes/restricted/restricted_prior_reweight_decision_map.py', 'e72a12cf9f38cfeee0272aad2eb295fca46edbc2088898d63f8c9e13e05c092e')
POST_TOOLS = {'a199dcefda4f29db3ee2ff3e62f94e817a856ebac2baa3947f9b15f63522343b': 'post_restricted_noisemap_v2.py', 'd933f3a94b8a8bb87cb42c12c04eea66f7764f04480c269e8ec4725ee1e94ad1': 'restricted_prior_lines_decision_map.py'}
PRIOR_TOOLS = {'2d0820212ae83a9816c05cf703abdef33afb163ccfc19d00dd552f3346f8cf18': 'post_restricted_prior_v1.py', 'e72a12cf9f38cfeee0272aad2eb295fca46edbc2088898d63f8c9e13e05c092e': 'restricted_prior_reweight_decision_map.py'}
TH = ('6', '7', '8')
PRIOR_SEED, NPRI, TOL = 7, 20000, 1e-6


class Refused(Exception):
    pass


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def canon(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'))


def setup_key_fn(path=None, want=None):
    path, want = path or PRIOR_TOOL[0], want or PRIOR_TOOL[1]
    if sha256(path) != want:
        raise Refused('%s has sha256 %s, pinned %s' % (path, sha256(path), want))
    spec = importlib.util.spec_from_file_location('post_restricted_prior_v2', path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.setup_key


def load_selection(path, setup_key):
    raw = open(path, 'rb').read(); S = json.loads(raw)
    if not isinstance(S, dict) or S.get('kind') != 'restricted_t4_selection_v1':
        raise Refused('%s is not a restricted_t4_selection_v1 file' % path)
    runs = {}
    for r in S['runs']:
        if r['run_id'] in runs:
            raise Refused('run ID %s twice in the selection' % r['run_id'])
        runs[r['run_id']] = r
    ids = set()
    for c in S['comparisons']:
        if c['id'] in ids:
            raise Refused('comparison %s twice in the selection' % c['id'])
        ids.add(c['id'])
        if c.get('lnB') is not None:
            if c.get('num_run_id') not in runs or c.get('den_run_id') not in runs:
                raise Refused('comparison %s names runs %s / %s that are not selected' % (c['id'], c.get('num_run_id'), c.get('den_run_id')))
            a, b = runs[c['num_run_id']], runs[c['den_run_id']]
            if abs(c['lnB'] - (a['lnZ'] - b['lnZ'])) > TOL:
                raise Refused('comparison %s: ln B %r is not ln Z_A - ln Z_B = %r in the selection' % (c['id'], c['lnB'], a['lnZ'] - b['lnZ']))
    for rid, r in runs.items():
        if not os.path.isfile(r['result']) or sha256(r['result']) != r['result_sha256']:
            raise Refused('result of %s missing or changed since the selection: %s' % (rid, r['result']))
        if not os.path.isfile(r['config']) or sha256(r['config']) != r['config_sha256']:
            raise Refused('config of %s missing or changed since the selection: %s' % (rid, r['config']))
        cfg = json.load(open(r['config']))
        if cfg.get('run_id') != rid or cfg.get('label') != r['label']:
            raise Refused('config %s does not name run %s' % (r['config'], rid))
        if setup_key(cfg['identity']) != r['setup_key']:
            raise Refused('setup_key of %s recomputed from its config differs from the selection' % rid)
        x = json.load(open(r['result']))
        r['_res'] = dict(lnZ=float(x['log_evidence']), lnBF=float(x['log_bayes_factor']), lnN=float(x['log_noise_evidence']))
        if abs(r['_res']['lnZ'] - r['lnZ']) > TOL:
            raise Refused('result of %s: log_evidence %r, the selection (Table IV collector) has %r' % (rid, r['_res']['lnZ'], r['lnZ']))
    return S, sha256_bytes(raw), runs


def read_lines(paths):
    L, files, bad = [], [], []
    for p in paths:
        raw = open(p, 'rb').read(); files.append(dict(path=os.path.abspath(p), sha256=sha256_bytes(raw)))
        for n, text in enumerate(raw.decode().split('\n'), 1):
            if not text.strip():
                continue
            try:
                d = json.loads(text)
            except ValueError:
                bad.append(dict(file=p, n=n, reason='not JSON')); continue
            if not isinstance(d, dict):
                bad.append(dict(file=p, n=n, reason='not a JSON object')); continue
            L.append(dict(file=os.path.abspath(p), n=n, text_sha256=sha256_bytes(text.encode()), d=d))
        files[-1]['n_lines'] = sum(1 for x in L if x['file'] == os.path.abspath(p))
    return L, files, bad


def read_priors(dirs):
    Q, info = [], []
    for dd in dirs:
        fs = sorted(glob.glob(os.path.join(dd, 'prior_*_s%d.json' % PRIOR_SEED)))
        for p in fs:
            raw = open(p, 'rb').read()
            try:
                d = json.loads(raw)
            except ValueError:
                continue
            if isinstance(d, dict):
                Q.append(dict(path=os.path.abspath(p), sha256=sha256_bytes(raw), d=d))
        info.append(dict(dir=os.path.abspath(dd), n_files=len(fs)))
    return Q, info


def line_problems(d, r):
    bad = []
    if d.get('kind') != 'restricted_posterior_fraction_v2': bad.append('kind %r' % d.get('kind'))
    if d.get('result_sha256') != r['result_sha256']: bad.append('another result (sha256 %s, selected %s)' % (str(d.get('result_sha256'))[:12], r['result_sha256'][:12]))
    if d.get('config_sha256') != r['config_sha256']: bad.append('config sha256 differs')
    if d.get('check_ok') is not True: bad.append('likelihood check not passed (check_ok %r, max |diff| %r)' % (d.get('check_ok'), d.get('check_max_absdiff')))
    if d.get('noise_seed') is not None: bad.append('noise seed %r' % d.get('noise_seed'))
    if d.get('label') != r['label']: bad.append('label differs')
    if (d.get('injection'), d.get('recovery'), d.get('m1'), d.get('m2')) != (r['injection'], r['recovery'], r['m1'], r['m2']): bad.append('injection/recovery/masses differ')
    if d.get('pinned_code_sha256') != r['code_sha256']: bad.append('rebuilt with code %s, the run has %s' % (str(d.get('pinned_code_sha256'))[:8], r['code_sha256'][:8]))
    if d.get('code_sha256') not in POST_TOOLS: bad.append('posterior tool %s not pinned' % str(d.get('code_sha256'))[:8])
    if d.get('setup_key') != r['setup_key']: bad.append('setup_key %r, the selected config gives %r' % (d.get('setup_key'), r['setup_key']))
    for k in ('lnBF', 'lnZ', 'log_noise_evidence'):
        if not isnum(d.get(k)): bad.append('%s not a number' % k)
    th = d.get('th') if isinstance(d.get('th'), dict) else {}
    for t in TH:
        e = th.get(t) if isinstance(th.get(t), dict) else {}
        f, er = e.get('post_fraction'), e.get('post_ln_err')
        if not (isnum(f) and 0.0 <= f <= 1.0): bad.append('posterior fraction %s = %r' % (t, f))
        elif not (er is None or (isnum(er) and er >= 0)): bad.append('posterior ln error %s = %r' % (t, er))
    return bad


def prior_problems(q, r):
    d = q['d']; bad = []
    if d.get('kind') != 'restricted_prior_fraction_v1': bad.append('kind %r' % d.get('kind'))
    if d.get('setup_key') != r['setup_key']: bad.append('setup_key differs')
    if d.get('seed') != PRIOR_SEED or d.get('npri') != NPRI: bad.append('seed %r / draws %r (need %d / %d)' % (d.get('seed'), d.get('npri'), PRIOR_SEED, NPRI))
    if (d.get('injection'), d.get('recovery'), d.get('m1'), d.get('m2')) != (r['injection'], r['recovery'], r['m1'], r['m2']): bad.append('injection/recovery/masses differ')
    if d.get('pinned_code_sha256') != r['code_sha256']: bad.append('made with code %s, the run has %s' % (str(d.get('pinned_code_sha256'))[:8], r['code_sha256'][:8]))
    if d.get('code_sha256') not in PRIOR_TOOLS: bad.append('prior tool %s not pinned' % str(d.get('code_sha256'))[:8])
    th = d.get('th') if isinstance(d.get('th'), dict) else {}
    for t in TH:
        e = th.get(t) if isinstance(th.get(t), dict) else {}
        f, er = e.get('prior_fraction'), e.get('ln_err')
        if not (isnum(f) and 0.0 <= f <= 1.0): bad.append('prior fraction %s = %r' % (t, f))
        elif not (er is None or (isnum(er) and er >= 0)): bad.append('prior ln error %s = %r' % (t, er))
    if bad:
        return bad
    npz = os.path.join(os.path.dirname(q['path']), str(d.get('npz')))
    if not d.get('npz') or not os.path.isfile(npz):
        return ['.npz missing (%s)' % d.get('npz')]
    try:
        z = np.load(npz); c = np.asarray(z['contrib'], float); thz = [str(int(x)) for x in np.asarray(z['th'])]
    except Exception as e:
        return ['.npz unreadable (%s)' % type(e).__name__]
    if thz != list(TH) or c.shape != (len(TH), NPRI):
        return ['.npz thresholds %s / shape %s (need %s / (3, %d))' % (thz, c.shape, list(TH), NPRI)]
    for k, t in enumerate(TH):
        f, er = th[t]['prior_fraction'], th[t]['ln_err']; m = float(c[k].mean())
        if abs(m - f) > 1e-12*max(abs(f), 1e-300):
            bad.append('.npz mean %r differs from the stated prior fraction %s %r' % (m, t, f))
        elif f > 0 and er is not None:
            e2 = float(c[k].std(ddof=1)/np.sqrt(c.shape[1])/f)
            if abs(e2 - er) > 1e-9*max(er, 1e-300): bad.append('.npz error %r differs from the stated ln error %s %r' % (e2, t, er))
    return bad


def draw_of_label(label):
    m = re.search(r'_idraw(\d+)_', str(label))
    return int(m.group(1)) if m else None


def collect(sel_path, line_paths, prior_dirs, setup_key, expect_runs=None):
    S, sel_sha, runs = load_selection(sel_path, setup_key)
    L, lfiles, lbad = read_lines(line_paths)
    Q, qinfo = read_priors(prior_dirs)
    sel_keys = {(r['m1'], r['m2'], r['injection'], r['injected_draw'], r['recovery']): rid for rid, r in runs.items()}
    not_used = [dict(file=b['file'], n=b['n'], run_id=None, label=None, reason=b['reason']) for b in lbad]
    byrun = {}
    for x in L:
        d = x['d']; rid = d.get('run_id')
        if rid in runs:
            byrun.setdefault(rid, []).append(x); continue
        if d.get('noise_seed') is not None:
            why = 'noise-map line (noise seed %r): not a Table IV run' % d.get('noise_seed')
        elif (d.get('m1'), d.get('m2'), d.get('injection'), draw_of_label(d.get('label')), d.get('recovery')) in sel_keys:
            k = (d.get('m1'), d.get('m2'), d.get('injection'), draw_of_label(d.get('label')), d.get('recovery'))
            why = 'superseded: another run of the Table IV line whose counted run is %s' % sel_keys[k]
        else:
            why = 'not a Table IV run'
        not_used.append(dict(file=x['file'], n=x['n'], run_id=rid, label=d.get('label'), reason=why))
    qby = {}
    for q in Q:
        qby.setdefault(q['d'].get('setup_key'), []).append(q)
    used_prior_paths = set()
    RUNS = {}
    for rid in sorted(runs):
        r = runs[rid]; ent = dict(run_id=rid, label=r['label'], era=r.get('era'), code_sha256=r['code_sha256'], m1=r['m1'], m2=r['m2'], injection=r['injection'],
                                  eos_row=r.get('eos_row'), injected_draw=r.get('injected_draw'), recovery=r['recovery'], setup_key=r['setup_key'], result=r['result'],
                                  result_sha256=r['result_sha256'], line=None, prior=None, problems=[], usable=False, th={})
        good = []
        for x in byrun.get(rid, []):
            b = line_problems(x['d'], r)
            if b:
                not_used.append(dict(file=x['file'], n=x['n'], run_id=rid, label=x['d'].get('label'), reason='; '.join(b)))
            else:
                good.append(x)
        if len({canon([x['d']['th'], x['d']['lnBF'], x['d']['lnZ'], x['d']['log_noise_evidence']]) for x in good}) > 1:
            raise Refused('two usable lines of run %s differ: %s' % (rid, ['%s:%d' % (os.path.basename(x['file']), x['n']) for x in good]))
        if good:
            x = good[0]; d = x['d']
            if d['lnBF'] != r['_res']['lnBF']:
                raise Refused('ln BF tie-back failed for %s: line %r, result file %r (%s)' % (rid, d['lnBF'], r['_res']['lnBF'], r['result']))
            if abs(d['lnZ'] - r['_res']['lnZ']) > TOL or abs(d['lnZ'] - r['lnZ']) > TOL or abs(d['log_noise_evidence'] - r['_res']['lnN']) > TOL:
                raise Refused('ln Z tie-back failed for %s: line %r / %r, result %r / %r, selection %r' % (rid, d['lnZ'], d['log_noise_evidence'], r['_res']['lnZ'], r['_res']['lnN'], r['lnZ']))
            ent['line'] = dict(file=x['file'], n=x['n'], text_sha256=x['text_sha256'], copies=len(good), tool=POST_TOOLS[d['code_sha256']], check_max_absdiff=d.get('check_max_absdiff'),
                               n_used=d.get('n_used'), lnBF=d['lnBF'], lnZ=d['lnZ'], log_noise_evidence=d['log_noise_evidence'])
        else:
            ent['problems'].append('no usable posterior-fraction line' + (' (%d line(s) of this run ID not usable)' % len(byrun.get(rid, [])) if byrun.get(rid) else ''))
        gq, whyq = [], []
        for q in qby.get(r['setup_key'], []):
            b = prior_problems(q, r)
            (whyq.append('%s: %s' % (os.path.basename(q['path']), '; '.join(b))) if b else gq.append(q))
        if len({canon(q['d']['th']) for q in gq}) > 1:
            raise Refused('two usable prior files of setup %s (run %s) differ: %s' % (r['setup_key'], rid, [q['path'] for q in gq]))
        if gq:
            q = gq[0]; used_prior_paths.update(x['path'] for x in gq)
            ent['prior'] = dict(file=q['path'], sha256=q['sha256'], copies=len(gq), tool=PRIOR_TOOLS[q['d']['code_sha256']], from_run_id=q['d'].get('run_id'),
                                from_same_run=(q['d'].get('run_id') == rid))
        else:
            ent['problems'].append('no usable prior-fraction file with setup_key %s%s' % (r['setup_key'], (' (%s)' % ' | '.join(whyq)) if whyq else ''))
        if good and gq:
            ent['usable'] = True; dl, dq = good[0]['d']['th'], gq[0]['d']['th']
            for t in TH:
                fp, ep, fq, eq = dl[t]['post_fraction'], dl[t].get('post_ln_err'), dq[t]['prior_fraction'], dq[t].get('ln_err')
                g = (math.log(fp) - math.log(fq)) if (fp > 0 and fq > 0) else None
                ge = math.hypot(ep, eq) if (g is not None and ep is not None and eq is not None) else None
                ent['th'][t] = dict(post_fraction=fp, post_ln_err=ep, prior_fraction=fq, prior_ln_err=eq, g=g, g_err=ge,
                                    undefined=(None if g is not None else ('posterior fraction 0' if fp <= 0 else 'prior fraction 0')))
        RUNS[rid] = ent
    COMP = []
    for c in S['comparisons']:
        e = dict(id=c['id'], pair=c['pair'], m1=c['m1'], m2=c['m2'], inj=c['inj'], inj_row=c['inj_row'], rec=c['rec'], rec_den=c['rec_den'], draw=c.get('draw'),
                 num_run_id=c.get('num_run_id'), den_run_id=c.get('den_run_id'), lnB=c['lnB'], lnB_err=c['err'], complete=False, missing=[], th={})
        if c['lnB'] is None:
            e['missing'].append('the Table IV collector gives no ln B (missing runs %s)' % c.get('missing')); COMP.append(e); continue
        A_, B_ = RUNS[c['num_run_id']], RUNS[c['den_run_id']]
        for nm, x in (('numerator', A_), ('denominator', B_)):
            if not x['usable']:
                e['missing'].append('%s run %s: %s' % (nm, x['run_id'], '; '.join(x['problems'])))
        if e['missing']:
            COMP.append(e); continue
        dlnbf = A_['line']['lnBF'] - B_['line']['lnBF']
        if abs(dlnbf - c['lnB']) > TOL:
            raise Refused('comparison %s: lnBF_A - lnBF_B = %r, the Table IV collector has ln B %r (difference %.3e > 1e-6)' % (c['id'], dlnbf, c['lnB'], dlnbf - c['lnB']))
        if abs(A_['line']['log_noise_evidence'] - B_['line']['log_noise_evidence']) > TOL:
            raise Refused('comparison %s: the two runs have different log_noise_evidence (not the same data)' % c['id'])
        e.update(complete=True, lnBF_tieback_diff=dlnbf - c['lnB'])
        for t in TH:
            a, b = A_['th'][t], B_['th'][t]
            if a['g'] is None or b['g'] is None:
                e['th'][t] = dict(delta=None, delta_err=None, restricted_lnB=None, restricted_err=None, side_of_3_changes=None, sign_changes=None,
                                  undefined='%s%s' % (('numerator: %s ' % a['undefined']) if a['g'] is None else '', ('denominator: %s' % b['undefined']) if b['g'] is None else ''))
                continue
            dl = a['g'] - b['g']; de = math.hypot(a['g_err'], b['g_err']) if (a['g_err'] is not None and b['g_err'] is not None) else None; rl = c['lnB'] + dl
            e['th'][t] = dict(delta=dl, delta_err=de, restricted_lnB=rl, restricted_err=(math.hypot(c['err'], de) if de is not None else None),
                              side_of_3_changes=bool((c['lnB'] > 3) != (rl > 3)), sign_changes=bool((c['lnB'] > 0) != (rl > 0)), undefined=None)
        COMP.append(e)
    n_c = sum(e['complete'] for e in COMP)
    out = dict(kind='restricted_t4_summary_v1', created=datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S KST'), code=os.path.abspath(__file__),
               code_sha256=sha256(os.path.abspath(__file__)), setup_key_from=PRIOR_TOOL[0], setup_key_from_sha256=PRIOR_TOOL[1],
               accepted_posterior_tools=POST_TOOLS, accepted_prior_tools=PRIOR_TOOLS,
               definitions=dict(g='ln f_post - ln f_prior of one run (f_prior: the prior fraction of the run\'s own setup, seed 7, 20000 draws, distance-integrated)',
                                g_err='sqrt(post_ln_err^2 + prior ln_err^2) (delta method; restricted_table1_v3.py)',
                                delta='g(numerator run) - g(denominator run), the two runs of a Table IV comparison as collect_results_for_restricted_prior.py pairs them',
                                delta_err='sqrt(g_err_A^2 + g_err_B^2) (restricted_collect_v1.py change_err)',
                                restricted_lnB='lnB + delta; lnB and lnB_err from the Table IV collector (one run per hypothesis)',
                                restricted_err='sqrt(lnB_err^2 + delta_err^2) (added here; independent errors)',
                                side_of_3_changes='(lnB > 3) != (restricted_lnB > 3) (restricted_collect_v1.py side_changes)', sign_changes='(lnB > 0) != (restricted_lnB > 0)',
                                rho_th=list(TH), complete='both runs of the comparison have a usable line and a usable prior file'),
               inputs=dict(selection=os.path.abspath(sel_path), selection_sha256=sel_sha, selection_created=S.get('created'), selection_driver_sha256=S.get('driver_sha256'),
                           table_IV_collector=S.get('collector'), table_IV_collector_sha256=S.get('collector_sha256'), sim_dirs=S.get('sim_dirs'),
                           lines=lfiles, priors=qinfo, prior_seed=PRIOR_SEED, npri=NPRI, tolerance=TOL),
               counts=dict(runs_selected=len(runs), runs_v14b=sum(r.get('era') == 'v14b' for r in runs.values()), runs_v15=sum(r.get('era') == 'v15' for r in runs.values()),
                           runs_usable=sum(x['usable'] for x in RUNS.values()), runs_without_usable_line=sum(x['line'] is None for x in RUNS.values()),
                           runs_without_usable_prior=sum(x['prior'] is None for x in RUNS.values()), runs_prior_from_same_run=sum(bool(x['prior'] and x['prior']['from_same_run']) for x in RUNS.values()),
                           comparisons=len(COMP), comparisons_complete=n_c, comparisons_incomplete=len(COMP) - n_c,
                           undefined_values={t: sum(1 for e in COMP if e['complete'] and e['th'][t]['undefined']) for t in TH},
                           lines_read=len(L), lines_used=sum(1 for x in RUNS.values() if x['line']), lines_not_used=len(not_used),
                           lines_superseded=sum(1 for x in not_used if x['reason'].startswith('superseded')), priors_read=len(Q), prior_files_used=len(used_prior_paths)),
               complete=bool(COMP) and n_c == len(COMP) and (expect_runs is None or len(runs) == expect_runs),
               expected_runs=expect_runs, runs=[RUNS[k] for k in sorted(RUNS)], comparisons=COMP, lines_not_used=not_used)
    if expect_runs is not None and len(runs) != expect_runs:
        out['expected_runs_note'] = 'the selection holds %d runs, %d expected: not complete' % (len(runs), expect_runs)
    return out


def write_summary(out, outdir):
    os.makedirs(outdir, exist_ok=True); p = os.path.join(outdir, 'restricted_prior_decision_map.json')
    with open(p, 'x') as f:
        json.dump(out, f, indent=1)
    return p


def show(out):
    c = out['counts']
    print('Table IV restricted prior: %d selected runs (v14b %d, v15 %d), %d usable (line and prior); comparisons %d complete of %d; lines read %d, used %d, not used %d (superseded %d)'
          % (c['runs_selected'], c['runs_v14b'], c['runs_v15'], c['runs_usable'], c['comparisons_complete'], c['comparisons'], c['lines_read'], c['lines_used'], c['lines_not_used'], c['lines_superseded']), flush=True)
    for e in out['comparisons']:
        if not e['complete']:
            print('  INCOMPLETE %-40s %s' % (e['id'], ' | '.join(e['missing'])[:300]), flush=True); continue
        f = lambda t, k: ('%+.3f' % e['th'][t][k]) if e['th'][t][k] is not None else 'undef'
        print('  %-40s lnB %+8.3f +- %.3f | Delta6 %s +- %s -> %s | Delta7 %s | Delta8 %s%s'
              % (e['id'], e['lnB'], e['lnB_err'], f('6', 'delta'), ('%.3f' % e['th']['6']['delta_err']) if e['th']['6']['delta_err'] is not None else 'undef',
                 f('6', 'restricted_lnB'), f('7', 'delta'), f('8', 'delta'), '  SIDE OF 3 CHANGES at %s' % [t for t in TH if e['th'][t]['side_of_3_changes']] if any(e['th'][t]['side_of_3_changes'] for t in TH) else ''), flush=True)
    print('COMPLETE: %s' % out['complete'], flush=True)


def selftest(scratch):
    import tempfile, shutil
    os.makedirs(scratch, exist_ok=True); d = tempfile.mkdtemp(prefix='t4col_selftest_', dir=scratch); fails = []

    def chk(ok, msg):
        print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
        if not ok:
            fails.append(msg)
    sk = setup_key_fn()
    V14, V15 = '8511c8b70ec83000d630c329fc98bc5a82f867100a8197e49722bb1d3f53519e', '318d35dff277bbaa7eec1da9a6fc1c63e0ff17c2f6d1f44bcbbaf67065c59a4e'
    POST_NEW, POST_OLD = 'd933f3a94b8a8bb87cb42c12c04eea66f7764f04480c269e8ec4725ee1e94ad1', 'a199dcefda4f29db3ee2ff3e62f94e817a856ebac2baa3947f9b15f63522343b'
    PRI_NEW, PRI_OLD = 'e72a12cf9f38cfeee0272aad2eb295fca46edbc2088898d63f8c9e13e05c092e', '2d0820212ae83a9816c05cf703abdef33afb163ccfc19d00dd552f3346f8cf18'
    rng = np.random.default_rng(11); runsd = os.path.join(d, 'runs'); os.makedirs(runsd)
    spec = [('nsA', 'NS', 'NSlow', 1393, V15, -20.0), ('nsB', 'NS', 'PBHlow', 1393, V14, -24.0), ('nsC', 'NS', 'NS', 1393, V14, -21.0),
            ('pbA', 'PBH', 'PBHlow', None, V14, -22.0), ('pbB', 'PBH', 'NSlow', None, V15, -26.5), ('soA', 'NS', 'NSlow', 914, V14, -19.0), ('soB', 'NS', 'PBHlow', 914, V14, -23.5)]
    RUNS = {}
    for name, inj, rec, draw, code, lnz in spec:
        g = {'GWSS_DPRIOR': '10,1000'}
        if draw is not None: g['GWSS_INJ_DRAW'] = str(draw)
        if rec == 'NSlow': g['GWSS_NSAMAX'] = '0.05'
        ident = dict(schema='x', argv=dict(m1=0.5, m2=0.3, injection=inj, recovery=('NS' if rec.startswith('NS') else 'PBHlow'), npool=4), gwss=g, inputs=dict(code_sha256=code))
        rid = hashlib.sha256(canon(ident).encode()).hexdigest()[:12]; lab = 'fast_%s_%s%s_v14_%s' % (inj, rec, ('_idraw%d' % draw) if draw else '', rid)
        rd = os.path.join(runsd, name); os.makedirs(rd); cp = os.path.join(rd, lab + '_config.json'); rp = os.path.join(rd, lab + '_result.json')
        json.dump(dict(run_id=rid, label=lab, identity=ident), open(cp, 'w')); json.dump(dict(label=lab, log_evidence=lnz, log_evidence_err=0.1, log_noise_evidence=-40.5, log_bayes_factor=lnz + 40.5), open(rp, 'w'))
        RUNS[name] = dict(run_id=rid, label=lab, dir=rd, config=cp, config_sha256=sha256(cp), result=rp, result_sha256=sha256(rp), code_sha256=code, era=('v15' if code == V15 else 'v14b'),
                          m1=0.5, m2=0.3, injection=inj, recovery=rec, eos_row=('median' if draw == 1393 else ('pct5' if draw == 914 else '-')), injected_draw=draw, noise_seed=None,
                          lnZ=float(lnz), lnZ_err=0.1, setup_key=sk(ident))

    def comp(cid, a, b, inj, row, rec, rden):
        A_, B_ = RUNS[a], RUNS[b]
        return dict(id=cid, pair='0.5+0.3', m1=0.5, m2=0.3, inj=inj, inj_row=row, rec=rec, rec_den=rden, draw=A_['injected_draw'], lnB=A_['lnZ'] - B_['lnZ'], err=math.hypot(0.1, 0.1),
                    missing=[], num_run_id=A_['run_id'], den_run_id=B_['run_id'])
    COMPS = [comp('c1', 'nsA', 'nsB', 'NS', 'median', 'NSlow[nuc]', 'PBHlow'), comp('c2', 'nsC', 'nsB', 'NS', 'median', 'NS[nuc]', 'PBHlow'),
             comp('c3', 'pbA', 'pbB', 'PBH', '-', 'PBHlow', 'NSlow[nuc]'), comp('c4', 'soA', 'soB', 'NS', 'pct5', 'NSlow[nuc]', 'PBHlow')]

    def write_sel(runs=None, comps=None, name='sel.json'):
        p = os.path.join(d, name); json.dump(dict(kind='restricted_t4_selection_v1', created='synthetic', runs=list((runs or RUNS).values()), comparisons=comps or COMPS), open(p, 'w')); return p
    FP = {n: {t: float(rng.uniform(0.3, 0.99)) for t in TH} for n in RUNS}

    def line(n, **kw):
        r = RUNS[n]; x = dict(kind='restricted_posterior_fraction_v2', run_id=r['run_id'], label=r['label'], result=r['result'], result_sha256=r['result_sha256'], config=r['config'],
                              config_sha256=r['config_sha256'], setup_key=r['setup_key'], injection=r['injection'], recovery=r['recovery'], m1=0.5, m2=0.3, noise_seed=None, check_ok=True,
                              check_max_absdiff=2e-4, lnZ=r['lnZ'], lnBF=r['lnZ'] + 40.5, log_noise_evidence=-40.5, pinned_code_sha256=r['code_sha256'],
                              code_sha256=(POST_NEW if r['era'] == 'v15' else POST_OLD), n_used=2000, th={t: dict(post_fraction=FP[n][t], post_ln_err=0.002) for t in TH})
        x.update(kw); return x

    def prior(n, pdir, scale=1.0, **kw):
        r = RUNS[n]; os.makedirs(pdir, exist_ok=True); c = rng.uniform(0, 0.02*scale, size=(3, NPRI)); base = 'prior_%s_%s_id%s_s7' % (r['injection'], r['recovery'], r['run_id'])
        np.savez_compressed(os.path.join(pdir, base + '.npz'), contrib=c, th=np.array([6.0, 7.0, 8.0]))
        x = dict(kind='restricted_prior_fraction_v1', run_id=r['run_id'], label=r['label'], setup_key=r['setup_key'], injection=r['injection'], recovery=r['recovery'], m1=0.5, m2=0.3,
                 seed=7, npri=NPRI, pinned_code_sha256=r['code_sha256'], code_sha256=(PRI_NEW if r['era'] == 'v15' else PRI_OLD), npz=base + '.npz',
                 th={t: dict(prior_fraction=float(c[k].mean()), ln_err=float(c[k].std(ddof=1)/np.sqrt(NPRI)/c[k].mean())) for k, t in enumerate(TH)})
        x.update(kw); json.dump(x, open(os.path.join(pdir, base + '.json'), 'w')); return x

    def lines_file(name, items):
        p = os.path.join(d, name); open(p, 'w').write(''.join(json.dumps(x) + '\n' for x in items)); return p
    PD = os.path.join(d, 'priors'); PRI = {n: prior(n, PD) for n in RUNS}
    base_lines = [line(n) for n in RUNS]
    sel = write_sel(); L0 = lines_file('lines_all.jsonl', base_lines)
    o = collect(sel, [L0], [PD], sk)
    e1 = [e for e in o['comparisons'] if e['id'] == 'c1'][0]
    hand = {t: (math.log(FP['nsA'][t]) - math.log(PRI['nsA']['th'][t]['prior_fraction'])) - (math.log(FP['nsB'][t]) - math.log(PRI['nsB']['th'][t]['prior_fraction'])) for t in TH}
    herr = {t: math.sqrt(0.002**2 + PRI['nsA']['th'][t]['ln_err']**2 + 0.002**2 + PRI['nsB']['th'][t]['ln_err']**2) for t in TH}
    chk(o['complete'] and all(abs(e1['th'][t]['delta'] - hand[t]) < 1e-12 and abs(e1['th'][t]['delta_err'] - herr[t]) < 1e-12 and abs(e1['th'][t]['restricted_lnB'] - (4.0 + hand[t])) < 1e-12
                              and abs(e1['th'][t]['restricted_err'] - math.hypot(math.hypot(0.1, 0.1), herr[t])) < 1e-12 for t in TH),
        'all inputs present: complete; Delta, its error, the restricted ln B and its error equal the hand computation (Delta6 %.6f, restricted %.6f)' % (hand['6'], 4.0 + hand['6']))
    e2 = [e for e in o['comparisons'] if e['id'] == 'c2'][0]
    chk(e2['complete'] and abs(e2['th']['6']['delta'] - ((math.log(FP['nsC']['6']) - math.log(PRI['nsC']['th']['6']['prior_fraction'])) - (math.log(FP['nsB']['6']) - math.log(PRI['nsB']['th']['6']['prior_fraction'])))) < 1e-12,
        'the shared PBHlow run enters both comparisons of its signal with the same values')
    chk(o['counts']['runs_usable'] == 7 and o['counts']['lines_used'] == 7 and o['counts']['prior_files_used'] == 7, 'counts: 7 runs usable, 7 lines and 7 prior files used')
    o = collect(sel, [L0], [PD], sk, expect_runs=8)
    chk(not o['complete'] and 'expected' in o.get('expected_runs_note', ''), 'a selection with another number of runs than expected is not complete')
    L1 = lines_file('lines_othersha.jsonl', [line(n) for n in RUNS if n != 'nsA'] + [line('nsA', result_sha256='0' * 64)])
    o = collect(sel, [L1], [PD], sk); e1 = [e for e in o['comparisons'] if e['id'] == 'c1'][0]
    chk(not o['complete'] and not e1['complete'] and any('another result' in x['reason'] for x in o['lines_not_used']) and 'no usable posterior-fraction line' in ' '.join(e1['missing']),
        'a line with the selected run ID but another result sha256 is not used; its comparison is incomplete')
    sup = line('soA', run_id='0123456789ab', label=RUNS['soA']['label'].replace(RUNS['soA']['run_id'], '0123456789ab'), result_sha256='1' * 64, config_sha256='2' * 64)
    L2 = lines_file('lines_superseded.jsonl', [line(n) for n in RUNS if n != 'soA'] + [sup])
    o = collect(sel, [L2], [PD], sk); e4 = [e for e in o['comparisons'] if e['id'] == 'c4'][0]
    chk(not e4['complete'] and any(x['reason'].startswith('superseded') and x['run_id'] == '0123456789ab' for x in o['lines_not_used']),
        'a v14b line of a superseded run of the same line is refused (listed superseded); the comparison stays incomplete')
    sup2 = dict(sup, th={t: dict(post_fraction=0.001, post_ln_err=0.5) for t in TH})
    L2b = lines_file('lines_superseded_and_selected.jsonl', [line(n) for n in RUNS] + [sup2])
    o = collect(sel, [L2b], [PD], sk); e4 = [e for e in o['comparisons'] if e['id'] == 'c4'][0]
    h4 = (math.log(FP['soA']['6']) - math.log(PRI['soA']['th']['6']['prior_fraction'])) - (math.log(FP['soB']['6']) - math.log(PRI['soB']['th']['6']['prior_fraction']))
    chk(e4['complete'] and abs(e4['th']['6']['delta'] - h4) < 1e-12, 'with the selected run\'s own line present, a superseded line of the same line is ignored')
    PD2 = os.path.join(d, 'priors_missing'); shutil.copytree(PD, PD2)
    for f in glob.glob(os.path.join(PD2, '*id%s_s7.*' % RUNS['pbB']['run_id'])): os.remove(f)
    o = collect(sel, [L0], [PD2], sk); e3 = [e for e in o['comparisons'] if e['id'] == 'c3'][0]
    chk(not o['complete'] and not e3['complete'] and 'no usable prior-fraction file' in ' '.join(e3['missing']) and o['counts']['comparisons_complete'] == 3,
        'a missing prior file marks its comparison incomplete; the other three stay complete')
    PD3 = os.path.join(d, 'priors_badnpz'); shutil.copytree(PD, PD3); j = glob.glob(os.path.join(PD3, '*id%s_s7.json' % RUNS['pbA']['run_id']))[0]; x = json.load(open(j))
    x['th']['6']['prior_fraction'] *= 1.001; json.dump(x, open(j, 'w'))
    o = collect(sel, [L0], [PD3], sk); e3 = [e for e in o['comparisons'] if e['id'] == 'c3'][0]
    chk(not e3['complete'] and '.npz mean' in ' '.join(e3['missing']), 'a prior file whose .npz does not give its stated fraction is not used')
    L3 = lines_file('lines_checkfail.jsonl', [line(n) for n in RUNS if n != 'pbA'] + [line('pbA', check_ok=False, check_max_absdiff=0.02)])
    o = collect(sel, [L3], [PD], sk); e3 = [e for e in o['comparisons'] if e['id'] == 'c3'][0]
    chk(not e3['complete'] and 'likelihood check not passed' in ' '.join(x['reason'] for x in o['lines_not_used']), 'a line with check_ok false is not used (comparison incomplete)')
    L4 = lines_file('lines_wrongcode.jsonl', [line(n) for n in RUNS if n != 'nsA'] + [line('nsA', pinned_code_sha256=V14)])
    o = collect(sel, [L4], [PD], sk)
    chk(not [e for e in o['comparisons'] if e['id'] == 'c1'][0]['complete'], 'a line rebuilt with another code than the run\'s is not used')
    o = collect(sel, [L0, lines_file('lines_copy.jsonl', base_lines)], [PD, PD], sk)
    chk(o['complete'] and all(x['line']['copies'] == 2 for x in o['runs']), 'identical copies of the lines and prior files (two sources) are accepted, one used')

    def refused(fn, msg, want):
        try:
            fn(); chk(False, msg + ' (not refused)')
        except Refused as e:
            chk(want in str(e), '%s -> REFUSED (%s)' % (msg, str(e)[:90]))
    refused(lambda: collect(sel, [L0, lines_file('lines_differ.jsonl', [line('nsA', th={t: dict(post_fraction=0.5, post_ln_err=0.002) for t in TH})])], [PD], sk),
            'two usable lines of one run that differ', 'two usable lines')
    PD4 = os.path.join(d, 'priors_dup'); prior('nsA', PD4, scale=2.0)
    refused(lambda: collect(sel, [L0], [PD, PD4], sk), 'two usable prior files of one setup that differ', 'two usable prior files')
    refused(lambda: collect(sel, [lines_file('lines_lnbf.jsonl', [line(n) for n in RUNS if n != 'nsB'] + [line('nsB', lnBF=RUNS['nsB']['lnZ'] + 40.5 + 1e-3)])], [PD], sk),
            'a line whose ln BF differs from its result file', 'tie-back failed')
    bad = [dict(c) for c in COMPS]; bad[0]['lnB'] += 2e-6
    refused(lambda: collect(write_sel(comps=bad, name='sel_badlnb.json'), [L0], [PD], sk), 'a selection whose ln B is not ln Z_A - ln Z_B', 'ln Z_A - ln Z_B')
    RUNS2 = {k: dict(v) for k, v in RUNS.items()}; RUNS2['pbB']['lnZ'] += 0.5; bad = [dict(c) for c in COMPS]; bad[2]['lnB'] = RUNS2['pbA']['lnZ'] - RUNS2['pbB']['lnZ']
    refused(lambda: collect(write_sel(runs=RUNS2, comps=bad, name='sel_badlnz.json'), [L0], [PD], sk), 'a selection whose ln Z differs from the result file', 'log_evidence')
    RUNS3 = {k: dict(v) for k, v in RUNS.items()}; RUNS3['soB']['result_sha256'] = '3' * 64
    refused(lambda: collect(write_sel(runs=RUNS3, name='sel_badsha.json'), [L0], [PD], sk), 'a selected result whose sha256 changed since the selection', 'changed since the selection')
    L5 = lines_file('lines_zero.jsonl', [line(n) for n in RUNS if n != 'pbB'] + [line('pbB', th={'6': dict(post_fraction=0.9, post_ln_err=0.002), '7': dict(post_fraction=0.6, post_ln_err=0.004),
                                                                                                   '8': dict(post_fraction=0.0, post_ln_err=None)})])
    o = collect(sel, [L5], [PD], sk); e3 = [e for e in o['comparisons'] if e['id'] == 'c3'][0]
    chk(e3['complete'] and e3['th']['8']['restricted_lnB'] is None and 'posterior fraction 0' in e3['th']['8']['undefined'] and e3['th']['6']['restricted_lnB'] is not None
        and o['counts']['undefined_values']['8'] == 1, 'a posterior fraction 0 leaves rho_th 8 undefined (null) and rho_th 6, 7 defined')
    od = os.path.join(d, 'out'); p = write_summary(collect(sel, [L0], [PD], sk), od)
    try:
        write_summary(collect(sel, [L0], [PD], sk), od); chk(False, 'second summary refused')
    except FileExistsError:
        chk(os.path.isfile(p), 'the summary is written once (mode x); a second write into the same folder is refused')
    print('SELFTEST %s: %d failure(s); files in %s' % ('ALL PASS' if not fails else 'FAILED', len(fails), d), flush=True)
    return 1 if fails else 0


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == 'selftest':
        return selftest(sys.argv[2] if len(sys.argv) > 2 else '.')
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--selection', required=True); ap.add_argument('--lines', nargs='+', required=True); ap.add_argument('--priors', nargs='+', required=True)
    ap.add_argument('--outdir', required=True); ap.add_argument('--expect-runs', type=int, default=122)
    A = ap.parse_args()
    try:
        out = collect(A.selection, A.lines, A.priors, setup_key_fn(), expect_runs=A.expect_runs)
    except Refused as e:
        print('REFUSED: %s' % e, flush=True); return 2
    show(out); p = write_summary(out, A.outdir)
    print('summary written: %s (sha256 %s)' % (p, sha256(p)), flush=True)
    return 0 if out['complete'] else 3


if __name__ == '__main__':
    sys.exit(main())
