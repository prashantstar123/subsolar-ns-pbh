"""Restricted-prior column of Table V, run by run: matches each counted realisation with its restricted value and writes the summary read by the collector.
Usage: python -I -B restricted_prior_table5.py --collector-out OUT.json --lines L.jsonl [L2.jsonl ...] --priors DIR --outdir DIR [--prior-seed 7]
       python -I -B restricted_prior_table5.py empty FILE.json     (an empty summary for the collector's first run; no restricted values)
       python -I -B restricted_prior_table5.py selftest SCRATCH          (synthetic files only; SCRATCH must not exist)
       python -I -B restricted_prior_table5.py selftest-e2e SCRATCH      (synthetic collection: the real collector before and after this tool)
"""
import sys, os, json, math, glob, hashlib, argparse, datetime, importlib.util, subprocess
sys.dont_write_bytecode = True
R = 'ANALYSIS_ROOT/analysis/'
CODES = R + 'codes/'
PIN = dict(v3=(CODES + 'restricted/restricted_noisemap_collect_v3.py', '0bb110d32d4aee4cf47b802114e7b87779b1e86336e8e27c6125a7f4d9cd33ed'),
           collector=(CODES + 'collector/collect_results_for_restricted_prior.py', '3071a89501f09fb41b41fcf269d108cc2d4455dd44dd27099ae82a86cefdd27d'),
           post=(CODES + 'restricted/restricted_prior_lines_noise_maps.py', 'ad5c2f351793bfdebb71426ceb5e3f11b5a6c32d85260ab1c6a3a5b7f2652c91'),
           collector19=(CODES + 'collector/collect_results.py', '8f42c4e98536ca0f0cbab0c1b2ab285a9a17d250cbe18c85f327de98292f800f'),
           prior=(CODES + 'restricted/restricted_prior_reweight_noise_maps.py', 'db6e1939d30080aa9cee4c876efed955ce96aa01a8482032ac9a640d1e2ed7b3'),
           synth=(CODES + 'collector/tests/test_synthetic_v4.py', '23322f16e8d399885dde251ff47ab756d12da8bb5e9185deaff665516d80c8cf'))
REG = (R + 'work/multibanded_repeat/multibanded_replacement.json', 'c97ebefbbd2d63fb6d12d60620c2915dde6fb4f1e10ccded55450c3d8011becb')
V16RB = '7a54eb849939da54939b5920eaed18e3b9f7efe6e3bfb12854ddb43513765e6b'
V15 = '318d35dff277bbaa7eec1da9a6fc1c63e0ff17c2f6d1f44bcbbaf67065c59a4e'
SNR_CLASS = 'MBGravitationalWaveTransient'
FAILED_RUNS = ('72ffc16b0f82',)
OWN_CLASS = {'RB': 'RelativeBinningGravitationalWaveTransient', 'MB': 'MBGravitationalWaveTransient'}
REC_OLD = {'NSlow': 'NSlow[nuc]', 'NS': 'NS[nuc]', 'PBHlow': 'PBHlow'}
TH = ('6', '7', '8')
HYPS = {'NS': ('NSlow', 'PBHlow'), 'PBH': ('PBHlow', 'NSlow')}
TOL = 1e-5
OUTNAME = 'restricted_prior_table5.json'
LINE_SAME = ('run_id', 'label', 'result_sha256', 'setup_key', 'injection', 'recovery', 'm1', 'm2', 'noise_seed', 'lnZ', 'lnZ_err', 'lnBF', 'log_noise_evidence',
             'check_ok', 'code_sha256', 'pinned_code_sha256', 'config_sha256')
SETUP_FREE = (('argv', 'npool'), ('gwss', 'GWSS_NOISE_SEED'), ('gwss', 'GWSS_SAMPLER_SEED'))
CODE_FREE = (('inputs', 'code_sha256'), ('gwss', 'GWSS_LIKELIHOOD'), ('gwss', 'GWSS_RB_EPSILON'), ('gwss', 'GWSS_RB_FIDUCIAL_RULE'))


class Refused(Exception):
    pass


_SHA = {}


def sha256(p):
    st = os.stat(p); key = (os.path.realpath(p), st.st_size, st.st_mtime_ns)
    if key not in _SHA:
        h = hashlib.sha256()
        with open(p, 'rb') as f:
            for b in iter(lambda: f.read(1 << 22), b''):
                h.update(b)
        _SHA[key] = h.hexdigest()
    return _SHA[key]


_MODS = {}


def mod(name):
    if name not in _MODS:
        path, want = PIN[name]
        if not os.path.isfile(path):
            raise Refused('%s does not exist' % path)
        got = sha256(path)
        if got != want:
            raise Refused('%s has sha256 %s, pinned %s' % (path, got, want))
        spec = importlib.util.spec_from_file_location('byrun_' + name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        _MODS[name] = m
    return _MODS[name]


_CE = []


def ce():
    if not _CE:
        _CE.append(mod('collector').load_ce())
    return _CE[0]


def r6(x):
    return round(float(x), 6)


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def read_collector_out(path):
    try:
        T = json.load(open(path))
    except (OSError, ValueError) as e:
        raise Refused('collector output %s unreadable (%s)' % (path, e))
    if not isinstance(T, dict) or not isinstance(T.get('noise_maps'), list) or not isinstance(T.get('runs'), list):
        raise Refused('%s is not a Table V collector output (needs the lists noise_maps and runs)' % path)
    st = (T.get('noise_maps_rb') or {}).get('status')
    if st != 'built':
        raise Refused('%s: Table V was not built by the collector (status %r): there are no counted realisations to follow' % (path, st))
    if not T['noise_maps']:
        raise Refused('%s: no Table V rows' % path)
    return T


def line_signature(d):
    th = d.get('th') if isinstance(d.get('th'), dict) else {}
    return json.dumps([d.get(k) for k in LINE_SAME] + [[(th.get(t) or {}).get('post_fraction') if isinstance(th.get(t), dict) else None for t in TH]], default=repr)


def index_lines(paths):
    idx, n, skipped = {}, 0, []
    for p in paths:
        raw_all = open(p).read().split('\n')
        last = len(raw_all) - 1
        for k, raw in enumerate(raw_all, 1):
            if not raw.strip():
                continue
            try:
                d = json.loads(raw)
            except ValueError as e:
                if k - 1 == last:
                    skipped.append('%s:%d' % (p, k)); continue
                raise Refused('%s line %d: not JSON (%s)' % (p, k, e))
            if not isinstance(d, dict) or not isinstance(d.get('run_id'), str) or not d['run_id']:
                raise Refused('%s line %d: not a posterior line with a run ID' % (p, k))
            idx.setdefault(d['run_id'], []).append((d, '%s:%d' % (p, k))); n += 1
    dup = {rid: [w for d, w in L] for rid, L in idx.items() if len(L) > 1}
    if dup:
        raise Refused('%d run ID(s) with more than one posterior line (v2: exactly one line per run ID, even when the lines agree): %s'
                      % (len(dup), '; '.join('%s at %s' % (rid, ws) for rid, ws in sorted(dup.items())[:4])))
    return idx, n, skipped


def load_prior_files(pdir, seed):
    if not os.path.isdir(pdir):
        raise Refused('prior folder %s does not exist' % pdir)
    Q = {}
    for p in sorted(glob.glob(os.path.join(pdir, 'prior_*_s%d.json' % seed))):
        try:
            d = json.load(open(p))
        except ValueError as e:
            raise Refused('prior file %s: not JSON (%s)' % (p, e))
        if not isinstance(d, dict) or not all(k in d for k in ('injection', 'recovery', 'm1', 'm2', 'setup_key', 'th')):
            raise Refused('prior file %s lacks injection / recovery / m1 / m2 / setup_key / th' % p)
        d['_path'] = p
        Q.setdefault((d['injection'], d['recovery'], r6(d['m1']), r6(d['m2'])), []).append(d)
    return Q


def load_registration(path, want_sha, base):
    if not os.path.isfile(path):
        raise Refused('replacement record %s does not exist' % path)
    got = sha256(path)
    if got != want_sha:
        raise Refused('replacement record %s has sha256 %s, pinned %s' % (path, got, want_sha))
    g = json.load(open(path)); f, p, rep = g['replaces_failed_run'], g['partner_run'], g['repeat']
    if not f['result'].endswith('_result.json'):
        raise Refused('replacement record: the failed run\'s result path does not end with _result.json')
    cfg = os.path.join(base, f['result'][:-len('_result.json')] + '_config.json')
    if not os.path.isfile(cfg) or sha256(cfg) != f['config_sha256']:
        raise Refused('replacement record: the failed run\'s config %s is missing or its sha256 differs from the expected %s' % (cfg, f['config_sha256']))
    cj = json.load(open(cfg)); I = cj['identity']; a = I['argv']
    if cj.get('run_id') != f['run_id']:
        raise Refused('replacement record: the failed run\'s config names run %s, the replacement record %s' % (cj.get('run_id'), f['run_id']))
    seed = I['gwss'].get('GWSS_NOISE_SEED')
    key = (r6(a['m1']), r6(a['m2']), a['injection'], mod('prior').rec_name(I), int(seed) if seed is not None else None)
    return dict(path=path, sha256=got, failed_run_id=f['run_id'], failed_config=cfg, failed_key=key, partner_run_id=p['run_id'], partner_result_sha256=p['result_sha256'],
                run_id=rep['run_id'], label=rep['label'], code=rep['code'], code_sha256=rep['code_sha256'], data_key=rep['data_key'], prior_key=rep['prior_key'])


def table_v_runs(T):
    sel = {}
    for x in T['runs']:
        if not isinstance(x, dict) or x.get('kind') != 'simulation' or not str(x.get('used_in') or '').startswith('Table V'):
            continue
        sel.setdefault((r6(x['m1']), r6(x['m2']), x['injection'], x['recovery'], x['noise_seed']), []).append(x)
    return sel


def pick(sel, key, what):
    L = sel.get(key, [])
    if len(L) != 1:
        raise Refused('%s: the collector output marks %d runs as used in Table V (%s); exactly one is needed' % (what, len(L), [x.get('run_id') for x in L]))
    x = L[0]
    if x.get('validity') != 'valid' or not x.get('result') or not x.get('run_id') or not x.get('label'):
        raise Refused('%s: the selected run %s is not a valid finished run in the collector output (validity %r, result %r)' % (what, x.get('run_id'), x.get('validity'), x.get('result')))
    return x


def result_sha(x, what):
    if not os.path.isfile(x['result']):
        raise Refused('%s: the result file the collector names does not exist: %s' % (what, x['result']))
    s = sha256(x['result'])
    if x.get('result_sha256') is not None and x['result_sha256'] != s:
        raise Refused('%s: result %s changed since the collection (collector sha256 %s, file now %s)' % (what, x['result'], x['result_sha256'], s))
    return s


def match_line(idx, x, sha, what):
    L = idx.get(x['run_id'], [])
    if not L:
        return None, None
    other = [w for d, w in L if d.get('result_sha256') != sha]
    if other:
        raise Refused('%s: posterior line(s) %s of the selected run %s were made from another result (line sha256 %s, the collector\'s result %s)'
                      % (what, other, x['run_id'], sorted({str(d.get('result_sha256'))[:16] for d, w in L}), sha[:16]))
    if len({line_signature(d) for d, w in L}) > 1:
        raise Refused('%s: %d posterior lines of the selected run %s disagree (%s)' % (what, len(L), x['run_id'], [w for d, w in L]))
    d, w = L[0]
    if d.get('check_ok') is not True:
        raise Refused('%s: the posterior line %s of the selected run %s failed its likelihood check (check_ok %r, max |diff| %s)'
                      % (what, w, x['run_id'], d.get('check_ok'), d.get('check_max_absdiff')))
    return d, w


def check_line(d, w, x, m1, m2, sig, h, s, what):
    why = []
    if d.get('code_sha256') != PIN['post'][1] or d.get('prior_code_sha256') != PIN['prior'][1]:
        why.append('not written by restricted_prior_lines_noise_maps.py with restricted_prior_reweight_noise_maps.py (code sha256 %s, prior code %s)'
                   % (str(d.get('code_sha256'))[:16], str(d.get('prior_code_sha256'))[:16]))
    if d.get('snr_likelihood') != SNR_CLASS:
        why.append('SNR of the cut from %r, not the multibanded likelihood (%s)' % (d.get('snr_likelihood'), SNR_CLASS))
    if d.get('weight_likelihood') != OWN_CLASS.get(x.get('likelihood')):
        why.append('distance weights from %r, the selected run\'s own likelihood is %r' % (d.get('weight_likelihood'), OWN_CLASS.get(x.get('likelihood'))))
    if d.get('pinned_code_sha256') != x.get('code_sha256'):
        why.append('made with run code %s, the run\'s code is %s' % (str(d.get('pinned_code_sha256'))[:16], str(x.get('code_sha256'))[:16]))
    if d.get('label') != x['label']:
        why.append('label %r, the collector\'s run %r' % (d.get('label'), x['label']))
    if d.get('injection') != sig or d.get('recovery') != h or d.get('noise_seed') != s or not finite(d.get('m1')) or not finite(d.get('m2')) or r6(d['m1']) != r6(m1) or r6(d['m2']) != r6(m2):
        why.append('configuration %s %s %s+%s seed %s, the row needs %s %s %s+%s seed %s' % (d.get('injection'), d.get('recovery'), d.get('m1'), d.get('m2'), d.get('noise_seed'), sig, h, m1, m2, s))
    if x.get('lnZ') is not None and d.get('lnZ') != x['lnZ']:
        why.append('ln Z %r, the collector read %r from the result' % (d.get('lnZ'), x['lnZ']))
    if not isinstance(d.get('th'), dict) or any(not isinstance(d['th'].get(t), dict) or not finite(d['th'][t].get('post_fraction')) for t in TH):
        why.append('posterior fractions missing or not numbers')
    for f in ('lnBF', 'log_noise_evidence'):
        if not finite(d.get(f)):
            why.append('%s not a number' % f)
    if why:
        raise Refused('%s: posterior line %s of the selected run %s: %s' % (what, w, x['run_id'], '; '.join(why)))


def choose_prior(Q, key, zline, zx, what):
    cands = Q.get(key, [])
    if zline is None:
        return None, 'no prior file: the selected zero-noise run has no posterior line'
    same = [q for q in cands if q.get('setup_key') == zline.get('setup_key')]
    if len(same) > 1:
        same = [q for q in same if q.get('run_id') == zx['run_id']]
        if len(same) != 1:
            raise Refused('%s: two prior files for %s with setup_key %s (%s)' % (what, key, zline.get('setup_key'), [q['_path'] for q in cands]))
    if not same:
        if cands:
            raise Refused('%s: prior file(s) %s have setup_key %s, the selected zero-noise run %s has %s: another prior or setup'
                          % (what, [os.path.basename(q['_path']) for q in cands], sorted({q.get('setup_key') for q in cands}), zx['run_id'], zline.get('setup_key')))
        return None, 'prior file missing for %s' % (key,)
    q = same[0]
    if q.get('code_sha256') != PIN['prior'][1] or q.get('pinned_code_sha256') != zx.get('code_sha256') or q.get('kind') != 'restricted_prior_fraction_v1':
        raise Refused('%s: prior file %s not written by restricted_prior_reweight_noise_maps.py for the zero-noise run\'s code (kind %r, code %s, run code %s)'
                      % (what, q['_path'], q.get('kind'), str(q.get('code_sha256'))[:16], str(q.get('pinned_code_sha256'))[:16]))
    if q.get('snr_likelihood') != SNR_CLASS:
        raise Refused('%s: prior file %s takes the SNR of the cut from %r, not the multibanded likelihood (%s)' % (what, q['_path'], q.get('snr_likelihood'), SNR_CLASS))
    if any(not isinstance(q['th'].get(t), dict) or not finite(q['th'][t].get('prior_fraction')) for t in TH):
        raise Refused('%s: prior file %s lacks a prior fraction at a threshold' % (what, q['_path']))
    return q, ('made from the selected zero-noise run %s' % zx['run_id']) if q.get('run_id') == zx['run_id'] else ('made from run %s of the same setup' % q.get('run_id'))


def identity_diff(a, b):
    a, b = json.loads(json.dumps(a)), json.loads(json.dumps(b))
    for y in (a, b):
        for sec, k in SETUP_FREE + CODE_FREE:
            if isinstance(y.get(sec), dict):
                y[sec].pop(k, None)

    def flat(y, p=''):
        if isinstance(y, dict):
            return {kk: vv for k, v in y.items() for kk, vv in flat(v, p + '.' + str(k) if p else str(k)).items()}
        return {p: y}
    fa, fb = flat(a), flat(b)
    return ['%s: %r vs %r' % (k, fa.get(k), fb.get(k)) for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)]


def check_replacement(x, d, q, partner, partner_sha, key, reg, what):
    C, CE = mod('collector'), ce(); why = []
    if x.get('run_id') != reg['run_id'] or x.get('label') != reg['label']:
        why.append('run %s (%s) is not the designated repeat %s' % (x.get('run_id'), x.get('label'), reg['run_id']))
    if x.get('code_sha256') != reg['code_sha256'] or (x.get('code') is not None and x['code'] != reg['code']):
        why.append('code %s / %s, expected %s / %s' % (x.get('code'), str(x.get('code_sha256'))[:16], reg['code'], reg['code_sha256'][:16]))
    if key != reg['failed_key']:
        why.append('used for %s, but the replacement record replaces run %s of %s' % (key, reg['failed_run_id'], reg['failed_key']))
    if partner['run_id'] != reg['partner_run_id'] or partner_sha != reg['partner_result_sha256']:
        why.append('the other hypothesis of this realisation is run %s (result %s), the designated partner is %s (%s)'
                   % (partner['run_id'], partner_sha[:16], reg['partner_run_id'], reg['partner_result_sha256'][:16]))
    if d is not None:
        cfg = d.get('config')
        if not cfg or not os.path.isfile(cfg) or sha256(cfg) != d.get('config_sha256'):
            why.append('the line\'s config %s is missing or changed' % cfg)
        else:
            cj = json.load(open(cfg)); I = cj.get('identity') or {}
            dk, pk = C.sim_keys_of(I, CE)
            if cj.get('run_id') != reg['run_id'] or (I.get('inputs') or {}).get('code_sha256') != reg['code_sha256']:
                why.append('the line\'s config names run %s, code %s' % (cj.get('run_id'), str((I.get('inputs') or {}).get('code_sha256'))[:16]))
            if dk != reg['data_key']:
                why.append('data key %s, expected %s (not the same data)' % (dk, reg['data_key']))
            if q is None:
                why.append('the row has no prior file for this signal, masses and hypothesis')
            else:
                qc = q.get('config')
                if (q.get('injection'), q.get('recovery'), r6(q['m1']), r6(q['m2'])) != (key[2], key[3], key[0], key[1]):
                    why.append('the prior file %s is for %s %s %s+%s, the repeat for %s %s %s+%s' % (os.path.basename(q['_path']), q.get('injection'), q.get('recovery'), q['m1'], q['m2'],
                                                                                                    key[2], key[3], key[0], key[1]))
                if not qc or not os.path.isfile(qc) or sha256(qc) != q.get('config_sha256'):
                    why.append('the config %s of the prior file\'s zero-noise run is missing or changed' % qc)
                else:
                    QI = json.load(open(qc)).get('identity') or {}
                    diff = identity_diff(I, QI)
                    if diff:
                        why.append('the prior file %s was made from a run whose full physical setup differs from the repeat\'s (all identity fields except npool, '
                                   'the seeds, the code sha256 and the relative-binning settings): %s' % (os.path.basename(q['_path']), diff[:6]))
    if why:
        raise Refused('%s: designated multibanded replacement not accepted: %s' % (what, '; '.join(why)))


def selected_runs_check(e, X, shas, counted, num, den, what):
    sr = e.get('selected_runs')
    if sr is None:
        return 'absent (collector output without selected_runs)'
    want = {('noise_free', h): (X[(h, None)]['run_id'], shas[(h, None)], None) for h in (num, den)}
    want.update({(str(s), h): (X[(h, s)]['run_id'], shas[(h, s)], X[(h, s)].get('likelihood')) for s in counted for h in (num, den)})
    have, bad = {}, []
    try:
        for h in (num, den):
            v = sr['noise_free'][REC_OLD[h]]; have[('noise_free', h)] = (v['run_id'], v['result_sha256'], None)
        for s_, byh in sr['realisations'].items():
            for h in (num, den):
                v = byh[REC_OLD[h]]; have[(str(s_), h)] = (v['run_id'], v['result_sha256'], v.get('likelihood'))
    except (KeyError, TypeError, AttributeError) as ex:
        raise Refused('%s: malformed selected_runs in the collector output (%s: %s)' % (what, type(ex).__name__, ex))
    for k, (rid, sh, lk) in sorted(want.items(), key=str):
        g = have.get(k)
        if g is None:
            bad.append('%s %s: no entry' % k); continue
        if g[0] != rid:
            bad.append('%s %s: run ID %s, the runs lines give %s' % (k[0], k[1], g[0], rid))
        if g[1] != sh:
            bad.append('%s %s: result sha256 %s, the runs lines and the result file give %s' % (k[0], k[1], str(g[1])[:16], sh[:16]))
        if lk is not None and g[2] != lk:
            bad.append('%s %s: likelihood %r, the runs lines give %r' % (k[0], k[1], g[2], lk))
    extra = sorted((k for k in have if k not in want), key=str)
    if extra:
        bad.append('entries for realisations that do not count: %s' % extra)
    if bad:
        raise Refused('%s: selected_runs of the collector output disagree with its runs lines: %s' % (what, '; '.join(bad[:6])))
    return 'agrees (%d runs: the zero-noise pair and %d counted realisation(s))' % (len(want), len(counted))


def empty_row(m1, m2, sig, note):
    num, den = HYPS[sig]
    return dict(pair='%.1f + %.1f' % (m1, m2), m1=m1, m2=m2, signal=sig, num=num, den=den, seeds_expected=[], seeds_used=[], missing_seeds=[],
                undefined_seeds={t: [] for t in TH}, lnB=[], delta={t: [] for t in TH}, prior_files=[None, None], prior_fraction={num: None, den: None}, note=note,
                complete=False, th={t: dict(n=None, mean_delta=None, err_mean=None, median=None, min=None, max=None, n_strong_restricted=None, n_strong_both=None,
                                            n_strong_full=None, noise_free_delta=None, missing_seeds=[], undefined_seeds=[], complete=False, partial=None, note=note) for t in TH})


def build(T, idx, Q, reg_loader):
    V3 = mod('v3'); sel = table_v_runs(T); rows, used_ids, replacements, prior_used = [], set(), [], {}
    for e in T['noise_maps']:
        m1, m2, sig = float(e['m1']), float(e['m2']), e['signal']
        if sig not in HYPS:
            raise Refused('Table V row with signal %r' % sig)
        num, den = HYPS[sig]; what = 'Table V row %s %s signal' % (str(e.get('pair')).replace(' ', ''), sig)
        if str(e.get('pair')).replace(' ', '') != ('%.1f + %.1f' % (m1, m2)).replace(' ', ''):
            raise Refused('%s: pair label differs from the masses %s, %s' % (what, m1, m2))
        counted = [int(s) for s in e['seeds']]
        if e.get('n_counted') != len(counted) or len(set(counted)) != len(counted):
            raise Refused('%s: n_counted %r and the counted realisations %s disagree' % (what, e.get('n_counted'), counted))
        zl = e.get('noise_free_runs')
        if not (isinstance(zl, list) and len(zl) == 2):
            raise Refused('%s: noise_free_runs %r is not the pair of zero-noise labels' % (what, zl))
        km = (r6(m1), r6(m2))
        X = {}
        for h, lab in zip((num, den), zl):
            X[(h, None)] = pick(sel, km + (sig, h, None), '%s, zero noise, %s hypothesis' % (what, h))
            if X[(h, None)]['label'] != lab:
                raise Refused('%s: the zero-noise run marked as used is %s, the row names %s' % (what, X[(h, None)]['label'], lab))
        for s in counted:
            for h in (num, den):
                X[(h, s)] = pick(sel, km + (sig, h, s), '%s, realisation %d, %s hypothesis' % (what, s, h))
        for (h, s), x in X.items():
            if x['run_id'] in FAILED_RUNS:
                raise Refused('%s: the collector output selects the failed relative-binning run %s (%s, %s hypothesis); it is never admitted'
                              % (what, x['run_id'], 'zero noise' if s is None else 'realisation %d' % s, h))
            if x.get('likelihood') == 'RB' and x.get('code_sha256') != V16RB:
                raise Refused('%s: relative-binning run %s with code %s' % (what, x['run_id'], str(x.get('code_sha256'))[:16]))
            if x.get('likelihood') != 'RB' and s is None:
                raise Refused('%s: zero-noise run %s is not a relative-binning run (likelihood %r)' % (what, x['run_id'], x.get('likelihood')))
        lines, rec, shas = {}, {}, {}
        for (h, s), x in X.items():
            w_ = '%s, %s, %s hypothesis' % (what, 'zero noise' if s is None else 'realisation %d' % s, h)
            shas[(h, s)] = result_sha(x, w_)
            d, w = match_line(idx, x, shas[(h, s)], w_)
            if d is not None:
                check_line(d, w, x, m1, m2, sig, h, s, w_); used_ids.add(x['run_id'])
            lines[(h, s)] = d
            rec[(h, s)] = dict(run_id=x['run_id'], label=x['label'], likelihood=x.get('likelihood'), code=x.get('code'), used_in=x.get('used_in'), result=x['result'],
                               result_sha256=shas[(h, s)], result_sha256_from=('collector output' if x.get('result_sha256') else 'file named by the collector'), line=w)
        srcheck = selected_runs_check(e, X, shas, counted, num, den, what)
        q, qhow = {}, {}
        for h in (num, den):
            q[h], qhow[h] = choose_prior(Q, (sig, h) + km, lines[(h, None)], X[(h, None)], '%s, %s hypothesis' % (what, h))
            if q[h] is not None:
                prior_used[q[h]['_path']] = sha256(q[h]['_path'])
        repl = None
        for (h, s), x in sorted(X.items(), key=lambda kv: (kv[0][1] is not None, kv[0][1] or 0, kv[0][0])):
            if x.get('likelihood') == 'RB':
                continue
            reg = reg_loader(); other = den if h == num else num
            check_replacement(x, lines[(h, s)], q[h], X[(other, s)], shas[(other, s)], km + (sig, h, s), reg, '%s, realisation %d, %s hypothesis' % (what, s, h))
            if replacements or repl is not None:
                raise Refused('%s: the designated multibanded run %s is used a second time (only one designated replacement exists)' % (what, x['run_id']))
            repl = dict(run_id=x['run_id'], label=x['label'], seed=s, hypothesis=h, replaces=reg['failed_run_id'], replacement_record=reg['path'], replacement_record_sha256=reg['sha256'],
                        data_key=reg['data_key'], prior_file=(q[h]['_path'] if q[h] else None), prior_rule='v2: the row\'s prior file of this signal, masses and hypothesis, '
                        'made from a run with the repeat\'s full physical setup', line_present=lines[(h, s)] is not None)
            if lines[(h, s)] is not None and q[h] is not None:
                d2 = dict(lines[(h, s)]); repl['line_setup_key'] = d2['setup_key']; d2['setup_key'] = q[h]['setup_key']; repl['setup_key_used'] = q[h]['setup_key']
                lines[(h, s)] = d2
        if repl:
            replacements.append(repl)
        if not counted:
            row = empty_row(m1, m2, sig, 'no realisation counts in this Table V row')
        else:
            L = {(sig, h) + km + (s,): [d] for (h, s), d in lines.items() if d is not None}
            QQ = {(sig, h) + km: q[h] for h in (num, den) if q[h] is not None}
            try:
                out = V3.collect(L, QQ, pairs=[(m1, m2)], expected_seeds=counted)
            except V3.Refused as ex:
                raise Refused('%s: %s' % (what, ex))
            row = [r for r in out if r['signal'] == sig][0]
        if str(row['pair']).replace(' ', '') != str(e['pair']).replace(' ', ''):
            raise Refused('%s: summary row pair %r' % (what, row['pair']))
        vals = e.get('values') or []
        pos = {s: i for i, s in enumerate(counted)}
        for s, v in zip(row['seeds_used'], row['lnB']):
            if pos.get(s) is None or pos[s] >= len(vals) or not finite(vals[pos[s]]) or abs(v - vals[pos[s]]) > TOL:
                raise Refused('%s, realisation %s: ln B from the lines %r differs from the collector\'s %r (beyond %g)' % (what, s, v, vals[pos[s]] if pos.get(s) is not None and pos[s] < len(vals) else None, TOL))
        if row.get('noise_free_lnB') is not None and (not finite(e.get('noise_free')) or abs(row['noise_free_lnB'] - e['noise_free']) > TOL):
            raise Refused('%s: zero-noise ln B from the lines %r differs from the collector\'s %r' % (what, row['noise_free_lnB'], e.get('noise_free')))
        row['byrun'] = dict(builder='restricted_prior_table5.py', counted_seeds=counted, n_counted=len(counted), order=(T.get('noise_maps_rb') or {}).get('order'),
                            collector_row_complete=e.get('complete'), first_gap=e.get('first_gap'), valid_after_gap_not_counted=e.get('valid_after_gap_not_counted'),
                            noise_free=dict((h, rec[(h, None)]) for h in (num, den)),
                            realisations=[dict(seed=s, **{h: rec[(h, s)] for h in (num, den)}) for s in counted],
                            prior_files={h: dict(file=(q[h]['_path'] if q[h] else None), run_id=(q[h].get('run_id') if q[h] else None), setup_key=(q[h].get('setup_key') if q[h] else None), how=qhow[h]) for h in (num, den)},
                            registered_replacement=repl, selected_runs_check=srcheck,
                            complete_rule='complete = every counted realisation of the collector row has both posterior lines and both prior files exist (v3 with expected seeds = counted)')
        rows.append(row)
    ignored = {}
    for rid, L in idx.items():
        if rid in used_ids:
            continue
        faults = []
        if any(d.get('check_ok') is not True for d, w in L):
            faults.append('check_ok not true')
        if len({line_signature(d) for d, w in L}) > 1:
            faults.append('%d lines disagree' % len(L))
        ignored[rid] = dict(lines=[w for d, w in L], label=L[0][0].get('label'), faults=faults)
    return rows, dict(used_runs=sorted(used_ids), ignored_runs=ignored, replacements=replacements, prior_files_used=prior_used)


def tie_back_verdicts(rows, T):
    C = mod('collector'); out = {}
    by = {(str(r['pair']).replace(' ', ''), r['signal']): r for r in rows}
    for e in T['noise_maps']:
        k = (str(e['pair']).replace(' ', ''), e['signal'])
        if e['n_counted'] < 2:
            out[k] = 'skipped by the collector (fewer than two counted realisations)'; continue
        try:
            out[k] = C.restricted_issue_rb(by.get(k), e)
        except Exception as ex:
            out[k] = 'malformed (%s: %s)' % (type(ex).__name__, ex)
    return out


def summary_doc(rows, inputs, report):
    v3 = PIN['v3'][0]
    return dict(kind='restricted_noisemap_summary_v2', builder='restricted_prior_table5.py', created=datetime.datetime.now().strftime('%F %T'), rows=rows,
                definitions=dict(lnB='ln BF(injected model recovery) - ln BF(other recovery)', delta='[ln f_post - ln f_prior](injected) - [ln f_post - ln f_prior](other), noise-free f_prior',
                                 restricted_lnB='lnB + delta', strong='> 3', err_mean='sd(ddof=1)/sqrt(n)', rho_th=list(TH),
                                 selection='by run: per Table V row exactly the realisations the collector counts and, for each, the one run of each hypothesis the collector marks as used in '
                                           'Table V, matched to its posterior line by run ID and result sha256; statistics by restricted_noisemap_collect_v3.collect() with expected seeds = counted',
                                 complete='every counted realisation has both posterior lines and both prior files exist',
                                 snr_of_the_cut='multibanded likelihood (snr_likelihood %s) on every selected line and every prior file (v2)' % SNR_CLASS,
                                 weights_of_the_posterior_fraction='the selected run\'s own likelihood (weight_likelihood) on every selected line (v3)'),
                inputs=inputs, ignored_lines=report['ignored_runs'], registered_replacements=report['replacements'],
                code_sha256={'restricted_prior_table5.py': sha256(os.path.abspath(__file__)), os.path.basename(v3): sha256(v3),
                             os.path.basename(PIN['post'][0]): sha256(PIN['post'][0]), os.path.basename(PIN['prior'][0]): sha256(PIN['prior'][0]),
                             os.path.basename(PIN['collector'][0]) + ' (sim_keys_of, load_ce, restricted_issue_rb)': sha256(PIN['collector'][0])})


def run_build(collector_out, line_paths, prior_dir, outdir, prior_seed=7, reg=REG, reg_base=R, verbose=True):
    T = read_collector_out(collector_out)
    idx, nlines, skipped = index_lines(line_paths)
    Q = load_prior_files(prior_dir, prior_seed)
    cache = []

    def reg_loader():
        if not cache:
            cache.append(load_registration(reg[0], reg[1], reg_base))
        return cache[0]
    rows, report = build(T, idx, Q, reg_loader)
    verdict = tie_back_verdicts(rows, T)
    inputs = dict(collector_out=dict(path=os.path.abspath(collector_out), sha256=sha256(collector_out), collector_tool_sha256=T.get('tool_sha256'), generated=T.get('generated'),
                                     table_v_order=(T.get('noise_maps_rb') or {}).get('order')),
                  lines={os.path.abspath(p): sha256(p) for p in line_paths}, lines_read=nlines, lines_unfinished_skipped=skipped,
                  runs_with_lines=len(idx), runs_used=len(report['used_runs']), runs_ignored=len(report['ignored_runs']),
                  priors_dir=os.path.abspath(prior_dir), prior_seed=prior_seed, prior_files_used=report['prior_files_used'],
                  replacement_record=(dict(path=cache[0]['path'], sha256=cache[0]['sha256']) if cache else None))
    for r in rows:
        k = (str(r['pair']).replace(' ', ''), r['signal']); r['byrun']['collector_v16rb_verdict'] = 'ties back' if verdict.get(k) is None else verdict[k]
    os.makedirs(outdir, exist_ok=True)
    p = os.path.join(outdir, OUTNAME)
    with open(p, 'x') as fh:
        json.dump(summary_doc(rows, inputs, report), fh, indent=1)
    bad = [k for k, v in verdict.items() if v is not None and not str(v).startswith('skipped')]
    if verbose:
        show(rows, verdict, inputs, report, skipped)
        print('WROTE %s' % p, flush=True)
    return p, (3 if bad else 0)


def show(rows, verdict, inputs, report, skipped):
    co = inputs['collector_out']
    print('collector output %s (sha256 %s), written by collector sha256 %s at %s; Table V order %s'
          % (co['path'], co['sha256'][:16], str(co['collector_tool_sha256'])[:16], co['generated'], co['table_v_order']), flush=True)
    print('lines: %d read from %d file(s), %d runs with lines; %d selected runs matched, %d runs ignored (not selected by the collector)%s'
          % (inputs['lines_read'], len(inputs['lines']), inputs['runs_with_lines'], inputs['runs_used'], inputs['runs_ignored'],
             ('; unfinished last line(s) skipped: %s' % skipped) if skipped else ''), flush=True)
    for rid, v in sorted(report['ignored_runs'].items()):
        if v['faults']:
            print('  ignored run %s (%s): %s' % (rid, v['label'], ', '.join(v['faults'])), flush=True)
    for x in report['replacements']:
        print('designated multibanded replacement used: run %s for realisation %d, %s hypothesis (replaces %s); line setup_key %s, prior setup_key %s'
              % (x['run_id'], x['seed'], x['hypothesis'], x['replaces'], x.get('line_setup_key'), x.get('setup_key_used')), flush=True)
    for r in rows:
        k = (str(r['pair']).replace(' ', ''), r['signal']); t = r['th']['6']; s = t if r['complete'] else (t.get('partial') or {})
        f = lambda v: ('%+.4f' % v) if finite(v) else 'n/a'
        print('%-8s %-3s counted %s, used %s, missing %s%s | Delta(SNR>=6): n %s, mean %s +- %s, median %s, range %s to %s, noise-free %s | strong full %s, restricted %s, both %s | collector check: %s'
              % (k[0], k[1], r['byrun']['counted_seeds'], r['seeds_used'], r['missing_seeds'] or 'none', '' if r['complete'] else ' (INCOMPLETE)',
                 s.get('n'), f(s.get('mean_delta')), f(s.get('err_mean')), f(s.get('median')), f(s.get('min')), f(s.get('max')), f(t.get('noise_free_delta')),
                 s.get('n_strong_full'), s.get('n_strong_restricted'), s.get('n_strong_both'), 'ties back' if verdict.get(k) is None else verdict[k]), flush=True)


def empty_summary(path):
    with open(path, 'x') as fh:
        json.dump(dict(kind='restricted_noisemap_summary_v2', builder='restricted_prior_table5.py empty', created=datetime.datetime.now().strftime('%F %T'), rows=[],
                       note='empty summary for the collector\'s first run (the collector requires --restricted); no row has a restricted value',
                       code_sha256={'restricted_prior_table5.py': sha256(os.path.abspath(__file__))}), fh, indent=1)
    return path


class World:
    NC = {'H1': {'file': 'aLIGO_O4_high_asd.txt', 'sha256': 'eb5e' * 16}, 'L1': {'file': 'aLIGO_O4_high_asd.txt', 'sha256': 'eb5e' * 16}, 'V1': {'file': 'avirgo_O4high_NEW.txt', 'sha256': '07ea' * 16}}
    VERS = dict(astropy='8.0.1', bilby='2.8.1', dynesty='3.1.0', numpy='2.2.6', python='3.11.15')

    def __init__(self, d):
        self.d = d; self.runs = []; self.lines = []; os.makedirs(os.path.join(d, 'priors'))

    def identity(self, m1, m2, inj, rec, seed, lik, sampler_seed=None, extra_gwss=None):
        g = {'GWSS_DPRIOR': '10,1000', 'GWSS_FMAX': '2048', 'GWSS_FS': '4096', 'GWSS_INJ_EXT': '4.0143,1.0136,0.6,0.4,1.0,1446995943.362', 'GWSS_TABLE': 'table_v4b.npz'}
        if inj == 'NS':
            g['GWSS_INJ_DRAW'] = '1393'
        if rec == 'NSlow':
            g['GWSS_NSAMAX'] = '0.05'
        if seed is not None:
            g['GWSS_NOISE_SEED'] = str(seed)
        if lik == 'RB':
            g.update(GWSS_LIKELIHOOD='RB', GWSS_RB_EPSILON='0.005', GWSS_RB_FIDUCIAL_RULE='injmatched_fitmismatched_v1')
        if sampler_seed is not None:
            g['GWSS_SAMPLER_SEED'] = str(sampler_seed)
        g.update(extra_gwss or {})
        return dict(argv=dict(chi=0.0, injection=inj, m1=m1, m2=m2, nlive=1000, npool=4, recovery=('NS' if rec == 'NSlow' else rec), snr_target=9.0), bilby_incorrect_psd_normalization='',
                    gwss=g, inputs=dict(code_sha256=(V16RB if lik == 'RB' else V15), eos_indexed_sha256='bde5' * 16, noise_curves=self.NC, rectable_sha256='7d6f' * 16, table_sha256='7d6f' * 16),
                    schema='subsolar_injection_fast_cl_v15 run identity 1', versions=self.VERS, walk_limit=500000)

    def run(self, m1, m2, inj, rec, seed, lnz, noise, lik='RB', err=0.1, valid=True, used=True, sampler_seed=None, extra_gwss=None):
        I = self.identity(m1, m2, inj, rec, seed, lik, sampler_seed, extra_gwss)
        rid = hashlib.sha256(json.dumps(I, sort_keys=True).encode()).hexdigest()[:12]
        label = 'fast_%sinj_%srec_m%s_%s_chi0.0_snr9.0%s%s_v14_%s' % (inj, I['argv']['recovery'], m1, m2, ('_n%d' % seed) if seed is not None else '', '_rbe0.005' if lik == 'RB' else '', rid)
        rd = os.path.join(self.d, 'runs', label); os.makedirs(rd)
        cp = os.path.join(rd, label + '_config.json'); json.dump(dict(identity=I, label=label, run_id=rid, repeat_key=rid[:6] + 'rk', sampler_seed=sampler_seed or 1), open(cp, 'x'))
        rp = os.path.join(rd, label + '_result.json')
        json.dump(dict(label=label, log_evidence=lnz, log_evidence_err=err, log_noise_evidence=noise, log_bayes_factor=lnz - noise), open(rp, 'x'))
        x = dict(kind='simulation', result=rp, label=label, run_id=rid, m1=m1, m2=m2, injection=inj, code_sha256=I['inputs']['code_sha256'], likelihood=lik,
                 code=('subsolar_injection_relative_binning.py' if lik == 'RB' else 'subsolar_injection.py'), validity=('valid' if valid else 'invalid'),
                 used_in=(('Table V (relative binning)' if lik == 'RB' else 'Table V (designated multibanded replacement)') if (used and valid) else 'not used'),
                 recovery=rec, noise_seed=seed, lnZ=lnz, lnZ_err=err, _config=cp, _identity=I)
        self.runs.append(x)
        return x

    def line(self, x, fp, check_ok=True):
        P = mod('prior'); rj = json.load(open(x['result'])); I = x['_identity']
        d = dict(kind='restricted_posterior_fraction_v2', run_dir=os.path.dirname(x['result']), config=x['_config'], config_sha256=sha256(x['_config']), run_id=x['run_id'], label=x['label'],
                 setup_key=P.setup_key(I), injection=x['injection'], recovery=x['recovery'], m1=float(x['m1']), m2=float(x['m2']), noise_seed=x['noise_seed'], result=x['result'],
                 result_sha256=sha256(x['result']), lnZ=float(rj['log_evidence']), lnZ_err=float(rj['log_evidence_err']), lnBF=float(rj['log_bayes_factor']),
                 log_noise_evidence=float(rj['log_noise_evidence']), use_ratio=True, n_posterior=4000, n_used=2000, check_n=20, check_max_absdiff=(2e-4 if check_ok else 5e-3),
                 check_ok=check_ok, th={t: dict(post_fraction=fp[i], post_ln_err=1e-3) for i, t in enumerate(TH)}, code_sha256=PIN['post'][1], prior_code_sha256=PIN['prior'][1],
                 pinned_code_sha256=I['inputs']['code_sha256'], snr_likelihood=SNR_CLASS, weight_likelihood=OWN_CLASS[x['likelihood']])
        self.lines.append(d)
        return d

    def prior(self, x, fq):
        P = mod('prior'); I = x['_identity']
        d = dict(kind='restricted_prior_fraction_v1', run_dir=os.path.dirname(x['result']), config=x['_config'], config_sha256=sha256(x['_config']), run_id=x['run_id'], label=x['label'],
                 setup_key=P.setup_key(I), injection=x['injection'], recovery=x['recovery'], m1=float(x['m1']), m2=float(x['m2']), seed=7, npri=20000,
                 th={t: dict(prior_fraction=fq[i], ln_err=6e-3, n_nonzero=20000) for i, t in enumerate(TH)}, code_sha256=PIN['prior'][1], pinned_code_sha256=I['inputs']['code_sha256'],
                 snr_likelihood=SNR_CLASS)
        p = os.path.join(self.d, 'priors', 'prior_%sinj_%s_m%r_%r_id%s_s7.json' % (x['injection'], x['recovery'], float(x['m1']), float(x['m2']), x['run_id']))
        json.dump(d, open(p, 'x'))
        return d

    def write_lines(self, name, lines=None):
        p = os.path.join(self.d, name)
        with open(p, 'x') as fh:
            fh.write(''.join(json.dumps(y) + '\n' for y in (self.lines if lines is None else lines)))
        return p

    def collector_out(self, name, rows, v19=False):
        NM = []
        for rw in rows:
            num, den = HYPS[rw['signal']]; zn, zd = rw['zero']
            vals = [rw['sel'][(num, s)]['lnZ'] - rw['sel'][(den, s)]['lnZ'] for s in rw['counted']]
            NM.append(dict(m1=rw['m1'], m2=rw['m2'], pair='%g + %g' % (rw['m1'], rw['m2']), signal=rw['signal'], likelihood='RB', seeds=list(rw['counted']), n_counted=len(rw['counted']),
                           n_expected=8, order=[1, 2, 3, 4, 17, 18, 19, 20], values=vals, noise_free=zn['lnZ'] - zd['lnZ'], noise_free_runs=[zn['label'], zd['label']],
                           complete=(len(rw['counted']) == 8), first_gap=rw.get('gap'), valid_after_gap_not_counted=rw.get('after', [])))
            if v19:
                NM[-1]['selected_runs'] = dict(noise_free={REC_OLD[h]: dict(run_id=z['run_id'], result_sha256=sha256(z['result'])) for h, z in ((num, zn), (den, zd))},
                                               realisations={str(s): {REC_OLD[h]: dict(run_id=rw['sel'][(h, s)]['run_id'], result_sha256=sha256(rw['sel'][(h, s)]['result']),
                                                                                       likelihood=rw['sel'][(h, s)]['likelihood']) for h in (num, den)} for s in rw['counted']})
        runs = [{k: v for k, v in x.items() if not k.startswith('_')} for x in self.runs]
        if v19:
            for x in runs:
                if str(x.get('used_in', '')).startswith('Table V'):
                    x['result_sha256'] = sha256(x['result'])
        T = dict(tool_sha256='synthetic', generated='selftest', noise_maps_rb=dict(status='built', order=[1, 2, 3, 4, 17, 18, 19, 20]), noise_maps=NM, runs=runs)
        p = os.path.join(self.d, name)
        json.dump(T, open(p, 'x'))
        return p, T


def frac(tag, lo=0.35, hi=0.95):
    return lo + (hi - lo)*int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16)/2**32


def hand_stats(lnb, dl):
    import numpy as np
    v, d = np.array(lnb, float), np.array(dl, float); n = len(d)
    return dict(n=n, mean_delta=float(d.mean()), err_mean=(float(d.std(ddof=1)/math.sqrt(n)) if n > 1 else None), median=float(np.median(d)), min=float(d.min()), max=float(d.max()),
                n_strong_restricted=int(np.sum(v + d > 3)), n_strong_both=int(np.sum((v + d > 3) & (v > 3))), n_strong_full=int(np.sum(v > 3)))


def selftest(root):
    if os.path.exists(root):
        print('refused: %s exists' % root); return 4
    os.makedirs(root); fails = []
    C = mod('collector'); CE = ce()

    def chk(ok, msg):
        print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
        if not ok:
            fails.append(msg)

    def expect_refused(fn, text, msg):
        try:
            fn(); ok, why = False, 'not refused'
        except Refused as ex:
            ok, why = (text in str(ex)), str(ex)
        chk(ok, 'refused: %s (%s)' % (msg, why[:170]))

    ORDER = [1, 2, 3, 4, 17, 18, 19, 20]

    def world(name, mb=False, truncated=False):
        W = World(os.path.join(root, name)); rows = []
        for sig in ('PBH', 'NS'):
            num, den = HYPS[sig]; sel = {}
            zn = W.run(0.5, 0.3, sig, num, None, -50.0, -60.0); zd = W.run(0.5, 0.3, sig, den, None, -54.0, -60.0)
            for x in (zn, zd):
                W.line(x, [frac(x['run_id'] + t) for t in TH])
            W.prior(zn, [0.010, 0.012, 0.014] if num == 'NSlow' else [0.020, 0.024, 0.028]); W.prior(zd, [0.010, 0.012, 0.014] if den == 'NSlow' else [0.020, 0.024, 0.028])
            for j, s in enumerate(ORDER):
                noise = -1000.0 - 10*s
                a = W.run(0.5, 0.3, sig, num, s, noise + 6.0 + 0.7*math.sin(j), noise)
                if sig == 'PBH' and s == 3:
                    b = W.run(0.5, 0.3, sig, den, s, noise + 2.5, noise, valid=False)
                    W.line(b, [0.5, 0.4, 0.3], check_ok=False)
                    W.failed = b
                    if mb:
                        b = W.run(0.5, 0.3, sig, den, s, noise + 2.45, noise, lik='MB', sampler_seed=2045745844)
                        W.mb = b; W.partner = a
                else:
                    b = W.run(0.5, 0.3, sig, den, s, noise + 1.0 + 0.5*math.cos(j), noise)
                for x in (a, b):
                    if x['validity'] == 'valid':
                        W.line(x, [frac(x['run_id'] + t) for t in TH])
                sel[(num, s)], sel[(den, s)] = a, b
            counted = ORDER if (sig == 'NS' or mb) else [1, 2]
            rows.append(dict(m1=0.5, m2=0.3, signal=sig, counted=counted, zero=(zn, zd), sel=sel, gap=(None if counted == ORDER else dict(seed=3)), after=([] if counted == ORDER else [4, 17, 18, 19, 20])))
        W.rows = rows
        return W

    def replacement_record(W, extra=None):
        f = W.failed
        g = dict(kind='multibanded_repeat_registration_v2', replaces_failed_run=dict(run_id=f['run_id'], result=os.path.relpath(f['result'], W.d), result_sha256=sha256(f['result']),
                                                                                    config_sha256=sha256(f['_config'])),
                 partner_run=dict(run_id=W.partner['run_id'], hypothesis='PBHlow', likelihood='RB', result_sha256=sha256(W.partner['result'])),
                 repeat=dict(run_id=W.mb['run_id'], label=W.mb['label'], code='subsolar_injection.py', code_sha256=V15,
                             data_key=C.sim_keys_of(W.mb['_identity'], CE)[0], prior_key=C.sim_keys_of(W.mb['_identity'], CE)[1]))
        g.update(extra or {})
        p = os.path.join(W.d, 'REGISTRATION_test.json'); json.dump(g, open(p, 'x'), indent=1)
        return (p, sha256(p))

    def hand_row(W, rw, th='6'):
        num, den = HYPS[rw['signal']]; k = TH.index(th)
        L = {(y['run_id']): y for y in W.lines}
        fq = {h: [q for q in glob.glob(os.path.join(W.d, 'priors', 'prior_%sinj_%s_*' % (rw['signal'], h)))] for h in (num, den)}
        fq = {h: json.load(open(v[0]))['th'][th]['prior_fraction'] for h, v in fq.items()}
        lnb, dl = [], []
        for s in rw['counted']:
            a, b = L[rw['sel'][(num, s)]['run_id']], L[rw['sel'][(den, s)]['run_id']]
            lnb.append(a['lnBF'] - b['lnBF'])
            dl.append((math.log(a['th'][th]['post_fraction']) - math.log(fq[num])) - (math.log(b['th'][th]['post_fraction']) - math.log(fq[den])))
        za, zb = L[rw['zero'][0]['run_id']], L[rw['zero'][1]['run_id']]
        nfd = (math.log(za['th'][th]['post_fraction']) - math.log(fq[num])) - (math.log(zb['th'][th]['post_fraction']) - math.log(fq[den]))
        return lnb, dl, nfd

    def same_stats(t, h):
        return all((t[k] is None and h[k] is None) or (finite(t[k]) and abs(t[k] - h[k]) < 1e-12) for k in ('n', 'mean_delta', 'err_mean', 'median', 'min', 'max', 'n_strong_restricted', 'n_strong_both', 'n_strong_full'))

    W = world('c1_truncated'); lp = W.write_lines('lines.jsonl'); cp, T = W.collector_out('collector_out.json', W.rows)
    p, rc = run_build(cp, [lp], os.path.join(W.d, 'priors'), os.path.join(W.d, 'out'), verbose=False); S = json.load(open(p))
    rows = {(r['pair'].replace(' ', ''), r['signal']): r for r in S['rows']}; rp, rn = rows[('0.5+0.3', 'PBH')], rows[('0.5+0.3', 'NS')]
    lnb, dl, nfd = hand_row(W, W.rows[0]); h6 = hand_stats(lnb, dl)
    chk(rp['seeds_used'] == [1, 2] and rp['seeds_expected'] == [1, 2] and rp['complete'] is True and rp['th']['6']['n'] == 2 and same_stats(rp['th']['6'], h6)
        and abs(rp['th']['6']['noise_free_delta'] - nfd) < 1e-12 and rp['lnB'] == lnb,
        'truncated row: realisations used %s (counted 1-2 only), n %s, complete %s, statistics equal the independent computation (mean %.6f, err %.6f)'
        % (rp['seeds_used'], rp['th']['6']['n'], rp['complete'], rp['th']['6']['mean_delta'], rp['th']['6']['err_mean']))
    lnb, dl, nfd = hand_row(W, W.rows[1]); h6 = hand_stats(lnb, dl); lnb8, dl8, _ = hand_row(W, W.rows[1], '8'); h8 = hand_stats(lnb8, dl8)
    chk(rn['seeds_used'] == ORDER and rn['complete'] is True and same_stats(rn['th']['6'], h6) and same_stats(rn['th']['8'], h8),
        'complete row: 8 realisations, statistics at rho_th 6 and 8 equal the independent computation')
    chk(W.failed['run_id'] in S['ignored_lines'] and 'check_ok not true' in S['ignored_lines'][W.failed['run_id']]['faults'] and rc == 0,
        'the failed (invalid) run\'s line with check_ok false is ignored, listed, and does not stop the build (exit %d)' % rc)
    ent = {(e['pair'].replace(' ', ''), e['signal']): e for e in T['noise_maps']}
    chk(all(C.restricted_issue_rb(rows[k], ent[k]) is None for k in rows), 'the collector\'s own restricted_issue_rb accepts both rows (seeds, per-realisation ln B, noise-free ln B, complete, n)')
    rs, codes, _ = C.read_restricted(p)
    chk(set(rs) == set(rows) and 'restricted_prior_table5.py' in codes, 'the collector\'s read_restricted reads the summary layout (rows %s)' % sorted(rs))
    try:
        run_build(cp, [lp], os.path.join(W.d, 'priors'), os.path.join(W.d, 'out'), verbose=False); ok = False
    except FileExistsError:
        ok = True
    chk(ok, 'an existing summary is never overwritten (mode x)')

    W = world('c2_mbrep', mb=True); lp = W.write_lines('lines.jsonl'); cp, T = W.collector_out('collector_out.json', W.rows); REGT = replacement_record(W)
    p, rc = run_build(cp, [lp], os.path.join(W.d, 'priors'), os.path.join(W.d, 'out'), reg=REGT, reg_base=W.d, verbose=False); S = json.load(open(p))
    rp = [r for r in S['rows'] if r['signal'] == 'PBH'][0]; lnb, dl, nfd = hand_row(W, W.rows[0]); h6 = hand_stats(lnb, dl)
    ent = [e for e in T['noise_maps'] if e['signal'] == 'PBH'][0]
    mbline = [y for y in W.lines if y['run_id'] == W.mb['run_id']][0]
    chk(rp['seeds_used'] == ORDER and rp['complete'] is True and rp['th']['6']['n'] == 8 and same_stats(rp['th']['6'], h6) and C.restricted_issue_rb(rp, ent) is None
        and rp['byrun']['registered_replacement']['run_id'] == W.mb['run_id'] and rp['byrun']['realisations'][2]['NSlow']['run_id'] == W.mb['run_id']
        and abs(rp['lnB'][2] - (W.partner['lnZ'] - W.mb['lnZ'])) < 1e-9 and rp['byrun']['registered_replacement']['line_setup_key'] == mbline['setup_key']
        and rp['byrun']['registered_replacement']['setup_key_used'] != mbline['setup_key'] and rc == 0,
        'designated replacement: realisations 1-8 used, realisation 3 from the multibanded line with the row\'s relative-binning zero-noise prior file of the same physical setup '
        '(data key %s), statistics equal the independent computation, the collector\'s check accepts the row' % rp['byrun']['registered_replacement']['data_key'])
    chk(W.failed['run_id'] in S['ignored_lines'], 'the failed relative-binning run\'s line is ignored when its replacement is used')
    badmb = [json.loads(json.dumps(y)) for y in W.lines]; [y.update(weight_likelihood='RelativeBinningGravitationalWaveTransient') for y in badmb if y['run_id'] == W.mb['run_id']]
    expect_refused(lambda: run_build(cp, [W.write_lines('lines_wmb.jsonl', badmb)], os.path.join(W.d, 'priors'), os.path.join(W.d, 'out_wmb'), reg=REGT, reg_base=W.d, verbose=False),
                   'distance weights', 'v3: the multibanded replacement\'s line with relative-binning weights')
    out2 = [0]

    def again(lines=None, reg=REGT, Tm=None, priors=None):
        out2[0] += 1; lp_ = W.write_lines('lines_%d.jsonl' % out2[0], lines) if lines is not None else lp; cp_ = cp
        if Tm is not None:
            cp_ = os.path.join(W.d, 'collector_out_%d.json' % out2[0]); json.dump(Tm, open(cp_, 'x'))
        return run_build(cp_, [lp_], priors or os.path.join(W.d, 'priors'), os.path.join(W.d, 'out_%d' % out2[0]), reg=reg, reg_base=W.d, verbose=False)
    REGX = (REGT[0], '0' * 64)
    expect_refused(lambda: again(reg=REGX), 'replacement_record', 'replacement record file whose sha256 differs from the pin')
    T2 = json.loads(json.dumps(T))
    W2x = W.run(0.5, 0.3, 'NS', 'PBHlow', 4, -1040.0 + 1.5, -1040.0, lik='MB', sampler_seed=11)
    x4 = [x for x in T2['runs'] if x['injection'] == 'NS' and x['recovery'] == 'PBHlow' and x['noise_seed'] == 4][0]; x4['used_in'] = 'not used'; x4['validity'] = 'invalid'
    T2['runs'].append({k: v for k, v in W2x.items() if not k.startswith('_')})
    ne = [e for e in T2['noise_maps'] if e['signal'] == 'NS'][0]; ne['values'][3] = W.rows[1]['sel'][('NSlow', 4)]['lnZ'] - W2x['lnZ']
    W.line(W2x, [0.6, 0.5, 0.4])
    expect_refused(lambda: again(lines=W.lines, Tm=T2), 'not the designated repeat', 'a multibanded run that is not the designated one, used for another realisation')
    W.lines.pop()
    Wb = World(os.path.join(root, 'c2b_prior_key'))
    T3 = json.loads(json.dumps(T)); xb = Wb.run(0.5, 0.3, 'PBH', 'NSlow', 3, W.mb['lnZ'], -1030.0, lik='MB', sampler_seed=2045745844, extra_gwss={'GWSS_DPRIOR': '10,900'})
    lnew = Wb.line(xb, [0.55, 0.45, 0.35]); xbr = {k: v for k, v in xb.items() if not k.startswith('_')}
    for i, x in enumerate(T3['runs']):
        if x['run_id'] == W.mb['run_id']:
            T3['runs'][i] = xbr
    reg3 = json.load(open(REGT[0])); reg3['repeat'].update(run_id=xb['run_id'], label=xb['label'])
    p3 = os.path.join(W.d, 'REGISTRATION_test_dprior.json'); json.dump(reg3, open(p3, 'x'))
    expect_refused(lambda: again(lines=W.lines + [lnew], reg=(p3, sha256(p3)), Tm=T3), 'full physical setup', 'the repeat on another distance prior: its full physical setup differs from the prior file\'s run')
    Wc = World(os.path.join(root, 'c2c_table'))
    T5 = json.loads(json.dumps(T)); xc = Wc.run(0.5, 0.3, 'PBH', 'NSlow', 3, W.mb['lnZ'], -1030.0, lik='MB', sampler_seed=2045745844, extra_gwss={'GWSS_TABLE': 'other_table.npz'})
    lc = Wc.line(xc, [0.55, 0.45, 0.35])
    for i, x in enumerate(T5['runs']):
        if x['run_id'] == W.mb['run_id']:
            T5['runs'][i] = {k: v for k, v in xc.items() if not k.startswith('_')}
    reg5 = json.load(open(REGT[0])); reg5['repeat'].update(run_id=xc['run_id'], label=xc['label'], data_key=C.sim_keys_of(xc['_identity'], CE)[0])
    p5 = os.path.join(W.d, 'REGISTRATION_test_table.json'); json.dump(reg5, open(p5, 'x'))
    expect_refused(lambda: again(lines=W.lines + [lc], reg=(p5, sha256(p5)), Tm=T5), 'full physical setup', 'the repeat with another EOS table (designated data key, so only the setup differs)')
    T4 = json.loads(json.dumps(T)); reg4 = json.load(open(REGT[0])); reg4['partner_run']['result_sha256'] = 'f' * 64
    p4 = os.path.join(W.d, 'REGISTRATION_test_partner.json'); json.dump(reg4, open(p4, 'x'))
    expect_refused(lambda: again(reg=(p4, sha256(p4)), Tm=T4), 'designated partner', 'the partner run\'s result differs from the designated partner')

    W = world('c4_v19'); lp = W.write_lines('lines.jsonl'); cp, T = W.collector_out('collector_out.json', W.rows, v19=True)
    p, rc = run_build(cp, [lp], os.path.join(W.d, 'priors'), os.path.join(W.d, 'out'), verbose=False); S = json.load(open(p))
    chk(rc == 0 and all(r['byrun']['selected_runs_check'].startswith('agrees') for r in S['rows']),
        'v3: the selected_runs of a v19rb-style output agree with its runs lines (%s)' % [r['byrun']['selected_runs_check'] for r in S['rows']])
    n4 = [0]

    def with_T(mut):
        n4[0] += 1; Tm = json.loads(json.dumps(T)); mut(Tm); cpm = os.path.join(W.d, 'collector_out_%d.json' % n4[0]); json.dump(Tm, open(cpm, 'x'))
        return run_build(cpm, [lp], os.path.join(W.d, 'priors'), os.path.join(W.d, 'out_%d' % n4[0]), verbose=False)

    def sr_of(Tm, sig):
        return [e for e in Tm['noise_maps'] if e['signal'] == sig][0]['selected_runs']
    expect_refused(lambda: with_T(lambda Tm: sr_of(Tm, 'NS')['realisations']['17']['PBHlow'].update(run_id='0123456789ab')), 'disagree', 'v3: selected_runs names another run ID for one realisation')
    expect_refused(lambda: with_T(lambda Tm: sr_of(Tm, 'NS')['noise_free']['NSlow[nuc]'].update(result_sha256='0' * 64)), 'disagree', 'v3: selected_runs names another result sha256 for a zero-noise run')
    expect_refused(lambda: with_T(lambda Tm: sr_of(Tm, 'PBH')['realisations'].pop('2')), 'disagree', 'v3: selected_runs lacks a counted realisation')
    expect_refused(lambda: with_T(lambda Tm: sr_of(Tm, 'PBH')['realisations']['1']['PBHlow'].update(likelihood='MB')), 'disagree', 'v3: selected_runs gives another likelihood for a realisation\'s run')
    expect_refused(lambda: with_T(lambda Tm: [x.update(result_sha256='f' * 64) for x in Tm['runs'] if x['run_id'] == W.rows[1]['sel'][('NSlow', 3)]['run_id']]),
                   'changed since the collection', 'v3: a runs line whose result_sha256 is not the file\'s')
    sid = W.rows[1]['sel'][('PBHlow', 4)]['run_id']
    bad = [json.loads(json.dumps(y)) for y in W.lines]; [y.update(weight_likelihood='MBGravitationalWaveTransient') for y in bad if y['run_id'] == sid]
    expect_refused(lambda: run_build(cp, [W.write_lines('lines_w1.jsonl', bad)], os.path.join(W.d, 'priors'), os.path.join(W.d, 'out_w1'), verbose=False), 'distance weights',
                   'v3: a relative-binning run\'s line weighted with the multibanded likelihood (the v4 mixing)')
    bad = [json.loads(json.dumps(y)) for y in W.lines]; [y.pop('weight_likelihood') for y in bad if y['run_id'] == sid]
    expect_refused(lambda: run_build(cp, [W.write_lines('lines_w2.jsonl', bad)], os.path.join(W.d, 'priors'), os.path.join(W.d, 'out_w2'), verbose=False), 'distance weights',
                   'v3: a line without weight_likelihood (a v4 line)')
    W1 = world('c4_v16'); cp1, T1 = W1.collector_out('collector_out.json', W1.rows); p1, rc1 = run_build(cp1, [W1.write_lines('lines.jsonl')], os.path.join(W1.d, 'priors'), os.path.join(W1.d, 'out'), verbose=False)
    chk(rc1 == 0 and all(r['byrun']['selected_runs_check'].startswith('absent') for r in json.load(open(p1))['rows']), 'v3: a v16rb-style output without selected_runs is built and reported as such')
    W = world('c3_lines'); cp, T = W.collector_out('collector_out.json', W.rows); base = [json.loads(json.dumps(y)) for y in W.lines]
    sel_id = W.rows[1]['sel'][('PBHlow', 17)]['run_id']; n = [0]

    def with_lines(L):
        n[0] += 1; lp_ = W.write_lines('lines_%d.jsonl' % n[0], L)
        return run_build(cp, [lp_], os.path.join(W.d, 'priors'), os.path.join(W.d, 'out_%d' % n[0]), verbose=False)
    dup = json.loads(json.dumps([y for y in base if y['run_id'] == sel_id][0])); dup['lnBF'] += 0.5
    expect_refused(lambda: with_lines(base + [dup]), 'exactly one line per run ID', 'a duplicate line of a selected run that disagrees (ln BF)')
    dup2 = json.loads(json.dumps([y for y in base if y['run_id'] == sel_id][0])); dup2['th']['7']['post_fraction'] *= 0.9
    expect_refused(lambda: with_lines(base + [dup2]), 'exactly one line per run ID', 'a duplicate line of a selected run that disagrees (a posterior fraction)')
    same = json.loads(json.dumps([y for y in base if y['run_id'] == sel_id][0])); same['runtime_s'] = {'total': 1.0}
    expect_refused(lambda: with_lines(base + [same]), 'exactly one line per run ID', 'v2: a duplicate line that agrees (only its run time differs)')
    expect_refused(lambda: with_lines(base + [json.loads(json.dumps(base[0]))]), 'exactly one line per run ID', 'v2: an identical second line of a run')
    bad = [json.loads(json.dumps(y)) for y in base]; [y.update(snr_likelihood='RelativeBinningGravitationalWaveTransient') for y in bad if y['run_id'] == sel_id]
    expect_refused(lambda: with_lines(bad), 'not the multibanded likelihood', 'v2: a selected line whose SNR comes from the relative-binning likelihood')
    bad = [json.loads(json.dumps(y)) for y in base]; [y.pop('snr_likelihood') for y in bad if y['run_id'] == sel_id]
    expect_refused(lambda: with_lines(bad), 'not the multibanded likelihood', 'v2: a selected line without snr_likelihood (an older tool\'s line)')
    bad = [json.loads(json.dumps(y)) for y in base]; [y.update(prior_code_sha256='a' * 64) for y in bad if y['run_id'] == sel_id]
    expect_refused(lambda: with_lines(bad), 'post_restricted_prior_v3', 'v2: a selected line made with another prior code')
    Tf = json.loads(json.dumps(T)); fl = [json.loads(json.dumps(y)) for y in base]
    for x in Tf['runs']:
        if x['run_id'] == sel_id:
            x['run_id'] = '72ffc16b0f82'
    for y in fl:
        if y['run_id'] == sel_id:
            y['run_id'] = '72ffc16b0f82'
    cpf = os.path.join(W.d, 'collector_out_failed.json'); json.dump(Tf, open(cpf, 'x'))
    expect_refused(lambda: run_build(cpf, [W.write_lines('lines_f.jsonl', fl)], os.path.join(W.d, 'priors'), os.path.join(W.d, 'out_f'), verbose=False),
                   'never admitted', 'v2: the collector output selects run 72ffc16b0f82')
    bad = [json.loads(json.dumps(y)) for y in base]; [y.update(check_ok=False) for y in bad if y['run_id'] == sel_id]
    expect_refused(lambda: with_lines(bad), 'failed its likelihood check', 'a selected run\'s line with check_ok false')
    bad = [json.loads(json.dumps(y)) for y in base]; [y.update(result_sha256='e' * 64) for y in bad if y['run_id'] == sel_id]
    expect_refused(lambda: with_lines(bad), 'another result', 'a selected run\'s line made from another result (sha256)')
    bad = [json.loads(json.dumps(y)) for y in base]; [y.update(lnZ=y['lnZ'] + 1e-6) for y in bad if y['run_id'] == sel_id]
    expect_refused(lambda: with_lines(bad), 'the collector read', 'a selected run\'s line whose ln Z is not the one the collector read')
    bad = [json.loads(json.dumps(y)) for y in base]; [y.update(code_sha256='c' * 64) for y in bad if y['run_id'] == sel_id]
    expect_refused(lambda: with_lines(bad), 'post_restricted_noisemap_v5', 'a selected run\'s line not written by restricted_prior_lines_noise_maps.py')
    ext = json.loads(json.dumps(base[0])); ext.update(run_id='feedfacecafe', label='other_design_run', check_ok=False, lnBF=99.0)
    ext2 = json.loads(json.dumps(ext)); ext2['lnBF'] = 98.0
    p_, rc_ = with_lines(base + [ext]); S_ = json.load(open(p_))
    chk(rc_ == 0 and S_['ignored_lines']['feedfacecafe']['faults'] == ['check_ok not true'], 'the line of a run the collector does not select (failed check) is only listed')
    expect_refused(lambda: with_lines(base + [ext, ext2]), 'exactly one line per run ID', 'v2: two lines of a run the collector does not select')
    miss = [y for y in base if y['run_id'] != sel_id]
    p_, rc_ = with_lines(miss); S_ = json.load(open(p_)); rr = [r for r in S_['rows'] if r['signal'] == 'NS'][0]; ent = [e for e in T['noise_maps'] if e['signal'] == 'NS'][0]
    chk(rc_ == 3 and rr['complete'] is False and rr['missing_seeds'] == [17] and rr['th']['6']['n'] is None and rr['th']['6']['partial']['n'] == 7
        and 'made from realisations' in (C.restricted_issue_rb(rr, ent) or ''), 'a counted realisation without its line: row incomplete (missing [17], statistics null), exit 3, the collector would not attach it')
    Tm = json.loads(json.dumps(T)); [e for e in Tm['noise_maps'] if e['signal'] == 'NS'][0]['values'][4] += 2e-5
    cpm = os.path.join(W.d, 'collector_out_values.json'); json.dump(Tm, open(cpm, 'x'))
    expect_refused(lambda: run_build(cpm, [W.write_lines('lines_v.jsonl', base)], os.path.join(W.d, 'priors'), os.path.join(W.d, 'out_v'), verbose=False),
                   'differs from the collector', 'per-realisation ln B 2e-5 away from the collector\'s value')
    Tm = json.loads(json.dumps(T)); Tm['runs'].append(dict(Tm['runs'][[i for i, x in enumerate(Tm['runs']) if x['run_id'] == sel_id][0]], run_id='abcabcabcabc'))
    cpm = os.path.join(W.d, 'collector_out_two.json'); json.dump(Tm, open(cpm, 'x'))
    expect_refused(lambda: run_build(cpm, [W.write_lines('lines_t.jsonl', base)], os.path.join(W.d, 'priors'), os.path.join(W.d, 'out_t'), verbose=False),
                   'exactly one is needed', 'two runs of one configuration marked as used in Table V')
    Tm = json.loads(json.dumps(T)); Tm['noise_maps_rb']['status'] = 'stopped: RB reference check FAIL (disagreement)'
    cpm = os.path.join(W.d, 'collector_out_stopped.json'); json.dump(Tm, open(cpm, 'x'))
    expect_refused(lambda: run_build(cpm, [W.write_lines('lines_s.jsonl', base)], os.path.join(W.d, 'priors'), os.path.join(W.d, 'out_s'), verbose=False),
                   'not built', 'a collector output whose Table V was not built')
    pd = os.path.join(W.d, 'priors_other'); os.makedirs(pd)
    for f in glob.glob(os.path.join(W.d, 'priors', '*.json')):
        q = json.load(open(f))
        if q['injection'] == 'NS' and q['recovery'] == 'PBHlow':
            q['setup_key'] = 'another_setup'
        json.dump(q, open(os.path.join(pd, os.path.basename(f)), 'x'))
    expect_refused(lambda: run_build(cp, [W.write_lines('lines_q.jsonl', base)], pd, os.path.join(W.d, 'out_q'), verbose=False), 'another prior or setup', 'a prior file of another setup')
    pr = os.path.join(W.d, 'priors_rbsnr'); os.makedirs(pr)
    for f in glob.glob(os.path.join(W.d, 'priors', '*.json')):
        q = json.load(open(f))
        if q['injection'] == 'NS' and q['recovery'] == 'NSlow':
            q['snr_likelihood'] = 'RelativeBinningGravitationalWaveTransient'
        json.dump(q, open(os.path.join(pr, os.path.basename(f)), 'x'))
    expect_refused(lambda: run_build(cp, [W.write_lines('lines_r.jsonl', base)], pr, os.path.join(W.d, 'out_r'), verbose=False), 'not the multibanded likelihood',
                   'v2: a prior file whose SNR comes from the relative-binning likelihood')
    pm = os.path.join(W.d, 'priors_missing'); os.makedirs(pm)
    for f in glob.glob(os.path.join(W.d, 'priors', '*.json')):
        q = json.load(open(f))
        if not (q['injection'] == 'NS' and q['recovery'] == 'PBHlow'):
            json.dump(q, open(os.path.join(pm, os.path.basename(f)), 'x'))
    p_, rc_ = run_build(cp, [W.write_lines('lines_m.jsonl', base)], pm, os.path.join(W.d, 'out_m'), verbose=False); S_ = json.load(open(p_))
    rr = [r for r in S_['rows'] if r['signal'] == 'NS'][0]
    chk(rc_ == 3 and rr['complete'] is False and 'prior-fraction file missing' in (rr.get('note') or ''), 'a missing prior file: row incomplete with v3\'s note, exit 3')
    lp_ = os.path.join(W.d, 'lines_partial.jsonl'); open(lp_, 'x').write(''.join(json.dumps(y) + '\n' for y in base) + '{"run_id": "abc", "lab')
    p_, rc_ = run_build(cp, [lp_], os.path.join(W.d, 'priors'), os.path.join(W.d, 'out_p'), verbose=False); S_ = json.load(open(p_))
    chk(rc_ == 0 and len(S_['inputs']['lines_unfinished_skipped']) == 1, 'an unfinished last line (no newline) is skipped and reported')
    lp_ = os.path.join(W.d, 'lines_broken.jsonl'); open(lp_, 'x').write('{"run_id": "abc", "lab\n' + ''.join(json.dumps(y) + '\n' for y in base))
    expect_refused(lambda: run_build(cp, [lp_], os.path.join(W.d, 'priors'), os.path.join(W.d, 'out_b'), verbose=False), 'not JSON', 'a malformed line inside the file')
    print('RESULT restricted_prior_table5 selftest: %s (%d failures); files in %s' % ('ALL PASS' if not fails else 'FAIL', len(fails), root), flush=True)
    return 1 if fails else 0


def selftest_e2e(root):
    if os.path.exists(root):
        print('refused: %s exists' % root); return 4
    os.makedirs(root); fails = []
    TS = mod('synth'); P = mod('prior')
    if sha256(PIN['collector19'][0]) != PIN['collector19'][1]:
        raise Refused('%s has sha256 %s, pinned %s' % (PIN['collector19'][0], sha256(PIN['collector19'][0]), PIN['collector19'][1]))

    def chk(ok, msg):
        print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
        if not ok:
            fails.append(msg)

    def collector(top, rs, out):
        o = os.path.join(top, out)
        pr = subprocess.run([sys.executable, '-I', '-B', PIN['collector19'][0], o, '--sim-dir', os.path.join(top, 'sim'), '--ssm-dir', os.path.join(top, 'ssm'), '--nt-dir', os.path.join(top, 'nt'),
                             '--restricted', rs, '--expected-seeds', '1-4,17-20', '--nt-gauss-seeds', '1-50', '--rb-reweight-dir', os.path.join(top, 'rw'), '--rb-check-dir', os.path.join(top, 'pw')],
                            capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1'))
        open(o + '.stdout.txt', 'x').write(pr.stdout + pr.stderr)
        return pr.returncode, (json.load(open(o)) if os.path.exists(o) else None), pr.stdout + pr.stderr

    def inputs(top):
        os.makedirs(os.path.join(top, 'priors')); L = []
        for cfgp in sorted(glob.glob(os.path.join(top, 'sim', '*', '*_config.json'))):
            cj = json.load(open(cfgp)); I = cj['identity']
            if I['inputs']['code_sha256'] != V16RB:
                continue
            rp = cfgp[:-len('_config.json')] + '_result.json'; rj = json.load(open(rp)); a = I['argv']; s = I['gwss'].get('GWSS_NOISE_SEED')
            L.append(dict(kind='restricted_posterior_fraction_v2', config=cfgp, config_sha256=sha256(cfgp), run_id=cj['run_id'], label=cj['label'], setup_key=P.setup_key(I),
                          injection=a['injection'], recovery=P.rec_name(I), m1=float(a['m1']), m2=float(a['m2']), noise_seed=(int(s) if s is not None else None), result=rp,
                          result_sha256=sha256(rp), lnZ=float(rj['log_evidence']), lnZ_err=float(rj['log_evidence_err']), lnBF=float(rj['log_bayes_factor']),
                          log_noise_evidence=float(rj['log_noise_evidence']), check_ok=True, check_max_absdiff=2e-4, th={t: dict(post_fraction=frac(cj['run_id'] + t)) for t in TH},
                          code_sha256=PIN['post'][1], prior_code_sha256=PIN['prior'][1], pinned_code_sha256=V16RB, snr_likelihood=SNR_CLASS,
                          weight_likelihood='RelativeBinningGravitationalWaveTransient'))
            if s is None:
                rec = P.rec_name(I); base = {'NSlow': 0.010, 'PBHlow': 0.020}[rec]
                json.dump(dict(kind='restricted_prior_fraction_v1', config=cfgp, config_sha256=sha256(cfgp), run_id=cj['run_id'], label=cj['label'], setup_key=P.setup_key(I),
                               injection=a['injection'], recovery=rec, m1=float(a['m1']), m2=float(a['m2']), seed=7, th={t: dict(prior_fraction=base*(1 + 0.2*k)) for k, t in enumerate(TH)},
                               code_sha256=PIN['prior'][1], pinned_code_sha256=V16RB, snr_likelihood=SNR_CLASS),
                          open(os.path.join(top, 'priors', 'prior_%sinj_%s_m%r_%r_id%s_s7.json' % (a['injection'], rec, float(a['m1']), float(a['m2']), cj['run_id'])), 'x'))
        lp = os.path.join(top, 'posterior_lines.jsonl'); open(lp, 'x').write(''.join(json.dumps(y) + '\n' for y in L))
        return lp, {y['run_id']: y for y in L}

    V = TS.base_values()
    for case in ('A', 'B'):
        top = os.path.join(root, case)
        if case == 'A':
            TS.build(top, V)
        else:
            k3 = (0.5, 0.3, 'PBH', 'NSlow', 3, 'RB'); lz, er = V[k3]
            TS.build(top, V, skip=(k3,), extra=[lambda sim: TS.make_run(sim, 0.5, 0.3, 'PBH', 'NSlow', 3, TS.V16, lnz=lz, err=er, noise=-1000.0 - 30 - 0.5,
                                                                         rw=dict(n=1000, ess=999.0, dlnz=-0.1176, passed=False, rebuild_check=dict(passed=True)))])
        ph = empty_summary(os.path.join(top, 'restricted_empty.json'))
        rc1, T1, out1 = collector(top, ph, 'tidy_first.json')
        chk(T1 is not None and T1['noise_maps_rb']['status'] == 'built' and all(e.get('restricted') is None for e in T1['noise_maps']),
            '%s: first collector run with the empty summary: Table V built, no restricted value (rc %s)' % (case, rc1))
        lp, LB = inputs(top)
        p, rc = run_build(os.path.join(top, 'tidy_first.json'), [lp], os.path.join(top, 'priors'), os.path.join(top, 'byrun'), verbose=(case == 'B'))
        S = json.load(open(p))
        chk(all(str(r['byrun']['selected_runs_check']).startswith('agrees') for r in S['rows']),
            '%s: the selected_runs of the real v19rb output agree with its runs lines in all %d rows' % (case, len(S['rows'])))
        rc2, T2, out2 = collector(top, p, 'tidy_second.json')
        att = {(e['pair'].replace(' ', ''), e['signal']): e for e in T2['noise_maps']}
        chk(len(att) == 10 and all(e.get('restricted') is not None and not e.get('restricted_problem') for e in att.values()),
            '%s: second collector run with this tool\'s summary: all 10 Table V rows carry their restricted value (problems: %s)'
            % (case, {k: e.get('restricted_problem') for k, e in att.items() if e.get('restricted_problem')}))
        e = att[('0.5+0.3', 'PBH')]; srow = [r for r in S['rows'] if r['pair'].replace(' ', '') == '0.5+0.3' and r['signal'] == 'PBH'][0]
        q = {h: json.load(open(srow['byrun']['prior_files'][h]['file']))['th']['6']['prior_fraction'] for h in ('PBHlow', 'NSlow')}
        dl = []
        for rz in srow['byrun']['realisations']:
            a, b = LB[rz['PBHlow']['run_id']], LB[rz['NSlow']['run_id']]
            dl.append((math.log(a['th']['6']['post_fraction']) - math.log(q['PBHlow'])) - (math.log(b['th']['6']['post_fraction']) - math.log(q['NSlow'])))
        want = [1, 2, 3, 4, 17, 18, 19, 20] if case == 'A' else [1, 2]
        chk(e['seeds'] == want and srow['seeds_used'] == want and e['restricted']['n'] == len(want) and abs(e['restricted']['mean'] - sum(dl)/len(dl)) < 1e-12,
            '%s: row 0.5+0.3 PBH: collector counts %s, summary uses %s, attached restricted mean %.6f = independent mean Delta %.6f (n %d)'
            % (case, e['seeds'], srow['seeds_used'], e['restricted']['mean'], sum(dl)/len(dl), e['restricted']['n']))
        if case == 'B':
            bad = [x for x in T1['runs'] if x['injection'] == 'PBH' and x['recovery'] == 'NSlow' and x['noise_seed'] == 3 and x['likelihood'] == 'RB'][0]
            chk(bad['validity'] == 'invalid' and bad['run_id'] in S['ignored_lines'] and bad['run_id'] in LB and e['first_gap']['seed'] == 3,
                'B: the failed run %s (invalid in the collector, reweighting check not passed) has a line, which is ignored; the row stops at the gap (realisation 3)' % bad['run_id'])
    print('RESULT restricted_prior_table5 selftest-e2e: %s (%d failures); files in %s' % ('ALL PASS' if not fails else 'FAIL', len(fails), root), flush=True)
    return 1 if fails else 0


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ('selftest', 'selftest-e2e', 'empty'):
        if len(sys.argv) != 3:
            print('usage: %s %s PATH' % (os.path.basename(__file__), sys.argv[1])); sys.exit(4)
        try:
            if sys.argv[1] == 'empty':
                print('WROTE %s' % empty_summary(sys.argv[2])); sys.exit(0)
            sys.exit((selftest if sys.argv[1] == 'selftest' else selftest_e2e)(os.path.abspath(sys.argv[2])))
        except Refused as e:
            print('REFUSED (test setup): %s' % e, flush=True); sys.exit(2)
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--collector-out', required=True, help='the Table V collector\'s output JSON (tidy file)')
    ap.add_argument('--lines', nargs='+', required=True, help='posterior-fraction JSONL file(s) of restricted_prior_lines_decision_map.py')
    ap.add_argument('--priors', required=True, help='folder of the prior-fraction files of restricted_prior_reweight_decision_map.py')
    ap.add_argument('--outdir', required=True); ap.add_argument('--prior-seed', type=int, default=7)
    A = ap.parse_args()
    for p in [A.collector_out] + A.lines:
        if not os.path.isfile(p):
            print('CONFIG-ERROR: %s does not exist' % p, flush=True); sys.exit(4)
    if os.path.exists(os.path.join(A.outdir, OUTNAME)):
        print('CONFIG-ERROR: %s exists (never overwritten)' % os.path.join(A.outdir, OUTNAME), flush=True); sys.exit(4)
    try:
        p, rc = run_build(A.collector_out, A.lines, A.priors, A.outdir, A.prior_seed)
    except Refused as e:
        print('REFUSED: %s' % e, flush=True); sys.exit(2)
    print('EXIT %d (%s)' % (rc, 'every row with at least two counted realisations ties back' if rc == 0 else 'some row does not tie back: see the lines above'), flush=True)
    sys.exit(rc)


if __name__ == '__main__':
    main()
