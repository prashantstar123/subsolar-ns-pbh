"""Result collector: reads the finished simulation runs, applies the walk test, the gap rule and the reweighting check, selects one valid run per line, and writes the final result file (tidy_final.json) with the values of Table IV and Table V, the coverage lists and the restricted-prior column.
Usage (v10): python collect_results.py OUT.json --sim-dir D [D ...] --ssm-dir D [D ...] --nt-dir D [D ...] --restricted SUMMARY.json [--nt-gauss-seeds 1-50]
     [the other v8 options]; the selftest, restricted-check and inventory subcommands are those of v8.
Usage:
  python collect_results.py OUT.json --restricted SUMMARY.json [--expected-seeds 1-20] [--allow-incomplete-noise-maps]
  python collect_results.py restricted-check SUMMARY.json [--expected-seeds 1-20]
  python collect_results.py inventory OUT.json DIR [DIR ...] [--nlive N] --sim-dir D [D ...] --ssm-dir D [D ...] --nt-dir D [D ...] [--nlive 1000] [--evidence-sha SHA256 (overrides the pinned evidence_combine sha)]
"""
import os, sys, json, math, hashlib, argparse, importlib.util, datetime, csv, glob
import numpy as np
from scipy.stats import beta

R = 'ANALYSIS_ROOT/analysis/'
EC_DIR = R + 'codes/'
EC_PATH = EC_DIR + 'evidence_combine_v1.py'
FIXED_SHA256 = dict(nt_code_v5='5bc6ad9edeb58266f3e6b67c70ec9db43925a59ab9695812f69a6f24266432a3', pinned_point_v3='cc59c395444d2e04893ac96e147ce37d8546cadae0332d82e01aee1b3c3f28b6',
              evidence_combine='ca9528544cd20bd839f7a6962fe251fc31281167f0212e36c8f929da7941319b',
              evidence_combine_v1='2ce9d3a53a3d1601014310ea0ab267932859e671ca51e718e009d06a1826bfd4',
              sim_code='8511c8b70ec83000d630c329fc98bc5a82f867100a8197e49722bb1d3f53519e', ssm_code='3629d3512e896581c36aeccd8fdcfa579c3f0e4097bec74cc39d88fac81be70b',
              table='7d6fb0d6b385a0ea3a2373e40e9e239448b038ef5789ca43674017c066b8a342')
TABLE = R + 'eos_v4/lambda_table_nuc2000_sub_stdcrust_nofallback_v4b_clean_sortL05.npz'
RUNLISTS = [R + 'runlists/map_v14_jobs_v6.txt', R + 'runlists/noise_v14_jobs_v6.txt']
DRAW_ROLE = {1393: 'median', 914: 'pct5', 503: 'pct95', 1705: 'pct50', 1665: 'ext'}
REC_OLD = {'NSlow': 'NSlow[nuc]', 'NS': 'NS[nuc]', 'PBHlow': 'PBHlow'}
SIM_GWSS = {'GWSS_FS': '4096', 'GWSS_FMAX': '2048', 'GWSS_DPRIOR': '10,1000', 'GWSS_INJ_EXT': '4.0143,1.0136,0.6,0.4,1.0,1446995943.362'}
NOISE_PAIRS = [(0.5, 0.3), (0.5, 0.5), (0.8, 0.4), (0.7, 0.5), (0.6, 0.6)]
NOISE_SEEDS = list(range(1, 21))
def parse_seeds(spec):
    out = set()
    for part in str(spec).split(','):
        part = part.strip()
        if not part: continue
        if '-' in part: a, b = part.split('-', 1); out.update(range(int(a), int(b) + 1))
        else: out.add(int(part))
    if not out: raise CollectError('empty --expected-seeds %r' % spec)
    return sorted(out)
GW = 'ANALYSIS_ROOT/'
SIM_CODES = {
    FIXED_SHA256['sim_code']: dict(name='subsolar_injection_earlier_input_check.py', schema='subsolar_injection_fast_cl_v14 run identity 1', walk_limit=None, likelihood='MB', era='old'),
    '318d35dff277bbaa7eec1da9a6fc1c63e0ff17c2f6d1f44bcbbaf67065c59a4e': dict(name='subsolar_injection.py', schema='subsolar_injection_fast_cl_v15 run identity 1',
                                                                             walk_limit=500000, likelihood='MB', era='current'),
    '7a54eb849939da54939b5920eaed18e3b9f7efe6e3bfb12854ddb43513765e6b': dict(name='subsolar_injection_relative_binning.py', schema='subsolar_injection_fast_cl_v15 run identity 1',
                                                                             walk_limit=500000, likelihood='RB', era='current')}
RB_GWSS = {'GWSS_LIKELIHOOD': 'RB', 'GWSS_RB_EPSILON': '0.005', 'GWSS_RB_FIDUCIAL_RULE': 'injmatched_fitmismatched_v1'}
RB_TAG = '_rbe0.005'
WALK_SURVEY = dict(
    B=dict(table=R + 'walk_survey/walk_survey_runs_set_b.txt', table_sha256='4c3685b39df06a20197e5462ccef478336d8255b392bf728f8c0871e6c466895',
           failing=R + 'walk_survey/failing_walk_check_runs_set_b.txt', failing_sha256='471c9d0fd21bc4e91d70ed59372b54e9beefe7700f403e91582397d8533c4cd6'),
    A=dict(table=GW + 'walk_survey/walk_survey_runs_set_a.txt', table_sha256='f02af189018a9c001f9d6dce015b7f2de2abda90ebd10525c120b62e54886883',
           failing=GW + 'walk_survey/failing_walk_check_runs_set_a.txt', failing_sha256='d084341b5ca896a4aaedbe169ce3cb58c2f9890d291b011e98443694c7765dd7'))
WALK_LIMITS = dict(zero_accept_max=0.01, cut_short_max=0.01, p10_min=30.0, naccept_cut=60)
WALK_REC = np.dtype([('t', '<f8'), ('walks', '<i4'), ('accept', '<i4')])
WALK_GAP_MAX_S, WALK_SPAN_SLACK_S = 1800.0, 3600.0
REF_K = 3.0
REF_MEAN_K = 3.0
RB_CHECK_DIRS = [R + 'codes/rb_build/pointwise/results']
RB_REWEIGHT_DIR = R + 'rb_reweight_checks_v1'
RB_REWEIGHT_TOOL_SHA = '114a0011e8f9a4d6577137bb899e349b2751684423c842c18249579a48b82a06'
RB_REWEIGHT_LIMITS = dict(ess_min=100.0, dlnz_max=0.1, n_min=900)
RB_REWEIGHT_TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rb_reweight_check.py')
MBREP_RECORD = R + 'work/multibanded_repeat/multibanded_replacement.json'
MBREP_RECORD_SHA = 'c97ebefbbd2d63fb6d12d60620c2915dde6fb4f1e10ccded55450c3d8011becb'
MBREP_FIXED_TIME = '2026-12-15T20:00:00'
MBREP_FIXED_EPOCH = datetime.datetime(2026, 12, 15, 20, 0, 0, tzinfo=datetime.timezone(datetime.timedelta(hours=9))).timestamp()

ONSOURCE_GATES = {'H1': [514.0], 'L1': [174.0, 632.7]}
SSM_HYP = {'PBHlow': ('PBHlow', 0.05, None), 'PBH0.9': ('PBH', 0.9, None), 'PBH0.1': ('PBH', 0.1, None), 'PBH0.2': ('PBH', 0.2, None), 'PBH0.3': ('PBH', 0.3, None),
           'NS_loveq': ('NS', 0.7, False), 'NS_kappa1': ('NS', 0.7, True)}
SSM_SEEDS = (20261207, 20261208)
SSM_EXPECTED = {(h, True, 300.0): SSM_SEEDS for h in ('PBHlow', 'PBH0.9', 'NS_loveq', 'NS_kappa1', 'PBH0.1', 'PBH0.2', 'PBH0.3')}
SSM_EXPECTED.update({(h, False, 300.0): SSM_SEEDS for h in ('PBHlow', 'PBH0.9', 'NS_loveq')})
SSM_EXPECTED.update({(h, True, d): (20261207,) for h in ('PBHlow', 'PBH0.9', 'NS_loveq') for d in (600.0, 1200.0)})
NT_WINDOWS = [1267720256, 1267721280, 1267722304, 1267723328, 1267726037, 1267728085, 1267729109, 1267730133, 1267731157]
NT_GAUSS = list(range(1, 100))
NT_GAUSS_DESIGN = tuple(range(1, 100))
def parse_nt_gauss(spec):
    out = set()
    for part in str(spec).split(','):
        part = part.strip()
        if not part: continue
        try:
            if '-' in part:
                a, b = (int(x) for x in part.split('-', 1))
                if a > b: raise CollectError('--nt-gauss-seeds %r: reversed range %r' % (spec, part))
                out.update(range(a, b + 1))
            else: out.add(int(part))
        except ValueError: raise CollectError('--nt-gauss-seeds %r: %r is neither a seed nor a range a-b' % (spec, part))
    if not out: raise CollectError('empty --nt-gauss-seeds %r' % spec)
    bad = sorted(s for s in out if s not in NT_GAUSS_DESIGN)
    if bad: raise CollectError('--nt-gauss-seeds %r lists seed(s) %s outside 1-99, the Gaussian seeds of the noise-test design' % (spec, bad[:10]))
    return sorted(out)

class CollectError(Exception):
    pass

def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()

def load_ce(ec_sha=None):
    path, name = EC_DIR + 'evidence_combine.py', 'evidence_combine'; want = ec_sha or FIXED_SHA256['evidence_combine']
    if not os.path.exists(path): raise CollectError('%s does not exist' % path)
    s = sha256(path)
    if s != want: raise CollectError('evidence_combine.py has sha256 %s, pinned %s (the shared module changed: re-pin only on instruction)' % (s, want))
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    miss = [f for f in ('load_result', 'combine_records', 'pair_records', 'combine', 'MODULE_SHA256') if not hasattr(m, f)]
    if miss: raise CollectError('%s lacks %s (API changed: adapt this tool)' % (name, miss))
    if m.MODULE_SHA256 != s: raise CollectError('%s reports sha256 %s, file has %s' % (name, m.MODULE_SHA256, s))
    m.PATH, m.NAME, m.PINNED = path, name, True
    return m

def kr_wording(x):
    a = abs(x); w = 'not worth more than a bare mention' if a < 1 else ('positive' if a < 3 else ('strong' if a <= 5 else 'very strong'))
    return w
def wording_block(v, e):
    return dict(central=kr_wording(v), favours=('numerator' if v > 0 else ('denominator' if v < 0 else 'neither')), minus_1sigma=kr_wording(v - e), plus_1sigma=kr_wording(v + e),
                note='wording of the central value; the +-1 sigma entries show whether the error interval crosses a boundary of the wording scale')

def cp(k, n):
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1); hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k); return [float(lo), float(hi)]

def noise_stats(v, z, uz):
    v = np.asarray(v, float); n = len(v); d = v - z; k3, k0 = int((v > 3).sum()), int((v < 0).sum()); s = float(v.std(ddof=1)) if n > 1 else float('nan')
    return dict(n=n, noise_free=float(z), noise_free_err=float(uz), median=float(np.median(v)), strong=k3, strong_ci=cp(k3, n), below_zero=k0, wrong_sign_ci=cp(k0, n),
                below_noise_free=int((v < z).sum()), shift=float(d.mean()), shift_sd=s, shift_err=float(math.sqrt(s**2/n + uz**2)),
                shift_err_without_u_zero=float(s/math.sqrt(n)), shift_rule='sqrt(s^2/N + u_zero^2), s = sd(ln B, ddof 1), N = n, u_zero = error of the noise-free ln B',
                min=float(v.min()), strong_other=int((v < -3).sum()), values=v.tolist())

def nt_statistic(gauss, real, obs):
    g = np.asarray(gauss, float); N = len(g); b = int((g >= obs).sum()); rr = np.asarray(real, float)
    ul = float(beta.ppf(0.95, b + 1, N - b)) if b < N else 1.0
    return dict(N=N, b=b, b_over_N=b/N if N else None, p_MC=(b + 1)/(N + 1), upper95_one_sided=ul, upper95_rule='Clopper-Pearson one-sided: beta.ppf(0.95, b+1, N-b); = 1 - 0.05^(1/N) for b = 0',
                N_real=len(rr), b_real=int((rr >= obs).sum()), observed_gated_lnBs=float(obs))

def read_integrity(dirs):
    import re as _re
    files, runs, seen = {}, {}, set()
    roots = set()
    for top in dirs:
        a = os.path.abspath(top); roots.add(a); b = a
        for _ in range(3): b = os.path.dirname(b); roots.add(b)
    cand = []
    for r0 in sorted(roots):
        if not os.path.isdir(r0): continue
        deep = any(os.path.abspath(t) == r0 or r0.startswith(os.path.abspath(t) + os.sep) for t in dirs)
        it = os.walk(r0) if deep else [(r0, [], os.listdir(r0))] + [(os.path.join(r0, x), [], os.listdir(os.path.join(r0, x))) for x in sorted(os.listdir(r0))
                                                                      if x.startswith('logs') and os.path.isdir(os.path.join(r0, x))]
        for d, sub, fs in it:
            if deep: sub[:] = [x for x in sub if not x.startswith('.')]
            for f in fs:
                if f in ('DONE', 'DONE.txt', 'SHA256SUMS_collected.txt', 'NODE_MANIFEST.sha256') or f.endswith('.DONE'): cand.append(os.path.join(d, f))
    for path in cand:
        if path in seen: continue
        seen.add(path); d, f = os.path.dirname(path), os.path.basename(path)
        try: txt = open(path, errors='replace').read()
        except OSError: continue
        if f == 'DONE':
            try: j = json.loads(txt)
            except ValueError: raise CollectError('%s: DONE marker is not JSON' % path)
            for k, kk in (('result', 'result_sha256'), ('config', 'config_sha256')):
                if j.get(kk): files.setdefault(os.path.join(d, os.path.basename(str(j.get(k) or ''))), []).append((j[kk], path))
            runs.setdefault(j.get('run') or os.path.basename(d), []).append(('DONE', j.get('result_sha256'), path))
        elif f in ('SHA256SUMS_collected.txt', 'NODE_MANIFEST.sha256'):
            for line in txt.splitlines():
                m = _re.match(r'^([0-9a-f]{64})\s+\*?(.+)$', line.strip())
                if m: files.setdefault(os.path.normpath(os.path.join(d, m.group(2))), []).append((m.group(1), path))
        elif f == 'DONE.txt':
            for line in txt.splitlines():
                kv = dict(t.split('=', 1) for t in line.split() if '=' in t)
                if kv.get('run') and kv.get('sha256'): runs.setdefault(kv['run'], []).append(('DONE.txt', kv['sha256'], path))
        else:
            t = txt.split(); kv = {t[i]: t[i + 1] for i in range(0, len(t) - 1, 2)}
            if kv.get('result', '-') not in ('-', '') and kv.get('sha256', '-') not in ('-', ''): files.setdefault(os.path.join(d, os.path.basename(kv['result'])), []).append((kv['sha256'], path)); runs.setdefault(kv.get('run', f[:-5]), []).append(('n01 DONE', kv['sha256'], path))
            if kv.get('config_sha256', '-') not in ('-', ''): runs.setdefault(kv.get('run', f[:-5]), []).append(('n01 DONE config', kv['config_sha256'], path))
            runs.setdefault(kv.get('run', f[:-5]), []).append(('n01 DONE (no result)' if kv.get('result', '-') in ('-', '') else 'n01 DONE seen', None, path))
    return files, runs

_SHA_CACHE = {}
def _sha(path):
    path = os.path.abspath(path)
    if path not in _SHA_CACHE: _SHA_CACHE[path] = sha256(path)
    return _SHA_CACHE[path]

def read_records(dirs):
    import re as _re
    Rr = dict(desktop={}, cluster={}, queue={}, manifest={}, failed={}, bad=[])
    roots = set()
    for top in dirs:
        a = os.path.abspath(top); roots.add(a); b = a
        for _ in range(3): b = os.path.dirname(b); roots.add(b)
    cand, seen = [], set()
    for r0 in sorted(roots):
        if not os.path.isdir(r0): continue
        deep = any(os.path.abspath(t) == r0 or r0.startswith(os.path.abspath(t) + os.sep) for t in dirs)
        it = os.walk(r0) if deep else [(r0, [], os.listdir(r0))] + [(os.path.join(r0, x), [], os.listdir(os.path.join(r0, x))) for x in sorted(os.listdir(r0)) if x.startswith('logs') and os.path.isdir(os.path.join(r0, x))]
        for d, sub, fs in it:
            if deep: sub[:] = [x for x in sub if not x.startswith('.')]
            for f in fs:
                if f in ('DONE', 'DONE.txt', 'SHA256SUMS_collected.txt', 'NODE_MANIFEST.sha256') or f.endswith('.DONE') or f.endswith('.FAILED'): cand.append(os.path.abspath(os.path.join(d, f)))
    for path in cand:
        if path in seen: continue
        seen.add(path); d, f = os.path.dirname(path), os.path.basename(path)
        try: txt = open(path, errors='replace').read()
        except OSError as e: Rr['bad'].append('%s unreadable (%s)' % (path, e)); continue
        if f == 'DONE':
            try: j = json.loads(txt)
            except ValueError: Rr['bad'].append('%s: DONE marker is not JSON' % path); continue
            if not isinstance(j, dict): Rr['bad'].append('%s: DONE marker is not a JSON object' % path); continue
            Rr['desktop'][d] = (j, path)
        elif f.endswith('.DONE'):
            t = txt.split(); kv = dict(zip(t[0::2], t[1::2])); run = kv.get('run') or f[:-5]
            Rr['cluster'].setdefault(run, []).append((kv, path))
        elif f.endswith('.FAILED'):
            t = txt.split(); Rr['failed'].setdefault((t[1] if len(t) > 1 and t[0] == 'run' else f[:-7]), []).append(path)
        elif f == 'DONE.txt':
            for line in txt.splitlines():
                kv = dict(x.split('=', 1) for x in line.split() if '=' in x)
                if kv.get('run') and kv.get('sha256'): Rr['queue'].setdefault(kv['run'], []).append((kv['sha256'], path))
        else:
            for line in txt.splitlines():
                m = _re.match(r'^([0-9a-f]{64})\s+\*?(.+)$', line.strip())
                if m: Rr['manifest'].setdefault(os.path.normpath(os.path.join(d, m.group(2))), []).append((m.group(1), path))
    return Rr

def completion(rec, Rr):
    out = []; d = os.path.abspath(rec['dir']); res = rec['result']; cfg = os.path.join(d, rec['label'] + '_config.json'); rid = (rec.get('config') or {}).get('run_id')
    run = os.path.basename(d); kind = src = None
    if d in Rr['desktop']:
        j, src = Rr['desktop'][d]; kind = 'desktop DONE'
        if not res: out.append('%s: completion record %s exists but its result is missing' % (d, src))
        else:
            if j.get('label') != rec['label'] or j.get('run_id') != rid: out.append('%s: DONE label/run_id %r/%r differ from the config %r/%r' % (d, j.get('label'), j.get('run_id'), rec['label'], rid))
            if os.path.basename(str(j.get('result'))) != os.path.basename(res) or os.path.basename(str(j.get('config'))) != os.path.basename(cfg): out.append('%s: DONE names other files (%s, %s)' % (d, j.get('result'), j.get('config')))
            if _sha(res) != j.get('result_sha256'): out.append('result %s changed after completion (sha256 %s, DONE %s)' % (res, _sha(res)[:16], str(j.get('result_sha256'))[:16]))
            if _sha(cfg) != j.get('config_sha256'): out.append('config %s changed after completion (sha256 %s, DONE %s)' % (cfg, _sha(cfg)[:16], str(j.get('config_sha256'))[:16]))
    else:
        cands = Rr['cluster'].get(run, []); X = os.path.dirname(os.path.dirname(d))
        same = [c for c in cands if os.path.dirname(os.path.dirname(c[1])) == X]; use = same or cands
        if use:
            if len({(c[0].get('result', '-'), c[0].get('sha256'), c[0].get('config_sha256')) for c in use}) > 1: out.append('%s: %d different completion records for run %s: %s' % (d, len(use), run, [c[1] for c in use]))
            kv, src = use[0]; kind = 'cluster DONE'; rr = kv.get('result', '-')
            if rr in ('-', ''):
                if res: out.append('%s: cluster record %s names no result (test job), but a result is present' % (d, src)); kind = None
            elif not res: out.append('%s: completion record %s names %s but the result is missing' % (d, src, os.path.basename(rr)))
            else:
                if kv.get('rc') != '0': out.append('%s: cluster record %s has rc %s' % (d, src, kv.get('rc')))
                if kv.get('run_id') != rid: out.append('%s: cluster record run_id %s, config run_id %s' % (d, kv.get('run_id'), rid))
                if os.path.basename(rr) != os.path.basename(res): out.append('%s: cluster record names %s, the result is %s' % (d, os.path.basename(rr), os.path.basename(res)))
                if _sha(res) != kv.get('sha256'): out.append('result %s changed after completion (sha256 %s, %s records %s)' % (res, _sha(res)[:16], os.path.basename(src), str(kv.get('sha256'))[:16]))
                if _sha(cfg) != kv.get('config_sha256'): out.append('config %s changed after completion (sha256 %s, %s records %s)' % (cfg, _sha(cfg)[:16], os.path.basename(src), str(kv.get('config_sha256'))[:16]))
    if res and kind is None:
        fl = Rr['failed'].get(run)
        out.append('%s: result without a producer completion record (desktop <run dir>/DONE or cluster logs/<run>.DONE)%s; a transport manifest is not enough' % (res, (' (FAILED marker %s)' % fl[0]) if fl else ''))
    for pth in [x for x in (res, cfg) if x and os.path.exists(x)]:
        for shv, src2 in Rr['manifest'].get(os.path.normpath(os.path.abspath(pth)), []):
            if _sha(pth) != shv: out.append('%s differs from the transport manifest %s' % (pth, src2))
    for shv, src2 in Rr['queue'].get(run, []):
        if res and shv not in ('-', '') and _sha(res) != shv: out.append('result %s differs from the queue log %s' % (res, src2))
    return kind, src, out

def integrity_issues(rec, integ):
    files, runs = integ; out, checked = [], []
    for kind, path in (('result', rec['result']), ('config', os.path.join(rec['dir'], rec['label'] + '_config.json'))):
        if not path: continue
        for sha, src in files.get(os.path.normpath(path), []):
            h = sha256(path); checked.append(src)
            if h != sha: out.append('%s %s has sha256 %s, %s records %s' % (kind, path, h[:16], src, sha[:16]))
    for kind, sha, src in runs.get(os.path.basename(rec['dir']), []):
        if kind == 'DONE.txt' and rec['result']:
            h = sha256(rec['result']); checked.append(src)
            if h != sha: out.append('result %s has sha256 %s, %s records %s' % (rec['result'], h[:16], src, sha[:16]))
    return out, sorted(set(checked))

def scan(dirs):
    recs, orphans = [], []
    for top in dirs:
        if not os.path.isdir(top): raise CollectError('not a directory: %s' % top)
        for d, sub, files in os.walk(top):
            sub[:] = sorted(x for x in sub if not x.startswith('.'))
            cfgs = {f[:-len('_config.json')] for f in files if f.endswith('_config.json')}
            ress = {f[:-len('_result.json')] for f in files if f.endswith('_result.json')}
            for lab in sorted(ress - cfgs): orphans.append(os.path.join(d, lab + '_result.json'))
            job = json.load(open(os.path.join(d, 'job.json'))) if 'job.json' in files else None
            for lab in sorted(cfgs):
                c = json.load(open(os.path.join(d, lab + '_config.json')))
                if c.get('label') != lab: raise CollectError('%s: config label %r differs from its file name' % (os.path.join(d, lab + '_config.json'), c.get('label')))
                rp = os.path.join(d, lab + '_result.json') if lab in ress else None
                recs.append(dict(dir=d, label=lab, config=c, result=rp, job=job))
    if orphans: raise CollectError('%d result file(s) without their <label>_config.json (configuration cannot be checked): %s' % (len(orphans), orphans[:5]))
    Rr = read_records(dirs)
    if Rr['bad']: raise CollectError('unreadable completion records: %s' % Rr['bad'][:5])
    probs = []
    for rec in recs:
        kind, src, bad = completion(rec, Rr); rec['completion'] = dict(kind=kind, record=src); probs += bad
    if probs: raise CollectError('%d completion problem(s); a production result enters only with an unchanged producer completion record: %s%s' % (len(probs), '; '.join(probs[:10]), ' ... (%d more)' % (len(probs) - 10) if len(probs) > 10 else ''))
    return recs

def parse_line(line):
    p = line.split(); kv = dict(t.split('=', 1) for t in p[6:])
    return dict(m1=float(p[0]), m2=float(p[1]), chi=float(p[2]), snr=float(p[3]), inj=p[4], rec=p[5], kv=kv,
                draw=int(kv['GWSS_INJ_DRAW']) if 'GWSS_INJ_DRAW' in kv else None, nseed=int(kv['GWSS_NOISE_SEED']) if 'GWSS_NOISE_SEED' in kv else None)

def _canon(x): return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False)
def identity_hashes(I):
    rid = hashlib.sha256(_canon(I).encode()).hexdigest()[:12]
    rkey = hashlib.sha256(_canon(dict(I, argv=dict(I['argv'], npool=None), gwss={k: v for k, v in I['gwss'].items() if k != 'GWSS_SAMPLER_SEED'})).encode()).hexdigest()[:12]
    return rid, rkey

def read_walk_survey():
    out = {}
    for desk, f in sorted(WALK_SURVEY.items()):
        for kind in ('table', 'failing'):
            if not os.path.isfile(f[kind]): raise CollectError('walk survey file missing: %s' % f[kind])
            if sha256(f[kind]) != f[kind + '_sha256']: raise CollectError('walk survey file %s has sha256 %s, pinned %s' % (f[kind], sha256(f[kind])[:16], f[kind + '_sha256'][:16]))
        fail = {x.strip() for x in open(f['failing']) if x.strip()}
        rows, nsum = {}, None
        for line in open(f['table']):
            p = line.split()
            if len(p) >= 9 and p[1].isdigit() and p[2] in ('y', 'n'):
                if p[0] in rows: raise CollectError('walk survey %s: run %s listed twice' % (desk, p[0]))
                rows[p[0]] = (p[2] == 'y')
            if line.startswith('SUMMARY: runs '): nsum = int(p[2])
        if nsum != len(rows): raise CollectError('walk survey %s: %d run rows read, its summary line says %s' % (desk, len(rows), nsum))
        unk = sorted(fail - set(rows))
        if unk: raise CollectError('walk survey %s: failing runs not in its table: %s' % (desk, unk[:3]))
        for lab, fin in rows.items():
            if lab in out: raise CollectError('walk survey: run %s in the tables of two desktops' % lab)
            out[lab] = dict(desktop=desk, finished=fin, failing=(lab in fail))
    return out

def old_run_validity(rec, survey):
    lab = rec['label']; s = survey.get(lab[5:] if lab.startswith('fast_') else lab)
    if s is None: return 'invalid', 'old code (walk limit 5000) and not in the walk survey of 11 Dec: no walk check'
    if s['failing']: return 'invalid', 'old code (walk limit 5000): failed the walk survey of 11 Dec (Desktop %s); rerun with the current code' % s['desktop']
    if not s['finished']: return 'invalid', 'old code (walk limit 5000): still running at the walk survey of 11 Dec (Desktop %s), so the finished run has no walk check' % s['desktop']
    return 'valid', 'old code: passed the walk survey of 11 Dec (Desktop %s)' % s['desktop']

def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)

def _int_num(x):
    return isinstance(x, int) and not isinstance(x, bool)

def _finite(x):
    try: return x is not None and not isinstance(x, bool) and math.isfinite(float(x))
    except (TypeError, ValueError): return False

def sampler_record(d, label, result, limit):
    f = os.path.join(d, label + '_dynesty.pickle')
    if not os.path.isfile(f): return dict(ok=False, error='no final sampler record (%s)' % os.path.basename(f))
    try:
        import dill
        with open(f, 'rb') as fh: Rr = dill.load(fh)
        ps, logz, nl = list(Rr['proposal_stats']), np.asarray(Rr['logz'], float), int(Rr['nlive'])
    except Exception as e:
        return dict(ok=False, error='unreadable final sampler record (%s)' % repr(e)[:200])
    try:
        rj = json.load(open(result)); lnbf = float(rj['log_evidence']) - float(rj['log_noise_evidence'])
    except Exception as e:
        return dict(ok=False, error='result without log_evidence and log_noise_evidence (%s)' % type(e).__name__)
    if not (len(logz) and math.isfinite(logz[-1]) and abs(logz[-1] - lnbf) <= 1e-4):
        return dict(ok=False, error='the final sampler record does not belong to this result (its last ln Z differs from the result by more than 1e-4)')
    walk = [x for x in ps if isinstance(x, dict) and 'accept' in x and 'reject' in x]
    unif = sum(1 for x in ps if isinstance(x, dict) and 'n_proposals' in x); live = sum(1 for x in ps if x is None)
    if len(walk) + unif + live != len(ps): return dict(ok=False, error='final sampler record with entries of unknown kind')
    if live != nl: return dict(ok=False, error='final sampler record: %d final live points for %d live points' % (live, nl))
    if not walk: return dict(ok=False, error='final sampler record without walk points')
    acc = np.array([x['accept'] for x in walk], float); tot = acc + np.array([x['reject'] for x in walk], float)
    if not (np.all(np.isfinite(tot)) and np.all(acc >= 0)): return dict(ok=False, error='final sampler record not finite')
    cs = (tot >= limit) & (acc < WALK_LIMITS['naccept_cut'])
    return dict(ok=True, file=os.path.basename(f), walk_points=int(len(walk)), prior_draws=int(unif), final_live_points=int(live), share_zero_accepted=float(np.mean(acc == 0)),
                share_at_walk_limit_reported_only=float(np.mean(tot >= limit)), share_cut_short=float(np.mean(cs)), cut_short=int(np.sum(cs)), walk_length_max=int(tot.max()))

def walk_test(rec):
    d, lab, res = rec['dir'], rec['label'], rec['result']; limit = rec['config']['identity'].get('walk_limit'); nums, why = {}, []
    f = os.path.join(d, lab + '_walk_gate_v15.json'); a = None
    if os.path.isfile(f):
        try: s = json.load(open(f))
        except ValueError as e: return False, 'unreadable end-of-run walk summary (%s)' % e, nums
        if not isinstance(s, dict) or s.get('label') != lab: return False, 'the end-of-run walk summary names another run', nums
        a = s.get('walk_attempts') or {}
        if not isinstance(a, dict) or a.get('available') is not True: return False, 'no attempt record (%s)' % (a.get('error', 'not available') if isinstance(a, dict) else 'walk_attempts is not an object'), nums
        keys = ('attempts', 'share_zero_accepted', 'share_at_walk_limit', 'accepted_p10_second_half', 'walk_length_max', 'walk_limit')
        badk = [k for k in keys if not _num(a.get(k))] + [k for k in ('attempts', 'walk_limit') if _num(a.get(k)) and not _int_num(a.get(k))]
        if badk: return False, 'end-of-run walk summary: field(s) %s missing or not a real JSON number (%s)' % (', '.join(badk), ', '.join('%s=%r' % (k, a.get(k)) for k in badk)), nums
        if a['attempts'] <= 0: return False, 'attempt record empty', nums
        nums.update(summary=os.path.basename(f), summary_attempts=a['attempts'], summary_share_at_walk_limit_reported_only=a['share_at_walk_limit'], summary_gate_reported_only=s.get('walk_gate'))
        if a['walk_limit'] != limit: why.append('end-of-run summary walk limit %s, run identity %s' % (a['walk_limit'], limit))
    else: nums['summary'] = 'not present beside the result (not collected): the attempt-count cross-check with it is skipped; the raw and sampler records decide'
    fs = sorted(glob.glob(os.path.join(glob.escape(d), 'walk_attempts_*.bin'))); raw = None
    bad = [os.path.basename(x) for x in fs if os.path.getsize(x) % WALK_REC.itemsize]
    if not fs: why.append('no raw attempt files')
    elif bad: why.append('raw attempt file with a partial record: %s' % ', '.join(bad))
    else:
        r = np.concatenate([np.fromfile(x, dtype=WALK_REC) for x in fs])
        if len(r) == 0: why.append('empty raw attempt record')
        elif not np.all(np.isfinite(r['t'])): why.append('raw attempt record with non-finite times')
        else:
            r = r[np.argsort(r['t'], kind='stable')]; t = r['t']; h = r[t >= 0.5*(t[0] + t[-1])]; gaps = np.diff(t)
            cs = (r['walks'] >= limit) & (r['accept'] < WALK_LIMITS['naccept_cut'])
            raw = dict(attempts=int(len(r)), files=len(fs), share_zero_accepted=float(np.mean(r['accept'] == 0)), share_at_walk_limit_reported_only=float(np.mean(r['walks'] >= limit)),
                       share_cut_short=float(np.mean(cs)), cut_short=int(np.sum(cs)), accepted_p10_second_half=float(np.percentile(h['accept'], 10)),
                       max_gap_s=float(gaps.max()) if len(gaps) else 0.0, span_s=float(t[-1] - t[0]))
            try: st_ = json.load(open(res)).get('sampling_time'); raw['sampling_time_s'] = float(st_) if _num(st_) else float('nan')
            except Exception: raw['sampling_time_s'] = float('nan')
            nums['raw_attempt_record'] = raw
            if a is not None and raw['attempts'] != a['attempts']: why.append('raw attempt record holds %d walks, the end-of-run summary %d' % (raw['attempts'], a['attempts']))
            if raw['share_zero_accepted'] > WALK_LIMITS['zero_accept_max']: why.append('raw record: share of walks without an accepted step %.4f > 0.01' % raw['share_zero_accepted'])
            if raw['share_cut_short'] > WALK_LIMITS['cut_short_max']: why.append('raw record: share of walks cut short %.4f > 0.01' % raw['share_cut_short'])
            if raw['cut_short'] > 0: why.append('final walk length not recorded and %d walk(s) of the raw record cut short (at the limit with fewer than 60 accepted steps)' % raw['cut_short'])
            if raw['accepted_p10_second_half'] < WALK_LIMITS['p10_min']: why.append('raw record: 10th percentile of accepted steps (second half in time) %.1f < 30' % raw['accepted_p10_second_half'])
            if raw['max_gap_s'] > WALK_GAP_MAX_S: why.append('attempt record has a gap of %.0f s (> %.0f s): attempts may be missing' % (raw['max_gap_s'], WALK_GAP_MAX_S))
            if not math.isfinite(raw['sampling_time_s']): why.append('result without sampling_time: the coverage of the attempt record cannot be verified')
            elif raw['span_s'] < raw['sampling_time_s'] - WALK_SPAN_SLACK_S:
                why.append('attempt record spans %.0f s of a %.0f s run (more than %.0f s missing): attempts may be missing' % (raw['span_s'], raw['sampling_time_s'], WALK_SPAN_SLACK_S))
    sr = sampler_record(d, lab, res, limit); nums['sampler_record'] = sr
    if not sr['ok']: why.append('sampler record: %s' % sr['error'])
    else:
        if sr['share_zero_accepted'] > WALK_LIMITS['zero_accept_max']: why.append('sampler record: share of walk points without an accepted step %.4f > 0.01' % sr['share_zero_accepted'])
        if sr['share_cut_short'] > WALK_LIMITS['cut_short_max']: why.append('sampler record: share of walk points cut short %.4f > 0.01' % sr['share_cut_short'])
        if raw is not None and raw['attempts'] < sr['walk_points']: why.append('attempt record incomplete: %d recorded walks for %d walk points in the sampler record' % (raw['attempts'], sr['walk_points']))
    return (not why), ('; '.join(why) if why else 'pass'), nums

def sim_keys_of(I, CE):
    I14 = dict(I, schema='subsolar_injection_fast_cl_v14 run identity 1'); dk, _ = CE.data_key_from_identity(I14); pk, _ = CE.prior_key_from_identity(I14)
    return dk, pk

def sim_key_from_config(rec, nlive):
    c = rec['config']; I = c['identity']; a = I['argv']; g = I['gwss']; inp = I['inputs']; where = rec['dir']
    code = SIM_CODES.get(inp.get('code_sha256'))
    if code is None: raise CollectError('%s: produced by another simulation code (sha256 %s)' % (where, inp.get('code_sha256')))
    if I.get('schema') != code['schema']: raise CollectError('%s: identity schema %r, the %s code writes %r' % (where, I.get('schema'), code['name'], code['schema']))
    if I.get('walk_limit') != code['walk_limit']: raise CollectError('%s: walk limit %r in the identity, the %s code records %r' % (where, I.get('walk_limit'), code['name'], code['walk_limit']))
    rid, rkey = identity_hashes(I)
    if c.get('run_id') != rid or c.get('repeat_key') != rkey: raise CollectError('%s: run_id/repeat_key %s/%s of the config are not those of its identity (%s/%s)' % (where, c.get('run_id'), c.get('repeat_key'), rid, rkey))
    lik = 'RB' if any(k in g for k in RB_GWSS) else 'MB'
    if code['likelihood'] == 'RB':
        if lik != 'RB': raise CollectError('%s: %s without the relative-binning settings (multibanded mode of v16rb is not part of the design)' % (where, code['name']))
        for k, v in RB_GWSS.items():
            if g.get(k) != v: raise CollectError('%s: %s = %r, the relative-binning noise maps need %r' % (where, k, g.get(k), v))
        if RB_TAG + '_v14_' + c['run_id'] not in c['label']: raise CollectError('%s: relative-binning label without %s before _v14_<run ID>' % (where, RB_TAG))
    elif lik == 'RB' or '_rbe' in c['label']: raise CollectError('%s: relative-binning settings or label with the %s code' % (where, code['name']))
    if inp['table_sha256'] != FIXED_SHA256['table'] or inp['rectable_sha256'] != FIXED_SHA256['table']: raise CollectError('%s: another EOS table (sha256 %s / %s)' % (where, inp['table_sha256'], inp['rectable_sha256']))
    if g.get('GWSS_TABLE') != os.path.basename(TABLE): raise CollectError('%s: GWSS_TABLE %r' % (where, g.get('GWSS_TABLE')))
    for k, v in SIM_GWSS.items():
        if g.get(k) != v: raise CollectError('%s: %s = %r, the design of the simulations needs %r' % (where, k, g.get(k), v))
    extra = set(g) - set(SIM_GWSS) - {'GWSS_TABLE', 'GWSS_NSAMAX', 'GWSS_INJ_DRAW', 'GWSS_NOISE_SEED', 'GWSS_SAMPLER_SEED'} - (set(RB_GWSS) if lik == 'RB' else set())
    if 'GWSS_SAMPLER_SEED' in g:
        if not (isinstance(g['GWSS_SAMPLER_SEED'], str) and g['GWSS_SAMPLER_SEED'].isdigit()): raise CollectError('%s: GWSS_SAMPLER_SEED %r is not a decimal integer' % (where, g['GWSS_SAMPLER_SEED']))
        if c.get('sampler_seed') != int(g['GWSS_SAMPLER_SEED']): raise CollectError('%s: config sampler_seed %r differs from GWSS_SAMPLER_SEED %s' % (where, c.get('sampler_seed'), g['GWSS_SAMPLER_SEED']))
    if extra: raise CollectError('%s: GWSS settings outside the run lists: %s' % (where, sorted(extra)))
    if a['chi'] != 0.0 or a['snr_target'] != 9.0 or a['nlive'] != nlive: raise CollectError('%s: chi %r, snr %r, nlive %r (need 0, 9, %d)' % (where, a['chi'], a['snr_target'], a['nlive'], nlive))
    if a['recovery'] == 'NS': recq = 'NSlow' if g.get('GWSS_NSAMAX') == '0.05' else ('NS' if 'GWSS_NSAMAX' not in g else None)
    elif a['recovery'] == 'PBHlow' and 'GWSS_NSAMAX' not in g: recq = 'PBHlow'
    else: recq = None
    if recq is None: raise CollectError('%s: recovery %r with GWSS_NSAMAX %r is not one of the run-list recoveries' % (where, a['recovery'], g.get('GWSS_NSAMAX')))
    draw = int(g['GWSS_INJ_DRAW']) if 'GWSS_INJ_DRAW' in g else None
    if (a['injection'] == 'NS') != (draw is not None): raise CollectError('%s: injection %s with GWSS_INJ_DRAW %r' % (where, a['injection'], draw))
    if draw is not None and draw not in DRAW_ROLE: raise CollectError('%s: injected draw %d is not one of the draws of the design %s' % (where, draw, sorted(DRAW_ROLE)))
    if not c['label'].endswith('_v14_' + c['run_id']): raise CollectError('%s: label does not end with _v14_<run ID>' % where)
    if rec['job'] is not None:
        j = rec['job']; pl = parse_line(j['line'])
        same = (j.get('label') == c['label'] and j.get('run_id') == c['run_id'] and j.get('code_sha256') == inp['code_sha256'] and j.get('table_sha256') == FIXED_SHA256['table']
                and pl['m1'] == a['m1'] and pl['m2'] == a['m2'] and pl['chi'] == a['chi'] and pl['snr'] == a['snr_target'] and pl['inj'] == a['injection'] and pl['rec'] == recq
                and all(g.get(k) == v for k, v in pl['kv'].items()) and j.get('nlive') == a['nlive'])
        if not same: raise CollectError('%s: job.json disagrees with the config (label/run ID/code/table/line)' % where)
    nseed = int(g['GWSS_NOISE_SEED']) if 'GWSS_NOISE_SEED' in g else None
    return (a['m1'], a['m2'], a['injection'], DRAW_ROLE[draw] if draw is not None else '-', recq, nseed), draw, lik, code

def ssm_key_from_config(rec, nlive):
    c = rec['config']; I = c['identity']; s = I['settings']; where = os.path.join(rec['dir'], rec['label'])
    code = I['inputs'].get('code_sha256')
    if 'noise_test' in s or 'likelihood_rb' in s:
        if code != FIXED_SHA256['nt_code_v5']: raise CollectError('%s_config.json: %s config produced by code sha256 %s; only ssm_pe_h5_gated_seed_v5_noisetest.py (%s) is accepted' % (where, 'noise-test' if 'noise_test' in s else 'observed-RB', code, FIXED_SHA256['nt_code_v5'][:16]))
        why = rb_issue(s, I)
        if why: raise CollectError('%s_config.json: %s' % (where, why))
    else:
        if lik_class(s.get('likelihood'), where) != 'MB': raise CollectError('%s_config.json: relative-binning likelihood without settings.likelihood_rb (neither the main analysis nor an observed-RB run)' % where)
        if code != FIXED_SHA256['ssm_code']: raise CollectError('%s_config.json: on-source multibanded (main-analysis) run produced by code sha256 %s; only ssm_pe_h5_gated_seed_v3.py (%s) is accepted' % (where, code, FIXED_SHA256['ssm_code'][:16]))
    if s['model'] == 'NS' and I['inputs']['table_sha256'] != FIXED_SHA256['table']: raise CollectError('%s: another EOS table' % where)
    if s['nlive'] != nlive or s['fmax'] != 1600.0 or s['dmin'] != 5.0 or s['rolloff'] != 0.4: raise CollectError('%s: nlive/fmax/dmin/rolloff %r/%r/%r/%r differ from the design of the simulations' % (where, s['nlive'], s['fmax'], s['dmin'], s['rolloff']))
    hyp = [h for h, (m, b, k) in SSM_HYP.items() if m == s['model'] and abs(b - s['spin_bound']) < 1e-12 and (k is None or k == s['kappa1'])]
    if len(hyp) != 1: raise CollectError('%s: model %s, spin bound %r, kappa1 %r is not a main-analysis hypothesis' % (where, s['model'], s['spin_bound'], s.get('kappa1')))
    if not c['label'].endswith('_id' + c['run_id']): raise CollectError('%s: label does not end with _id<run ID>' % where)
    return hyp[0], s

def rb_issue(s, I):
    rb = s.get('likelihood_rb')
    if not isinstance(rb, dict): return 'no settings.likelihood_rb (the noise test and the observed statistic use relative binning)'
    if rb.get('likelihood') != 'RB': return 'likelihood_rb.likelihood %r (RB expected)' % rb.get('likelihood')
    if rb.get('epsilon') != 0.005: return 'RB epsilon %r (0.005 fixed in advance)' % rb.get('epsilon')
    if rb.get('chi') != 1: return 'RB chi %r (1 fixed in advance)' % rb.get('chi')
    if rb.get('fiducial_file_sha256') != FIXED_SHA256['pinned_point_v3']: return 'RB fiducial point sha256 %s (pinned point v3 %s fixed in advance)' % (str(rb.get('fiducial_file_sha256'))[:16], FIXED_SHA256['pinned_point_v3'][:16])
    on = [k for k, v in rb.items() if 'update' in str(k).lower() and v not in (False, None, 0, 'off', 'false', 'False')]
    if on: return 'fiducial update switched on (%s)' % on
    if not str(s.get('likelihood', '')).startswith('RelativeBinningGravitationalWaveTransient'): return 'settings.likelihood %r is not the relative-binning description' % str(s.get('likelihood'))[:50]
    if (I.get('versions') or {}).get('bilby') != '2.8.1': return 'bilby %r (2.8.1, whose RB default keeps the fiducial point fixed, as set in advance)' % (I.get('versions') or {}).get('bilby')
    if 'noise_test' in s and ((I.get('inputs') or {}).get('noise_test') or {}).get('params_sha256') != FIXED_SHA256['pinned_point_v3']:
        return 'injection point sha256 %s (pinned point v3 fixed in advance)' % str(((I.get('inputs') or {}).get('noise_test') or {}).get('params_sha256'))[:16]
    return None

def nt_key(s, where):
    nt = s.get('noise_test'); want = {'gauss': {'kind', 'seed'}, 'real': {'kind', 'gps'}, 'zero': {'kind'}}
    if not isinstance(nt, dict) or nt.get('kind') not in want or set(nt) != want[nt['kind']]: raise CollectError('%s: settings.noise_test %r is not {kind: gauss, seed} | {kind: real, gps} | {kind: zero}' % (where, nt))
    return ('zero', 0) if nt['kind'] == 'zero' else (nt['kind'], int(nt['seed']) if nt['kind'] == 'gauss' else int(nt['gps']))

def lik_class(text, where):
    t = (text or '').lower()
    if 'relativebinning' in t or 'relative binning' in t or t.startswith('rb'): return 'RB'
    if 'mbgravitationalwavetransient' in t or 'multiband' in t: return 'MB'
    raise CollectError('%s: settings.likelihood %r is neither relative binning (RB) nor multibanded (MB)' % (where, text))

class Tab:
    def __init__(self):
        if sha256(TABLE) != FIXED_SHA256['table']: raise CollectError('EOS table is not the v4b table fixed in advance')
        d = np.load(TABLE); L = d['Lambda']; ok = np.isfinite(L).sum(axis=1) > 10
        self.M = d['M']; self.R = d['R_km'][ok]; self.D = d['draw'][ok]; Lk = L[ok]; self.logL = np.log(np.where(np.isfinite(Lk) & (Lk > 0), Lk, np.nan))
    def row(self, draw):
        h = np.where(self.D == draw)[0]
        if len(h) != 1: raise CollectError('draw %d found %d times in the v4b table' % (draw, len(h)))
        return int(h[0])
    def lam(self, draw, m): return float(np.exp(np.interp(m, self.M, self.logL[self.row(draw)])))
    def fcut(self, draw, m1, m2):
        ie = self.row(draw); R1 = float(np.interp(m1, self.M, self.R[ie])); R2 = float(np.interp(m2, self.M, self.R[ie]))
        q = m2/m1; rl = 0.49*q**(2/3)/(0.6*q**(2/3) + np.log(1 + q**(1/3))); a = max(R2/rl, R1 + R2)
        return float(1/np.pi*np.sqrt(6.674e-11*(m1 + m2)*1.98847e30/(a*1e3)**3))

def read_restricted(path):
    if not path or not os.path.isfile(path): raise CollectError('restricted-prior summary not found: %r (every Table II row has a value)' % path)
    raw = open(path, 'rb').read()
    try: d = json.loads(raw)
    except ValueError as e: raise CollectError('%s: not JSON (%s)' % (path, e))
    codes = {k: v for k, v in d.items() if 'sha256' in str(k).lower() or str(k).lower() in ('codes', 'code')} if isinstance(d, dict) else {}
    if not (isinstance(d, dict) and str(d.get('kind', '')).startswith('restricted_noisemap_summary_v') and isinstance(d.get('rows'), list)):
        raise CollectError('%s: not the layout of restricted_noisemap_collect_v2/v3.py (a dict with kind restricted_noisemap_summary_v*, a list "rows", each row with pair, signal and th {"6": ...}); kind %r' % (path, d.get('kind') if isinstance(d, dict) else type(d).__name__))
    out = {}
    for i, r in enumerate(d['rows']):
        if not (isinstance(r, dict) and 'pair' in r and 'signal' in r and isinstance(r.get('th'), dict)): raise CollectError('%s: row %d lacks pair / signal / th' % (path, i))
        key = (str(r['pair']).replace(' ', ''), str(r['signal']))
        if key in out: raise CollectError('%s: two rows for %s %s' % (path, key[0], key[1]))
        out[key] = r
    return out, (d.get('code_sha256') or {}), hashlib.sha256(raw).hexdigest()
    flat = None
    if isinstance(d, list): flat = d
    elif isinstance(d, dict):
        for k in ('entries', 'rows', 'results'):
            if isinstance(d.get(k), list): flat = d[k]; break
    out = {}
    def put(pair, sig, rho, e, where):
        try: key = (str(pair).replace(' ', ''), str(sig), int(float(rho)))
        except (TypeError, ValueError): raise CollectError('%s: bad pair/signal/rho_th %r/%r/%r' % (path, pair, sig, rho))
        if key in out: raise CollectError('%s: two entries for %s' % (path, key))
        out[key] = e
    if flat is not None:
        for i, e in enumerate(flat):
            if not isinstance(e, dict) or not all(k in e for k in ('pair', 'signal', 'rho_th')): raise CollectError('%s: entry %d lacks pair/signal/rho_th' % (path, i))
            put(e['pair'], e['signal'], e['rho_th'], e, i)
    elif isinstance(d, dict):
        nest = {k: v for k, v in d.items() if '+' in str(k)}
        if not nest: raise CollectError('%s: neither a list of entries nor a nested {pair: {signal: {rho_th: ...}}} layout' % path)
        for pair, bysig in nest.items():
            for sig, byrho in bysig.items():
                for rho, e in byrho.items(): put(pair, sig, rho, e, (pair, sig, rho))
    else: raise CollectError('%s: unexpected top level %s' % (path, type(d).__name__))
    return out, codes, hashlib.sha256(raw).hexdigest()

def restricted_issue(r, expected):
    note = (' (row note: %s)' % r['note']) if r.get('note') else ''
    if r.get('seeds_expected') is not None and sorted(int(x) for x in r['seeds_expected']) != expected:
        return 'the summary row was made with expected seeds %s, the design needs %s-%s%s' % (r['seeds_expected'], expected[0], expected[-1], note)
    t = r['th'].get('6') if isinstance(r.get('th'), dict) else None
    if not isinstance(t, dict): return 'no rho_th 6 entry%s' % note
    miss = sorted(set(int(x) for x in (t.get('missing_seeds') or [])) | set(int(x) for x in (r.get('missing_seeds') or [])) | (set(expected) - set(int(x) for x in (r.get('seeds_used') or expected))))
    und = sorted(int(x) for x in (t.get('undefined_seeds') or []))
    if miss: return 'seed(s) %s missing%s' % (miss, note)
    if und: return 'seed(s) %s undefined at rho_th 6%s' % (und, note)
    if t.get('complete') is False or r.get('complete') is False: return 'marked incomplete%s' % note
    if t.get('n') != len(expected): return 'n = %r, the design needs %d seeds%s' % (t.get('n'), len(expected), note)
    try: mv, ev = float(t['mean_delta']), float(t['err_mean'])
    except (KeyError, TypeError, ValueError): return 'null statistics (mean_delta %r, err_mean %r)%s' % (t.get('mean_delta'), t.get('err_mean'), note)
    if not (math.isfinite(mv) and math.isfinite(ev) and ev >= 0): return 'non-finite statistics (mean_delta %r, err_mean %r)%s' % (mv, ev, note)
    return None

def restricted_issue_rb(r, ent):
    if not isinstance(r, dict): return 'the restricted-prior summary has no row for this pair and signal'
    note = (' (row note: %s)' % r['note']) if r.get('note') else ''
    t = r['th'].get('6') if isinstance(r.get('th'), dict) else None
    if not isinstance(t, dict): return 'no rho_th 6 entry%s' % note
    try: used = [int(x) for x in (r.get('seeds_used') or [])]
    except (TypeError, ValueError): return 'unreadable seeds_used%s' % note
    if used != list(ent['seeds']): return 'made from realisations %s, the row counts %s%s' % (used, ent['seeds'], note)
    lnb = r.get('lnB')
    if not isinstance(lnb, list) or len(lnb) != len(ent['values']) or any(not _finite(x) or abs(float(x) - v) > 1e-5 for x, v in zip(lnb, ent['values'])):
        return 'its per-realisation ln B are not those of the relative-binning runs of this row (made from other runs?)%s' % note
    nf = r.get('noise_free_lnB')
    if not _finite(nf) or abs(float(nf) - ent['noise_free']) > 1e-5: return 'its noise-free ln B is not the relative-binning zero-noise value of this row%s' % note
    if t.get('complete') is not True or r.get('complete') is not True: return 'marked incomplete%s' % note
    if sorted(int(x) for x in (t.get('undefined_seeds') or [])): return 'seed(s) %s undefined at rho_th 6%s' % (sorted(int(x) for x in t['undefined_seeds']), note)
    if t.get('n') != ent['n_counted']: return 'n = %r at rho_th 6, the row counts %d%s' % (t.get('n'), ent['n_counted'], note)
    try: mv, ev = float(t['mean_delta']), float(t['err_mean'])
    except (KeyError, TypeError, ValueError): return 'null statistics (mean_delta %r, err_mean %r)%s' % (t.get('mean_delta'), t.get('err_mean'), note)
    if not (math.isfinite(mv) and math.isfinite(ev) and ev >= 0): return 'non-finite statistics%s' % note
    return None

def rb_pointwise_names(dirs):
    out = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, '*.json'))):
            try: j = json.load(open(f))
            except Exception: continue
            if isinstance(j, dict) and j.get('code_sha256') == '7a54eb849939da54939b5920eaed18e3b9f7efe6e3bfb12854ddb43513765e6b' and j.get('pass_all') is True and j.get('finished') and isinstance(j.get('label'), str) and j['label']:
                out.setdefault(j['label'], f)
    return out

def rb_reweight_status(rec, folder, tool_sha):
    try: return rb_reweight_status_inner(rec, folder, tool_sha)
    except Exception as e: return False, 'reweighting check could not be read (%s: %s)' % (type(e).__name__, str(e)[:120]), None

def rb_reweight_status_inner(rec, folder, tool_sha):
    f = os.path.join(folder, rec['label'] + '_rbreweight.json')
    if not os.path.isfile(f): return False, 'no reweighting check (%s)' % os.path.basename(f), None
    try: j = json.load(open(f))
    except Exception as e: return False, 'unreadable reweighting check (%s)' % type(e).__name__, None
    why = []
    if not isinstance(j, dict): return False, 'reweighting check is not a JSON object', None
    if j.get('kind') != 'rb_reweight_check_v1' or j.get('test') is not False or (tool_sha and j.get('tool_sha256') != tool_sha): why.append('check file not written by the pinned rb_reweight_check.py for a real run')
    if j.get('label') != rec['label'] or j.get('run_id') != rec['config'].get('run_id') or j.get('result_sha256') != sha256(rec['result']): why.append('check file names another run or another result')
    if j.get('passed') is not True: why.append('the check does not say passed (passed %r)' % j.get('passed'))
    if not isinstance(j.get('rebuild_check'), dict) or j['rebuild_check'].get('passed') is not True: why.append('likelihood-reconstruction check not passed (%r)' % ((j.get('rebuild_check') or {}).get('passed') if isinstance(j.get('rebuild_check'), dict) else j.get('rebuild_check')))
    n, ess, dl = j.get('n'), j.get('ess'), j.get('dlnz')
    for fld, val, ok in (('n', n, _int_num(n) and _num(n)), ('ess', ess, _num(ess)), ('dlnz', dl, _num(dl))):
        if fld not in j: why.append('field %s missing' % fld)
        elif not ok: why.append('field %s is not a real JSON number%s (%s %r)' % (fld, ' (an integer)' if fld == 'n' else '', type(val).__name__, val))
    if _int_num(n) and n < RB_REWEIGHT_LIMITS['n_min']: why.append('reweighting with %r samples (< %d)' % (n, RB_REWEIGHT_LIMITS['n_min']))
    if _num(ess) and ess < RB_REWEIGHT_LIMITS['ess_min']: why.append('effective sample size %r < 100' % ess)
    if _num(dl) and abs(dl) > RB_REWEIGHT_LIMITS['dlnz_max']: why.append('evidence change %r beyond 0.1' % dl)
    return (not why), ('; '.join(why) if why else 'reweighting check passed'), {k: j.get(k) for k in ('n', 'ess', 'dlnz', 'tool_sha256')}

def read_mbrep_registration(path=None, pinned=None):
    path, pinned = path or MBREP_RECORD, pinned or MBREP_RECORD_SHA
    if not os.path.isfile(path): raise CollectError('replacement record of the multibanded repeat not found: %s' % path)
    raw = open(path, 'rb').read(); s = hashlib.sha256(raw).hexdigest()
    if s != pinned: raise CollectError('replacement record %s has sha256 %s, pinned %s: refused (the replacement rule uses only the designated file)' % (path, s, pinned))
    try: j = json.loads(raw)
    except ValueError as e: raise CollectError('replacement record %s is not JSON (%s)' % (path, e))
    F, P, Q = ((j.get(x) if isinstance(j, dict) else None) for x in ('replaces_failed_run', 'repeat', 'partner_run'))
    for name, d, ks in (('replaces_failed_run', F, ('run_id', 'result_sha256', 'config_sha256', 'check_file', 'check_file_sha256')),
                        ('repeat', P, ('run_id', 'repeat_key', 'label', 'code', 'code_sha256', 'data_key', 'prior_key')), ('partner_run', Q, ('run_id', 'result_sha256'))):
        bad = [x for x in ks if not (isinstance(d, dict) and isinstance(d.get(x), str) and d[x])]
        if bad: raise CollectError('replacement record %s: %s lacks %s' % (path, name, bad))
    if not (_int_num(P.get('sampler_seed')) and _int_num(P.get('npool'))): raise CollectError('replacement record %s: repeat sampler_seed / npool are not integers' % path)
    code = SIM_CODES.get(P['code_sha256'])
    if code is None or code['name'] != P['code'] or code['likelihood'] != 'MB' or code['era'] != 'current':
        raise CollectError('replacement record %s: repeat code %s (%s) is not the multibanded current code' % (path, P['code'], P['code_sha256'][:16]))
    if not str(j.get('fixed_time', '')).startswith(MBREP_FIXED_TIME.replace('T', ' ')): raise CollectError('replacement record %s: fixed time %r is not %s' % (path, j.get('fixed_time'), MBREP_FIXED_TIME))
    return dict(path=os.path.abspath(path), sha256=s, failed=F, repeat=P, partner=Q, fixed_time=MBREP_FIXED_TIME, rule=j.get('rule'))

def rb_limits_only(rec, folder, tool_sha):
    try:
        f = os.path.join(folder, rec['label'] + '_rbreweight.json')
        if not rec.get('result') or not os.path.isfile(f): return False, 'no result or no reweighting check file', None
        raw = open(f, 'rb').read(); j = json.loads(raw)
        if not isinstance(j, dict): return False, 'reweighting check is not a JSON object', None
        rs, why = sha256(rec['result']), []
        if j.get('kind') != 'rb_reweight_check_v1' or j.get('test') is not False or j.get('tool_sha256') != tool_sha: why.append('check file not written by the pinned tool for a real run')
        if j.get('label') != rec['label'] or j.get('run_id') != rec['config'].get('run_id') or j.get('result_sha256') != rs: why.append('check file names another run or another result')
        if not isinstance(j.get('rebuild_check'), dict) or j['rebuild_check'].get('passed') is not True: why.append('likelihood-reconstruction check not passed')
        if j.get('passed') is not False: why.append('the check does not say passed false (passed %r)' % j.get('passed'))
        n, ess, dl = j.get('n'), j.get('ess'), j.get('dlnz')
        if not (_int_num(n) and _num(n) and n >= RB_REWEIGHT_LIMITS['n_min']): why.append('n %r is not an integer >= %d' % (n, RB_REWEIGHT_LIMITS['n_min']))
        if not (_num(ess) and _num(dl)): why.append('ess / dlnz are not real JSON numbers (%r, %r)' % (ess, dl))
        lim = (['effective sample size %r < 100' % ess] if _num(ess) and ess < RB_REWEIGHT_LIMITS['ess_min'] else []) + (['evidence change %r beyond 0.1' % dl] if _num(dl) and abs(dl) > RB_REWEIGHT_LIMITS['dlnz_max'] else [])
        if not lim: why.append('no reweighting limit failed')
        if why: return False, '; '.join(why), None
        return True, 'failed only the reweighting limits (%s), reconstruction check passed' % '; '.join(lim), dict(
            check_file=os.path.basename(f), check_sha256=hashlib.sha256(raw).hexdigest(), result_sha256=rs, config_sha256=sha256(os.path.join(rec['dir'], rec['label'] + '_config.json')),
            n=n, ess=ess, dlnz=dl, limits_failed=lim)
    except Exception as e: return False, 'reweighting check could not be read (%s: %s)' % (type(e).__name__, str(e)[:120]), None

def mbrep_end_line(rec, run_id):
    import re as _re
    d = os.path.abspath(rec['dir']); base, name = os.path.dirname(os.path.dirname(d)), os.path.basename(d)
    logs = [os.path.join(base, x, name + '.log') for x in sorted(os.listdir(base)) if x.startswith('logs') and os.path.isfile(os.path.join(base, x, name + '.log'))]
    if len(logs) != 1: return None, ('no run log %s.log in a logs* folder beside the output folder %s' % (name, os.path.dirname(d)) if not logs else '%d run logs %s.log (one expected): %s' % (len(logs), name, logs))
    st = end = None; nst = 0
    with open(logs[0], 'rb') as fh:
        for raw in fh:
            if not raw.startswith(b'#RQ2 '): continue
            m = _re.match(r'^#RQ2 (START|END) (.*)$', raw.decode('utf-8', 'replace').rstrip('\n'))
            if not m: continue
            kv = dict(t.split('=', 1) for t in m.group(2).split() if '=' in t)
            if m.group(1) == 'START': st, end, nst = kv, None, nst + 1
            elif st is not None and kv.get('pid') == st.get('pid') and kv.get('host') == st.get('host'): end = kv
    if st is None: return None, 'run log %s has no START line' % logs[0]
    if st.get('run_id') != run_id: return None, 'run log %s: its last START names run %s' % (logs[0], st.get('run_id'))
    if end is None: return None, 'run log %s: no END line after the last START (still running, or stopped without its end line)' % logs[0]
    return dict(end, log=logs[0], starts=nst), 'end line found'

def mbrep_issues(rep, kk, k, kp, rb_sel, reg, keys_of, LR, pair_fn, num):
    P, Q = reg['repeat'], reg['partner']; probs, late, det = [], False, {}
    c = rep['config']; I = c['identity']; g = I['gwss']
    if kk != k: probs.append('the designated run is a run of configuration %s, not %s' % (list(kk), list(k)))
    if rep['lik'] != 'MB' or any(x == 'GWSS_LIKELIHOOD' or str(x).startswith('GWSS_RB_') for x in g): probs.append('not a multibanded run (relative-binning settings in its identity)')
    if I['inputs'].get('code_sha256') != P['code_sha256'] or rep['code']['name'] != P['code']: probs.append('code %s (%s), expected %s' % (rep['code']['name'], str(I['inputs'].get('code_sha256'))[:16], P['code']))
    for fld, have, want in (('run ID', c.get('run_id'), P['run_id']), ('repeat key', c.get('repeat_key'), P['repeat_key']), ('label', rep['label'], P['label']), ('sampler seed', c.get('sampler_seed'), P['sampler_seed']),
                            ('GWSS_SAMPLER_SEED', g.get('GWSS_SAMPLER_SEED'), str(P['sampler_seed'])), ('npool', I['argv'].get('npool'), P['npool'])):
        if have != want: probs.append('%s %r, expected %r' % (fld, have, want))
    if not rep['result']: return probs, late, det
    if rep['validity'][0] != 'valid': probs.append('not valid by the current-code rules (%s)' % rep['validity'][1])
    if (rep.get('completion') or {}).get('kind') != 'desktop DONE' or not os.path.isfile(os.path.join(rep['dir'], 'DONE')): probs.append('no DONE marker in its run folder')
    end, why = mbrep_end_line(rep, P['run_id'])
    dn_ = os.path.join(rep['dir'], 'DONE')
    if os.path.isfile(dn_):
        dm_ = os.path.getmtime(dn_); det['done_mtime'] = datetime.datetime.fromtimestamp(dm_, datetime.timezone(datetime.timedelta(hours=9))).strftime('%Y-%m-%dT%H:%M:%S.%f')
        if dm_ > MBREP_FIXED_EPOCH: late = True; probs.insert(0, 'its DONE marker was written at %s (KST), after the fixed time %s' % (det['done_mtime'], reg['fixed_time']))
    if end is None: probs.append(why)
    else:
        t = str(end.get('time')); det['end_line'] = dict(time=t, rc=end.get('rc'), host=end.get('host'), pid=end.get('pid'), by=end.get('by'), log=end['log'], starts=end['starts'])
        if end.get('rc') != '0': probs.append('END line rc %s (0 needed)' % end.get('rc'))
        if not re_full(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}', t): probs.append('END line time %r unreadable' % t)
        elif datetime.datetime.strptime(t, '%Y-%m-%dT%H:%M:%S') > datetime.datetime.strptime(reg['fixed_time'], '%Y-%m-%dT%H:%M:%S'):
            late = True; probs.insert(0, 'its END line time %s is after the fixed time %s' % (t, reg['fixed_time']))
    x = LR(rep['result'])
    if x['label'] != rep['label'] or x['seed'] != c.get('sampler_seed'): probs.append('result label %r / sampler seed %r differ from the config' % (x['label'], x['seed']))
    dk, pk = keys_of(I); det.update(data_key=dk, prior_key=pk)
    if dk != P['data_key'] or pk != P['prior_key']: probs.append('data key %s / prior key %s, expected %s / %s' % (dk, pk, P['data_key'], P['prior_key']))
    partner = rb_sel.get(kp)
    if partner is None: probs.append('the other hypothesis of this realisation has no (single) valid relative-binning run'); return probs, late, det
    det['partner_run'] = os.path.join(partner['dir'], partner['label'])
    if partner['config'].get('run_id') != Q['run_id'] or sha256(partner['result']) != Q['result_sha256']: probs.append('the partner run is %s, the replacement record names %s' % (partner['config'].get('run_id'), Q['run_id']))
    if tuple(keys_of(partner['config']['identity'])) != (dk, pk): probs.append('the partner run has data key / prior key %s, the replacement %s' % (list(keys_of(partner['config']['identity'])), [dk, pk]))
    y = LR(partner['result']); det['log_noise_evidence'] = [x['log_noise_evidence'], y['log_noise_evidence']]
    if x['log_noise_evidence'] is None or y['log_noise_evidence'] is None or abs(x['log_noise_evidence'] - y['log_noise_evidence']) > 1e-6:
        probs.append('log_noise_evidence %r and the partner\'s %r are missing or differ by more than 1e-6 (not the same data)' % (x['log_noise_evidence'], y['log_noise_evidence']))
    if not probs:
        try: pair_fn(*((rep, partner) if k[4] == num else (partner, rep)))
        except Exception as e: probs.append('pairing refused (%s: %s)' % (type(e).__name__, str(e)[:160]))
    return probs, late, det

def re_full(pat, s):
    import re as _re
    return _re.fullmatch(pat, s) is not None

def mbrep_select(cand, rb_keys, order, rb_sel, reg, rwd, tool_sha, keys_of, LR, pair_fn):
    sel, report = {}, []
    F, P = reg['failed'], reg['repeat']
    for k in rb_keys:
        if k[5] is None or k[5] not in order or any(r['validity'][0] == 'valid' for r in cand.get((k, 'RB'), [])): continue
        lim = []
        for r in cand.get((k, 'RB'), []):
            if r['validity'][0] != 'invalid' or (r.get('walk_test') or {}).get('passed') is not True or (r.get('reweight_check') or {}).get('passed') is not False: continue
            ok_, why_, info_ = rb_limits_only(r, rwd, tool_sha)
            if ok_: lim.append((r, why_, info_))
        if not lim: continue
        num, den = ('NSlow', 'PBHlow') if k[2] == 'NS' else ('PBHlow', 'NSlow')
        kp = k[:4] + ((den if k[4] == num else num), k[5])
        ent = dict(key=list(k), pair='%g+%g' % (k[0], k[1]), signal=k[2], hypothesis=REC_OLD[k[4]], seed=k[5], registered_replacement=P['run_id'], used=False,
                   failed_runs=[dict(run=os.path.join(r['dir'], r['label']), run_id=r['config'].get('run_id'), reweighting=why_, ess=info_['ess'], dlnz=info_['dlnz'], check_file=info_['check_file'],
                                     check_file_sha256=info_['check_sha256'], designated=(r['config'].get('run_id') == F['run_id'] and info_['result_sha256'] == F['result_sha256'] and info_['config_sha256'] == F['config_sha256']
                                                                                          and info_['check_file'] == os.path.basename(F['check_file']) and info_['check_sha256'] == F['check_file_sha256'])) for r, why_, info_ in lim])
        others = [os.path.join(r['dir'], r['label']) for r in cand.get((k, 'MB'), []) if r['config'].get('run_id') != P['run_id']]
        if others: ent['other_multibanded_runs_comparison_only'] = others
        if not any(x['designated'] for x in ent['failed_runs']):
            ent['status'] = 'no replacement: the replacement record names the failed run %s (run ID, result, config and check file pinned), not this run; the realisation stays missing in the fixed order' % F['run_id']
            report.append(ent); continue
        found = [(kk, r) for (kk, lik_), L_ in sorted(cand.items(), key=lambda x_: str(x_[0])) for r in L_ if r['config'].get('run_id') == P['run_id']]
        if not found: ent['status'] = 'missing (designated run %s not found yet)' % P['run_id']; report.append(ent); continue
        if len(found) > 1: ent['status'] = 'not used: %d runs with the designated run ID %s (one expected): %s' % (len(found), P['run_id'], [os.path.join(r['dir'], r['label']) for _, r in found]); report.append(ent); continue
        kk, rep = found[0]; ent['replacement_run'] = os.path.join(rep['dir'], rep['label'])
        try: probs, late, det = mbrep_issues(rep, kk, k, kp, rb_sel, reg, keys_of, LR, pair_fn, num)
        except Exception as e: probs, late, det = ['could not be checked (%s: %s)' % (type(e).__name__, str(e)[:160])], False, {}
        ent.update(det)
        if not rep['result']: ent['status'] = 'not finished yet (designated run %s has no result)%s: not used' % (P['run_id'], (': ' + '; '.join(probs)) if probs else '')
        elif late: ent['status'] = 'finished after the fixed time, not used: ' + '; '.join(probs)
        elif probs: ent['status'] = 'not used: ' + '; '.join(probs)
        else: sel[k] = rep; ent.update(used=True, status='used: designated multibanded run %s replaces the relative-binning run %s (END %s, DONE written %s), paired with the relative-binning partner %s' % (P['run_id'], F['run_id'], det['end_line']['time'], det.get('done_mtime'), reg['partner']['run_id']))
        report.append(ent)
    conf = sorted({str(list(kk)) for (kk, lik_), L_ in cand.items() for r in L_ if r['config'].get('run_id') == P['run_id'] and r['result'] and any(x['validity'][0] == 'valid' for x in cand.get((kk, 'RB'), []))})
    fr = [r for (kk, lik_), L_ in cand.items() if lik_ == 'RB' for r in L_ if r['config'].get('run_id') == F['run_id']]
    trig = [x for x in report if any(y['designated'] for y in x['failed_runs'])]
    regst = dict(failed_run_id=F['run_id'], failed_run_found=[os.path.join(r['dir'], r['label']) for r in fr], repeat_run_id=P['run_id'], partner_run_id=reg['partner']['run_id'],
                 conflicts=conf, status=('refused: a valid relative-binning run and the designated repeat both exist for configuration(s) %s' % conf) if conf else (trig[0]['status'] if trig else ('the designated failed run is not among the scanned runs' if not fr else 'the designated failed run does not trigger a replacement (it is valid, its configuration has a valid relative-binning run, or it did not fail only the reweighting limits with the reconstruction check passed: %s); no replacement' % '; '.join('%s (%s)' % (r['validity'][0], r['validity'][1]) for r in fr))))
    return sel, report, regst

def collect(sim_dirs, ssm_dirs, nt_dirs, nlive=1000, allow_partial_lists=False, ec_sha=None, restricted_path=None, expected_seeds='1-20', allow_incomplete_nm=False, nt_gauss_seeds=None, rb_check_dirs=None, rb_reweight_dir=None, mbrep_registration=None, mbrep_registration_sha=None):
    global NOISE_SEEDS, NT_GAUSS
    NOISE_SEEDS = parse_seeds(expected_seeds)
    NT_GAUSS = list(NT_GAUSS_DESIGN) if nt_gauss_seeds is None else parse_nt_gauss(nt_gauss_seeds)
    NT_LISTED = NT_GAUSS != list(NT_GAUSS_DESIGN)
    RS, RS_CODES, RS_SHA = read_restricted(restricted_path)
    REG = read_mbrep_registration(mbrep_registration, mbrep_registration_sha)
    if not rb_reweight_dir or not os.path.isdir(rb_reweight_dir): raise CollectError('--rb-reweight-dir is required and must be a folder (v19rb; given %r): the reweighting checks of the relative-binning runs, '
                                                                               'for the build work/rb_reference_check/out' % (rb_reweight_dir,))
    scan(list(sim_dirs) + list(ssm_dirs) + list(nt_dirs))
    CE = load_ce(ec_sha); tab = Tab(); now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S KST')
    expected = {}
    for f in RUNLISTS:
        for line in open(f):
            if not line.strip() or line.startswith('#'): continue
            pl = parse_line(line.strip())
            if pl['draw'] is not None and pl['draw'] not in DRAW_ROLE: raise CollectError('run list %s: draw %d not among the draws of the design' % (f, pl['draw']))
            k = (pl['m1'], pl['m2'], pl['inj'], DRAW_ROLE[pl['draw']] if pl['draw'] is not None else '-', pl['rec'], pl['nseed'])
            if k in expected: raise CollectError('run lists: duplicate entry %s' % (k,))
            expected[k] = line.strip()
    if len(expected) != 522: raise CollectError('run lists hold %d runs, the design needs 122 + 400' % len(expected))
    SURVEY = read_walk_survey()
    RB_DESIGN = {}
    for m1_, m2_ in NOISE_PAIRS:
        for sig_ in ('NS', 'PBH'):
            for rq_ in ('NSlow', 'PBHlow'):
                for s_ in [None] + list(range(1, 21)):
                    k_ = (m1_, m2_, sig_, 'median' if sig_ == 'NS' else '-', rq_, s_)
                    if k_ not in expected: raise CollectError('run lists lack the noise-map configuration %s (the relative-binning runs repeat run-list lines)' % (k_,))
                    RB_DESIGN[k_] = expected[k_]
    cand = {}
    PWN = rb_pointwise_names(list(RB_CHECK_DIRS) + list(rb_check_dirs or []))
    RWD = rb_reweight_dir
    for rec in scan(sim_dirs):
        k, draw, lik, code = sim_key_from_config(rec, nlive)
        if lik == 'MB' and k not in expected: raise CollectError('%s: run %s is not in the run lists runlists_v6 (not covered by the design of the analysis)' % (rec['dir'], k))
        if lik == 'RB' and k not in RB_DESIGN: raise CollectError('%s: relative-binning run %s is not a noise-map configuration (zero noise or seeds 1-20 of the five noise-map pairs; decision of 12 Dec 2026)' % (rec['dir'], k))
        rec['key'], rec['lik'], rec['code'] = k, lik, code
        if not rec['result']: rec['validity'] = ('unfinished', 'config without result')
        elif code['era'] == 'old': rec['validity'] = old_run_validity(rec, SURVEY)
        else:
            try: ok_, why_, nums_ = walk_test(rec)
            except Exception as e_: ok_, why_, nums_ = False, 'walk test could not be evaluated (%s: %s)' % (type(e_).__name__, str(e_)[:120]), {}
            rec['walk_test'] = dict(passed=ok_, reason=why_, numbers=nums_)
            rec['validity'] = ('valid', 'current code: walk test passed') if ok_ else ('invalid', 'current code: walk test failed: ' + why_)
            if ok_ and lik == 'RB':
                mism = (k[2] == 'NS' and k[4] == 'PBHlow') or (k[2] == 'PBH' and k[4] == 'NSlow')
                if mism and rec['label'] not in PWN: rec['validity'] = ('invalid', 'wrong-hypothesis relative-binning run whose name has no passed pointwise check (180-case check or a check of its own name)')
                else:
                    okr, whyr, chk_ = rb_reweight_status(rec, RWD, RB_REWEIGHT_TOOL_SHA); rec['reweight_check'] = dict(passed=okr, reason=whyr, check=chk_)
                    if not okr: rec['validity'] = ('invalid', 'relative binning: ' + whyr)
                    else: rec['validity'] = ('valid', 'current code: walk test passed; reweighting check passed' + ('; pointwise check of its name passed' if mism else ''))
        cand.setdefault((k, lik), []).append(rec)
    def valid_of(k, lik): return [r for r in cand.get((k, lik), []) if r['validity'][0] == 'valid']
    def state_of(k, lik):
        L_ = cand.get((k, lik), [])
        return 'no run directory' if not L_ else '; '.join('%s: %s (%s)' % (os.path.basename(r['dir']), r['validity'][0], r['validity'][1]) for r in L_)
    MB0 = sorted({k for (k, lik) in cand if lik == 'MB' and k[5] is None}, key=str)
    dup = {k: [os.path.join(r['dir'], r['label']) for r in valid_of(k, 'MB')] for k in MB0 if len(valid_of(k, 'MB')) > 1}
    if dup: raise CollectError('two or more valid runs for one Table IV configuration (not covered by the design of the analysis): %s' % list(dup.items())[:3])
    done = {k: valid_of(k, 'MB')[0] for k in MB0 if valid_of(k, 'MB')}
    unfinished = sorted('%s %s' % (k, lik) for (k, lik), L_ in cand.items() if not any(r['validity'][0] == 'valid' for r in L_) and any(r['validity'][0] == 'unfinished' for r in L_))
    miss_sim = [dict(key=list(k), likelihood='MB', line=expected[k], state=state_of(k, 'MB')) for k in sorted(expected, key=str) if k[5] is None and k not in done]
    _LR = {}
    def LR(path):
        if path not in _LR: _LR[path] = CE.load_result(path)
        return _LR[path]
    def checked(rec):
        r = LR(rec['result'])
        if r['label'] != rec['label']: raise CollectError('%s: result label %r differs from the config label' % (rec['result'], r['label']))
        if r['seed'] != rec['config'].get('sampler_seed'): raise CollectError('%s: sampler seed %r differs from the config %r' % (rec['result'], r['seed'], rec['config'].get('sampler_seed')))
        return r
    rr = {k: checked(rec) for k, rec in done.items()}
    def guarded_pair(ra, rb):
        if ra['code']['era'] == 'old' and rb['code']['era'] == 'old': return CE.pair_records([checked(ra)], [checked(rb)])
        ka_, kb_ = sim_keys_of(ra['config']['identity'], CE), sim_keys_of(rb['config']['identity'], CE)
        if ka_[0] is None or ka_[0] != kb_[0]: raise CollectError('%s and %s are not on the same data (data keys %s, %s): no paired Bayes factor' % (ra['label'], rb['label'], ka_[0], kb_[0]))
        if ka_[1] is None or ka_[1] != kb_[1]: raise CollectError('%s and %s do not share the common priors (prior keys %s, %s): no Bayes factor' % (ra['label'], rb['label'], ka_[1], kb_[1]))
        return CE.pair_records([checked(ra)], [checked(rb)], allow_missing_config=True)
    def pairsim(ka, kb):
        if ka not in rr or kb not in rr: return None
        p = guarded_pair(done[ka], done[kb]); return p
    PAIRS = sorted({(k[0], k[1]) for k in expected if k[5] is None})
    DM, missing_dm = [], []
    for m1, m2 in PAIRS:
        rows = [('NS', role, 'NSlow', 'PBHlow') for role in ('median', 'pct5', 'pct95', 'pct50', 'ext')] + [('NS', 'median', 'NS', 'PBHlow'), ('PBH', '-', 'PBHlow', 'NSlow')]
        for inj, role, num, den in rows:
            ka, kb = (m1, m2, inj, role, num, None), (m1, m2, inj, role, den, None)
            if ka not in expected: continue
            p = pairsim(ka, kb); ent = dict(m1=m1, m2=m2, pair='%g+%g' % (m1, m2), inj=inj, inj_row=role, rec=REC_OLD[num], rec_den=REC_OLD[den],
                                            draw=next((d for d, r in DRAW_ROLE.items() if r == role), None) if inj == 'NS' else None, noise='zero', chi=0.0, snr=9.0, nlive=nlive)
            if p is None:
                ent.update(lnB=None, err=None, missing=[str(x) for x in (ka, kb) if x not in rr]); missing_dm.append(ent); DM.append(ent); continue
            ent.update(lnB=p['ln_BF_A_over_B'], err=p['error'], lnZ_num=p['A']['log_evidence'], lnZ_den=p['B']['log_evidence'], err_num=p['A']['error'], err_den=p['B']['error'],
                       quoted_num=p['A']['quoted'], quoted_den=p['B']['quoted'], K_num=p['A']['K'], K_den=p['B']['K'], files=p['A']['files'] + p['B']['files'], flags=p['A']['flags'] + p['B']['flags'],
                       source=p['A']['files'][0], wording=wording_block(p['ln_BF_A_over_B'], p['error']), missing=[])
            if inj == 'NS':
                ip = [json.load(open(done[x]['result']))['injection_parameters'] for x in (ka, kb)]
                lam = [ip[0]['lambda_1'], ip[0]['lambda_2']]
                if any(abs(ip[1][q] - ip[0][q]) > 1e-9*max(1.0, abs(ip[0][q])) for q in ('lambda_1', 'lambda_2')): raise CollectError('injected Lambda differs between %s and %s' % (ka, kb))
                lt = [tab.lam(ent['draw'], m1), tab.lam(ent['draw'], m2)]
                if any(abs(a - b) > 1e-6*b for a, b in zip(lam, lt)): raise CollectError('%s: injected Lambda %s differs from the v4b table draw %d %s' % (ka, lam, ent['draw'], lt))
                X = (16/13)*((m1 + 12*m2)*m1**4*lam[0] + (m2 + 12*m1)*m2**4*lam[1])/(m1 + m2)**5*(m1 + m2)**(5/3)
                ent.update(Lambda_inj=lam, f_cut=tab.fcut(ent['draw'], m1, m2), X=X)
            DM.append(ent)
    ORDER = sorted(NOISE_SEEDS)
    rb_keys = sorted((k for k in RB_DESIGN if k[5] is None or k[5] in ORDER), key=str)
    rb_present = sorted({k for (k, lik) in cand if lik == 'RB'}, key=str)
    rb_dups = [dict(key=list(k), runs=[dict(run=os.path.join(r['dir'], r['label']), repeat_key=r['config']['repeat_key'], npool=r['config']['identity']['argv'].get('npool'))
                                       for r in valid_of(k, 'RB')]) for k in rb_keys if len(valid_of(k, 'RB')) > 1]
    rb_sel = {k: valid_of(k, 'RB')[0] for k in rb_keys if len(valid_of(k, 'RB')) == 1}
    rb_missing = [dict(key=list(k), likelihood='RB', line=RB_DESIGN[k], state=state_of(k, 'RB')) for k in rb_keys if not valid_of(k, 'RB')]
    rb_ignored = [dict(key=list(k), runs=[os.path.join(r['dir'], r['label']) for r in cand[(k, 'RB')]]) for k in rb_present if k not in rb_keys]
    rr_rb = {k: checked(rec) for k, rec in rb_sel.items()}
    def pairrb(ka, kb):
        if ka not in rr_rb or kb not in rr_rb: return None
        return guarded_pair(rb_sel[ka], rb_sel[kb])
    rep_sel, REPL, REGST = mbrep_select(cand, rb_keys, ORDER, rb_sel, REG, RWD, RB_REWEIGHT_TOOL_SHA, lambda I_: sim_keys_of(I_, CE), LR, guarded_pair)
    tv_sel = dict(rb_sel); tv_sel.update(rep_sel); rr_tv = dict(rr_rb); rr_tv.update({k: checked(rec) for k, rec in rep_sel.items()})
    def pairtv(ka, kb):
        if ka not in rr_tv or kb not in rr_tv: return None
        return guarded_pair(tv_sel[ka], tv_sel[kb])
    def gst(kx): return 'valid' if kx in rr_rb else (('valid: designated multibanded replacement %s' % tv_sel[kx]['config']['run_id']) if kx in rr_tv else state_of(kx, 'RB'))
    def hyps(sig): return ('median' if sig == 'NS' else '-'), (('NSlow', 'PBHlow') if sig == 'NS' else ('PBHlow', 'NSlow'))
    REF = []
    for m1, m2 in NOISE_PAIRS:
        for sig in ('NS', 'PBH'):
            role, nd = hyps(sig)
            for rq in nd:
                k = (m1, m2, sig, role, rq, None); it = dict(pair='%g+%g' % (m1, m2), signal=sig, hypothesis=REC_OLD[rq], key=list(k))
                if k not in rr_rb or k not in rr:
                    it.update(status='missing', reason=' and '.join(x for x, ok in (('no valid relative-binning zero-noise run', k in rr_rb), ('no valid Table IV run', k in rr)) if not ok))
                    REF.append(it); continue
                a, b = rr_rb[k], rr[k]; ka_, kb_ = sim_keys_of(rb_sel[k]['config']['identity'], CE), sim_keys_of(done[k]['config']['identity'], CE)
                ca, cb = CE.combine_records([a], allow_missing_config=True), CE.combine_records([b], allow_missing_config=True)
                it.update(rb_run=rb_sel[k]['label'], mb_run=done[k]['label'], mb_code=done[k]['code']['name'], err_RB=ca['error'], err_MB=cb['error'],
                          lnB_RB=(ca['log_evidence'] - a['log_noise_evidence']) if a['log_noise_evidence'] is not None else None,
                          lnB_MB=(cb['log_evidence'] - b['log_noise_evidence']) if b['log_noise_evidence'] is not None else None)
                if ka_[0] is None or ka_[0] != kb_[0] or ka_[1] is None or ka_[1] != kb_[1]: it.update(status='not comparable', reason='not the same data or common priors (data keys %s / %s, prior keys %s / %s)' % (ka_[0], kb_[0], ka_[1], kb_[1]))
                elif a['log_noise_evidence'] is None or b['log_noise_evidence'] is None or abs(a['log_noise_evidence'] - b['log_noise_evidence']) > 1e-6:
                    it.update(status='not comparable', reason='log_noise_evidence missing or different (not the same data)')
                else:
                    dd = it['lnB_RB'] - it['lnB_MB']; lim = REF_K*math.hypot(ca['error'], cb['error'])
                    it.update(difference=dd, combined_error=math.hypot(ca['error'], cb['error']), limit=lim, status=('agree' if abs(dd) <= lim else 'disagree'))
                REF.append(it)
    ref_bad = [it for it in REF if it['status'] != 'agree']
    MEAN = None
    if len(REF) == 20 and all('difference' in it for it in REF):
        mu = float(np.mean([it['difference'] for it in REF])); se = math.sqrt(sum(it['combined_error']**2 for it in REF))/len(REF)
        MEAN = dict(mean=mu, standard_error=se, limit=REF_MEAN_K*se, passed=bool(abs(mu) <= REF_MEAN_K*se), empirical_standard_error_reported_only=float(np.std([it['difference'] for it in REF], ddof=1)/math.sqrt(len(REF))),
                    rule='|mean of the 20 differences| <= 3 SE, SE = sqrt(sum of the 20 combined variances)/20')
    REFCHK = dict(status=('PASS' if len(REF) == 20 and not ref_bad and MEAN is not None and MEAN['passed'] else 'FAIL'), comparisons=len(REF), agree=sum(it['status'] == 'agree' for it in REF), mean_test=MEAN,
                  failing=['%s %s signal, %s recovery: %s' % (it['pair'], it['signal'], it['hypothesis'], it.get('reason') or it['status']) for it in ref_bad] + (['mean test: mean %+.4f beyond 3 SE %.4f' % (MEAN['mean'], MEAN['limit'])] if (MEAN and not MEAN['passed']) else []), items=REF,
                  rule='fixed in advance: every relative-binning zero-noise run agrees with the multibanded Table IV run of the same signal and hypothesis, '
                       '|ln B_RB - ln B_MB| <= 3 sqrt(e_RB^2 + e_MB^2) (ln B against noise, dynesty errors, same data), and |mean of the 20 differences| <= 3 sqrt(sum of the combined variances)/20; a missing run is a failing item; FAIL stops the Table V build')
    TV_STOP = []
    if any(it['status'] in ('disagree', 'not comparable') for it in REF) or (MEAN is not None and not MEAN['passed']): TV_STOP.append(('refused', 'RB reference check FAIL (disagreement)'))
    elif REFCHK['status'] != 'PASS': TV_STOP.append(('waiting', 'RB reference check FAIL (%d of 20 comparisons missing)' % sum(it['status'] == 'missing' for it in REF)))
    if rb_dups: TV_STOP.append(('refused', 'two or more valid relative-binning runs for %d configuration(s)' % len(rb_dups)))
    if REGST['conflicts']: TV_STOP.append(('refused', 'a valid relative-binning run and the designated multibanded repeat %s both exist for configuration(s) %s' % (REG['repeat']['run_id'], ', '.join(REGST['conflicts']))))
    NM, missing_nm = [], []
    if not TV_STOP:
        for m1, m2 in NOISE_PAIRS:
            for sig in ('NS', 'PBH'):
                role, (num, den) = hyps(sig)
                kza, kzb = (m1, m2, sig, role, num, None), (m1, m2, sig, role, den, None); z = pairrb(kza, kzb)
                vals, errs, counted, after, gap = [], [], [], [], None
                for s in ORDER:
                    ka, kb = (m1, m2, sig, role, num, s), (m1, m2, sig, role, den, s)
                    if ka in rr_tv and kb in rr_tv:
                        if gap is None: p = pairtv(ka, kb); vals.append(p['ln_BF_A_over_B']); errs.append(p['error']); counted.append(s)
                        else: after.append(s)
                    elif gap is None: gap = dict(seed=s, runs={REC_OLD[num]: gst(ka), REC_OLD[den]: gst(kb)})
                ent = dict(m1=m1, m2=m2, pair='%g + %g' % (m1, m2), signal=sig, likelihood='RB', seeds=counted, value_errors=errs, missing_seeds=[s for s in ORDER if s not in counted],
                           n_counted=len(counted), n_expected=len(ORDER), order=ORDER, first_gap=gap, valid_after_gap_not_counted=after, restricted=None,
                           restricted_note='restricted prior rho_opt >= 6, mean Delta +- error of the mean, from the --restricted summary (must tie back to these RB runs)',
                           noise_free_source='relative-binning zero-noise pair of this signal (v16rb, epsilon 0.005), not Table IV', noise_free_runs=[rb_sel[kza]['label'], rb_sel[kzb]['label']],
                           noise_free_lnZ_errors=[z['A']['error'], z['B']['error']], missing_noise_free=False)
                if len(counted) >= 2: ent.update(noise_stats(vals, z['ln_BF_A_over_B'], z['error']))
                else: ent.update(n=len(counted), values=vals, noise_free=z['ln_BF_A_over_B'], noise_free_err=z['error'], statistics_note='no statistics: %d realisation(s) count' % len(counted))
                ent['complete'] = (len(counted) == len(ORDER))
                rp_ = [dict(seed=s, hypothesis=REC_OLD[q], run=os.path.join(tv_sel[kx]['dir'], tv_sel[kx]['label']), run_id=tv_sel[kx]['config']['run_id'], likelihood='MB', replaces=REG['failed']['run_id'],
                            counted=(s in counted), partner_run_id=tv_sel[ky]['config']['run_id'], partner_likelihood='RB', replacement_record_sha256=REG['sha256'])
                       for s in counted + after for q, kx, ky in ((num, (m1, m2, sig, role, num, s), (m1, m2, sig, role, den, s)), (den, (m1, m2, sig, role, den, s), (m1, m2, sig, role, num, s))) if kx in rep_sel]
                ent['selected_runs'] = dict(noise_free={REC_OLD[q]: dict(run_id=rb_sel[kx]['config']['run_id'], result_sha256=_sha(rb_sel[kx]['result'])) for q, kx in ((num, kza), (den, kzb))},
                                            realisations={str(s): {REC_OLD[q]: dict(run_id=tv_sel[(m1, m2, sig, role, q, s)]['config']['run_id'], result_sha256=_sha(tv_sel[(m1, m2, sig, role, q, s)]['result']),
                                                                                    likelihood=('MB' if (m1, m2, sig, role, q, s) in rep_sel else 'RB')) for q in (num, den)} for s in counted})
                if rp_:
                    ent['likelihood'] = 'RB except %s' % '; '.join('realisation %d %s hypothesis: MB (designated replacement %s of %s)' % (x['seed'], x['hypothesis'], x['run_id'], x['replaces']) for x in rp_)
                    ent.update(replacements=rp_, likelihood_by_seed={str(s): {REC_OLD[q]: ('MB' if (m1, m2, sig, role, q, s) in rep_sel else 'RB') for q in (num, den)} for s in counted + after},
                               likelihood_note='relative binning (RB) for every run of this row except: %s' % '; '.join('realisation %d, %s hypothesis: multibanded (MB) run %s, the designated repeat of the relative-binning run %s, which failed only the reweighting limits%s'
                                                                                                                % (x['seed'], x['hypothesis'], x['run_id'], x['replaces'], '' if x['counted'] else ' (after the gap, not counted)') for x in rp_))
                NM.append(ent)
        for ent in NM:
            if ent['n_counted'] < 2: continue
            pk = ent['pair'].replace(' ', ''); r = RS.get((pk, ent['signal']))
            try: why = restricted_issue_rb(r, ent)
            except Exception as e_: why = 'malformed restricted-summary row (%s: %s)' % (type(e_).__name__, str(e_)[:120])
            if why: ent.update(restricted=None, restricted_problem=why, complete=False); continue
            t = r['th']['6']
            ent['restricted'] = dict(n=t['n'], mean=float(t['mean_delta']), err=float(t['err_mean']), noise_free=t.get('noise_free_delta'), median=t.get('median'), min=t.get('min'), max=t.get('max'),
                                     n_strong_restricted=t.get('n_strong_restricted'), n_strong_both=t.get('n_strong_both'), n_strong_full=t.get('n_strong_full'), missing_seeds=[], rho_th=6, undefined=[])
            ent['restricted_all'] = r['th']
        missing_nm = [e for e in NM if not e['complete']]
    RS_MISSING_OTHER = ['%s %s rho_th %s' % (e['pair'].replace(' ', ''), e['signal'], q) for e in NM if e.get('restricted') for q in ('7', '8') if q not in (e.get('restricted_all') or {})]
    MBC = []
    for m1, m2 in NOISE_PAIRS:
        for sig in ('NS', 'PBH'):
            role, (num, den) = hyps(sig)
            for s in range(1, 21):
                ka, kb = (m1, m2, sig, role, num, s), (m1, m2, sig, role, den, s)
                if (ka, 'MB') not in cand and (kb, 'MB') not in cand: continue
                ent = dict(pair='%g+%g' % (m1, m2), signal=sig, seed=s, used_in_table_V=False, note='comparison only: multibanded noise-map runs never enter Table V',
                           runs={REC_OLD[q]: [dict(run=os.path.join(r['dir'], r['label']), code=r['code']['name'], npool=r['config']['identity']['argv'].get('npool'), validity=list(r['validity']))
                                              for r in cand.get((kk, 'MB'), [])] for q, kk in ((num, ka), (den, kb))})
                va, vb = valid_of(ka, 'MB'), valid_of(kb, 'MB')
                if len(va) == 1 and len(vb) == 1:
                    p = guarded_pair(va[0], vb[0]); ent.update(lnB_MB=p['ln_BF_A_over_B'], err_MB=p['error'])
                    q = pairrb(ka, kb)
                    if q is not None: ent.update(lnB_RB=q['ln_BF_A_over_B'], err_RB=q['error'], RB_minus_MB=q['ln_BF_A_over_B'] - p['ln_BF_A_over_B'], combined_error=math.hypot(q['error'], p['error']))
                else: ent['why_no_value'] = 'needs exactly one valid multibanded run of each hypothesis (%d and %d)' % (len(va), len(vb))
                for kx in [x_ for x_ in (ka, kb) if x_ in rep_sel]:
                    ent.update(used_in_table_V=True, note='the multibanded run %s is the designated replacement of the relative-binning run %s and enters Table V; every other multibanded run listed here is comparison only' % (rep_sel[kx]['config']['run_id'], REG['failed']['run_id']))
                    ent['table_V_replacement'] = dict(run=os.path.join(rep_sel[kx]['dir'], rep_sel[kx]['label']), run_id=rep_sel[kx]['config']['run_id'], hypothesis=REC_OLD[kx[4]],
                                                      note='this multibanded run is the designated replacement of the relative-binning run %s and enters Table V paired with the relative-binning run of the other hypothesis; every other multibanded run listed here is comparison only' % REG['failed']['run_id'])
                MBC.append(ent)
    TV = dict(status=('no relative-binning runs yet' if not rb_present else ('stopped: ' + '; '.join(t for _, t in TV_STOP) if TV_STOP else 'built')), likelihood='RB',
              stop=[dict(kind=a_, reason=b_) for a_, b_ in TV_STOP], order=ORDER, expected_configurations=len(rb_keys), valid_selected=len(rb_sel), duplicates=rb_dups,
              missing=rb_missing, ignored_not_expected_seed=rb_ignored, reference_check=REFCHK,
              rows_counted={'%s %s' % (e['pair'].replace(' ', ''), e['signal']): e['n_counted'] for e in NM},
              rule='Table V from relative-binning runs only; per row only the unbroken series of realisations in the order %s counts, each needing one valid run of both hypotheses; '
                   'zero-noise value and u_zero from the relative-binning zero-noise pair of the same signal' % ORDER)
    TV['rule'] += ('; v18rb exception: a realisation whose relative-binning run failed only the reweighting limits counts with the designated multibanded repeat %s of %s '
                   '(replacement record sha256 %s) when that run is valid, has its DONE marker and its END line at or before %s; the row then says so in likelihood and replacements' % (REG['repeat']['run_id'], REG['failed']['run_id'], REG['sha256'][:16], REG['fixed_time']))
    TV.update(replacements=REPL, replacement_registration=dict(path=REG['path'], sha256=REG['sha256'], fixed_time=REG['fixed_time'], **REGST),
              replacement_rule='v17rb: a realisation whose relative-binning run failed only the reweighting limits (ESS < 100 or |dlnz| > 0.1, reconstruction check passed) counts with the fixed in advance '
                               'multibanded repeat (replacement record sha256 %s: failed run %s, repeat %s) when that run is valid by the current-code rules, has its DONE marker and its END line at or before %s, '
                               'and pairs with the designated relative-binning partner %s (same data key, common-prior key and log_noise_evidence); otherwise the realisation stays missing in the fixed order'
                               % (REG['sha256'][:16], REG['failed']['run_id'], REG['repeat']['run_id'], REG['fixed_time'], REG['partner']['run_id']))
    ssm_groups, nt_groups, obs_groups, nt_lik, nt_codes, nt_params = {}, {}, {}, {}, set(), set()
    for rec in scan(ssm_dirs) + scan(nt_dirs):
        I = rec['config'].get('identity', {})
        if I.get('schema') != 'ssm_pe_h5_gated_seed_v3 run identity 1': raise CollectError('%s: not a v3 real-data config' % os.path.join(rec['dir'], rec['label']))
        hyp, s = ssm_key_from_config(rec, nlive); where = os.path.join(rec['dir'], rec['label'])
        lk = lik_class(s.get('likelihood'), where)
        if 'noise_test' in s:
            k = nt_key(s, where)
            if hyp not in ('PBH0.9', 'PBHlow'): raise CollectError('%s: noise-test model %s (noise test: PBH 0.9 and PBHlow only)' % (where, hyp))
            if s['dmax'] != 300.0: raise CollectError('%s: noise-test distance bound %r' % (where, s['dmax']))
            if k[0] == 'gauss' and (s['gates'] != ONSOURCE_GATES or k[1] not in NT_GAUSS_DESIGN): raise CollectError('%s: Gaussian realisation %r with gates %r (noise-test design: seeds 1-99, on-source gates)' % (where, k[1], s['gates']))
            if k[0] == 'zero' and s['gates'] != ONSOURCE_GATES: raise CollectError('%s: zero-noise reference with gates %r (on-source gates expected)' % (where, s['gates']))
            if k[0] == 'real' and k[1] not in NT_WINDOWS: raise CollectError('%s: real window %r is not one of the nine windows of the noise-test design' % (where, k[1]))
            nt_groups.setdefault((k, hyp), []).append((rec, s)); nt_lik.setdefault(lk, []).append(where); nt_codes.add(I['inputs']['code_sha256'])
            nt_params.add((I['inputs'].get('noise_test') or {}).get('params_sha256'))
        elif 'likelihood_rb' in s:
            if hyp not in ('PBH0.9', 'PBHlow') or s['gates'] != ONSOURCE_GATES or s['dmax'] != 300.0: raise CollectError('%s: on-source RB run %s with gates %r, d_max %r (noise test: PBH 0.9 and PBHlow, on-source gates, 300 Mpc)' % (where, hyp, s['gates'], s['dmax']))
            if s['seed'] not in SSM_SEEDS: raise CollectError('%s: on-source RB run with seed %r (on-source runs of the noise test: seeds %s)' % (where, s['seed'], SSM_SEEDS))
            obs_groups.setdefault(hyp, []).append((rec, s)); nt_lik.setdefault(lk, []).append(where); nt_codes.add(I['inputs']['code_sha256'])
        else:
            if s['gates'] not in (None, ONSOURCE_GATES): raise CollectError('%s: gates %r are neither none nor the on-source gates' % (where, s['gates']))
            gk = (hyp, s['gates'] is not None, float(s['dmax']))
            if gk not in SSM_EXPECTED: raise CollectError('%s: %s is not a main-analysis run' % (where, gk))
            if s['seed'] not in SSM_EXPECTED[gk]: raise CollectError('%s: seed %r for %s; the main analysis fixes the seeds %s (extra seeds are not covered)' % (where, s['seed'], gk, SSM_EXPECTED[gk]))
            ssm_groups.setdefault(gk, []).append((rec, s))
    for gk, L_ in list(ssm_groups.items()) + list(nt_groups.items()) + list(obs_groups.items()):
        seeds = [s['seed'] for _, s in L_]
        if len(seeds) != len(set(seeds)): raise CollectError('two runs with the same seed for %s: %s' % (gk, [r['dir'] + '/' + r['label'] for r, _ in L_]))
    for gk, L_ in nt_groups.items():
        if len(L_) > 1: raise CollectError('%d runs for noise-test realisation %s, model %s (one expected; not covered by the design of the analysis): %s' % (len(L_), gk[0], gk[1], [r['dir'] + '/' + r['label'] for r, _ in L_]))
    if len(nt_lik) > 1: raise CollectError('noise-test stage runs use more than one likelihood: %s' % {k: v[:3] for k, v in nt_lik.items()})
    if len(nt_params) > 1: raise CollectError('noise-test runs inject more than one point (inputs.noise_test.params_sha256): %s' % sorted(map(str, nt_params)))
    LIK = next(iter(nt_lik), None)
    def group_results(L_):
        return [LR(r['result']) for r, _ in L_ if r['result']]
    HYP, missing_ssm = {}, []
    for gk, seeds in SSM_EXPECTED.items():
        have = {s['seed']: r for r, s in ssm_groups.get(gk, []) if r['result']}
        miss = [s for s in seeds if s not in have]
        name = '%s|%s|d%g' % (gk[0], 'gated' if gk[1] else 'ungated', gk[2])
        if miss: missing_ssm.append(dict(group=name, missing_seeds=miss))
        if not miss:
            res = [LR(have[s]['result']) for s in seeds]
            for x, s in zip(res, seeds):
                if x['seed'] != s: raise CollectError('%s: sampler seed %r in the result, %r in the config' % (x['path'], x['seed'], s))
            HYP[name] = dict(CE.combine_records(res), hypothesis=gk[0], gated=gk[1], dmax=gk[2], seeds=list(seeds))
            HYP[name]['_res'] = res
    def bf(a, b):
        if a not in HYP or b not in HYP: return dict(lnB=None, err=None, missing=[x for x in (a, b) if x not in HYP])
        p = CE.pair_records(HYP[a]['_res'], HYP[b]['_res'])
        return dict(lnB=p['ln_BF_A_over_B'], err=p['error'], numerator=a, denominator=b, rule=p['rule'], quoted_num=p['A']['quoted'], quoted_den=p['B']['quoted'],
                    flags=p['A']['flags'] + p['B']['flags'], wording=wording_block(p['ln_BF_A_over_B'], p['error']), missing=[])
    BF = {}
    for g in ('gated', 'ungated'):
        BF['lnB_s|' + g] = bf('PBH0.9|%s|d300' % g, 'PBHlow|%s|d300' % g)
        BF['PBH0.9/NS_loveq|' + g] = bf('PBH0.9|%s|d300' % g, 'NS_loveq|%s|d300' % g)
        BF['NS_loveq/PBHlow|' + g] = bf('NS_loveq|%s|d300' % g, 'PBHlow|%s|d300' % g)
    BF['NS_kappa1/PBHlow|gated'] = bf('NS_kappa1|gated|d300', 'PBHlow|gated|d300')
    SPIN = [dict(a_max=a, **bf('PBH%s|gated|d300' % a, 'PBHlow|gated|d300')) for a in ('0.1', '0.2', '0.3', '0.9')]
    DIST = {}
    for d in (600, 1200):
        DIST['lnB_s|d%d' % d] = bf('PBH0.9|gated|d%d' % d, 'PBHlow|gated|d%d' % d); DIST['NS_loveq/PBHlow|d%d' % d] = bf('NS_loveq|gated|d%d' % d, 'PBHlow|gated|d%d' % d)
    if all(('%s|gated|d300' % h) in HYP for h in ('PBH0.9', 'PBHlow', 'NS_loveq')):
        one = {h: [x for x in HYP['%s|gated|d300' % h]['_res'] if x['seed'] == 20261207] for h in ('PBH0.9', 'PBHlow', 'NS_loveq')}
        for nm, (a, b) in (('lnB_s|d300_seed20261207', ('PBH0.9', 'PBHlow')), ('NS_loveq/PBHlow|d300_seed20261207', ('NS_loveq', 'PBHlow'))):
            p = CE.pair_records(one[a], one[b]); DIST[nm] = dict(lnB=p['ln_BF_A_over_B'], err=p['error'], numerator=a, denominator=b, missing=[])
    GA, RE, missing_nt = {}, {}, []
    for kind, ids in (('zero', [0]), ('gauss', NT_GAUSS), ('real', NT_WINDOWS)):
        for i in ids:
            A = [r for r, _ in nt_groups.get(((kind, i), 'PBH0.9'), []) if r['result']]; B = [r for r, _ in nt_groups.get(((kind, i), 'PBHlow'), []) if r['result']]
            if not A or not B: missing_nt.append(dict(kind=kind, id=i, missing=[m for m, x in (('PBH0.9', A), ('PBHlow', B)) if not x])); continue
            p = CE.pair_records([LR(r['result']) for r in A], [LR(r['result']) for r in B])
            (GA if kind in ('gauss', 'zero') else RE)['zero' if kind == 'zero' else str(i)] = [p['ln_BF_A_over_B'], p['error']]
    obs = {g: [BF['lnB_s|' + g]['lnB'], BF['lnB_s|' + g]['err']] for g in ('ungated', 'gated') if BF['lnB_s|' + g]['lnB'] is not None}
    OBS_RB, missing_obs = None, []
    if obs_groups or LIK == 'RB':
        have = {h: {s_['seed']: r for r, s_ in obs_groups.get(h, []) if r['result']} for h in ('PBH0.9', 'PBHlow')}
        missing_obs = [dict(kind='observed_RB', hypothesis=h, missing_seeds=[x for x in SSM_SEEDS if x not in have[h]]) for h in have if any(x not in have[h] for x in SSM_SEEDS)]
        if not missing_obs:
            p = CE.pair_records([LR(have['PBH0.9'][x]['result']) for x in SSM_SEEDS], [LR(have['PBHlow'][x]['result']) for x in SSM_SEEDS])
            OBS_RB = dict(lnB=p['ln_BF_A_over_B'], err=p['error'], quoted_num=p['A']['quoted'], quoted_den=p['B']['quoted'], flags=p['A']['flags'] + p['B']['flags'],
                          files=p['A']['files'] + p['B']['files'], rule=p['rule'])
    if LIK == 'RB': obs_used, used = (OBS_RB['lnB'] if OBS_RB else None), 'RB: the 4 on-source RB runs of the noise test'
    else: obs_used, used = (obs['gated'][0] if 'gated' in obs else None), 'MB: main analysis, gated, combined'
    if LIK == 'RB': missing_nt += missing_obs
    ngauss = sum(1 for k in GA if k != 'zero')
    STAT = nt_statistic([GA[str(i)][0] for i in NT_GAUSS if str(i) in GA], [RE[str(i)][0] for i in NT_WINDOWS if str(i) in RE], obs_used) if obs_used is not None else None
    if STAT is not None:
        STAT.update(complete=(ngauss == len(NT_GAUSS) and len(RE) == 9 and 'zero' in GA and not (LIK == 'RB' and missing_obs)), likelihood=LIK, observed_used=used,
                    observed_RB=OBS_RB, observed_MB_sectionB_gated=obs.get('gated'), observed_MB_sectionB_ungated=obs.get('ungated'), zero_noise=GA.get('zero'),
                    noise_test_codes=sorted(nt_codes), injection_params_sha256=sorted(map(str, nt_params)))
    for h in HYP.values(): h.pop('_res', None)
    RUNS = []
    USED = {id(r): 'Table IV' for r in done.values()}; USED.update({id(r): 'Table V (relative binning)' for r in rb_sel.values()})
    USED.update({id(r): 'Table V (designated multibanded replacement of %s)' % REG['failed']['run_id'] for r in rep_sel.values()})
    for (k, lik), L_ in sorted(cand.items(), key=lambda kv: str(kv[0])):
        for rec in L_:
            g = rec['config']['identity']['gwss']; x = LR(rec['result']) if rec['result'] else None
            use = USED.get(id(rec)) or ('comparison only (multibanded noise map)' if (lik == 'MB' and k[5] is not None) else 'not used')
            RUNS.append(dict(kind='simulation', result=rec['result'], label=rec['label'], run_id=rec['config']['run_id'], job_json=rec['job'] is not None, m1=k[0], m2=k[1], injection=k[2],
                             code_sha256=rec['config']['identity']['inputs']['code_sha256'], likelihood=lik, code=rec['code']['name'], npool=rec['config']['identity']['argv'].get('npool'),
                             repeat_key=rec['config'].get('repeat_key'), validity=rec['validity'][0], validity_reason=rec['validity'][1], used_in=use,
                             injected_draw=(int(g['GWSS_INJ_DRAW']) if 'GWSS_INJ_DRAW' in g else None), eos_row=k[3], recovery=k[4], noise_seed=k[5], gating=None,
                             distance_prior_Mpc=g['GWSS_DPRIOR'], sampler_seed=(x['seed'] if x else None), lnZ=(x['log_evidence'] if x else None), lnZ_err=(x['log_evidence_err'] if x else None)))
            if use.startswith('Table V'): RUNS[-1]['result_sha256'] = _sha(rec['result'])
    for src_, groups in (('SSM200308', ssm_groups), ('noise test', nt_groups), ('observed RB', obs_groups)):
        for gk, L_ in sorted(groups.items(), key=lambda kv: str(kv[0])):
            for rec, st in L_:
                x = LR(rec['result']) if rec['result'] else None
                RUNS.append(dict(kind=src_, result=rec['result'], label=rec['label'], run_id=rec['config']['run_id'], hypothesis=(gk[0] if src_ == 'SSM200308' else (gk[1] if src_ == 'noise test' else gk)),
                                 code_sha256=rec['config']['identity']['inputs']['code_sha256'], likelihood=lik_class(st.get('likelihood'), rec['label']),
                                 noise_test_params_sha256=(rec['config']['identity']['inputs'].get('noise_test') or {}).get('params_sha256'),
                                 likelihood_text=str(st.get('likelihood'))[:90], rb_epsilon=(st.get('likelihood_rb') or {}).get('epsilon'),
                                 model=st['model'], spin_bound=st['spin_bound'], kappa1=st.get('kappa1'), realisation=(list(gk[0]) if src_ == 'noise test' else None),
                                 gating=('gated' if st['gates'] else 'ungated'), gates=st['gates'], distance_prior_Mpc='%g,%g' % (st['dmin'], st['dmax']), sampler_seed=st['seed'],
                                 lnZ=(x['log_evidence'] if x else None), lnZ_err=(x['log_evidence_err'] if x else None)))
    complete = dict(decision_map=not missing_dm, noise_maps=(TV['status'] == 'built' and len(NM) == 10 and not missing_nm), ssm=not missing_ssm, noise_test=(not missing_nt and obs_used is not None))
    T_ = dict(generated=now, tool=os.path.abspath(__file__), tool_sha256=sha256(os.path.abspath(__file__)), evidence_module=CE.PATH, evidence_module_sha256=CE.MODULE_SHA256, evidence_module_pinned=CE.PINNED,
                inputs=dict(sim_dirs=sim_dirs, ssm_dirs=ssm_dirs, nt_dirs=nt_dirs, nlive=nlive, run_lists=RUNLISTS, table=TABLE, table_sha256=FIXED_SHA256['table'],
                            restricted_summary=os.path.abspath(restricted_path), restricted_summary_sha256=RS_SHA, restricted_codes=RS_CODES, restricted_missing_rho7_8=RS_MISSING_OTHER),
                rules=dict(evidence='%s.py (sha256 %s): ' % (CE.NAME, CE.MODULE_SHA256) + 'ln Z = max + ln(mean exp(lnZ - max)) = logsumexp(ln Z_j) - ln K; error = max(propagated, Z-scatter, lnZ-scatter); paired ln B = difference, errors in quadrature',
                           wording='Kass & Raftery on |ln B|: <1 bare mention, 1-3 positive, 3-5 strong, >5 very strong', shift_error='sqrt(s^2/N + u_zero^2)',
                           counts='two-sided 95 % Clopper-Pearson', noise_test='b of %d, p_MC = (b+1)/(N+1), one-sided 95 %% upper limit; b_real of 9' % len(NT_GAUSS),
                           draws=dict((r, d) for d, r in DRAW_ROLE.items()),
                           table_IV='v13rb: multibanded zero-noise runs, one valid run per run-list line: old code (v14b) only if it passed the walk survey of 11 Dec (finished, not failing), current code (v15) only with the walk test passed',
                           table_V=TV['rule'], table_V_replacement=TV['replacement_rule'], rb_reference_check=REFCHK['rule'],
                           walk_test='from the raw attempt record and the sampler record (walk_test)',
                           codes={v['name']: k for k, v in SIM_CODES.items()}, rb_settings=RB_GWSS),
                complete=complete, missing=dict(sim=miss_sim + rb_missing, sim_unfinished=unfinished, decision_map=[dict(m1=e['m1'], m2=e['m2'], inj=e['inj'], inj_row=e['inj_row'], rec=e['rec'], missing=e['missing']) for e in missing_dm],
                noise_maps=([dict(m1=e['m1'], m2=e['m2'], signal=e['signal'], missing_seeds=e['missing_seeds'], missing_noise_free=e['missing_noise_free'], n_counted=e['n_counted'], first_gap=e['first_gap'],
                                  restricted_problem=e.get('restricted_problem')) for e in missing_nm] if TV['status'] == 'built' else [dict(table_V=TV['status'])]),
                ssm=missing_ssm, noise_test=missing_nt),
                counts=dict(sim_results=len(done), sim_expected=len(expected), table_IV_runs_selected=len(done), table_IV_runs_expected=sum(1 for k in expected if k[5] is None),
                            rb_runs_selected=len(rb_sel), rb_runs_expected=len(rb_keys), rb_duplicate_configurations=len(rb_dups), sim_invalid_runs=sum(1 for L_ in cand.values() for r in L_ if r['validity'][0] == 'invalid'),
                            sim_unfinished_runs=sum(1 for L_ in cand.values() for r in L_ if r['validity'][0] == 'unfinished'), ssm_groups_complete=len(HYP), ssm_groups_expected=len(SSM_EXPECTED), nt_gauss=ngauss, nt_zero=('zero' in GA), nt_observed_RB_runs=sum(len(v) for v in obs_groups.values()), nt_real=len(RE)),
                runs=RUNS, decision_map=DM, noise_maps=NM, noise_maps_likelihood='RB', noise_maps_rb=TV, rb_reference_check=REFCHK, noise_maps_mb_comparison=MBC,
                ssm=dict(hypotheses=HYP, bayes_factors=BF, spin_limits=SPIN, distance_checks=DIST),
                noise_test=dict(gauss=GA, real=RE, zero=GA.get('zero'), obs=obs, obs_RB=OBS_RB, likelihood=LIK, statistic=STAT, codes=sorted(nt_codes),
                                format_note='v2: settings.noise_test layout of ssm_pe_h5_gated_seed_v4_noisetest.py NT3; zero-noise pair stored as gauss["zero"]'))
    if NT_LISTED:
        ign = sorted((dict(seed=gk[0][1], hypothesis=gk[1], config=os.path.join(r['dir'], r['label'] + '_config.json'), result=r['result'])
                      for gk, L_ in nt_groups.items() if gk[0][0] == 'gauss' and gk[0][1] not in NT_GAUSS for r, _ in L_), key=lambda x: (x['seed'], x['hypothesis'], x['config']))
        T_['inputs']['nt_gauss_seeds'] = str(nt_gauss_seeds)
        T_['rules']['nt_gauss_seeds'] = 'v10: Gaussian noise-test seeds %s (N = %d listed seeds, of the 99 of the design); Gaussian runs of other seeds are ignored (not counted) and reported' % (nt_gauss_seeds, len(NT_GAUSS))
        T_['counts'].update(nt_gauss_listed=len(NT_GAUSS), nt_gauss_ignored_runs=len(ign))
        T_['noise_test'].update(gauss_seeds_listed=list(NT_GAUSS), gauss_seeds_ignored=sorted({x['seed'] for x in ign}), gauss_runs_ignored=ign)
        for row in T_['runs']:
            if row['kind'] == 'noise test' and (row.get('realisation') or [None])[0] == 'gauss' and row['realisation'][1] not in NT_GAUSS: row['kind'] = 'noise test (ignored: seed not listed)'
    return T_

def write_csv(T, path):
    rows = []
    for e in T['decision_map']:
        rows.append(dict(section='decision_map', key='%s %s %s %s/%s' % (e['pair'], e['inj'], e['inj_row'], e['rec'], e['rec_den']), value=e['lnB'], error=e['err'],
                         n='', wording=(e.get('wording') or {}).get('central', ''), extra='f_cut=%s X=%s Lambda=%s' % (e.get('f_cut'), e.get('X'), e.get('Lambda_inj'))))
    for e in T['noise_maps']:
        if e.get('restricted'): rows.append(dict(section='noise_maps', key='%s %s restricted_rho6' % (e['pair'], e['signal']), value=e['restricted']['mean'], error=e['restricted']['err'], n=e['restricted']['n'], wording='', extra='noise_free_delta=%s' % e['restricted']['noise_free']))
        for q in ('noise_free', 'median', 'strong', 'below_zero', 'below_noise_free', 'shift', 'min'):
            rows.append(dict(section='noise_maps', key='%s %s %s' % (e['pair'], e['signal'], q), value=e.get(q), error=(e.get('shift_err') if q == 'shift' else (e.get('noise_free_err') if q == 'noise_free' else '')),
                             n=e.get('n'), wording='', extra=('ci=%s' % (e.get('strong_ci') if q == 'strong' else e.get('wrong_sign_ci'))) if q in ('strong', 'below_zero') else ''))
    for k, v in T['ssm']['bayes_factors'].items(): rows.append(dict(section='ssm', key=k, value=v['lnB'], error=v['err'], n='', wording=(v.get('wording') or {}).get('central', ''), extra=''))
    for v in T['ssm']['spin_limits']: rows.append(dict(section='spin_limits', key='a_max=%s' % v['a_max'], value=v['lnB'], error=v['err'], n='', wording=(v.get('wording') or {}).get('central', ''), extra=''))
    for k, v in T['ssm']['distance_checks'].items(): rows.append(dict(section='distance_checks', key=k, value=v['lnB'], error=v['err'], n='', wording='', extra=''))
    for kind in ('gauss', 'real'):
        for k, v in T['noise_test'][kind].items(): rows.append(dict(section='noise_test_' + kind, key=k, value=v[0], error=v[1], n='', wording='', extra=''))
    st = T['noise_test']['statistic'] or {}
    for q in ('likelihood', 'observed_used', 'N', 'b', 'b_over_N', 'p_MC', 'upper95_one_sided', 'N_real', 'b_real', 'observed_gated_lnBs'): rows.append(dict(section='noise_test_statistic', key=q, value=st.get(q), error='', n='', wording='', extra=''))
    with open(path, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['section', 'key', 'value', 'error', 'n', 'wording', 'extra']); w.writeheader(); w.writerows(rows)

def selftest():
    fails = []
    def chk(ok, msg): print(('PASS ' if ok else 'FAIL ') + msg, flush=True); fails.extend([] if ok else [msg])
    v = [1.0, 2.0, 4.0, 5.0]; st = noise_stats(v, 3.5, 0.3); s = np.std(v, ddof=1)
    chk(abs(st['shift_err'] - math.sqrt(s**2/4 + 0.09)) < 1e-12 and abs(st['shift'] - (-0.5)) < 1e-12, 'shift error sqrt(s^2/N + u0^2) = %.6f' % st['shift_err'])
    chk(st['strong'] == 2 and st['below_zero'] == 0 and st['below_noise_free'] == 2, 'counts > 3, < 0, below noise-free')
    lo, hi = cp(0, 20); chk(lo == 0.0 and abs(hi - (1 - 0.025**(1/20))) < 1e-12, 'Clopper-Pearson k = 0: upper %.6f = 1 - 0.025^(1/20)' % hi)
    lo, hi = cp(13, 20); chk(abs(lo - 0.4078115) < 1e-6 and abs(hi - 0.8460908) < 1e-6, 'Clopper-Pearson 13/20 = %.4f-%.4f (Table II row 1: 40--85)' % (lo, hi))
    S = nt_statistic(list(np.linspace(-2, 1, 99)), [0.5]*9, 7.57); chk(S['b'] == 0 and abs(S['p_MC'] - 0.01) < 1e-12 and abs(S['upper95_one_sided'] - (1 - 0.05**(1/99))) < 1e-12 and abs(S['upper95_one_sided'] - 0.0298) < 1e-4,
                                                                 'b = 0: p_MC 0.01, upper limit %.4f = 1 - 0.05^(1/99)' % S['upper95_one_sided'])
    S = nt_statistic([8.0, 7.57] + [0.0]*97, [8.0] + [0.0]*8, 7.57); chk(S['b'] == 2 and abs(S['p_MC'] - 0.03) < 1e-12 and S['b_real'] == 1, 'b counts >= (reaches): b = 2, p_MC 0.03, b_real 1')
    chk([kr_wording(x) for x in (0.5, -0.99, 1.0, 2.9, 3.0, 5.0, 5.01, -7)] == ['not worth more than a bare mention']*2 + ['positive']*2 + ['strong']*2 + ['very strong']*2, 'wording boundaries 1, 3, 5')
    CE = load_ce(); import tempfile; d = tempfile.mkdtemp(prefix='cr1_selftest_', dir=os.environ.get('SCR') or None); fs = []
    for k, z in enumerate((math.log(2.), math.log(8.))):
        p = os.path.join(d, 'r%d_idq%d_result.json' % (k, k)); json.dump(dict(label='r%d_idq%d' % (k, k), log_evidence=z, log_evidence_err=0.1, log_noise_evidence=0.0, sampler_kwargs=dict(seed=k + 1)), open(p, 'w'))
        json.dump(dict(run_id='q%d' % k, repeat_key='same', label='r%d_idq%d' % (k, k)), open(os.path.join(d, 'r%d_idq%d_config.json' % (k, k)), 'w')); fs.append(p)
    c = CE.combine_records([CE.load_result(p) for p in fs]); chk(abs(c['log_evidence'] - math.log(5.)) < 1e-12 and abs(c['error'] - math.log(4)/2) < 1e-12 and c['quoted'] == 'scatter_lnZ' and abs(c['scatter_Z_error'] - 0.6) < 1e-12,
        'evidence_combine_v1 through this tool: ln 2, ln 8 -> ln 5; error max(propagated, Z-scatter 0.6, lnZ-scatter ln4/2) = %.6f (%s); module sha256 %s' % (c['error'], c['quoted'], CE.MODULE_SHA256))
    c = CE.combine([0.0]*19 + [4.0], [0.01]*20); chk(abs(c['error'] - 0.7282540391165649) < 1e-12 and c['quoted'] == 'scatter_Z', 'reference fixture 19 x 0 + 1 x 4 through this tool: error %.10f (scatter_Z)' % c['error'])
    chk(nt_key({'noise_test': {'kind': 'zero'}}, '') == ('zero', 0) and nt_key({'noise_test': {'kind': 'real', 'gps': 1267720256}}, '') == ('real', 1267720256), 'v2 nt_key accepts zero and real')
    try: nt_key({'noise_test': {'kind': 'zero', 'seed': 1}}, 'x'); ok = False
    except CollectError: ok = True
    chk(ok, 'v2 nt_key refuses {kind: zero, seed} (exact layout)')
    chk(lik_class('MBGravitationalWaveTransient, phase marginalised', '') == 'MB' and lik_class('RelativeBinningGravitationalWaveTransient, phase marginalised', '') == 'RB', 'v2 likelihood classes MB and RB')
    try: lik_class('GravitationalWaveTransient', 'x'); ok = False
    except CollectError: ok = True
    chk(ok, 'v2 unknown likelihood refused')
    import tempfile as _tf; dd = _tf.mkdtemp(prefix='cr4_selftest_', dir=os.environ.get('SCR') or None)
    E = [dict(pair='0.5+0.3', signal='NS', rho_th=6, n=20, mean_delta=0.09, err_mean=0.03, missing_seeds=[])]
    th = {'6': dict(n=20, mean_delta=0.09, err_mean=0.03, missing_seeds=[], undefined_seeds=[], complete=True, noise_free_delta=0.1, partial=None)}
    obj = dict(kind='restricted_noisemap_summary_v2', rows=[dict(pair='0.5 + 0.3', signal='NS', seeds_expected=list(range(1, 21)), seeds_used=list(range(1, 21)), missing_seeds=[], complete=True, th=th)], code_sha256={'x.py': 'y'})
    pth = os.path.join(dd, 'real_layout.json'); json.dump(obj, open(pth, 'w')); rs, cd, _ = read_restricted(pth)
    chk(restricted_issue(rs[('0.5+0.3', 'NS')], list(range(1, 21))) is None, 'v6 real restricted layout read; complete row usable')
    r2 = json.loads(json.dumps(obj['rows'][0])); r2['th']['6'].update(n=None, mean_delta=None, err_mean=None, missing_seeds=[20], complete=False); r2.update(missing_seeds=[20], complete=False)
    chk('seed(s) [20] missing' in (restricted_issue(r2, list(range(1, 21))) or ''), 'v6 a missing seed 20 is named')
    chk(parse_seeds('1-20') == list(range(1, 21)) and parse_seeds('1-3,7') == [1, 2, 3, 7], 'v6 explicit expected-seed setting parsed')
    pth2 = os.path.join(dd, 'flat.json'); json.dump([dict(pair='0.5+0.3', signal='NS', rho_th=6)], open(pth2, 'w'))
    try: read_restricted(pth2); ok = False
    except CollectError: ok = True
    chk(ok, 'v6 the old flat test layout is refused (real layout only)')
    good = dict(likelihood='RelativeBinningGravitationalWaveTransient (bilby 2.8.1), phase marginalised, epsilon 0.005', likelihood_rb=dict(likelihood='RB', epsilon=0.005, chi=1, fiducial_file_sha256=FIXED_SHA256['pinned_point_v3']), noise_test={'kind': 'zero'})
    Ig = dict(versions=dict(bilby='2.8.1'), inputs=dict(noise_test=dict(params_sha256=FIXED_SHA256['pinned_point_v3'])))
    chk(rb_issue(good, Ig) is None, 'v8 RB settings fixed in advance accepted')
    chk('epsilon' in (rb_issue(dict(good, likelihood_rb=dict(good['likelihood_rb'], epsilon=0.01)), Ig) or ''), 'v8 wrong epsilon refused')
    chk('pinned point' in (rb_issue(dict(good, likelihood_rb=dict(good['likelihood_rb'], fiducial_file_sha256='cc1b35bc')), Ig) or ''), 'v8 old fiducial point refused')
    chk('update' in (rb_issue(dict(good, likelihood_rb=dict(good['likelihood_rb'], update_fiducial_parameters=True)), Ig) or ''), 'v8 fiducial update on refused')
    sv = read_walk_survey(); byd = {dk: [v for v in sv.values() if v['desktop'] == dk] for dk in ('A', 'B')}
    chk(len(byd['B']) == 69 and sum(v['failing'] for v in byd['B']) == 19 and sum(v['finished'] for v in byd['B']) == 65 and len(byd['A']) == 68 and sum(v['failing'] for v in byd['A']) == 9
        and sum(v['finished'] for v in byd['A']) == 64, 'v13rb walk survey read: B 69 runs (19 failing, 65 finished), A 68 runs (9 failing, 64 finished)')
    lab_p = next(k for k, v in sv.items() if v['finished'] and not v['failing']); lab_f = next(k for k, v in sv.items() if v['failing']); lab_u = next(k for k, v in sv.items() if not v['finished'] and not v['failing'])
    chk([old_run_validity(dict(label='fast_' + x), sv)[0] for x in (lab_p, lab_f, lab_u, 'NSinj_unknown_v14_000000000000')] == ['valid', 'invalid', 'invalid', 'invalid'],
        'v13rb old-code validity: passed survey valid; failed, unfinished at the survey and unsurveyed invalid')
    I0 = dict(schema='subsolar_injection_fast_cl_v15 run identity 1', walk_limit=500000, argv=dict(m1=0.5, m2=0.3, chi=0.0, snr_target=9.0, injection='NS', recovery='NS', nlive=1000, npool=4),
              gwss={'GWSS_NOISE_SEED': '3', 'GWSS_SAMPLER_SEED': '7'}, inputs={}, versions={})
    r4, k4 = identity_hashes(I0); r15, k15 = identity_hashes(dict(I0, argv=dict(I0['argv'], npool=15))); r_s, k_s = identity_hashes(dict(I0, gwss={'GWSS_NOISE_SEED': '3'}))
    chk(r4 != r15 and k4 == k15 and r_s != r4 and k_s == k4 and r4 == hashlib.sha256(json.dumps(I0, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:12],
        'v13rb identity hashes: npool and the sampler seed change run_id, not repeat_key')
    import dill
    dd2 = tempfile.mkdtemp(prefix='cr13_selftest_', dir=os.environ.get('SCR') or None)
    def fake(name, n=3000, cut=0, p10=70, summary_n=None, pickle=True, lnz_off=0.0, summary=True, gap=0.0, stime=None):
        d = os.path.join(dd2, name); os.makedirs(d); lab = 'fast_x_' + name
        w = np.full(n, 5000, np.int32); a = np.full(n, 70, np.int32); w[:cut] = 500000; a[:cut] = 10; a[n//2:] = p10
        r = np.zeros(n, dtype=WALK_REC); r['t'] = 1.797e9 + np.arange(n) + np.where(np.arange(n) >= n//2, gap, 0.0); r['walks'] = w; r['accept'] = a; r.tofile(os.path.join(d, 'walk_attempts_9.bin'))
        if summary: json.dump(dict(label=lab, walk_attempts=dict(available=True, attempts=summary_n or n, share_zero_accepted=0.0, share_at_walk_limit=float(np.mean(w >= 500000)), accepted_p10_second_half=float(p10),
                                                     walk_length_max=int(w.max()), walk_limit=500000), walk_gate=[True, 'pass']), open(os.path.join(d, lab + '_walk_gate_v15.json'), 'w'))
        json.dump(dict(label=lab, log_evidence=-20.0, log_evidence_err=0.1, log_noise_evidence=-100.0, **({} if stime is False else dict(sampling_time=(n - 1.0 + gap) if stime is None else stime))),
                  open(os.path.join(d, lab + '_result.json'), 'w'))
        if pickle: dill.dump(dict(proposal_stats=[{'n_proposals': 2}]*5 + [{'accept': int(x), 'reject': int(y - x)} for x, y in zip(a, w)] + [None]*10, logz=np.array([80.0 + lnz_off]), nlive=10),
                             open(os.path.join(d, lab + '_dynesty.pickle'), 'wb'))
        return dict(dir=d, label=lab, result=os.path.join(d, lab + '_result.json'), config=dict(identity=dict(walk_limit=500000)))
    res = {nm: walk_test(fake(nm, **kw)) for nm, kw in (('good', {}), ('cut1', dict(cut=1)), ('cut2pc', dict(cut=60)), ('lowp10', dict(p10=20)), ('countdiff', dict(summary_n=2999)),
                                                         ('nopickle', dict(pickle=False)), ('otherpickle', dict(lnz_off=0.5)), ('nosummary', dict(summary=False)), ('nosummary_cut', dict(summary=False, cut=1)),
                                                         ('gap60min', dict(gap=3600.0)), ('gap25min', dict(gap=1500.0)), ('coverage', dict(stime=3000.0 + 3600.0 + 600.0)), ('nostime', dict(stime=False)))}
    chk(res['good'][0] and res['good'][1] == 'pass', 'v13rb walk test: a healthy synthetic record passes')
    chk(not res['cut1'][0] and 'final walk length not recorded and 1 walk(s)' in res['cut1'][1], 'v13rb walk test: one walk cut short fails (final walk length not recorded)')
    chk(not res['cut2pc'][0] and 'share of walks cut short 0.0200 > 0.01' in res['cut2pc'][1] and 'sampler record: share of walk points cut short' in res['cut2pc'][1], 'v13rb walk test: 2 %% cut short fails in both records')
    chk(not res['lowp10'][0] and '10th percentile' in res['lowp10'][1], 'v13rb walk test: 10th percentile below 30 in the second half fails')
    chk(not res['countdiff'][0] and 'the end-of-run summary 2999' in res['countdiff'][1], 'v13rb walk test: attempt count differing from the summary fails')
    chk(not res['nopickle'][0] and 'no final sampler record' in res['nopickle'][1] and not res['otherpickle'][0] and 'does not belong to this result' in res['otherpickle'][1], 'v13rb walk test: missing or foreign sampler record fails')
    chk(not res['gap60min'][0] and 'attempt record has a gap of 3601 s (> 1800 s)' in res['gap60min'][1], 'v14rb walk test: a one-hour gap in the walk record is refused: %s' % res['gap60min'][1][:90])
    chk(res['gap25min'][0], 'v14rb walk test: a 25-minute gap is accepted (%s)' % res['gap25min'][1][:60])
    chk(not res['coverage'][0] and 'attempt record spans 2999 s of a 7200 s run (more than 3600 s missing)' in res['coverage'][1], 'v14rb walk test: a record covering too little of the sampling time is refused: %s' % res['coverage'][1][:90])
    chk(not res['nostime'][0] and 'result without sampling_time' in res['nostime'][1], 'v14rb walk test: a result without sampling_time is refused')
    chk(res['nosummary'][0] and not res['nosummary_cut'][0], 'v13rb walk test: without the end-of-run summary the raw and sampler records decide (healthy passes, one cut-short walk fails)')
    ent = dict(seeds=[1, 2, 3], values=[1.0, 2.0, 3.0], noise_free=0.5, n_counted=3)
    good = dict(seeds_used=[1, 2, 3], lnB=[1.0, 2.0, 3.0], noise_free_lnB=0.5, complete=True, th={'6': dict(n=3, mean_delta=0.1, err_mean=0.01, complete=True, undefined_seeds=[])})
    chk(restricted_issue_rb(good, ent) is None, 'v13rb restricted tie-back: a matching summary row is accepted')
    chk('made from realisations' in restricted_issue_rb(dict(good, seeds_used=[1, 2, 4]), ent) and 'per-realisation ln B' in restricted_issue_rb(dict(good, lnB=[1.0, 2.01, 3.0]), ent)
        and 'noise-free' in restricted_issue_rb(dict(good, noise_free_lnB=0.6), ent) and 'incomplete' in restricted_issue_rb(dict(good, complete=False), ent)
        and 'no row' in restricted_issue_rb(None, ent), 'v13rb restricted tie-back: other seeds, other ln B, other noise-free value, incomplete row and a missing row are refused')
    selftest_v17rb(chk)
    print('RESULT collect_results selftest: %s (%d failures)' % ('ALL PASS' if not fails else 'FAIL', len(fails)), flush=True); return 1 if fails else 0

def selftest_v17rb(chk):
    import tempfile, dill
    top = os.path.join(tempfile.mkdtemp(prefix='cr17_selftest_', dir=os.environ.get('SCR') or None), 'a', 'b'); os.makedirs(top); CE = load_ce(); tab = Tab()
    V15 = next(k for k, v in SIM_CODES.items() if v['name'] == 'subsolar_injection.py'); V16 = next(k for k, v in SIM_CODES.items() if v['name'] == 'subsolar_injection_relative_binning.py')
    NC = {'H1': {'file': 'aLIGO_O4_high_asd.txt', 'sha256': 'eb5e' * 16}, 'L1': {'file': 'aLIGO_O4_high_asd.txt', 'sha256': 'eb5e' * 16}, 'V1': {'file': 'avirgo_O4high_NEW.txt', 'sha256': '07ea' * 16}}
    def ident(m1, m2, inj, recq, seed, code, npool=4, sseed=None, nc=None):
        g = dict(SIM_GWSS, GWSS_TABLE=os.path.basename(TABLE))
        if inj == 'NS': g['GWSS_INJ_DRAW'] = '1393'
        if recq == 'NSlow': g['GWSS_NSAMAX'] = '0.05'
        if seed is not None: g['GWSS_NOISE_SEED'] = str(seed)
        if SIM_CODES[code]['likelihood'] == 'RB': g.update(RB_GWSS)
        if sseed is not None: g['GWSS_SAMPLER_SEED'] = str(sseed)
        I = dict(argv=dict(chi=0.0, injection=inj, m1=m1, m2=m2, nlive=1000, npool=npool, recovery=('NS' if recq == 'NSlow' else recq), snr_target=9.0), bilby_incorrect_psd_normalization='', gwss=g,
                 inputs=dict(code_sha256=code, eos_indexed_sha256='bde5' * 16, noise_curves=nc or NC, rectable_sha256=FIXED_SHA256['table'], table_sha256=FIXED_SHA256['table']), schema=SIM_CODES[code]['schema'],
                 versions=dict(bilby='2.8.1', dynesty='3.1.0'), walk_limit=500000)
        rid, rkey = identity_hashes(I)
        lab = 'fast_%sinj_%srec_m%s_%s_chi0.0_snr9.0%s%s_ext_fs4096_fmax2048_dp10_1000%s%s_v14_%s' % (inj, I['argv']['recovery'], m1, m2, ('_n%d' % seed) if seed is not None else '', '_nsamax0.05' if recq == 'NSlow' else '',
                                                                                             '_idraw1393' if inj == 'NS' else '', RB_TAG if SIM_CODES[code]['likelihood'] == 'RB' else '', rid)
        return dict(I=I, rid=rid, rkey=rkey, label=lab, sseed=(sseed if sseed is not None else int(hashlib.sha256(lab.encode()).hexdigest()[:8], 16)), m1=m1, m2=m2, inj=inj, recq=recq, seed=seed, code=code)
    def mk(d0, x, lnz, err=0.1, gap=0.0, name=None):
        noise = -1000.0 - 10*(x['seed'] or 0) - x['m1']; n = 200
        d = os.path.join(d0, name or ('r_' + x['rid'])); os.makedirs(d); cp, rp = os.path.join(d, x['label'] + '_config.json'), os.path.join(d, x['label'] + '_result.json')
        json.dump(dict(identity=x['I'], label=x['label'], repeat_key=x['rkey'], run_id=x['rid'], sampler_seed=x['sseed']), open(cp, 'w'), sort_keys=True, indent=1)
        res = dict(label=x['label'], log_evidence=lnz, log_evidence_err=err, log_noise_evidence=noise, log_bayes_factor=lnz - noise, sampler_kwargs=dict(seed=x['sseed']), sampling_time=(n - 1)*2.0 + gap + 30.0)
        if x['inj'] == 'NS': res['injection_parameters'] = dict(lambda_1=tab.lam(1393, x['m1']), lambda_2=tab.lam(1393, x['m2']))
        json.dump(res, open(rp, 'w'))
        json.dump(dict(run=os.path.basename(d), label=x['label'], run_id=x['rid'], result=rp, result_sha256=sha256(rp), config=cp, config_sha256=sha256(cp)), open(os.path.join(d, 'DONE'), 'w'))
        r = np.zeros(n, dtype=WALK_REC); r['t'] = 1.797e9 + np.arange(n)*2.0 + np.where(np.arange(n) >= n//2, gap, 0.0); r['walks'] = 5000; r['accept'] = 70; r.tofile(os.path.join(d, 'walk_attempts_1.bin'))
        dill.dump(dict(proposal_stats=[{'n_proposals': 3}]*5 + [{'accept': 70, 'reject': 4930}]*n + [None]*10, logz=np.array([-5.0, lnz - noise]), nlive=10), open(os.path.join(d, x['label'] + '_dynesty.pickle'), 'wb'))
        x = dict(x, dir=d, result=rp, config_path=cp)
        if SIM_CODES[x['code']]['likelihood'] == 'RB':
            rw0[x['label']] = dict(kind='rb_reweight_check_v1', test=False, tool_sha256=RB_REWEIGHT_TOOL_SHA, label=x['label'], run_id=x['rid'], result_sha256=sha256(rp), n=1000, ess=900.0, dlnz=0.01, passed=True, rebuild_check=dict(passed=True))
            if (x['inj'] == 'NS') != (x['recq'] == 'NSlow'): json.dump(dict(label=x['label'], code_sha256=V16, pass_all=True, finished='2026-12-15'), open(os.path.join(pw, x['label'] + '.json'), 'w'))
        return x
    rw0, pw, sim = {}, os.path.join(top, 'pw'), os.path.join(top, 'common', 'sim')
    for x_ in (pw, sim, os.path.join(top, 'ssm'), os.path.join(top, 'nt')): os.makedirs(x_)
    LZ = {}
    for i, (m1, m2) in enumerate(NOISE_PAIRS):
        for sig in ('NS', 'PBH'):
            num, den = ('NSlow', 'PBHlow') if sig == 'NS' else ('PBHlow', 'NSlow')
            for rq in (num, den):
                for code in (V15, V16): mk(sim, ident(m1, m2, sig, rq, None, code), -30.0 + i - (3.0 if rq == den else 0.0))
    for s in (1, 2, 3, 4):
        LZ[('PBHlow', s)], LZ[('NSlow', s)] = -30.0 + 0.3*s, -33.0 - 0.1*s
        X = {rq: mk(sim, ident(0.5, 0.3, 'PBH', rq, s, V16), LZ[(rq, s)]) for rq in ('PBHlow', 'NSlow')}
        if s == 3: FAIL, PART = X['NSlow'], X['PBHlow']
    REP = ident(0.5, 0.3, 'PBH', 'NSlow', 3, V15, npool=16, sseed=FAIL['sseed'] + 100); LZ_REP = -33.35
    keys_rep = sim_keys_of(REP['I'], CE)
    def case(name, rep=REP, rep_build=True, end='2026-12-15T19:59:59', gap=0.0, log=True, check=None, reg_over=None, extra_mb=None, counted=(1, 2), pin=None, extra_rb=None, done='2026-12-15T19:59:59'):
        d = os.path.join(top, name); out, rw = os.path.join(d, 'out'), os.path.join(d, 'rw'); os.makedirs(out); os.makedirs(rw); os.makedirs(os.path.join(d, 'logs_mbrep_v1'))
        for lab_, j_ in rw0.items(): json.dump(dict(j_, **((check or {}) if lab_ == FAIL['label'] else {})), open(os.path.join(rw, lab_ + '_rbreweight.json'), 'w'))
        if rep_build:
            rn = 'v15_PBHinj_NSlowrec_m0.5_0.3_chi0.0_snr9_selftest_id' + rep['rid']; mk(out, rep, LZ_REP, gap=gap, name=rn)
            te_ = datetime.datetime.strptime(done, '%Y-%m-%dT%H:%M:%S').replace(tzinfo=datetime.timezone(datetime.timedelta(hours=9))).timestamp(); os.utime(os.path.join(out, rn, 'DONE'), (te_, te_))
            if log: open(os.path.join(d, 'logs_mbrep_v1', rn + '.log'), 'w').write('#RQ2 START host=b pid=7 qpid=1 jobid=j-%s run_id=%s time=2026-12-15T10:00:00\nlines of the run\n' % (rep['rid'], rep['rid'])
                                                                                     + ('#RQ2 END host=b pid=7 jobid=j-%s rc=0 time=%s\n' % (rep['rid'], end) if end else ''))
        if extra_mb: mk(out, extra_mb, LZ_REP - 0.02)
        if extra_rb: xr_ = mk(out, extra_rb, LZ[('NSlow', 3)] - 0.01); json.dump(rw0[xr_['label']], open(os.path.join(rw, xr_['label'] + '_rbreweight.json'), 'w'))
        ck = os.path.join(rw, FAIL['label'] + '_rbreweight.json')
        reg = dict(kind='multibanded_repeat_registration_v2', rule='selftest', fixed_time='2026-12-15 20:00:00 KST, selftest',
                   replaces_failed_run=dict(run_id=FAIL['rid'], result_sha256=sha256(FAIL['result']), config_sha256=sha256(FAIL['config_path']), check_file='x/' + os.path.basename(ck), check_file_sha256=sha256(ck)),
                   partner_run=dict(run_id=PART['rid'], hypothesis='PBHlow', likelihood='RB', result_sha256=sha256(PART['result'])),
                   repeat=dict(run_id=rep['rid'], repeat_key=rep['rkey'], label=rep['label'], sampler_seed=rep['sseed'], npool=16, code='subsolar_injection.py', code_sha256=V15, data_key=keys_rep[0], prior_key=keys_rep[1]))
        for k_, v_ in (reg_over or {}).items(): reg[k_].update(v_)
        rp_ = os.path.join(d, 'reg.json'); json.dump(reg, open(rp_, 'w'))
        lnb = [LZ[('PBHlow', s)] - (LZ_REP if s == 3 else LZ[('NSlow', s)]) for s in counted]
        json.dump(dict(kind='restricted_noisemap_summary_v2', rows=[dict(pair='0.5 + 0.3', signal='PBH', seeds_used=list(counted), lnB=lnb, noise_free_lnB=3.0, complete=True,
                                                                         th={'6': dict(n=len(counted), mean_delta=0.1, err_mean=0.02, complete=True, undefined_seeds=[], missing_seeds=[])})]), open(os.path.join(d, 'rs.json'), 'w'))
        T = collect([sim, out], [os.path.join(top, 'ssm')], [os.path.join(top, 'nt')], 1000, restricted_path=os.path.join(d, 'rs.json'), expected_seeds='1-4', rb_check_dirs=[pw], rb_reweight_dir=rw,
                    mbrep_registration=rp_, mbrep_registration_sha=pin or sha256(rp_))
        row = ([e for e in T['noise_maps'] if e['pair'] == '0.5 + 0.3' and e['signal'] == 'PBH'] or [None])[0]
        return T, row, T['noise_maps_rb']['replacements']
    LIM = dict(ess=999.4, dlnz=-0.1176, passed=False)
    T, row, rp = case('accept', check=LIM, counted=(1, 2, 3, 4))
    chk(T['noise_maps_rb']['status'] == 'built' and row['seeds'] == [1, 2, 3, 4] and row['n_counted'] == 4 and row['complete'] is True and row['first_gap'] is None, 'v17rb accept: END 19:59:59 with DONE: the row counts realisations 1-4 (complete, restricted tie-back)')
    rx = (row.get('replacements') or [{}])[0]
    chk(len(row.get('replacements', [])) == 1 and rx.get('seed') == 3 and rx.get('run_id') == REP['rid'] and rx.get('likelihood') == 'MB' and rx.get('replaces') == FAIL['rid'] and rx.get('counted') is True
        and rx.get('partner_run_id') == PART['rid'] and rx.get('replacement_record_sha256') == T['noise_maps_rb']['replacement_registration']['sha256'] and row['likelihood_by_seed']['3'] == {'PBHlow': 'RB', 'NSlow[nuc]': 'MB'}
        and row['likelihood_by_seed']['2'] == {'PBHlow': 'RB', 'NSlow[nuc]': 'RB'} and 'multibanded (MB) run %s' % REP['rid'] in row['likelihood_note'], 'v17rb accept: the row marks realisation 3 as the multibanded replacement %s of %s' % (REP['rid'], FAIL['rid']))
    chk(abs(row['values'][2] - (LZ[('PBHlow', 3)] - LZ_REP)) < 1e-12 and abs(row['values'][1] - (LZ[('PBHlow', 2)] - LZ[('NSlow', 2)])) < 1e-12, 'v17rb accept: realisation 3 = ln Z(RB partner) - ln Z(MB replacement) = %.4f' % row['values'][2])
    ru = [x for x in T['runs'] if x.get('run_id') == REP['rid']]; mb = [e for e in T['noise_maps_mb_comparison'] if e['pair'] == '0.5+0.3' and e['signal'] == 'PBH' and e['seed'] == 3]
    chk(len(rp) == 1 and rp[0]['used'] is True and rp[0]['status'].startswith('used:') and len(ru) == 1 and ru[0]['used_in'] == 'Table V (designated multibanded replacement of %s)' % FAIL['rid']
        and len(mb) == 1 and mb[0]['table_V_replacement']['run_id'] == REP['rid'] and T['rules']['table_V_replacement'].startswith('v17rb'), 'v17rb accept: reported used; its runs line and its comparison entry say so')
    tv_ = [x for x in T['runs'] if str(x.get('used_in', '')).startswith('Table V')]; fl_ = [x for x in T['runs'] if x.get('run_id') == FAIL['rid']]
    chk(row['likelihood'] == 'RB except realisation 3 NSlow[nuc] hypothesis: MB (designated replacement %s of %s)' % (REP['rid'], FAIL['rid']) and 'v18rb exception' in T['noise_maps_rb']['rule']
        and T['rules']['table_V'] == T['noise_maps_rb']['rule'] and mb[0]['used_in_table_V'] is True and 'never' not in mb[0]['note'] and REP['rid'] in mb[0]['note'],
        'v18rb accept: the row\'s likelihood field, the Table V rule text and the comparison entry carry the exception')
    chk(len(tv_) == 28 and all(x.get('result_sha256') == sha256(x['result']) for x in tv_) and len(fl_) == 1 and fl_[0]['used_in'] == 'not used' and 'result_sha256' not in fl_[0] and ru[0]['validity'] == 'valid' and ru[0]['likelihood'] == 'MB',
        'v18rb accept: the %d runs lines used in Table V carry their result sha256; the replacement is valid and MB; the failed run is not used' % len(tv_))
    sr_ = row['selected_runs']; r3_ = sr_['realisations']['3']
    chk(sorted(sr_['realisations']) == ['1', '2', '3', '4'] and r3_['NSlow[nuc]']['run_id'] == REP['rid'] and r3_['NSlow[nuc]']['likelihood'] == 'MB' and r3_['NSlow[nuc]']['result_sha256'] == ru[0]['result_sha256']
        and r3_['PBHlow'] == dict(run_id=PART['rid'], result_sha256=sha256(PART['result']), likelihood='RB') and sr_['realisations']['1']['NSlow[nuc]']['likelihood'] == 'RB' and set(sr_['noise_free']) == {'PBHlow', 'NSlow[nuc]'},
        'v18rb accept: selected_runs names the run and result sha256 of both hypotheses for every counted realisation and the zero-noise pair')
    chk(str(rp[0].get('done_mtime', '')).startswith('2026-12-15T19:59:59') and rp[0]['end_line']['time'] == '2026-12-15T19:59:59' and 'DONE written 2026-12-15T19:59:59' in rp[0]['status'],
        'v19rb accept: END 19:59:59 and DONE written 19:59:59 (KST) -> used')
    T, row0, rp = case('missing', rep_build=False, check=LIM)
    chk(T['noise_maps_rb']['status'] == 'built' and row0['seeds'] == [1, 2] and row0['first_gap']['seed'] == 3 and row0['valid_after_gap_not_counted'] == [4] and 'replacements' not in row0
        and len(rp) == 1 and rp[0]['status'] == 'missing (designated run %s not found yet)' % REP['rid'], 'v17rb missing replacement: realisation 3 stays missing, the row counts 1-2 (gap at 3, 4 after it): %s' % rp[0]['status'])
    def same(r_): return json.dumps(r_, sort_keys=True) == json.dumps(row0, sort_keys=True)
    T, row, rp = case('late', check=LIM, end='2026-12-15T20:00:01')
    chk(T['noise_maps_rb']['status'] == 'built' and same(row) and rp[0]['status'].startswith('finished after the fixed time, not used') and rp[0]['used'] is False, 'v17rb late: END 20:00:01 -> not used, build not stopped, row as without replacement: %s' % rp[0]['status'][:110])
    T, row, rp = case('latedone', check=LIM, end='2026-12-15T19:59:58', done='2026-12-15T20:00:01')
    chk(T['noise_maps_rb']['status'] == 'built' and same(row) and rp[0]['used'] is False and rp[0]['status'].startswith('finished after the fixed time, not used') and 'DONE marker was written at 2026-12-15T20:00:01' in rp[0]['status'],
        'v19rb END 19:59:58 but DONE written 20:00:01 -> not used, build not stopped, row as without replacement: %s' % rp[0]['status'][:120])
    T, row, rp = case('noend', check=LIM, end=None)
    chk(same(row) and rp[0]['status'].startswith('not used') and 'no END line' in rp[0]['status'], 'v17rb no END line: not used: %s' % rp[0]['status'][:110])
    T, row, rp = case('walk', check=LIM, gap=3600.0)
    chk(same(row) and rp[0]['status'].startswith('not used') and 'walk test failed' in rp[0]['status'] and 'gap' in rp[0]['status'], 'v17rb replacement invalid by the walk test (one-hour gap): not used')
    NC2 = dict(NC, V1={'file': 'avirgo_other.txt', 'sha256': '0000' * 16}); REP2 = ident(0.5, 0.3, 'PBH', 'NSlow', 3, V15, npool=16, sseed=FAIL['sseed'] + 100, nc=NC2)
    T, row, rp = case('datakey', rep=REP2, check=LIM)
    chk(same(row) and rp[0]['status'].startswith('not used') and 'data key' in rp[0]['status'], 'v17rb replacement on other data (data key %s): not used' % sim_keys_of(REP2['I'], CE)[0])
    T, row, rp = case('priorkey', check=LIM, reg_over=dict(repeat=dict(prior_key='ffffffffffff')))
    chk(same(row) and rp[0]['status'].startswith('not used') and 'prior key' in rp[0]['status'], 'v17rb replacement whose prior key is not the designated one: not used')
    T, row, rp = case('rebuild', check=dict(LIM, rebuild_check=dict(passed=False)))
    chk(row['seeds'] == [1, 2] and row['first_gap']['seed'] == 3 and 'replacements' not in row and rp == [] and 'does not trigger' in T['noise_maps_rb']['replacement_registration']['status'],
        'v17rb a relative-binning run failing the reconstruction check: no trigger, no replacement (the valid designated run is not used)')
    T, row, rp = case('unregmb', rep_build=False, check=LIM, extra_mb=ident(0.5, 0.3, 'PBH', 'NSlow', 3, V15, npool=16, sseed=FAIL['sseed'] + 101))
    chk(same(row) and rp[0]['status'].startswith('missing') and len(rp[0].get('other_multibanded_runs_comparison_only', [])) == 1, 'v17rb an unregistered multibanded run of the failed configuration: no replacement (comparison only)')
    T, row, rp = case('unregfail', check=LIM, reg_over=dict(replaces_failed_run=dict(run_id='aaaaaaaaaaaa')))
    chk(same(row) and rp[0]['status'].startswith('no replacement') and rp[0]['failed_runs'][0]['designated'] is False, 'v17rb a failed relative-binning run that the replacement record does not name: no replacement')
    T, row, rp = case('conflict', check=LIM, extra_rb=ident(0.5, 0.3, 'PBH', 'NSlow', 3, V16, sseed=FAIL['sseed'] + 200))
    st_ = T['noise_maps_rb']
    chk(row is None and st_['status'].startswith('stopped') and any(x['kind'] == 'refused' and 'both exist' in x['reason'] for x in st_['stop']) and st_['replacement_registration']['status'].startswith('refused'),
        'v18rb a valid relative-binning run and the designated repeat for one configuration: the Table V build is refused (%s)' % st_['status'][:100])
    try: collect([sim], [os.path.join(top, 'ssm')], [os.path.join(top, 'nt')], 1000, restricted_path=os.path.join(top, 'accept', 'rs.json'), expected_seeds='1-4', rb_check_dirs=[pw], rb_reweight_dir=None,
                 mbrep_registration=os.path.join(top, 'accept', 'reg.json'), mbrep_registration_sha=sha256(os.path.join(top, 'accept', 'reg.json'))); ok = False
    except CollectError as e: ok = '--rb-reweight-dir is required' in str(e)
    chk(ok, 'v19rb without --rb-reweight-dir the collector refuses to start')
    try: case('pin', check=LIM, pin='0' * 64); ok = False
    except CollectError as e: ok = 'pinned' in str(e)
    chk(ok, 'v17rb a replacement record whose sha256 differs from the pin stops the collector before any work')
    chk(MBREP_RECORD_SHA == 'c97ebefbbd2d63fb6d12d60620c2915dde6fb4f1e10ccded55450c3d8011becb' and (not os.path.isfile(MBREP_RECORD) or read_mbrep_registration()['repeat']['run_id'] == '656dcec0d9cb'),
        'v17rb the real replacement record is pinned (c97ebefb...) and names the repeat 656dcec0d9cb')

def inventory(out, dirs, nlive):
    CE = load_ce(); expected = {}
    for f in RUNLISTS:
        for line in open(f):
            if line.strip() and not line.startswith('#'):
                pl = parse_line(line.strip()); expected[(pl['m1'], pl['m2'], pl['inj'], DRAW_ROLE.get(pl['draw'], '?') if pl['draw'] is not None else '-', pl['rec'], pl['nseed'])] = line.strip()
    Rr = read_records(dirs); rows, ignored = [], {}
    def ign(path, why): ignored.setdefault(why, []).append(path)
    for top in dirs:
        for d, sub, fs in os.walk(os.path.abspath(top)):
            for x in [x for x in sub if x.startswith('.')]: ign(os.path.join(d, x), 'hidden folder (queue id probe or marker), not scanned')
            sub[:] = sorted(x for x in sub if not x.startswith('.'))
            cfgs = {f[:-12] for f in fs if f.endswith('_config.json')}; ress = {f[:-12] for f in fs if f.endswith('_result.json')}
            job = None
            if 'job.json' in fs:
                try: job = json.load(open(os.path.join(d, 'job.json')))
                except ValueError: ign(os.path.join(d, 'job.json'), 'job.json unreadable')
            for lab in sorted(cfgs | ress):
                row = dict(folder=os.path.relpath(d, os.path.abspath(top)), top=top, label=lab, config=lab in cfgs, result=lab in ress, kind='?', mapping='', status='', lnZ='', integrity='')
                rec = dict(dir=d, label=lab, result=(os.path.join(d, lab + '_result.json') if lab in ress else None), job=job)
                try:
                    if lab not in cfgs: raise CollectError('result without its <label>_config.json (refused: configuration cannot be checked)')
                    c = json.load(open(os.path.join(d, lab + '_config.json'))); rec['config'] = c
                    if c.get('label') != lab: raise CollectError('config label %r differs from the file name' % c.get('label'))
                    sch = str((c.get('identity') or {}).get('schema'))
                    if sch in ('subsolar_injection_fast_cl_v14 run identity 1', 'subsolar_injection_fast_cl_v15 run identity 1'):
                        k, draw, lik, code = sim_key_from_config(rec, nlive); row['kind'] = 'simulation'
                        row['mapping'] = 'pair %g+%g, %s signal, draw %s (%s), recovery %s, noise %s, %s, %s, npool %s' % (k[0], k[1], k[2], draw, k[3], k[4], 'zero' if k[5] is None else 'seed %d' % k[5],
                                                                                                    lik, code['name'], c['identity']['argv'].get('npool'))
                        row['status'] = 'mapped, in runlists_v6' if k in expected else 'NOT in runlists_v6'
                    elif sch == 'ssm_pe_h5_gated_seed_v3 run identity 1':
                        hyp, st = ssm_key_from_config(rec, nlive); lk = lik_class(st.get('likelihood'), lab)
                        gated = 'gated' if st['gates'] == ONSOURCE_GATES else ('ungated' if st['gates'] is None else 'gates %s' % st['gates'])
                        if 'noise_test' in st:
                            k = nt_key(st, lab); row['kind'] = 'noise test'; row['mapping'] = 'realisation %s %s, model %s, %s, %s, seed %s' % (k[0], k[1], hyp, lk, gated, st['seed']); row['status'] = 'mapped (noise test)'
                        elif 'likelihood_rb' in st:
                            row['kind'] = 'observed RB'; row['mapping'] = '%s, %s, d_max %g, seed %s' % (hyp, gated, st['dmax'], st['seed']); row['status'] = 'mapped (on-source runs of the noise test)' if st['seed'] in SSM_SEEDS else 'seed not among the on-source runs of the noise test'
                        else:
                            gk = (hyp, st['gates'] is not None, float(st['dmax'])); row['kind'] = 'SSM200308 (main analysis)'
                            row['mapping'] = '%s, %s, d_max %g Mpc, seed %s' % (hyp, gated, st['dmax'], st['seed'])
                            row['status'] = ('mapped, main analysis' if st['seed'] in SSM_EXPECTED[gk] else 'seed %s not in the main analysis for this group' % st['seed']) if gk in SSM_EXPECTED else 'NOT a main-analysis group %s' % (gk,)
                    else: raise CollectError('unknown identity schema %r (not a production run)' % sch)
                except CollectError as e: row['status'] = 'REFUSED: %s' % e
                except Exception as e: row['status'] = 'REFUSED: %s: %s' % (type(e).__name__, e)
                if rec['result'] and lab in cfgs:
                    try: x = CE.load_result(rec['result']); row['lnZ'] = '%.3f +- %.3f (seed %s)' % (x['log_evidence'], x['log_evidence_err'], x['seed'])
                    except Exception as e: row['lnZ'] = 'module refused: %s' % e
                if lab in cfgs:
                    rec.setdefault('config', {})
                    kind, src, bad = completion(rec, Rr)
                    row['integrity'] = ('REFUSED: ' + '; '.join(bad)) if bad else (('%s ok (%s)' % (kind, os.path.basename(src))) if kind else 'unfinished (no result, no completion record)')
                rows.append(row)
            for f in fs:
                if f.endswith('_config.json') or f.endswith('_result.json'): continue
                pth = os.path.join(d, f)
                why = ('plot (bilby checkpoint png)' if f.endswith('.png') else 'sampler checkpoint (pickle)' if f.endswith('.pickle') else 'distance-marginalisation lookup (npz)' if f.endswith('.npz')
                       else 'queue run identity (job.json; used for the cross-check)' if f == 'job.json' else 'v3 summary JSON (refused by the evidence module by design; ln Z read from the result)' if f.endswith('_v3_summary.json')
                       else 'integrity record (used)' if (f in ('DONE', 'DONE.txt', 'SHA256SUMS_collected.txt', 'NODE_MANIFEST.sha256') or f.endswith('.DONE')) else 'log or text' if f.endswith(('.log', '.txt', '.out', '.md', '.tsv'))
                       else 'queue marker file' if f.endswith('.lock') else 'other: %s' % os.path.splitext(f)[1])
                ign(pth, why)
    res = dict(generated=datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S KST'), tool_sha256=sha256(os.path.abspath(__file__)), evidence_module_sha256=CE.MODULE_SHA256, dirs=dirs, nlive=nlive,
               rows=rows, ignored={k: v for k, v in sorted(ignored.items())}, completion_records=dict(desktop=len(Rr['desktop']), cluster=len(Rr['cluster']), queue=len(Rr['queue']), manifest_entries=len(Rr['manifest']), failed=len(Rr['failed'])))
    with open(out, 'x') as fh: json.dump(res, fh, indent=1)
    for r in rows: print('%-26s | %-118s | %-62s | %s | %s' % (r['kind'], (r['mapping'] or r['label'])[:118], r['status'][:62], r['lnZ'][:40] or ('no result' if not r['result'] else ''), r['integrity'][:150]))
    for k, v in sorted(ignored.items()): print('IGNORED %4d  %s' % (len(v), k))
    print('inventory written: %s (%d run entries; %d files ignored by category)' % (out, len(rows), sum(len(v) for v in ignored.values())))
    return 0

def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest': sys.exit(selftest())
    if len(sys.argv) > 1 and sys.argv[1] == 'restricted-check':
        args = sys.argv[2:]; spec = '1-20'
        if '--expected-seeds' in args: i = args.index('--expected-seeds'); spec = args[i + 1]; del args[i:i + 2]
        try:
            exp = parse_seeds(spec); rs, codes, sh = read_restricted(args[0])
        except CollectError as e: print('LAYOUT ERROR: %s' % e); sys.exit(2)
        print('read %s (sha256 %s): %d rows; code sha256s %s; expected seeds %s-%s' % (args[0], sh[:16], len(rs), {k: v[:12] for k, v in codes.items()}, exp[0], exp[-1]))
        bad = 0
        for (pk, sg), r in sorted(rs.items()):
            why = restricted_issue(r, exp); t = r['th'].get('6') or {}; bad += why is not None
            print('  %-8s %-3s thresholds %s | rho_th 6: n %s, mean_delta %s, err_mean %s | %s' % (pk, sg, sorted(r['th']), t.get('n'), t.get('mean_delta'), t.get('err_mean'), 'usable for Table II' if not why else 'NOT usable: ' + why))
        print('%d of %d rows usable for Table II with expected seeds %s-%s' % (len(rs) - bad, len(rs), exp[0], exp[-1])); sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == 'inventory':
        args = sys.argv[2:]; nl = 1000
        if '--nlive' in args: i = args.index('--nlive'); nl = int(args[i + 1]); del args[i:i + 2]
        if len(args) < 2 or os.path.exists(args[0]): sys.exit('usage: inventory OUT.json DIR [DIR ...] [--nlive N]  (OUT.json must not exist)')
        sys.exit(inventory(args[0], args[1:], nl))
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('out')
    ap.add_argument('--sim-dir', nargs='+', required=True); ap.add_argument('--ssm-dir', nargs='+', required=True); ap.add_argument('--nt-dir', nargs='+', required=True)
    ap.add_argument('--nlive', type=int, default=1000); ap.add_argument('--allow-partial-lists', action='store_true'); ap.add_argument('--evidence-sha', default=None); ap.add_argument('--restricted', required=True, help='restricted_noisemap_summary_v2/v3.json, real layout'); ap.add_argument('--expected-seeds', default='1-20'); ap.add_argument('--allow-incomplete-noise-maps', action='store_true')
    ap.add_argument('--rb-check-dir', nargs='*', default=[], help='v14rb (c): further folders of pointwise checks of individual run names'); ap.add_argument('--rb-reweight-dir', required=True, help='v14rb (b), v19rb (j): REQUIRED: folder of the reweighting checks (the build: work/rb_reference_check/out)')
    ap.add_argument('--nt-gauss-seeds', default=None, help='v10: the listed Gaussian noise-test seeds, e.g. 1-50 (default: all 99 seeds 1-99 of the noise-test design, exactly v8)')
    a = ap.parse_args()
    if any(os.path.exists(x) for x in (a.out, os.path.splitext(a.out)[0] + '.csv', os.path.splitext(a.out)[0] + '_runs.csv')): sys.exit('refused: %s or its .csv / _runs.csv exists' % a.out)
    try:
        T = collect([os.path.abspath(x) for x in a.sim_dir], [os.path.abspath(x) for x in a.ssm_dir], [os.path.abspath(x) for x in a.nt_dir], a.nlive, a.allow_partial_lists, a.evidence_sha, a.restricted, a.expected_seeds, a.allow_incomplete_noise_maps, nt_gauss_seeds=a.nt_gauss_seeds, rb_check_dirs=a.rb_check_dir, rb_reweight_dir=a.rb_reweight_dir)
    except CollectError as e:
        print('STOPPED (no tidy file written): %s' % e, flush=True); sys.exit(2)
    except Exception as e:
        print('STOPPED (no tidy file written): %s: %s' % (type(e).__name__, e), flush=True); sys.exit(2)
    with open(a.out, 'x') as f: json.dump(T, f, indent=1)
    write_csv(T, os.path.splitext(a.out)[0] + '.csv')
    keys = ['kind', 'label', 'run_id', 'm1', 'm2', 'injection', 'injected_draw', 'eos_row', 'recovery', 'noise_seed', 'hypothesis', 'model', 'spin_bound', 'kappa1', 'realisation', 'gating',
            'distance_prior_Mpc', 'sampler_seed', 'lnZ', 'lnZ_err', 'likelihood', 'rb_epsilon', 'likelihood_text', 'code_sha256', 'noise_test_params_sha256', 'job_json', 'result']
    with open(os.path.splitext(a.out)[0] + '_runs.csv', 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore'); w.writeheader(); w.writerows(T['runs'])
    print('written %s, %s and %s' % (a.out, os.path.splitext(a.out)[0] + '.csv', os.path.splitext(a.out)[0] + '_runs.csv'))
    print('counts: %s' % T['counts']); print('complete: %s' % T['complete'])
    for k, v in T['missing'].items():
        if v: print('MISSING %s (%d): %s' % (k, len(v), json.dumps(v[:6])))
    for name, h in T['ssm']['hypotheses'].items():
        if h.get('flags'): print('WARNING evidence flags for %s: %s (investigate; no repeat is dropped)' % (name, h['flags']))
    print('evidence module: %s sha256 %s' % (T['evidence_module'], T['evidence_module_sha256']))
    st = T['noise_test']['statistic']
    if st: print('noise test (%s; observed %s = %.4f; main-analysis multibanded gated %s): b = %d of %d, p_MC = %.4f, one-sided 95 %% upper limit %.4f, b_real = %d of %d (complete: %s); zero-noise ln B_s %s; codes %s'
                 % (st['likelihood'], st['observed_used'], st['observed_gated_lnBs'], st['observed_MB_sectionB_gated'], st['b'], st['N'], st['p_MC'], st['upper95_one_sided'], st['b_real'], st['N_real'], st['complete'], st['zero_noise'], st['noise_test_codes']))
    nts = T['noise_test']
    if 'gauss_seeds_listed' in nts: print('noise test, v10 setting --nt-gauss-seeds %s: N = %d listed Gaussian seeds; ignored (not listed, not counted): %d run(s) of seed(s) %s'
                                          % (T['inputs']['nt_gauss_seeds'], len(nts['gauss_seeds_listed']), len(nts['gauss_runs_ignored']), nts['gauss_seeds_ignored'] or 'none'))
    tv, rc = T['noise_maps_rb'], T['rb_reference_check']
    print('Table IV (multibanded): %d of %d runs selected (one valid run per line; old code only with a passed walk survey, current code only with a passed walk test)'
          % (T['counts']['table_IV_runs_selected'], T['counts']['table_IV_runs_expected']))
    for it in rc['items']:
        head = 'RB REFERENCE %s %s signal, %s recovery:' % (it['pair'], it['signal'], it['hypothesis'])
        if it['status'] == 'missing': print('%s missing (%s)' % (head, it['reason']))
        elif 'difference' in it: print('%s RB ln B = %.4f +- %.4f (%s), Table IV ln B = %.4f +- %.4f (%s, %s): difference %+.4f, limit 3 sqrt(e1^2+e2^2) = %.4f: %s'
                                       % (head, it['lnB_RB'], it['err_RB'], it['rb_run'], it['lnB_MB'], it['err_MB'], it['mb_run'], it['mb_code'], it['difference'], it['limit'], it['status'].upper()))
        else: print('%s NOT COMPARABLE (%s)' % (head, it['reason']))
    mt = rc.get('mean_test')
    print('RB REFERENCE MEAN TEST: %s' % (('mean of the 20 differences %+.4f, 3 standard errors %.4f: %s' % (mt['mean'], mt['limit'], 'PASS' if mt['passed'] else 'FAIL')) if mt else 'not computed (not all 20 comparisons exist)'))
    print('RB REFERENCE CHECK: PASS' if rc['status'] == 'PASS' else 'RB REFERENCE CHECK: FAIL (%s)' % '; '.join(rc['failing']))
    print('Table V (relative binning): %s' % tv['status'])
    for d_ in tv['duplicates']: print('TABLE V REFUSED, two or more valid relative-binning runs for configuration %s: %s' % (d_['key'], json.dumps(d_['runs'])))
    rg_ = tv['replacement_registration']
    print('Table V replacement replacement record %s (sha256 %s..., pinned): failed run %s, repeat %s, partner %s, fixed time %s: %s' % (rg_['path'], rg_['sha256'][:16], rg_['failed_run_id'], rg_['repeat_run_id'], rg_['partner_run_id'], rg_['fixed_time'], rg_['status']))
    for x_ in tv['replacements']: print('TABLE V REPLACEMENT %s %s signal, %s hypothesis, realisation %s (relative-binning run(s) %s failed only the reweighting limits): %s'
                                          % (x_['pair'], x_['signal'], x_['hypothesis'], x_['seed'], ', '.join('%s%s' % (f_['run_id'], '' if f_['designated'] else ' (not designated)') for f_ in x_['failed_runs']), x_['status']))
    for e in T['noise_maps']:
        print('Table V row %s %s signal: %d of %d realisations count (%s)%s%s%s%s' % (e['pair'].replace(' ', ''), e['signal'], e['n_counted'], e['n_expected'], e['seeds'],
              (', first gap at realisation %s' % e['first_gap']['seed']) if e['first_gap'] else '', (', valid but not counted after the gap: %s' % e['valid_after_gap_not_counted']) if e['valid_after_gap_not_counted'] else '',
              (', restricted column: %s' % e['restricted_problem']) if e.get('restricted_problem') else '',
              ''.join(', realisation %d %s hypothesis: multibanded replacement %s of %s%s' % (x_['seed'], x_['hypothesis'], x_['run_id'], x_['replaces'], '' if x_['counted'] else ' (after the gap)') for x_ in e.get('replacements', []))))
    if tv['ignored_not_expected_seed']: print('Table V: %d relative-binning configuration(s) of seeds outside --expected-seeds ignored' % len(tv['ignored_not_expected_seed']))
    nmb = len(T['noise_maps_mb_comparison'])
    if nmb: print('multibanded noise-map runs: %d realisation entries listed under noise_maps_mb_comparison (comparison only, never in Table V)' % nmb)
    if any(x['kind'] == 'refused' for x in tv['stop']): sys.exit(4)
    sys.exit(0 if all(T['complete'].values()) else 3)

if __name__ == '__main__':
    main()
