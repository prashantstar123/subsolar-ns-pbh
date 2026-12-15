"""Runs the restricted-prior computation over all noise-map runs and writes one line per run (posterior_lines.jsonl) and the prior files.
Usage: python -I restricted_prior_driver_noise_maps.py --out OUT --gwss-root ROOT --source DIR [--source DIR ...] [--jobs 6] [--expect 180] [--list-only]
"""
import os, sys, json, glob, time, hashlib, argparse, subprocess, threading, concurrent.futures as cf
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
V16RB = '7a54eb849939da54939b5920eaed18e3b9f7efe6e3bfb12854ddb43513765e6b'
TOOLS = {'post': os.path.join(HERE, 'restricted_prior_lines_noise_maps.py'), 'prior': os.path.join(HERE, 'restricted_prior_reweight_noise_maps.py')}
TOOL_SHA = {'post': 'ad5c2f351793bfdebb71426ceb5e3f11b5a6c32d85260ab1c6a3a5b7f2652c91', 'prior': 'db6e1939d30080aa9cee4c876efed955ce96aa01a8482032ac9a640d1e2ed7b3'}
PY = 'python3.11'


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def avail_gb():
    for l in open('/proc/meminfo'):
        if l.startswith('MemAvailable:'):
            return int(l.split()[1]) / 1048576.0
    return 0.0


def find_runs(sources):
    runs, other, dup = {}, 0, []
    for src in sources:
        if not os.path.isdir(src):
            raise SystemExit('REFUSED: source folder %s does not exist' % src)
        for dn in sorted(os.listdir(src)):
            d = os.path.join(src, dn)
            if not os.path.isdir(d):
                continue
            cf_ = glob.glob(os.path.join(d, '*_config.json'))
            if len(cf_) != 1:
                other += 1; continue
            c = json.load(open(cf_[0])); ident = c.get('identity') or {}
            if (ident.get('inputs') or {}).get('code_sha256') != V16RB or (ident.get('gwss') or {}).get('GWSS_LIKELIHOOD') != 'RB':
                other += 1; continue
            res = os.path.join(d, c['label'] + '_result.json')
            if not os.path.isfile(res):
                other += 1; continue
            if os.path.isfile(os.path.join(d, 'DONE')):
                try:
                    dm = json.load(open(os.path.join(d, 'DONE')))
                except Exception as e:
                    raise SystemExit('REFUSED: unreadable DONE in %s: %s' % (d, e))
                if dm.get('result_sha256') != sha256(res) or dm.get('config_sha256') != sha256(cf_[0]) or dm.get('run_id') != c['run_id'] or dm.get('label') != c['label']:
                    raise SystemExit('REFUSED: DONE marker of %s does not match its result/config/run ID/label' % d)
            if not os.path.isfile(os.path.join(d, 'DONE')):
                mk = os.path.join(os.path.dirname(src), 'logs', dn + '.DONE')
                t = open(mk).read() if os.path.isfile(mk) else ''
                if not (' rc 0 ' in t and ('sha256 %s' % sha256(res)) in t and ('config_sha256 %s' % sha256(cf_[0])) in t):
                    other += 1; continue
            rid = c['run_id']
            if rid in runs:
                dup.append((rid, runs[rid]['dir'], d)); continue
            runs[rid] = dict(dir=d, config=cf_[0], result=res, zero='GWSS_NOISE_SEED' not in ident['gwss'], label=c['label'])
    if dup:
        raise SystemExit('REFUSED: run IDs in two folders: %s' % dup)
    return runs, other


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True); ap.add_argument('--gwss-root', required=True); ap.add_argument('--source', action='append', required=True)
    ap.add_argument('--jobs', type=int, default=2); ap.add_argument('--expect', type=int, default=180); ap.add_argument('--min-avail-gb', type=float, default=10.0)
    ap.add_argument('--list-only', action='store_true')
    A = ap.parse_args()
    for k, p in TOOLS.items():
        if sha256(p) != TOOL_SHA[k]:
            raise SystemExit('REFUSED: %s has sha256 %s, pinned %s' % (p, sha256(p), TOOL_SHA[k]))
    runs, other = find_runs([os.path.abspath(s) for s in A.source])
    nz = sum(r['zero'] for r in runs.values())
    print('%s relative-binning runs found: %d (zero-noise %d); other folders skipped: %d' % (time.strftime('%F %T'), len(runs), nz, other), flush=True)
    for s in A.source:
        print('  source %s: %d runs' % (s, sum(os.path.dirname(r['dir']) == os.path.abspath(s) for r in runs.values())), flush=True)
    if len(runs) != A.expect:
        raise SystemExit('REFUSED: %d runs found, %d expected' % (len(runs), A.expect))
    if A.list_only:
        return 0
    out = os.path.abspath(A.out)
    for sub in ('done', 'logs', 'priors', 'work'):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    tasks = [('post', rid) for rid in sorted(runs)] + [('prior', rid) for rid in sorted(runs) if runs[rid]['zero']]
    LP = os.path.join(out, 'posterior_lines.jsonl')
    def lines_of(rid):
        if not os.path.isfile(LP):
            return []
        return [json.loads(l) for l in open(LP) if l.strip() and json.loads(l).get('run_id') == rid]
    pending = []
    for kind, rid in tasks:
        dp = os.path.join(out, 'done', '%s_%s.json' % (kind, rid)); r = runs[rid]
        if os.path.isfile(dp):
            d = json.load(open(dp))
            if d['result_sha256'] != sha256(r['result']) or d['config_sha256'] != sha256(r['config']):
                raise SystemExit('REFUSED: inputs of %s changed since its record %s' % (rid, dp))
            if d['rc'] == 0:
                if d.get('tool_sha256') != TOOL_SHA[kind]:
                    raise SystemExit('REFUSED: record %s was made by another tool version (%s)' % (dp, d.get('tool_sha256')))
                if kind == 'post':
                    L = lines_of(rid)
                    if len(L) != 1 or L[0].get('result_sha256') != d['result_sha256'] or L[0].get('check_ok') is not True or hashlib.sha256(json.dumps(L[0], sort_keys=True).encode()).hexdigest() != d.get('line_sha256'):
                        raise SystemExit('REFUSED: posterior output of %s does not check (%d lines)' % (rid, len(L)))
                else:
                    if len(d.get('outputs', [])) < 2:
                        raise SystemExit('REFUSED: prior record %s lists %d output files (need the .json and the .npz)' % (dp, len(d.get('outputs', []))))
                    for o in d.get('outputs', []):
                        if not os.path.isfile(o['path']) or sha256(o['path']) != o['sha256']:
                            raise SystemExit('REFUSED: prior output %s of %s missing or changed' % (o['path'], rid))
                continue
            raise SystemExit('REFUSED: %s %s failed before (rc %s, %s); not retried' % (kind, rid, d['rc'], dp))
        if kind == 'post' and lines_of(rid):
            raise SystemExit('REFUSED: run %s already has a posterior line but no record (killed earlier run?): no second line is appended' % rid)
        pending.append((kind, rid))
    print('tasks: %d in all, %d to run, %d done before' % (len(tasks), len(pending), len(tasks) - len(pending)), flush=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(('GWSS_', 'SSM_', 'BILBY_'))}
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', MPLBACKEND='Agg', NUMPY_MADVISE_HUGEPAGE='0')
    mutex = threading.Lock(); fails = []

    def one(kind, rid):
        r = runs[rid]
        w0 = time.time(); wl = 0
        while avail_gb() < A.min_avail_gb:
            if time.time() - wl > 300:
                with mutex:
                    print('%s %s %s waiting: MemAvailable %.1f GiB < %.1f GiB (%.0f s so far)' % (time.strftime('%T'), kind, rid, avail_gb(), A.min_avail_gb, time.time() - w0), flush=True)
                wl = time.time()
            time.sleep(20)
        dst = os.path.join(out, 'posterior_lines.jsonl') if kind == 'post' else os.path.join(out, 'priors')
        cmd = ['nice', '-n', '19', 'ionice', '-c3', PY, '-I', '-B', TOOLS[kind], r['dir'], os.path.abspath(A.gwss_root), dst]
        t0 = time.time(); st = time.strftime('%F %T')
        with open(os.path.join(out, 'logs', '%s_%s.log' % (kind, rid)), 'w') as lf:
            try:
                rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=os.path.join(out, 'work'), timeout=1800).returncode
            except subprocess.TimeoutExpired:
                rc = 124
        rec = dict(task=kind, run_id=rid, run_dir=r['dir'], label=r['label'], result_sha256=sha256(r['result']), config_sha256=sha256(r['config']),
                   tool=TOOLS[kind], tool_sha256=TOOL_SHA[kind], python=PY, rc=rc, wall_s=round(time.time() - t0, 1), started=st, finished=time.strftime('%F %T'),
                   driver_sha256=sha256(os.path.abspath(__file__)))
        if kind == 'post':
            L = lines_of(rid)
            if len(L) == 1:
                rec['line_sha256'] = hashlib.sha256(json.dumps(L[0], sort_keys=True).encode()).hexdigest()
        if kind == 'prior':
            rec['outputs'] = [dict(path=p, sha256=sha256(p)) for p in sorted(glob.glob(os.path.join(out, 'priors', 'prior_*_id%s_s*.*' % rid)))]
        with open(os.path.join(out, 'done', '%s_%s.json' % (kind, rid)), 'x') as f:
            json.dump(rec, f, indent=1)
        with mutex:
            print('%s %s %s rc %d (%.0f s)' % (time.strftime('%T'), kind, rid, rc, rec['wall_s']), flush=True)
            if rc != 0:
                fails.append((kind, rid, rc))

    with cf.ThreadPoolExecutor(max_workers=A.jobs) as ex:
        list(ex.map(lambda t: one(*t), pending))
    print('%s END: %d tasks run, %d failed: %s' % (time.strftime('%F %T'), len(pending), len(fails), fails), flush=True)
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
