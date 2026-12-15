"""Checks all inputs of the restricted-prior column before the final build (one line per run, distinct prior files, fractions between 0 and 1).
"""
import argparse, glob, hashlib, json, math, os, platform, sys, tempfile, time

THS = ('6', '7', '8')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def frac_status(f):
    if not isinstance(f, (int, float)) or isinstance(f, bool) or not math.isfinite(f):
        return 'FAIL'
    if f < 0 or f > 1:
        return 'FAIL'
    if f == 0:
        return 'UNDEFINED'
    return 'OK'


class Report:
    def __init__(self):
        self.fail, self.undef, self.n = [], [], {}

    def count(self, k):
        self.n[k] = self.n.get(k, 0) + 1

    def frac(self, where, name, f):
        s = frac_status(f)
        self.count('fractions_checked')
        if s == 'FAIL':
            self.fail.append(f'{where}: {name} = {f!r} is not a finite number in (0, 1]')
        elif s == 'UNDEFINED':
            self.undef.append(f'{where}: {name} = 0, logarithm undefined')


def check_rb_dir(d, rep):
    if not os.path.isfile(os.path.join(d, 'posterior_lines.jsonl')):
        rep.fail.append(f'{d}: posterior_lines.jsonl missing')
        return
    recs = sorted(glob.glob(os.path.join(d, 'done', 'prior_*.json')))
    for r in recs:
        rep.count('prior_records')
        try:
            rec = json.load(open(r))
        except Exception as e:
            rep.fail.append(f'{r}: unreadable ({e})'); continue
        if rec.get('rc') != 0:
            rep.fail.append(f'{r}: rc {rec.get("rc")!r}')
        outs = rec.get('outputs')
        if not isinstance(outs, list) or len(outs) != 2:
            rep.fail.append(f'{r}: outputs must be exactly two entries, found {outs!r:.200}'); continue
        paths = [o.get('path') for o in outs]
        if len(set(paths)) != 2:
            rep.fail.append(f'{r}: the two outputs are not distinct ({paths})'); continue
        js = [p for p in paths if isinstance(p, str) and p.endswith('.json')]
        nz = [p for p in paths if isinstance(p, str) and p.endswith('.npz')]
        if len(js) != 1 or len(nz) != 1:
            rep.fail.append(f'{r}: need one .json and one .npz, found {paths}'); continue
        ok = True
        for o in outs:
            p = o['path']
            if not os.path.isfile(p):
                rep.fail.append(f'{r}: listed output missing: {p}'); ok = False; continue
            if sha256(p) != o.get('sha256'):
                rep.fail.append(f'{r}: sha256 mismatch for {p}'); ok = False
        if not ok:
            continue
        pj = json.load(open(js[0]))
        if pj.get('npz') != os.path.basename(nz[0]) or os.path.dirname(js[0]) != os.path.dirname(nz[0]):
            rep.fail.append(f'{r}: the .json names npz {pj.get("npz")!r}, record lists {nz[0]}')
        for th in THS:
            rep.frac(js[0], f'th.{th}.prior_fraction', pj.get('th', {}).get(th, {}).get('prior_fraction'))
        rep.count('prior_files_checked')
    if not recs:
        rep.count('rb_dirs_without_prior_records')
    ids = set()
    for i, line in enumerate(open(os.path.join(d, 'posterior_lines.jsonl')), 1):
        if not line.strip():
            continue
        rep.count('posterior_lines')
        try:
            L = json.loads(line)
        except Exception as e:
            rep.fail.append(f'{d} line {i}: unreadable ({e})'); continue
        rid = L.get('run_id')
        if rid in ids:
            rep.fail.append(f'{d} line {i}: run_id {rid} appears twice')
        ids.add(rid)
        for th in THS:
            rep.frac(f'{d} line {i} (run {rid})', f'th.{th}.post_fraction', L.get('th', {}).get(th, {}).get('post_fraction'))


def check_t4(path, rep):
    t = json.load(open(path))
    if t.get('complete') is not True:
        rep.fail.append(f'{path}: complete is not true')
    for r in t.get('runs', []):
        rep.count('t4_runs')
        if r.get('usable') is not True:
            rep.fail.append(f'{path}: run {r.get("run_id")} not usable'); continue
        for th in THS:
            e = r.get('th', {}).get(th, {})
            for k in ('post_fraction', 'prior_fraction'):
                rep.frac(f'{path} run {r.get("run_id")}', f'th.{th}.{k}', e.get(k))


def run(rb_dirs, t4):
    rep = Report()
    for d in rb_dirs:
        check_rb_dir(d, rep)
    if t4:
        check_t4(t4, rep)
    return rep


def selftest():
    ok = True
    with tempfile.TemporaryDirectory() as tdir:
        d = os.path.join(tdir, 'rb'); os.makedirs(os.path.join(d, 'done')); os.makedirs(os.path.join(d, 'priors'))
        pj = os.path.join(d, 'priors', 'prior_x_s7.json'); pz = os.path.join(d, 'priors', 'prior_x_s7.npz')
        json.dump({'npz': 'prior_x_s7.npz', 'th': {t: {'prior_fraction': 0.01} for t in THS}}, open(pj, 'w'))
        open(pz, 'wb').write(b'npz')
        good = {'rc': 0, 'outputs': [{'path': pj, 'sha256': sha256(pj)}, {'path': pz, 'sha256': sha256(pz)}]}
        twice = {'rc': 0, 'outputs': [{'path': pj, 'sha256': sha256(pj)}, {'path': pj, 'sha256': sha256(pj)}]}
        lines = [{'run_id': 'a', 'th': {t: {'post_fraction': 0.5} for t in THS}}]
        def write(rec, lns):
            for f in glob.glob(os.path.join(d, 'done', '*')):
                os.remove(f)
            json.dump(rec, open(os.path.join(d, 'done', 'prior_x.json'), 'w'))
            with open(os.path.join(d, 'posterior_lines.jsonl'), 'w') as f:
                for L in lns:
                    f.write(json.dumps(L) + '\n')
        cases = []
        write(good, lines); r = run([d], None); cases.append(('clean inputs pass', not r.fail and not r.undef))
        write(twice, lines); r = run([d], None); cases.append(('same .json listed twice is caught', any('not distinct' in x for x in r.fail)))
        bad = [{'run_id': 'a', 'th': {'6': {'post_fraction': 1.1}, '7': {'post_fraction': 0.5}, '8': {'post_fraction': 0.5}}}]
        write(good, bad); r = run([d], None); cases.append(('fraction 1.1 is caught', any('1.1' in x for x in r.fail)))
        zero = [{'run_id': 'a', 'th': {'6': {'post_fraction': 0.5}, '7': {'post_fraction': 0.5}, '8': {'post_fraction': 0.0}}}]
        write(good, zero); r = run([d], None); cases.append(('zero is reported as undefined', len(r.undef) == 1 and not r.fail))
        nan = [{'run_id': 'a', 'th': {'6': {'post_fraction': float('nan')}, '7': {'post_fraction': 0.5}, '8': {'post_fraction': 0.5}}}]
        write(good, nan); r = run([d], None); cases.append(('NaN is caught', len(r.fail) == 1))
        neg = [{'run_id': 'a', 'th': {'6': {'post_fraction': -0.1}, '7': {'post_fraction': 0.5}, '8': {'post_fraction': 0.5}}}]
        write(good, neg); r = run([d], None); cases.append(('negative fraction is caught', len(r.fail) == 1))
        dup = lines + lines
        write(good, dup); r = run([d], None); cases.append(('duplicate run line is caught', any('appears twice' in x for x in r.fail)))
        json.dump({'npz': 'prior_x_s7.npz', 'th': {'6': {'prior_fraction': 1.5}, '7': {'prior_fraction': 0.01}, '8': {'prior_fraction': 0.01}}}, open(pj, 'w'))
        good2 = {'rc': 0, 'outputs': [{'path': pj, 'sha256': sha256(pj)}, {'path': pz, 'sha256': sha256(pz)}]}
        write(good2, lines); r = run([d], None); cases.append(('prior fraction 1.5 is caught', any('1.5' in x for x in r.fail)))
        for name, passed in cases:
            print(('PASS ' if passed else 'FAIL ') + name)
            ok &= passed
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rb-dir', action='append', default=[])
    ap.add_argument('--t4-summary')
    ap.add_argument('--out')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    env = {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}
    if a.selftest:
        ok = selftest()
        print('SELFTEST', 'PASS' if ok else 'FAIL')
        sys.exit(0 if ok else 1)
    if not a.rb_dir and not a.t4_summary:
        ap.print_usage(); sys.exit(2)
    rep = run(a.rb_dir, a.t4_summary)
    status = 'FAIL' if rep.fail else ('UNDEFINED VALUES PRESENT' if rep.undef else 'ALL PASS')
    out = {'kind': 'restricted_prior_validate_inputs', 'created': time.strftime('%Y-%m-%d %H:%M:%S %Z'),
           'code_sha256': sha256(os.path.abspath(__file__)), 'python': sys.executable, 'python_version': platform.python_version(),
           'thread_env': env, 'rb_dirs': a.rb_dir, 't4_summary': a.t4_summary,
           't4_summary_sha256': sha256(a.t4_summary) if a.t4_summary else None,
           'counts': rep.n, 'failures': rep.fail, 'undefined': rep.undef, 'status': status}
    print(json.dumps({k: out[k] for k in ('counts', 'status')}, indent=1))
    for x in rep.fail[:20]:
        print('FAIL', x)
    for x in rep.undef[:20]:
        print('UNDEFINED', x)
    if a.out:
        with open(a.out, 'x') as f:
            json.dump(out, f, indent=1)
    sys.exit(1 if rep.fail else (3 if rep.undef else 0))


if __name__ == '__main__':
    main()
