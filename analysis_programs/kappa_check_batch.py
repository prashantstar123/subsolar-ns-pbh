"""Quadrupole (kappa) check of the decision map, step 2: runs kappa_check_one_run.py (beside this file) for every run that the selection
marks for computation (or, with --validate, for chosen reused runs, into a separate folder, to compare with their earlier outputs). Each run is
rebuilt with the simulation program it was made with (chosen by the sha256 recorded in the final result file), 200 posterior samples are used and a
new scratch folder; at most four runs at once, each with one thread and a memory limit. An existing output is never redone.
Usage: python -I -B kappa_check_batch.py SELECTION_JSON OUTDIR [--sub new] [--only RUN_ID ...] [--validate RUN_ID ...] [--jobs 4]
"""
import os, sys, json, time, argparse, subprocess
R = 'ANALYSIS_ROOT/analysis'; C = R + '/codes'
PY = R + '/env/venv/bin/python'; HERE = os.path.dirname(os.path.abspath(__file__)); TOOL = os.path.join(HERE, 'kappa_check_one_run.py'); ROOT = R + '/runs_main/root'
CODES = {'8511c8b70ec83000d630c329fc98bc5a82f867100a8197e49722bb1d3f53519e': C + '/subsolar_injection_earlier_input_check.py',
         '318d35dff277bbaa7eec1da9a6fc1c63e0ff17c2f6d1f44bcbbaf67065c59a4e': C + '/subsolar_injection.py'}
def log(s): print('%s %s' % (time.strftime('%F %T'), s), flush=True)
def avail_gib():
    for l in open('/proc/meminfo'):
        if l.startswith('MemAvailable:'): return int(l.split()[1])/2**20
ap = argparse.ArgumentParser(); ap.add_argument('selection'); ap.add_argument('out'); ap.add_argument('--sub', default='new'); ap.add_argument('--only', nargs='*')
ap.add_argument('--validate', nargs='*'); ap.add_argument('--jobs', type=int, default=4); A = ap.parse_args(); A.jobs = max(1, min(4, A.jobs))
S = json.load(open(A.selection)); OUT = os.path.abspath(A.out); od = os.path.join(OUT, A.sub); os.makedirs(od, exist_ok=True); os.makedirs(os.path.join(OUT, 'scratch'), exist_ok=True)
if A.validate: pending = [r for r in S['runs'] if r['run_id'] in A.validate and r['decision'] == 'REUSE']
else: pending = [r for r in S['runs'] if r['decision'] == 'COMPUTE' and (not A.only or r['run_id'] in A.only)]
log('%d runs to do into %s (jobs %d)' % (len(pending), od, A.jobs)); running = []; done = fail = 0
def finish(p, r, o, t0, fh):
    global done, fail
    fh.close(); txt = open(o + '.log').read(); line = ([l for l in txt.splitlines() if l.startswith(('RESULT kappa', 'REFUSED'))] or ['(no result line)'])[-1]
    if p.returncode == 0 and os.path.exists(o + '.json'): done += 1
    else: fail += 1
    log('%s %s exit %d %.0f s | %s' % (r['run_id'], r['label'], p.returncode, time.time() - t0, line[:400]))
for r in pending:
    o = os.path.join(od, 'kappa_' + r['label'])
    if os.path.exists(o + '.json'): log('EXISTS %s' % r['label']); done += 1; continue
    code = CODES.get(r['code_sha256'])
    if code is None: log('NO PINNED CODE for %s (%s)' % (r['run_id'], r['code_sha256'])); fail += 1; continue
    while True:
        for x in list(running):
            if x[0].poll() is not None: finish(*x); running.remove(x)
        if len(running) < A.jobs and float(open('/proc/loadavg').read().split()[0]) < 21 and avail_gib() > 6: break
        time.sleep(5)
    sc = os.path.join(OUT, 'scratch', '%s_%s' % (A.sub, r['run_id']))
    cmd = ['systemd-run', '--user', '--scope', '-q', '-p', 'MemoryHigh=3G', '-p', 'MemoryMax=4G', 'nice', '-n', '19', 'env', 'OMP_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1',
           'MKL_NUM_THREADS=1', PY, '-I', '-B', TOOL, r['result'], '--code', code, '--root', ROOT, '--out', o, '--scratch', sc, '--nkappa', '200']
    fh = open(o + '.log', 'x'); fh.write('COMMAND ' + ' '.join(cmd) + '\n'); fh.flush()
    t0 = time.time(); p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=OUT); running.append((p, r, o, t0, fh)); log('START %s %s' % (r['run_id'], r['label']))
for x in running:
    x[0].wait(); finish(*x)
log('END: %d done, %d failed, of %d' % (done, fail, len(pending)))
