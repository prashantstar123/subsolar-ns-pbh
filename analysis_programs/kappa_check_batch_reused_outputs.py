"""Quadrupole (kappa) check of the simulations, batch of 10 Dec: runs kappa_check_one_run_reused_outputs.py, one run at a time with 200 posterior samples,
for every finished noise-free simulation run with an NS recovery (runs collected from the second workstation are read through a work folder per
run that links the collected result and configuration files and holds the run's own distance look-up file). 42 of its outputs are reused by the
check of the final decision map. An existing output is never redone.
Usage: python -I -B kappa_check_batch_reused_outputs.py OUTDIR
"""
import os, sys, json, glob, subprocess, time
R = 'ANALYSIS_ROOT/analysis'; C = R + '/codes'
PY = R + '/env/venv/bin/python'; TOOL = C + '/kappa_check_one_run_reused_outputs.py'; CODE = C + '/subsolar_injection_earlier_input_check.py'; ROOT = R + '/runs_main/root'
OUT = os.path.abspath(sys.argv[1]); WA = os.path.join(OUT, 'workA'); os.makedirs(OUT, exist_ok=True)
def log(s): print('%s %s' % (time.strftime('%F %T'), s), flush=True)
def ns0(cfg):
    i = json.load(open(cfg))['identity']; return i['argv']['recovery'] == 'NS' and 'GWSS_NOISE_SEED' not in (i.get('gwss') or {})
runs = []
for c in sorted(glob.glob(R + '/runs_main/out/*/*_config.json')):
    r = c[:-len('_config.json')] + '_result.json'
    if os.path.exists(r) and ns0(c): runs.append(('B', r))
cols = sorted(d for d in glob.glob(R + '/collected_workstation1/runs_2*') if 'test' not in os.path.basename(d) and os.path.exists(d + '/collect.log')
              and 'ALL OK' in open(d + '/collect.log').read())
if cols:
    for c in sorted(glob.glob(cols[-1] + '/runs/out/*/*_config.json')):
        r = c[:-len('_config.json')] + '_result.json'
        if not (os.path.exists(r) and ns0(c)): continue
        d, lab = os.path.basename(os.path.dirname(c)), os.path.basename(c)[:-len('_config.json')]
        w = os.path.join(WA, d); lk = os.path.join(w, lab + '_distance_marginalization_lookup.npz')
        if not os.path.exists(lk): log('SKIP A %s: no fetched lookup file' % d); continue
        for f in (r, c):
            dst = os.path.join(w, os.path.basename(f))
            if not os.path.islink(dst): os.symlink(f, dst)
        runs.append(('A', os.path.join(w, os.path.basename(r))))
log('collection of workstation 1: %s; %d runs (%d B, %d A)' % (cols[-1] if cols else 'none', len(runs), sum(s == 'B' for s, _ in runs), sum(s == 'A' for s, _ in runs)))
done = fail = 0
for src, r in runs:
    lab = json.load(open(r))['label']; o = os.path.join(OUT, 'kappa_' + lab)
    if os.path.exists(o + '.json'): log('EXISTS %s' % lab); done += 1; continue
    while float(open('/proc/loadavg').read().split()[0]) > 21: time.sleep(60)
    cmd = ['systemd-run', '--user', '--scope', '-q', '-p', 'MemoryHigh=3G', '-p', 'MemoryMax=4G', 'nice', '-n', '19', 'env', 'OMP_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1',
           'MKL_NUM_THREADS=1', PY, '-I', '-B', TOOL, r, '--code', CODE, '--root', ROOT, '--out', o, '--nkappa', '200']
    t0 = time.time(); p = subprocess.run(cmd, capture_output=True, text=True); txt = p.stdout + p.stderr
    open(o + '.log', 'w').write(txt); line = ([l for l in txt.splitlines() if l.startswith(('RESULT kappa', 'REFUSED'))] or ['(no result line)'])[-1]
    if p.returncode == 0: done += 1
    else: fail += 1
    log('%s %s exit %d %.0f s | %s' % (src, lab, p.returncode, time.time() - t0, line[:260]))
log('END: %d done, %d failed, of %d' % (done, fail, len(runs)))
