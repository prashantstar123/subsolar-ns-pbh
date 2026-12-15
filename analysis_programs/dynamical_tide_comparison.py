"""Dynamical-tide comparison: Bayes factors of the runs with the dynamical tide against the values of Table IV, using the walk test and evidence reading of the result collector. Usage: python dynamical_tide_comparison.py COLLECTOR.py tidy_final.json RUNS_FOLDER
"""
import sys, os, json, glob, math, importlib.util
cpath, tidy, out = sys.argv[1:4]
spec = importlib.util.spec_from_file_location('coll', cpath); C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
T = json.load(open(tidy))
t4 = {(r['pair'].replace(' ', ''), r['rec']): r for r in T['decision_map'] if r['inj'] == 'NS' and r['inj_row'] == 'median'}
runs = []
for d in sorted(glob.glob(os.path.join(out, '*'))):
    res = [f for f in glob.glob(os.path.join(d, '*_result.json')) if '_dtSH_' in f]
    if not res: continue
    res = res[0]; lab = os.path.basename(res)[:-len('_result.json')]
    cfg = json.load(open(os.path.join(d, lab + '_config.json')))
    rec = dict(dir=d, label=lab, result=res, config=cfg)
    ok, why, nums = C.walk_test(rec)
    R = json.load(open(res))
    runs.append(dict(dir=os.path.basename(d), label=lab, walk_ok=ok, walk_why=why, done=os.path.isfile(os.path.join(d, 'DONE')),
                     lnZ=R['log_evidence'], err=R['log_evidence_err'], lnN=R['log_noise_evidence'], rec=('NSlow' if '_NSinj_NSlowrec_' in d else 'PBHlow'),
                     m=os.path.basename(d).split('_m')[1].split('_chi')[0].replace('_', '+')))
for r in runs: print('%-8s %-6s DONE %s walk %s %s  lnZ-lnN %.3f +- %.3f' % (r['m'], r['rec'], r['done'], r['walk_ok'], (r['walk_why'] or '')[:80], r['lnZ'] - r['lnN'], r['err']))
print()
for m in sorted({r['m'] for r in runs}):
    a = [r for r in runs if r['m'] == m and r['rec'] == 'NSlow'][0]; b = [r for r in runs if r['m'] == m and r['rec'] == 'PBHlow'][0]
    lnB = (a['lnZ'] - a['lnN']) - (b['lnZ'] - b['lnN']); e = math.hypot(a['err'], b['err'])
    ref = t4.get((m, 'NSlow[nuc]'))
    print('%-8s dynamical tide ln B %.3f +- %.3f | Table IV %.3f +- %.3f | change %+.3f +- %.3f | both valid %s' % (m, lnB, e, ref['lnB'], ref['err'], lnB - ref['lnB'], math.hypot(e, ref['err']), a['walk_ok'] and b['walk_ok'] and a['done'] and b['done']))
