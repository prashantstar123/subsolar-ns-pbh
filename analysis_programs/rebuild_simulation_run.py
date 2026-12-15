"""Rebuilds the likelihood of a finished simulation run from its result and configuration files (used by kappa_check_one_run.py). The
simulation program the run was made with (its sha256 must equal the one the run recorded; runs of the two simulation programs of the decision map
are accepted) is executed in test mode with the run's own settings, in a new scratch folder that holds a copy of the run's configuration file and,
when the run folder has one, of its distance look-up file (otherwise the program builds it there). Run ID, label and configuration text must be
equal to those of the run. The run folder is only read.
"""
import os, sys, json, hashlib, shutil
SCHEMAS = ('subsolar_injection_fast_cl_v14 run identity 1', 'subsolar_injection_fast_cl_v15 run identity 1')
def _sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def refuse(msg): print('REFUSED (rebuild_simulation_run): ' + msg, flush=True); raise SystemExit(2)
def rebuild(result_json, code, root, scratch):
    r = json.load(open(result_json)); label = r['label']; d = os.path.dirname(os.path.abspath(result_json)); cp = os.path.join(d, label + '_config.json')
    if not os.path.exists(cp): refuse('no config file %s' % cp)
    cfg = json.load(open(cp)); ident = cfg.get('identity') or {}
    if ident.get('schema') not in SCHEMAS: refuse('%s: identity schema %r, expected one of %r' % (cp, ident.get('schema'), SCHEMAS))
    if _sha(code) != ident['inputs']['code_sha256']: refuse('code %s has sha256 %s, the run used %s' % (code, _sha(code), ident['inputs']['code_sha256']))
    gw = ident.get('gwss') or {}
    if any(not isinstance(v, str) for v in gw.values()) or 'GWSS_PSD_DIR' in gw or 'GWSS_INJ_DT' in gw: refuse('runs with GWSS_PSD_DIR or GWSS_INJ_DT are not supported (%s)' % sorted(k for k in gw if k in ('GWSS_PSD_DIR', 'GWSS_INJ_DT')))
    scratch = os.path.abspath(scratch); os.makedirs(scratch, exist_ok=False)
    shutil.copyfile(cp, os.path.join(scratch, os.path.basename(cp)))
    lk = os.path.join(d, label + '_distance_marginalization_lookup.npz'); lk_copied = os.path.exists(lk)
    if lk_copied: shutil.copyfile(lk, os.path.join(scratch, os.path.basename(lk)))
    print('REBUILD v3 scratch %s: config copied; lookup %s' % (scratch, 'copied from the run folder' if lk_copied else 'absent in the run folder, built in the scratch folder'), flush=True)
    for k in [k for k in os.environ if k.startswith('GWSS_')]: del os.environ[k]
    os.environ['GWSS_ROOT'] = root; os.environ.update(gw)
    if ident.get('bilby_incorrect_psd_normalization'): os.environ['BILBY_INCORRECT_PSD_NORMALIZATION'] = ident['bilby_incorrect_psd_normalization']
    else: os.environ.pop('BILBY_INCORRECT_PSD_NORMALIZATION', None)
    a = ident['argv']; argv = [code, scratch, str(float(a['m1'])), str(float(a['m2'])), str(float(a['chi'])), str(float(a['snr_target'])), a['injection'], str(int(a['nlive'])), str(int(a['npool'])), a['recovery'], 'test']
    ns = {'__name__': '__main__', '__file__': os.path.abspath(code), '__builtins__': __builtins__}; old = sys.argv; sys.argv = argv
    try: exec(compile(open(code).read(), os.path.abspath(code), 'exec'), ns)
    except SystemExit as e:
        if e.code not in (0, None): refuse('the simulation code stopped with %r in test mode' % (e.code,))
    finally: sys.argv = old
    same = ns.get('RUN_ID') == cfg['run_id'] and ns.get('LABEL_ID') == cfg['label'] == label and ns.get('CFG_TEXT') == open(cp).read()
    print('REBUILD %s: run ID %s (config %s), label equal %s, config text equal %s -> %s' % (os.path.basename(result_json), ns.get('RUN_ID'), cfg['run_id'], ns.get('LABEL_ID') == label,
          ns.get('CFG_TEXT') == open(cp).read(), 'IDENTICAL CONFIGURATION' if same else 'MISMATCH'), flush=True)
    if not same: refuse('the rebuilt run identity differs from %s' % cp)
    return ns, r, cfg, dict(scratch=scratch, lookup_copied=lk_copied, schema=ident['schema'])
