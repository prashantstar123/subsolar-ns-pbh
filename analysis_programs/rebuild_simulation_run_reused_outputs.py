"""Rebuilds the likelihood of a finished simulation run from its configuration (used by the quadrupole check).
"""
import os, sys, json, hashlib
SCHEMA = 'subsolar_injection_fast_cl_v14 run identity 1'
def _sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def refuse(msg): print('REFUSED (rebuild_simulation_run_reused_outputs): ' + msg, flush=True); raise SystemExit(2)
def rebuild(result_json, code, root):
    r = json.load(open(result_json)); label = r['label']; d = os.path.dirname(os.path.abspath(result_json)); cp = os.path.join(d, label + '_config.json')
    if not os.path.exists(cp): refuse('no config file %s' % cp)
    cfg = json.load(open(cp)); ident = cfg.get('identity') or {}
    if ident.get('schema') != SCHEMA: refuse('%s: identity schema %r, expected %r' % (cp, ident.get('schema'), SCHEMA))
    if _sha(code) != ident['inputs']['code_sha256']: refuse('code %s has sha256 %s, the run used %s' % (code, _sha(code), ident['inputs']['code_sha256']))
    gw = ident.get('gwss') or {}
    if any(not isinstance(v, str) for v in gw.values()) or 'GWSS_PSD_DIR' in gw or 'GWSS_INJ_DT' in gw: refuse('runs with GWSS_PSD_DIR or GWSS_INJ_DT are not supported (%s)' % sorted(k for k in gw if k in ('GWSS_PSD_DIR', 'GWSS_INJ_DT')))
    lk = os.path.join(d, label + '_distance_marginalization_lookup.npz')
    if not os.path.exists(lk): refuse('the run folder lacks its distance lookup file %s; a rebuild would write one there' % lk)
    for k in [k for k in os.environ if k.startswith('GWSS_')]: del os.environ[k]
    os.environ['GWSS_ROOT'] = root; os.environ.update(gw)
    if ident.get('bilby_incorrect_psd_normalization'): os.environ['BILBY_INCORRECT_PSD_NORMALIZATION'] = ident['bilby_incorrect_psd_normalization']
    else: os.environ.pop('BILBY_INCORRECT_PSD_NORMALIZATION', None)
    a = ident['argv']; argv = [code, d, str(float(a['m1'])), str(float(a['m2'])), str(float(a['chi'])), str(float(a['snr_target'])), a['injection'], str(int(a['nlive'])), str(int(a['npool'])), a['recovery'], 'test']
    ns = {'__name__': '__main__', '__file__': os.path.abspath(code), '__builtins__': __builtins__}; old = sys.argv; sys.argv = argv
    try: exec(compile(open(code).read(), os.path.abspath(code), 'exec'), ns)
    except SystemExit as e:
        if e.code not in (0, None): refuse('the simulation code stopped with %r in test mode' % (e.code,))
    finally: sys.argv = old
    same = ns.get('RUN_ID') == cfg['run_id'] and ns.get('LABEL_ID') == cfg['label'] == label
    print('REBUILD %s: run ID %s (config %s), label equal %s -> %s' % (os.path.basename(result_json), ns.get('RUN_ID'), cfg['run_id'], ns.get('LABEL_ID') == label, 'IDENTICAL CONFIGURATION' if same else 'MISMATCH'), flush=True)
    if not same: refuse('the rebuilt run identity differs from %s' % cp)
    return ns, r, cfg
