"""Rebuilds the likelihood and priors of one finished SSM200308 run, exactly as the run used them.

The source of ssm200308_pe.py is executed up to its test block, with the settings read from the run's
<label>_config.json, so that data, filtering, gates, roll-off, spectra, calibration models, priors, waveform models and
the likelihood are those of the run. The run code's own configuration check then compares the rebuilt configuration
(code checksum, input checksums, software versions and every setting) with the saved file and stops on any
difference; afterwards the run ID and the label must equal those of the configuration file and of the result.
rebuild_from_result(result_json, ...): the rebuild. With drop_gates the same settings are used without the glitch
gates; override_env (for example {'SSM_FMAX': '1024.0'}) changes settings for a check, with a separate output folder,
and then only settings may differ from the run, never its input files or software versions.
Further functions: load_posterior, param_keys, point, check_stored_lnl (the rebuilt log-likelihood against the stored
posterior values), snrs (the signal-to-noise terms of a sample, with its calibration factors), engine_for (the rebuild
engine named by the code checksum of a run). Used by ssm_side_checks.py; a rebuild writes nothing.
"""
import os, sys, json, hashlib
import numpy as np

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', '')
CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ssm200308_pe.py')
CODE_EARLIER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ssm200308_pe_earlier.py')
E2E = os.path.dirname(os.path.abspath(__file__))
V8_ENGINE, V8_ENGINE_SHA256 = E2E + '/rebuild_run_earlier.py', '1be2da8f68d58899c106bccffe7a07ffcbb3c6204d0c5d01cfc53089a9398cfe'
SCHEMA = 'ssm200308 calibrated run identity 1'
DEFAULT_PATHS = dict(SSM_DATA_DIR=G + 'ssm200308/raw', SSM_PSD_DIR=G + 'psd/psd_128s', SSM_CODE_DIR=os.path.dirname(os.path.abspath(__file__)),
                     SSM_TABLE=R + '/tables/lambda_table_nucleonic_stdcrust.npz', SSM_CAL_DIR=G + 'calibration')
LEGACY_ENV = dict(SSM_FMAX='2000', SSM_ROLLOFF='0.2', SSM_PSD_DIR=G + 'ssm200308/work', SSM_DMIN='5', SSM_DMAX='300')
GATES_FIXED = 'H1:514.0;L1:174.0,632.7'
ENV_KEYS = ('SSM_GATES', 'SSM_SEED', 'SSM_DMIN', 'SSM_DMAX', 'SSM_CHI_PBH', 'SSM_CHI_NS', 'SSM_KAPPA1', 'SSM_FMAX', 'SSM_FLO', 'SSM_DUR', 'SSM_T0', 'SSM_TRIG',
            'SSM_MC_LO', 'SSM_MC_HI', 'SSM_ROLLOFF', 'SSM_GATE_HALF', 'SSM_GATE_TAPER', 'BILBY_INCORRECT_PSD_NORMALIZATION', 'SSM_OUTDIR', 'SSM_DATA_DIR',
            'SSM_PSD_DIR', 'SSM_CODE_DIR', 'SSM_TABLE', 'GWSS_EIDIR', 'SSM_FNORM_N', 'SSM_CAL_DIR')

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''): h.update(b)
    return h.hexdigest()

def _source():
    s = open(CODE).read(); key = '\nif TEST:\n'
    if s.count(key) != 1: raise RuntimeError('layout changed: %d test blocks' % s.count(key))
    return s[:s.index(key) + 1]

def _exec(model, nlive, npool, env):
    for k in ENV_KEYS: os.environ.pop(k, None)
    for k, v in env.items():
        if v is not None: os.environ[k] = str(v)
    argv0 = sys.argv; sys.argv = [CODE, '-', '-', '-', model, str(int(nlive)), str(int(npool))]
    ns = {'__name__': 'case10_rebuild', '__file__': CODE}
    try: exec(compile(_source(), CODE, 'exec'), ns)
    finally: sys.argv = argv0
    ns['_rebuild_env'] = dict(env); ns['_code_sha256'] = sha256_file(CODE)
    return ns

def settings_to_env(st):
    env = dict(SSM_FMAX=repr(float(st['fmax'])), SSM_FLO=repr(float(st['flo'])), SSM_DUR=str(int(st['dur'])), SSM_T0=str(int(st['t0'])), SSM_TRIG=repr(float(st['trig'])),
               SSM_MC_LO=repr(float(st['mc_lo'])), SSM_MC_HI=repr(float(st['mc_hi'])), SSM_DMIN=repr(float(st['dmin'])), SSM_DMAX=repr(float(st['dmax'])),
               SSM_ROLLOFF=repr(float(st['rolloff'])), SSM_SEED=str(int(st['seed'])))
    if st['model'] == 'PBH': env['SSM_CHI_PBH'] = repr(float(st['spin_bound']))
    if st['model'] == 'NS':
        env['SSM_CHI_NS'] = repr(float(st['spin_bound']))
        if st.get('kappa1'): env['SSM_KAPPA1'] = '1'
    if st.get('gates'):
        env['SSM_GATES'] = ';'.join('%s:%s' % (k, ','.join(repr(float(t)) for t in v)) for k, v in st['gates'].items())
        env['SSM_GATE_HALF'] = repr(float(st['gate_half_width'])); env['SSM_GATE_TAPER'] = repr(float(st['gate_taper']))
    if st.get('bilby_incorrect_psd_normalization'): env['BILBY_INCORRECT_PSD_NORMALIZATION'] = st['bilby_incorrect_psd_normalization']
    return env

def config_of(result_json):
    r = json.load(open(result_json)); label = r['label']; cfg_path = os.path.join(os.path.dirname(os.path.abspath(result_json)), label + '_config.json')
    if not os.path.exists(cfg_path): return r, None, None
    return r, json.load(open(cfg_path)), cfg_path

def rebuild_from_result(result_json, paths=None, drop_gates=False, outdir=None, override_env=None):
    r, cfg, cfg_path = config_of(result_json)
    if cfg is None: raise RuntimeError('%s: no <label>_config.json beside the result: use rebuild_settings (legacy) instead' % result_json)
    st = cfg['identity']['settings']; env = dict(DEFAULT_PATHS); env.update(paths or {}); env.update(settings_to_env(st))
    if drop_gates:
        for k in ('SSM_GATES', 'SSM_GATE_HALF', 'SSM_GATE_TAPER'): env.pop(k, None)
        if outdir is None: raise RuntimeError('drop_gates needs a scratch outdir')
    if override_env:
        bad = [k for k in override_env if not (k.startswith('SSM_') and k in ENV_KEYS and k != 'SSM_OUTDIR')]
        if bad: raise RuntimeError('override_env: keys %s are not SSM_* settings of the run code (SSM_OUTDIR is given by outdir)' % bad)
        if outdir is None: raise RuntimeError('override_env needs a scratch outdir')
        if os.path.realpath(outdir) == os.path.realpath(os.path.dirname(os.path.abspath(result_json))): raise RuntimeError('override_env: the scratch outdir must not be the result folder %s' % outdir)
        csha = ((cfg['identity'].get('inputs') or {}).get('code_sha256'))
        if csha != sha256_file(CODE): raise RuntimeError('override_env: %s names code sha256 %s, not that of %s (%s); rebuild it with its own engine (engine_for)' % (cfg_path, csha, CODE, sha256_file(CODE)))
        env.update({k: str(v) for k, v in override_env.items()})
    env['SSM_OUTDIR'] = outdir or os.path.dirname(os.path.abspath(result_json))
    ns = _exec(st['model'], st['nlive'], st['npool'], env)
    if not drop_gates and not override_env:
        ok = (ns['RUN_ID'] == cfg['run_id'] and ns['label'] == cfg['label'] == r['label'] and ns['CFG_TEXT'] == open(cfg_path).read())
        print('REBUILD %s: run ID %s (config %s), label equal: %s, config text equal: %s -> %s' % (os.path.basename(result_json), ns['RUN_ID'], cfg['run_id'],
              ns['label'] == cfg['label'] == r['label'], ns['CFG_TEXT'] == open(cfg_path).read(), 'IDENTICAL CONFIGURATION' if ok else 'MISMATCH'), flush=True)
        if not ok: raise SystemExit('REBUILD MISMATCH: the rebuilt configuration differs from %s' % cfg_path)
    if override_env:
        d = ns['_diff'](cfg['identity'], ns['IDENTITY']); notset = [x for x in d if not x.startswith('/settings/')]
        print('REBUILD %s with override %s (scratch outdir %s): label %s, run ID %s; identity differs from the run at %s' % (os.path.basename(result_json),
              json.dumps(override_env, sort_keys=True), outdir, ns['label'], ns['RUN_ID'], ', '.join(d) or 'nothing'), flush=True)
        if notset: raise SystemExit('REBUILD OVERRIDE REFUSED: the rebuilt identity differs from %s outside the settings, at %s' % (cfg_path, ', '.join(notset)))
        ns['_override_env'] = dict(override_env); ns['_override_diff'] = d
    ns['_result'] = r; ns['_config'] = cfg; ns['_config_path'] = cfg_path
    return ns

def rebuild_settings(model, env_extra, nlive=1000, npool=1, outdir=None, paths=None):
    env = dict(DEFAULT_PATHS); env.update(paths or {}); env.update(env_extra); env['SSM_OUTDIR'] = outdir or os.path.join(E2E, 'post_scratch_outdir')
    os.makedirs(env['SSM_OUTDIR'], exist_ok=True)
    return _exec(model, nlive, npool, env)

def load_posterior(result_json):
    r = json.load(open(result_json)); post = r['posterior']
    c = post['content'] if isinstance(post, dict) and 'content' in post else post
    return r, {k: np.asarray(v) for k, v in c.items() if isinstance(v, list) and len(v) and not isinstance(v[0], (dict, list, str))}

def param_keys(ns, post):
    import bilby
    pr = ns['priors']
    return [k for k in pr.keys() if k in post and not isinstance(pr[k], bilby.core.prior.Constraint)]

def point(post, keys, i):
    return {k: float(post[k][i]) for k in keys}

def check_stored_lnl(ns, post, keys, idx):
    like = ns['like']; d = []
    for i in idx:
        like.parameters.update(point(post, keys, i)); d.append(like.log_likelihood_ratio() - float(post['log_likelihood'][i]))
    d = np.asarray(d); return float(np.max(np.abs(d))), d

def snrs(ns, p):
    like = ns['like']; wp = like.waveform_generator.frequency_domain_strain(p); q = dict(p); q.update(like.get_sky_frame_parameters(q)); tot = like._CalculatedSNRs()
    for ifo in like.interferometers: tot += like.calculate_snrs(waveform_polarizations=wp, interferometer=ifo, parameters=q)
    return complex(tot.d_inner_h), float(np.real(tot.optimal_snr_squared))

def engine_decision(result_json):
    r, cfg, cp = config_of(result_json)
    if cfg is None: raise RuntimeError('%s: no <label>_config.json beside the result' % result_json)
    ident = cfg.get('identity') or {}; csha = (ident.get('inputs') or {}).get('code_sha256'); sch = ident.get('schema')
    known = dict(case8=(CODE_EARLIER, 'ssm_earlier_'), case10=(CODE, 'ssm_main_')); have = {k: sha256_file(p) for k, (p, pre) in known.items()}
    hits = [k for k in known if have[k] == csha]
    if len(hits) != 1: raise RuntimeError('%s: the identity names code sha256 %s, which is neither ssm200308_pe_earlier.py (%s) nor ssm200308_pe.py (%s)' % (cp, csha, have['case8'], have['case10']))
    k = hits[0]; path, pre = known[k]
    if sch != SCHEMA: raise RuntimeError('%s: identity schema %r, expected %r' % (cp, sch, SCHEMA))
    if not (cfg.get('label') == r.get('label') and str(r.get('label', '')).startswith(pre)):
        raise RuntimeError('%s: label %r (result: %r) does not carry the prefix %s of %s' % (cp, cfg.get('label'), r.get('label'), pre, os.path.basename(path)))
    eng = V8_ENGINE if k == 'case8' else os.path.abspath(__file__)
    return dict(code=k, code_file=path, code_sha256=csha, schema=sch, label_prefix=pre, config=cp, engine_file=eng, engine_sha256=sha256_file(eng),
                fields_used='identity inputs.code_sha256 compared with the sha256 of the and code files; identity schema; label prefix in the result and the config')

def _this_module():
    m = sys.modules.get(__name__)
    if m is not None and os.path.abspath(getattr(m, '__file__', '') or '') == os.path.abspath(__file__): return m
    import importlib.util
    spec = importlib.util.spec_from_file_location('rebuild_run', os.path.abspath(__file__)); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def engine_for(result_json):
    d = engine_decision(result_json)
    print('ENGINE %s: identity code_sha256 %s = sha256 of %s; schema %r; label prefix %s -> %s (sha256 %s)' % (os.path.basename(result_json), d['code_sha256'],
          os.path.basename(d['code_file']), d['schema'], d['label_prefix'], os.path.basename(d['engine_file']), d['engine_sha256']), flush=True)
    if d['code'] == 'case10': return _this_module()
    if d['engine_sha256'] != V8_ENGINE_SHA256: raise RuntimeError('%s has sha256 %s, expected %s (pinned)' % (V8_ENGINE, d['engine_sha256'], V8_ENGINE_SHA256))
    import importlib.util
    spec = importlib.util.spec_from_file_location('rebuild_run_earlier', V8_ENGINE); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
