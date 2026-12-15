"""Restricted prior of one run: the posterior and prior fractions with optimal network SNR of at least 6, 7 and 8, which give the change of ln B when the prior is restricted to detectable signals.
Usage: python -I restricted_prior_reweight_noise_maps.py RUN_DIR GWSS_ROOT OUTDIR [--seed 7] [--npri 20000]
       (GWSS_ROOT: a folder with code/eos_indexed.py and tables/<GWSS_TABLE>; its contents are checked through the config's sha256 values.)
"""
import sys, os, re, json, glob, time, shutil, hashlib, argparse
CODES = {'8511c8b70ec83000d630c329fc98bc5a82f867100a8197e49722bb1d3f53519e': 'ANALYSIS_ROOT/analysis/codes/subsolar_injection_earlier_input_check.py',
         '318d35dff277bbaa7eec1da9a6fc1c63e0ff17c2f6d1f44bcbbaf67065c59a4e': 'ANALYSIS_ROOT/analysis/codes/subsolar_injection.py',
         '7a54eb849939da54939b5920eaed18e3b9f7efe6e3bfb12854ddb43513765e6b': 'ANALYSIS_ROOT/analysis/codes/subsolar_injection_relative_binning.py'}
CODE = CODES['8511c8b70ec83000d630c329fc98bc5a82f867100a8197e49722bb1d3f53519e']
TH = (6.0, 7.0, 8.0)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def canon(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False)


def setup_key(ident):
    d = json.loads(json.dumps(ident))
    d['argv'].pop('npool', None)
    for k in ('GWSS_NOISE_SEED', 'GWSS_SAMPLER_SEED'):
        d['gwss'].pop(k, None)
    return hashlib.sha256(canon(d).encode()).hexdigest()[:16]


def rec_name(ident):
    r = ident['argv']['recovery']
    if r == 'NS':
        return 'NSlow' if ident['gwss'].get('GWSS_NSAMAX') == '0.05' else ('NS' if 'GWSS_NSAMAX' not in ident['gwss'] else 'NS_nsamax' + ident['gwss']['GWSS_NSAMAX'])
    return r


def rebuild(run_dir, gwss_root, scratch, need_noise_free):
    cfgs = sorted(glob.glob(os.path.join(run_dir, '*_config.json')))
    if len(cfgs) != 1:
        raise SystemExit('REFUSED: %d config files in %s (need exactly one)' % (len(cfgs), run_dir))
    cfg_path = cfgs[0]; cfg = json.load(open(cfg_path)); ident = cfg['identity']; label = cfg['label']
    if not label.endswith('_v14_' + cfg['run_id']) or os.path.basename(cfg_path) != label + '_config.json':
        raise SystemExit('REFUSED: config label %s / file name / run ID %s inconsistent' % (label, cfg['run_id']))
    CODE = CODES.get(ident['inputs']['code_sha256'])
    if CODE is None:
        raise SystemExit('REFUSED: the config code_sha256 %s is none of the three pinned codes' % ident['inputs']['code_sha256'])
    if sha256(CODE) != ident['inputs']['code_sha256']:
        raise SystemExit('REFUSED: pinned code sha256 %s differs from the config code_sha256 %s' % (sha256(CODE), ident['inputs']['code_sha256']))
    for k in ('GWSS_PSD_DIR', 'GWSS_INJ_DT'):
        if k in ident['gwss']:
            raise SystemExit('REFUSED: %s is set in the config (path-valued setting, not supported here)' % k)
    if need_noise_free and 'GWSS_NOISE_SEED' in ident['gwss']:
        raise SystemExit('REFUSED: the config sets GWSS_NOISE_SEED=%s; the prior fraction is taken from the zero-noise run' % ident['gwss']['GWSS_NOISE_SEED'])
    os.makedirs(scratch, exist_ok=True)
    if os.listdir(scratch):
        raise SystemExit('REFUSED: scratch folder %s is not empty' % scratch)
    shutil.copyfile(cfg_path, os.path.join(scratch, os.path.basename(cfg_path)))
    lk = os.path.join(run_dir, label + '_distance_marginalization_lookup.npz')
    if os.path.isfile(lk):
        shutil.copyfile(lk, os.path.join(scratch, os.path.basename(lk)))
    for k in [k for k in os.environ if k.startswith(('GWSS_', 'SSM_', 'BILBY_'))]:
        del os.environ[k]
    os.environ.update(MPLBACKEND='Agg', NUMPY_MADVISE_HUGEPAGE='0', GWSS_ROOT=os.path.abspath(gwss_root))
    os.environ.update({k: str(v) for k, v in ident['gwss'].items()})
    if ident.get('bilby_incorrect_psd_normalization'):
        os.environ['BILBY_INCORRECT_PSD_NORMALIZATION'] = ident['bilby_incorrect_psd_normalization']
    a = ident['argv']
    sys.argv = [CODE, scratch, repr(float(a['m1'])), repr(float(a['m2'])), repr(float(a['chi'])), repr(float(a['snr_target'])), a['injection'], str(a['nlive']), str(a['npool']), a['recovery']]
    src = open(CODE).read(); cut = src.index('\n    config_check(True)')
    cwd = os.getcwd(); os.chdir(scratch)
    ns = {'__name__': '__main__', '__file__': CODE}
    try:
        exec(compile(src[:cut], CODE, 'exec'), ns)
    finally:
        os.chdir(cwd)
    if ns['RUN_ID'] != cfg['run_id'] or ns['LABEL'] != label or ns['CFG_TEXT'] != open(cfg_path).read():
        raise SystemExit('REFUSED: identity check failed: rebuilt run ID %s label %s (stored %s %s), config text equal: %s'
                         % (ns['RUN_ID'], ns['LABEL'], cfg['run_id'], label, ns['CFG_TEXT'] == open(cfg_path).read()))
    return ns['like'], ns, cfg, cfg_path


def mb_like(like, ns):
    import copy, bilby
    if not isinstance(like, bilby.gw.likelihood.RelativeBinningGravitationalWaveTransient):
        return like
    return bilby.gw.likelihood.MBGravitationalWaveTransient(interferometers=ns['ifos'], waveform_generator=ns['wfg'], reference_chirp_mass=like.priors['chirp_mass'].minimum,
            priors=copy.deepcopy(like.priors), phase_marginalization=True, distance_marginalization=(not ns['FREESKY']) or ns['DISTMARG'], distance_marginalization_lookup_table=ns['DMLOOKUP'])


def make_ab(like):
    dref = like._ref_dist

    def ab(p):
        p = dict(p); p['luminosity_distance'] = dref
        wp = like.waveform_generator.frequency_domain_strain(p); p.update(like.get_sky_frame_parameters(p)); tot = like._CalculatedSNRs()
        for ifo in like.interferometers:
            tot += like.calculate_snrs(waveform_polarizations=wp, interferometer=ifo, parameters=p)
        return abs(tot.d_inner_h)*dref, float(tot.optimal_snr_squared.real)*dref**2
    return ab


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('run_dir'); ap.add_argument('gwss_root'); ap.add_argument('outdir')
    ap.add_argument('--seed', type=int, default=7); ap.add_argument('--npri', type=int, default=20000)
    A = ap.parse_args()
    t0 = time.time(); os.makedirs(A.outdir, exist_ok=True)
    scratch = os.path.join(os.path.abspath(A.outdir), 'scratch_prior_%s_s%d_%d' % (os.path.basename(os.path.abspath(A.run_dir)), A.seed, os.getpid()))
    like, ns, cfg, cfg_path = rebuild(os.path.abspath(A.run_dir), A.gwss_root, scratch, need_noise_free=True)
    t1 = time.time()
    import numpy as np, bilby
    like_snr = mb_like(like, ns)
    ident = cfg['identity']; ab = make_ab(like_snr)
    lo, hi = float(like._distance_array[0]), float(like._distance_array[-1])
    assert abs(float(like_snr._ref_dist) - float(like._ref_dist)) < 1e-9 and float(like_snr._distance_array[0]) == lo and float(like_snr._distance_array[-1]) == hi, 'v3: distance grids differ'
    dpri = bilby.gw.prior.UniformSourceFrame(minimum=lo, maximum=hi, name='luminosity_distance', unit='Mpc')
    pri = like.priors
    from bilby.core.utils import random as brandom
    brandom.seed(A.seed)
    S = pri.sample(A.npri)
    fixed = {k: v for k, v in pri.items() if not hasattr(v, 'sample') and not isinstance(v, bilby.core.prior.Constraint)}
    keys = [k for k in S if k != 'luminosity_distance']
    b = np.empty(A.npri)
    for q in range(A.npri):
        s = {k: S[k][q] for k in keys}; s.update(fixed)
        b[q] = ab(s)[1]
    t2 = time.time()
    contrib = np.zeros((len(TH), A.npri))
    for k, th in enumerate(TH):
        dmax = np.sqrt(b)/th
        contrib[k] = np.where(dmax > lo, dpri.cdf(np.minimum(dmax, hi)), 0.0)
    rec = rec_name(ident); a = ident['argv']
    base = 'prior_%sinj_%s_m%s_%s_id%s_s%d' % (a['injection'], rec, repr(float(a['m1'])), repr(float(a['m2'])), cfg['run_id'], A.seed)
    np.savez_compressed(os.path.join(A.outdir, base + '.npz'), b=b, contrib=contrib, th=np.array(TH), lo=lo, hi=hi, d_ref=float(like._ref_dist))
    out = dict(kind='restricted_prior_fraction_v1', run_dir=os.path.abspath(A.run_dir), config=cfg_path, config_sha256=sha256(cfg_path), run_id=cfg['run_id'],
               label=cfg['label'], setup_key=setup_key(ident), injection=a['injection'], recovery=rec, m1=float(a['m1']), m2=float(a['m2']), seed=A.seed, npri=A.npri,
               distance_prior=[lo, hi], d_ref=float(like._ref_dist), drawn_keys=sorted(keys), fixed_keys=sorted(fixed), th={},
               runtime_s=dict(rebuild=round(t1 - t0, 2), prior_draws=round(t2 - t1, 2), total=round(time.time() - t0, 2), per_draw_ms=round(1e3*(t2 - t1)/A.npri, 3)),
               code_sha256=sha256(os.path.abspath(__file__)), pinned_code_sha256=sha256(ns['__file__']), npz=base + '.npz', snr_likelihood=type(like_snr).__name__)
    for k, th in enumerate(TH):
        x = contrib[k]; f = float(x.mean())
        out['th'][str(int(th))] = dict(prior_fraction=f, ln_err=(float(x.std(ddof=1)/np.sqrt(len(x))/f) if f > 0 else None), n_nonzero=int((x > 0).sum()))
        print('RESULT prior %s-signal %s m%s+%s seed %d rho_th %.0f: prior fraction %.6f (ln err %.4f, %d draws, distance-integrated over [%g, %g] Mpc)'
              % (a['injection'], rec, a['m1'], a['m2'], A.seed, th, f, out['th'][str(int(th))]['ln_err'] or float('nan'), A.npri, lo, hi), flush=True)
    with open(os.path.join(A.outdir, base + '.json'), 'x') as fh:
        json.dump(out, fh, indent=1)
    shutil.rmtree(scratch)
    print('RUNTIME rebuild %.1f s, %d prior draws %.1f s (%.2f ms per draw), total %.1f s' % (t1 - t0, A.npri, t2 - t1, 1e3*(t2 - t1)/A.npri, time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
