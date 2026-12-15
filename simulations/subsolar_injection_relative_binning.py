"""Simulation program with the relative-binning likelihood: injects one NS or PBH signal into simulated H1, L1 and Virgo data, in Gaussian noise or without noise, and recovers it with one hypothesis. It made the runs of the noise maps (Table V, Figure 2). Settings are read from GWSS_* environment variables, as in simulations/subsolar_injection.py.
"""
import sys, os, numpy as np, bilby, lalsimulation as ls
outdir, m1, m2, chi, snr_target, hyp = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
if hyp not in ('NS', 'PBH'): raise SystemExit('V14b ERROR: injection (argv[6]) must be NS or PBH, got %r' % hyp)
if len(sys.argv) > 9 and sys.argv[9] not in ('NS', 'PBH', 'PBHlow'): raise SystemExit('V14b ERROR: recovery (argv[9]) must be NS, PBH or PBHlow, got %r '
                                                                                         '(NSlow = NS with GWSS_NSAMAX=0.05, mapped by the queue)' % sys.argv[9])
nlive = int(sys.argv[7]) if len(sys.argv) > 7 else 1000; npool = int(sys.argv[8]) if len(sys.argv) > 8 else 8
FLO = 25.0; FSE = os.environ.get('GWSS_FS', ''); FS = float(FSE) if FSE else 2048.0
ROOT = os.environ['GWSS_ROOT']; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import eos_indexed as EI
TABFILE = os.path.join(ROOT, 'tables', os.environ.get('GWSS_TABLE', 'lambda_table_nuc2000_sub.npz')); TAB = EI.EOSTable(TABFILE)
Rtab = TAB.R
RTABNAME = os.environ.get('GWSS_RECTABLE', os.environ.get('GWSS_TABLE', 'lambda_table_nuc2000_sub.npz')); RTABFILE = os.path.join(ROOT, 'tables', RTABNAME)
RTAB = EI.EOSTable(RTABFILE); RRtab = RTAB.R; NSEED = os.environ.get('GWSS_NOISE_SEED', ''); NSAMAX = os.environ.get('GWSS_NSAMAX', ''); INJPCT = os.environ.get('GWSS_INJ_PCT', ''); QMIN = os.environ.get('GWSS_QMIN', ''); PBHAMAX = os.environ.get('GWSS_PBHAMAX', ''); PSDDIR = os.environ.get('GWSS_PSD_DIR', '')
MCR = os.environ.get('GWSS_MC_RANGE', ''); EXT = os.environ.get('GWSS_INJ_EXT', ''); FMAX = os.environ.get('GWSS_FMAX', ''); DPR = os.environ.get('GWSS_DPRIOR', ''); FREESKY = os.environ.get('GWSS_FREESKY', '') == '1'; DISTMARG = os.environ.get('GWSS_DISTMARG', '') == '1'
TAG = ('' if RTABFILE == TABFILE else '_rt' + RTABNAME.replace('lambda_table_', '').replace('.npz', '')) + ('_n' + NSEED if NSEED else '') + ('_nsamax' + NSAMAX if NSAMAX else '') + ('_ipct' + INJPCT if INJPCT else '') + ('_qmin' + QMIN if QMIN else '') + ('_pbhamax' + PBHAMAX if PBHAMAX else '') + ('_nl%d' % nlive if nlive != 1000 else '') + ('_psdO3b' if PSDDIR else '') + ('_mcr' + MCR.replace(',', '_') if MCR else '') + ('_ext' if EXT else '') + ('_fs' + FSE if FSE else '') + ('_fmax' + FMAX if FMAX else '') + ('_dp' + DPR.replace(',', '_') if DPR else '') + ('_freesky' if FREESKY else '') + ('_dm' if DISTMARG else '')
ECC = os.environ.get('GWSS_INJ_ECC', ''); FECC = os.environ.get('GWSS_INJ_FECC', '25'); TAG += ('_ecc' + ECC + '_fe' + FECC) if ECC and float(ECC) > 0 else ''
DTJ = os.environ.get('GWSS_INJ_DT', ''); TAG += '_dtSH' if DTJ else ''
SPRIOR = os.environ.get('GWSS_SPIN_PRIOR', 'aligned'); assert SPRIOR in ('aligned', 'uniform'); TAG += '_spu' if SPRIOR == 'uniform' else ''
import hashlib
V1CURVE = os.environ.get('GWSS_V1_CURVE', 'O4'); assert V1CURVE in ('O4', 'AdV'), 'GWSS_V1_CURVE must be O4 or AdV'; TAG += '_v1AdV' if V1CURVE == 'AdV' else ''
V1O4_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'noise_curves', 'avirgo_O4high_NEW.txt')
V1O4_SHA256 = '07eae64166a762db30cda3f757b6546723ce6209be633f7915efc7f270ae0a00'
INJDRAW = os.environ.get('GWSS_INJ_DRAW', ''); TAG += '_idraw' + INJDRAW if INJDRAW else ''
SSEED_E = os.environ.get('GWSS_SAMPLER_SEED', '')
GWSS_SETTINGS = sorted((k, v) for k, v in os.environ.items() if k.startswith('GWSS_') and k != 'GWSS_ROOT')
LIKE_E = os.environ.get('GWSS_LIKELIHOOD', ''); RBEPS_E = os.environ.get('GWSS_RB_EPSILON', ''); RBRULE = os.environ.get('GWSS_RB_FIDUCIAL_RULE', '')
USE_RB = LIKE_E == 'RB'
if USE_RB and (not RBEPS_E or RBRULE != 'injmatched_fitmismatched_v1'):
    raise SystemExit('V16rb ERROR: with GWSS_LIKELIHOOD=RB set GWSS_RB_EPSILON (e.g. 0.005) and GWSS_RB_FIDUCIAL_RULE=injmatched_fitmismatched_v1')
if not USE_RB and (LIKE_E or RBEPS_E or RBRULE):
    raise SystemExit('V16rb ERROR: GWSS_LIKELIHOOD must be unset (v15 multibanded likelihood) or RB; GWSS_RB_EPSILON and GWSS_RB_FIDUCIAL_RULE only with GWSS_LIKELIHOOD=RB')
if USE_RB: RBEPS = float(RBEPS_E); TAG += '_rbe' + RBEPS_E
import json, scipy, astropy, dynesty, lal

import glob as _wa_glob, time as _wa_time
REC = np.dtype([('t', '<f8'), ('walks', '<i4'), ('accept', '<i4')])
_ORIG = None; _OUTDIR = None
def _sample_logged(args):
    ret = _ORIG(args)
    try:
        ti = ret.tuning_info; a = int(ti['accept']); w = int(ti['accept'] + ti['reject'])
        with open(os.path.join(_OUTDIR, 'walk_attempts_%d.bin' % os.getpid()), 'ab') as fh: fh.write(np.array([(_wa_time.time(), w, a)], dtype=REC).tobytes())
    except Exception:
        pass
    return ret
def install(outdir):
    global _ORIG, _OUTDIR
    import bilby.core.sampler.dynesty3_utils as d3u
    if _ORIG is None: _ORIG = d3u.EnsembleWalkSampler.sample
    _OUTDIR = outdir
    d3u.EnsembleWalkSampler.sample = staticmethod(_sample_logged)
def summary(outdir, limit):
    fs = sorted(_wa_glob.glob(os.path.join(outdir, 'walk_attempts_*.bin')))
    if not fs: return dict(available=False, error='no attempt files')
    r = np.concatenate([np.fromfile(f, dtype=REC) for f in fs]); r = r[np.argsort(r['t'])]
    if len(r) == 0: return dict(available=False, error='empty')
    h = r[len(r)//2:]
    return dict(available=True, attempts=int(len(r)), files=len(fs), share_zero_accepted=float(np.mean(r['accept'] == 0)),
                share_at_walk_limit=float(np.mean(r['walks'] >= limit)), walk_length_max=int(r['walks'].max()), walk_length_median_second_half=float(np.median(h['walks'])),
                accepted_median_second_half=float(np.median(h['accept'])), accepted_p10_second_half=float(np.percentile(h['accept'], 10)), walk_limit=int(limit))
def gate(s, final_adaptive_walk_length=None):
    if not s.get('available'): return False, 'no attempt record'
    why = []
    if s['share_zero_accepted'] > 0.01: why.append('zero-accept share %.4f > 0.01' % s['share_zero_accepted'])
    if s['share_at_walk_limit'] > 0.01: why.append('share at the limit %.4f > 0.01' % s['share_at_walk_limit'])
    if s['accepted_p10_second_half'] < 30: why.append('10th percentile of accepted steps %.1f < 30' % s['accepted_p10_second_half'])
    if final_adaptive_walk_length is not None and final_adaptive_walk_length >= s['walk_limit']: why.append('final adaptive walk length at the limit')
    return (not why), ('; '.join(why) if why else 'pass')
def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def _canon(x): return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False)
REC_ID = sys.argv[9] if len(sys.argv) > 9 else hyp
_GW = {k: v for k, v in GWSS_SETTINGS if k not in ('GWSS_PSD_DIR', 'GWSS_INJ_DT')}
if PSDDIR: _GW['GWSS_PSD_DIR'] = 'set: the three files are hashed in inputs.noise_curves'
if DTJ: _GW['GWSS_INJ_DT'] = {'sha256': _sha256(DTJ)}
_NCD = os.path.join(os.path.dirname(bilby.__file__), 'gw', 'detector', 'noise_curves')
if PSDDIR: _CURVES = {d: {'file': d + '_offsource_psd.txt', 'sha256': _sha256(os.path.join(PSDDIR, d + '_offsource_psd.txt'))} for d in ('H1', 'L1', 'V1')}
else: _CURVES = dict({d: {'file': 'aLIGO_O4_high_asd.txt', 'sha256': _sha256(os.path.join(_NCD, 'aLIGO_O4_high_asd.txt'))} for d in ('H1', 'L1')},
                     V1=({'file': 'avirgo_O4high_NEW.txt', 'sha256': _sha256(V1O4_FILE)} if V1CURVE == 'O4' else {'file': 'AdV_asd.txt', 'sha256': _sha256(os.path.join(_NCD, 'AdV_asd.txt'))}))
IDENTITY = dict(schema='subsolar_injection_fast_cl_v15 run identity 1', walk_limit=500000, argv=dict(m1=m1, m2=m2, chi=chi, snr_target=snr_target, injection=hyp, recovery=REC_ID, nlive=nlive, npool=npool),
                gwss=_GW, bilby_incorrect_psd_normalization=os.environ.get('BILBY_INCORRECT_PSD_NORMALIZATION', ''),
                inputs=dict(code_sha256=_sha256(os.path.abspath(__file__)), table_sha256=_sha256(TABFILE), rectable_sha256=_sha256(RTABFILE), eos_indexed_sha256=_sha256(EI.__file__), noise_curves=_CURVES),
                versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__, astropy=astropy.__version__, bilby=bilby.__version__, dynesty=dynesty.__version__,
                              lal=lal.__version__, lalsimulation=ls.__version__))
RUN_ID = hashlib.sha256(_canon(IDENTITY).encode()).hexdigest()[:12]
REPEAT_KEY = hashlib.sha256(_canon(dict(IDENTITY, argv=dict(IDENTITY['argv'], npool=None), gwss={k: v for k, v in _GW.items() if k != 'GWSS_SAMPLER_SEED'})).encode()).hexdigest()[:12]
TAG += '_v14_' + RUN_ID
LABEL_ID = f'fast_{hyp}inj_{REC_ID}rec_m{m1}_{m2}_chi{chi}_snr{snr_target}{TAG}'
CFG_PATH = os.path.join(outdir, LABEL_ID + '_config.json')
CFG_TEXT = json.dumps(dict(run_id=RUN_ID, repeat_key=REPEAT_KEY, label=LABEL_ID, sampler_seed=(int(SSEED_E) if SSEED_E else int(hashlib.sha256(LABEL_ID.encode()).hexdigest()[:8], 16)),
                      identity=IDENTITY), sort_keys=True, indent=1, allow_nan=False) + '\n'
def _diff(a, b, p=''):
    if isinstance(a, dict) and isinstance(b, dict): return [x for k in sorted(set(a) | set(b)) for x in _diff(a.get(k, '<missing>'), b.get(k, '<missing>'), p + '/' + str(k))]
    return [] if a == b else [p or '/']
def config_check(write):
    if os.path.exists(CFG_PATH):
        old = open(CFG_PATH).read()
        if old != CFG_TEXT:
            try: why = 'differs at ' + ', '.join(_diff(json.loads(old), json.loads(CFG_TEXT))[:12])
            except ValueError as e: why = 'unreadable (%s)' % e
            raise SystemExit('V14 ERROR: %s exists and %s; refusing to run or resume this label: start a separately named run' % (CFG_PATH, why))
        print('V14 config %s exists and matches this configuration exactly' % CFG_PATH, flush=True); return
    old = [x for x in ('_resume.pickle', '_dynesty.pickle', '_result.json') if os.path.exists(os.path.join(outdir, LABEL_ID + x))]
    if old: raise SystemExit('V14 ERROR: %s holds %s of this label but no %s: the configuration cannot be checked; refusing to resume' % (outdir, old, os.path.basename(CFG_PATH)))
    if not write: print('V14 config %s not present (written just before sampling)' % CFG_PATH, flush=True); return
    os.makedirs(outdir, exist_ok=True)
    try:
        with open(CFG_PATH, 'x') as fh: fh.write(CFG_TEXT)
    except FileExistsError: return config_check(False)
    print('V14 config written %s' % CFG_PATH, flush=True)
_TD = np.load(TABFILE); DRAWS = _TD['draw'][TAB.kept] if 'draw' in _TD.files else None
def kappa(L): return 1.0 if L <= 0 else float(ls.SimUniversalRelationQuadMonVSlambda2Tidal(L))
def ns_source(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, lambda_1, lambda_2, **kw):
    kw = dict(kw); kw['dQuadMon1'] = kappa(lambda_1) - 1.0; kw['dQuadMon2'] = kappa(lambda_2) - 1.0
    fcut = kw.pop('f_cut', None)
    h = bilby.gw.source.binary_neutron_star_frequency_sequence(frequency_array, mass_1=mass_1, mass_2=mass_2, luminosity_distance=luminosity_distance, a_1=a_1,
            tilt_1=tilt_1, phi_12=phi_12, a_2=a_2, tilt_2=tilt_2, phi_jl=phi_jl, lambda_1=lambda_1, lambda_2=lambda_2, theta_jn=theta_jn, phase=phase, **kw)
    return h
def f_contact_or_rl(m1, m2, R1, R2):
    q = m2/m1; rl = 0.49*q**(2/3)/(0.6*q**(2/3) + np.log(1 + q**(1/3))); a_rl = R2/rl; a_c = R1 + R2; a = max(a_rl, a_c)
    G = 6.674e-11; Ms = 1.98847e30; return 1/np.pi*np.sqrt(G*(m1 + m2)*Ms/(a*1e3)**3)
MTSUN = 4.925490947641267e-06
def f_isco(mtot):
    return 1.0/(6**1.5*np.pi*mtot*MTSUN)
def taper(f, fc):
    return 0.5*(1 - np.tanh((np.asarray(f) - fc)/(0.02*fc)))
GUARD_HITS = [0]
def eos_valid_conversion(parameters):
    p = parameters.copy()
    if all(k in p for k in ('eos_index', 'chirp_mass', 'mass_ratio')):
        idx, cm, q = np.broadcast_arrays(*[np.atleast_1d(np.asarray(p[k], dtype=float)) for k in ('eos_index', 'chirp_mass', 'mass_ratio')])
        ma, mb = bilby.gw.conversion.chirp_mass_and_mass_ratio_to_component_masses(cm, q)
        ok = np.array([float(np.isfinite(RTAB.lam(i, a)) and np.isfinite(RTAB.lam(i, b))) for i, a, b in zip(idx, ma, mb)])
        p['eos_valid'] = ok if np.ndim(p['eos_index']) > 0 else float(ok[0])
    return p
if __name__ == '__main__':
    print('setup', m1, m2, chi, snr_target, hyp, flush=True)
    MODE = sys.argv[10] if len(sys.argv) > 10 else ''
    if MODE not in ('', 'test', 'debug', 'id'): raise SystemExit('V14 ERROR: argv[10] must be empty, test, debug or id, got %r' % MODE)
    print('V14 run ID %s | repeat_key %s | label %s | identity %s' % (RUN_ID, REPEAT_KEY, LABEL_ID, _canon(IDENTITY)), flush=True)
    config_check(False)
    if MODE == 'id': print('V14 id mode: exit before the injection', flush=True); sys.exit(0)
    if INJDRAW:
        if INJPCT: raise SystemExit('V13 ERROR: set GWSS_INJ_DRAW or GWSS_INJ_PCT, not both')
        if DRAWS is None: raise SystemExit('V13 ERROR: GWSS_INJ_DRAW is set but table %s has no draw column' % TABFILE)
        hit = np.where(DRAWS == int(INJDRAW))[0]
        if len(hit) != 1: raise SystemExit('V13 ERROR: GWSS_INJ_DRAW=%s is found %d times among the kept rows of %s (must be exactly once)' % (INJDRAW, len(hit), os.path.basename(TABFILE)))
        ie = int(hit[0])
    else:
        ie = int(np.argsort(np.array([np.interp(0.5, TAB.M, TAB.L[r]) for r in range(len(TAB.L))]))[len(TAB.L)//2 if not INJPCT else min(len(TAB.L) - 1, int(round(float(INJPCT)/100*(len(TAB.L) - 1))))])
    print('V13 injected EOS row %d (file row %d, draw %s) of %s' % (ie, TAB.kept[ie], DRAWS[ie] if DRAWS is not None else 'n/a', os.path.basename(TABFILE)), flush=True)
    L1 = float(np.exp(np.interp(m1, TAB.M, TAB.logL[ie]))); L2 = float(np.exp(np.interp(m2, TAB.M, TAB.logL[ie])))
    R1 = float(np.interp(m1, TAB.M, Rtab[ie])); R2 = float(np.interp(m2, TAB.M, Rtab[ie])); fcut = f_contact_or_rl(m1, m2, R1, R2)
    Mc = (m1*m2)**0.6/(m1 + m2)**0.2
    dur = 2**int(np.ceil(np.log2(1.15*bilby.gw.utils.calculate_time_to_merger(FLO, m1, m2) + 4))); print('duration', dur, 's; f_cut', round(fcut, 1), 'Hz; Lambda', round(L1), round(L2), flush=True)
    inj = dict(chirp_mass=Mc, mass_ratio=m2/m1, a_1=chi, a_2=chi, tilt_1=0., tilt_2=0., phi_12=0., phi_jl=0., luminosity_distance=100., theta_jn=0.4, psi=0.6, phase=1.0,
               ra=1.5, dec=0.3, geocent_time=1446995943.362, lambda_1=L1 if hyp == 'NS' else 0.0, lambda_2=L2 if hyp == 'NS' else 0.0)
    if EXT:
        e = [float(v) for v in EXT.split(',')]; inj.update(ra=e[0], dec=e[1], psi=e[2], theta_jn=e[3], phase=e[4], geocent_time=e[5])
        if len(e) >= 9:
            inj.update(a_1=abs(e[6]), tilt_1=0.0 if e[6] >= 0 else np.pi, a_2=abs(e[7]), tilt_2=0.0 if e[7] >= 0 else np.pi, luminosity_distance=e[8])
    print('injection', {k: round(v, 4) for k, v in inj.items()}, flush=True)
    NC = os.path.join(os.path.dirname(bilby.__file__), 'gw', 'detector', 'noise_curves') + '/'
    ifos = bilby.gw.detector.InterferometerList(['H1', 'L1', 'V1'])
    for ifo in ifos:
        if PSDDIR:
            P = np.loadtxt(os.path.join(PSDDIR, ifo.name + '_offsource_psd.txt')); ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(frequency_array=P[:, 0], psd_array=P[:, 1])
        elif ifo.name == 'V1' and V1CURVE == 'O4':
            assert hashlib.sha256(open(V1O4_FILE, 'rb').read()).hexdigest() == V1O4_SHA256, ('V1 O4 curve checksum mismatch', V1O4_FILE)
            ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(asd_file=V1O4_FILE)
        else:
            ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(asd_file=NC + ('AdV_asd.txt' if ifo.name == 'V1' else 'aLIGO_O4_high_asd.txt'))
        ifo.minimum_frequency = FLO; ifo.maximum_frequency = float(FMAX) if FMAX else FS/2
    if NSEED:
        NSEED_ACT = int(hashlib.sha256(('%d|%.6f|%.6f|%s' % (int(NSEED), m1, m2, hyp)).encode()).hexdigest()[:15], 16)
        bilby.core.utils.random.seed(NSEED_ACT); ifos.set_strain_data_from_power_spectral_densities(sampling_frequency=FS, duration=dur, start_time=inj['geocent_time'] + 2 - dur)
        print('Gaussian noise realisation: GWSS_NOISE_SEED %s -> noise seed %d (from seed, m1, m2, %s injection); H1 noise fingerprint sha256 %s' % (NSEED, NSEED_ACT, hyp,
              hashlib.sha256(ifos[0].strain_data.frequency_domain_strain.tobytes()).hexdigest()[:16]), flush=True)
    else:
        ifos.set_strain_data_from_zero_noise(sampling_frequency=FS, duration=dur, start_time=inj['geocent_time'] + 2 - dur)
    wf_inj = bilby.gw.waveform_generator.WaveformGenerator(duration=dur, sampling_frequency=FS, start_time=inj['geocent_time'] + 2 - dur,
              frequency_domain_source_model=bilby.gw.source.lal_binary_neutron_star, parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_neutron_star_parameters,
              waveform_arguments=dict(waveform_approximant='TaylorF2', reference_frequency=FLO, minimum_frequency=FLO, dQuadMon1=(kappa(inj['lambda_1']) - 1), dQuadMon2=(kappa(inj['lambda_2']) - 1)))
    fr = wf_inj.frequency_array; sel = fr >= FLO
    cpi, _ = bilby.gw.conversion.convert_to_lal_binary_neutron_star_parameters(dict(inj))
    hseq = ns_source(fr[sel], mass_1=cpi['mass_1'], mass_2=cpi['mass_2'], luminosity_distance=cpi['luminosity_distance'], a_1=cpi['a_1'], tilt_1=cpi['tilt_1'],
                     phi_12=cpi['phi_12'], a_2=cpi['a_2'], tilt_2=cpi['tilt_2'], phi_jl=cpi['phi_jl'], theta_jn=cpi['theta_jn'], phase=cpi['phase'],
                     lambda_1=inj['lambda_1'], lambda_2=inj['lambda_2'], waveform_approximant='TaylorF2', reference_frequency=FLO, frequencies=fr[sel])
    pol = {k: np.zeros(len(fr), complex) for k in ('plus', 'cross')}
    for k in pol: pol[k][sel] = hseq[k]
    if ECC and float(ECC) > 0:
        import lal
        dF = fr[1] - fr[0]; s1z = cpi['a_1']*np.cos(cpi['tilt_1']); s2z = cpi['a_2']*np.cos(cpi['tilt_2'])
        def _fd(e0):
            P = lal.CreateDict(); ls.SimInspiralWaveformParamsInsertEccentricityFreq(P, float(FECC))
            hp_, hc_ = ls.SimInspiralChooseFDWaveform(cpi['mass_1']*lal.MSUN_SI, cpi['mass_2']*lal.MSUN_SI, 0., 0., s1z, 0., 0., s2z, cpi['luminosity_distance']*1e6*lal.PC_SI,
                                                    cpi['theta_jn'], 0., 0., e0, 0., dF, FLO, fr[-1], FLO, P, ls.GetApproximantFromString('TaylorF2Ecc'))
            return hp_.data.data.copy(), hc_.data.data.copy()
        (pe, ce), (p0, c0) = _fd(float(ECC)), _fd(0.0); kk = np.rint(fr[sel]/dF).astype(int); assert kk[-1] < len(pe) and np.allclose(kk*dF, fr[sel])
        ok = np.abs(p0[kk]) > 0; R = np.ones(len(kk), complex); R[ok] = pe[kk][ok]/p0[kk][ok]; Rc = np.ones(len(kk), complex); okc = np.abs(c0[kk]) > 0; Rc[okc] = ce[kk][okc]/c0[kk][okc]
        for k in pol: pol[k][sel] = pol[k][sel]*R
        ph = np.unwrap(np.angle(R)); f_ = fr[sel]
        print('V10 eccentric injection: e0 %s at %s Hz (TaylorF2Ecc ratio); max ||R| - 1| %.1e, max |R(hc) - R(hp)| %.1e, guarded bins %d; phase of R at 30/50/100 Hz %.4f %.4f %.4f rad, at %.0f Hz %.4f rad'
              % (ECC, FECC, np.max(np.abs(np.abs(R) - 1)), np.max(np.abs(R - Rc)), int((~ok).sum()), np.interp(30, f_, ph), np.interp(50, f_, ph), np.interp(100, f_, ph), f_[-1], ph[-1]), flush=True)
    if DTJ and hyp == 'NS':
        import json as _json
        sc = _json.load(open(DTJ)); assert sc['table_row'] == int(TAB.kept[ie]), ('f-mode scan row', sc['table_row'], 'injected row', int(TAB.kept[ie]))
        MS = np.array([x['M'] for x in sc['scan'] if x['status'] == 0 and x['M'] > 0.24]); FF = np.array([x['f_kHz'] for x in sc['scan'] if x['status'] == 0 and x['M'] > 0.24])*1e3
        MTS = 4.925490947641267e-06; Mtot = m1 + m2; eta_ = m1*m2/Mtot**2; vv = (np.pi*Mtot*MTS*fr[sel])**(1/3); CSH = (10*np.sqrt(3)*np.pi - 27 - 30*np.log(2))/(96*eta_)
        psi_fm = np.zeros(len(vv)); ffs = []
        for mA, LA in ((m1, L1), (m2, L2)):
            XA = mA/Mtot; fA = float(np.interp(mA, MS, FF)); OmA = mA*MTS*2*np.pi*fA; ffs.append(fA)
            psi_fm += -CSH*LA*XA**6/OmA**2*(155 - 147*XA)*vv**11
        for k in pol: pol[k][sel] = pol[k][sel]*np.exp(-1j*psi_fm)
        print('V11 dynamical tide (Schmidt & Hinderer Eq. 2): row %d, f_f %.0f / %.0f Hz, Lambda %.0f / %.0f; psi_fm at 100 Hz %.4f rad, at f_cut %.1f Hz %.4f rad' % (sc['table_row'], ffs[0], ffs[1], L1, L2, np.interp(100, fr[sel], psi_fm), fcut, np.interp(fcut, fr[sel], psi_fm)), flush=True)
    if hyp == 'NS':
        W = 0.5*(1 - np.tanh((fr - fcut)/(0.02*fcut)))
        for k in pol: pol[k] = pol[k]*W
    else:
        W = taper(fr, f_isco(cpi['mass_1'] + cpi['mass_2']))
        for k in pol: pol[k] = pol[k]*W
        if MODE == 'test': print('V13 test PBH injection taper: f_ISCO %.1f Hz, max |1 - W| for %.0f <= f <= f_max %.0f Hz: %.3e' % (f_isco(cpi['mass_1'] + cpi['mass_2']), FLO, ifos[0].maximum_frequency,
                                 np.max(np.abs(1 - W[(fr >= FLO) & (fr <= ifos[0].maximum_frequency)]))), flush=True)
    rho2 = 0.0; rho2_ifo = {}
    for ifo in ifos: rho2_ifo[ifo.name] = ifo.optimal_snr_squared(ifo.get_detector_response(pol, inj)).real; rho2 += rho2_ifo[ifo.name]
    print('V13 SNR^2 shares at the injected sky position (V1 curve %s): %s' % ('GWSS_PSD_DIR' if PSDDIR else V1CURVE, ', '.join('%s %.4f' % (k, v/rho2) for k, v in rho2_ifo.items())), flush=True)
    if MODE == 'test' and not PSDDIR:
        V1 = ifos[2]; keep_psd = V1.power_spectral_density
        V1.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(asd_file=(NC + 'AdV_asd.txt') if V1CURVE == 'O4' else V1O4_FILE)
        r2v = V1.optimal_snr_squared(V1.get_detector_response(pol, inj)).real; V1.power_spectral_density = keep_psd
        print('V13 test: Virgo share with the %s curve instead: %.4f; V1 SNR^2 ratio (%s/%s) = %.3f' % ('AdV' if V1CURVE == 'O4' else 'O4', r2v/(rho2 - rho2_ifo['V1'] + r2v),
              V1CURVE, 'AdV' if V1CURVE == 'O4' else 'O4', rho2_ifo['V1']/r2v), flush=True)
    scale = snr_target/np.sqrt(rho2) if snr_target > 0 else 1.0; inj['luminosity_distance'] /= scale; print('distance scaled to', round(inj['luminosity_distance'], 2), 'Mpc for network SNR', snr_target, flush=True)
    if snr_target <= 0: print('V8 no rescaling: injected optimal network SNR %.3f at %.3f Mpc' % (np.sqrt(rho2), inj['luminosity_distance']), flush=True)
    pol = {k: v*scale for k, v in pol.items()}
    print('V13 injection fingerprint: Lambda %.6f %.6f, f_cut %.6f Hz, distance %.6f Mpc, sha256(h_plus) %s' % (inj['lambda_1'], inj['lambda_2'], fcut, inj['luminosity_distance'],
          hashlib.sha256(pol['plus'].tobytes()).hexdigest()[:16]), flush=True)
    for ifo in ifos: ifo.strain_data.frequency_domain_strain = ifo.strain_data.frequency_domain_strain + ifo.get_detector_response(pol, inj)
    rec = sys.argv[9] if len(sys.argv) > 9 else hyp
    priors = bilby.gw.prior.BBHPriorDict(aligned_spin=True)
    for k in ('mass_1', 'mass_2', 'chi_1', 'chi_2'): priors.pop(k, None)
    priors['chirp_mass'] = bilby.gw.prior.UniformInComponentsChirpMass(*( [float(v) for v in MCR.split(',')] if MCR else [Mc*0.998, Mc*1.002] ), name='chirp_mass')
    priors['mass_ratio'] = bilby.gw.prior.UniformInComponentsMassRatio(float(QMIN) if QMIN else 0.2, 1.0, name='mass_ratio')
    amax = 0.05 if rec == 'PBHlow' else (float(NSAMAX) if (rec == 'NS' and NSAMAX) else (float(PBHAMAX) if (rec == 'PBH' and PBHAMAX) else 0.5))
    if SPRIOR == 'uniform':
        priors['chi_1'] = bilby.core.prior.Uniform(-amax, amax, name='chi_1'); priors['chi_2'] = bilby.core.prior.Uniform(-amax, amax, name='chi_2')
    else:
        priors['chi_1'] = bilby.gw.prior.AlignedSpin(a_prior=bilby.core.prior.Uniform(0, amax), name='chi_1')
        priors['chi_2'] = bilby.gw.prior.AlignedSpin(a_prior=bilby.core.prior.Uniform(0, amax), name='chi_2')
    priors['luminosity_distance'] = bilby.gw.prior.UniformSourceFrame(*( [float(v) for v in DPR.split(',')] if DPR else [10, 400] ), name='luminosity_distance', unit='Mpc')
    priors['geocent_time'] = bilby.core.prior.Uniform(inj['geocent_time'] - 0.1, inj['geocent_time'] + 0.1, name='geocent_time')
    if not FREESKY: priors['ra'] = inj['ra']; priors['dec'] = inj['dec']
    if rec == 'NS':
        priors['eos_index'] = bilby.core.prior.Uniform(0, RTAB.n(), name='eos_index')
        priors['eos_valid'] = bilby.core.prior.Constraint(minimum=0.5, maximum=1.5, name='eos_valid')
        priors.conversion_function = eos_valid_conversion
    conv_ns = EI.make_conversion(RTAB)
    def src_pbh(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, **kw):
        return src_ns(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, eos_index=None, **kw)
    def src_ns(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, eos_index=None, **kw):
        p = dict(kw); p.update(mass_1=mass_1, mass_2=mass_2, luminosity_distance=luminosity_distance, a_1=a_1, tilt_1=tilt_1, phi_12=phi_12, a_2=a_2, tilt_2=tilt_2,
                               phi_jl=phi_jl, theta_jn=theta_jn, phase=phase); eidx = eos_index
        if eidx is not None and rec == 'NS':
            r = RTAB.rows[int(np.clip(np.floor(eidx), 0, RTAB.n() - 1))]
            lam1 = RTAB.lam(eidx, p['mass_1']); lam2 = RTAB.lam(eidx, p['mass_2'])
            if not (np.isfinite(lam1) and np.isfinite(lam2)):
                GUARD_HITS[0] += 1
                if GUARD_HITS[0] <= 3: print('V13 WARNING: NS source model called outside the EOS row mass range (eos_index %.3f, m %.4f %.4f): zero waveform' % (eidx, p['mass_1'], p['mass_2']), flush=True)
                return {k: np.zeros(len(p.get('frequencies', frequency_array)), complex) for k in ('plus', 'cross')}
            R1 = float(np.interp(p['mass_1'], RTAB.M, RRtab[r])); R2 = float(np.interp(p['mass_2'], RTAB.M, RRtab[r]))
            fc = f_contact_or_rl(max(p['mass_1'], p['mass_2']), min(p['mass_1'], p['mass_2']), R1 if p['mass_1'] >= p['mass_2'] else R2, R2 if p['mass_1'] >= p['mass_2'] else R1)
            p['lambda_1'], p['lambda_2'] = lam1, lam2
        else:
            p['lambda_1'] = p.get('lambda_1', 0.0) if rec == 'NS' else 0.0; p['lambda_2'] = p.get('lambda_2', 0.0) if rec == 'NS' else 0.0; fc = None
            if rec != 'NS': fc = f_isco(p['mass_1'] + p['mass_2'])
        h = ns_source(frequency_array, **{k: v for k, v in p.items()})
        if fc is not None:
            fq = p.get('frequencies', frequency_array)
            W = 0.5*(1 - np.tanh((np.asarray(fq) - fc)/(0.02*fc)))
            for k in h: h[k] = h[k]*W
        return h
    def conv(parameters):
        pp, added = bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters(dict(parameters))
        return pp, added
    wfg = bilby.gw.waveform_generator.WaveformGenerator(duration=dur, sampling_frequency=FS, start_time=inj['geocent_time'] + 2 - dur,
            frequency_domain_source_model=(src_ns if rec == 'NS' else src_pbh), parameter_conversion=conv,
            waveform_arguments=dict(waveform_approximant='TaylorF2', reference_frequency=FLO))
    LABEL = f'fast_{hyp}inj_{rec}rec_m{m1}_{m2}_chi{chi}_snr{snr_target}{TAG}'
    assert LABEL == LABEL_ID, (LABEL, LABEL_ID)
    os.makedirs(outdir, exist_ok=True); DMLOOKUP = os.path.join(outdir, LABEL + '_distance_marginalization_lookup.npz')
    SSEED = int(SSEED_E) if SSEED_E else int(hashlib.sha256(LABEL.encode()).hexdigest()[:8], 16)
    print('V13 label %s; sampler seed %d (%s); distance lookup %s' % (LABEL, SSEED, 'GWSS_SAMPLER_SEED' if SSEED_E else 'sha256 of the label', DMLOOKUP), flush=True)
    if USE_RB:
        import copy, time
        FMAXA = float(ifos[0].maximum_frequency); DMARG = (not FREESKY) or DISTMARG
        priors_orig = copy.deepcopy(priors)
        def _rb_core(frequency_array, a, eos_index, kw, mode):
            kw = dict(kw); fid = kw.pop('fiducial', 0); edges = kw.pop('frequency_bin_edges', None)
            f0 = src_ns if rec == 'NS' else src_pbh; extra = {'eos_index': eos_index} if rec == 'NS' else {}
            if mode == 'full' or fid == 1:
                m = (frequency_array >= FLO) & (frequency_array <= FMAXA); fb = frequency_array[m]
                if mode == 'rb' and rec == 'NS':
                    mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase = a
                    p = dict(kw, frequencies=fb); p.update(mass_1=mass_1, mass_2=mass_2, luminosity_distance=luminosity_distance, a_1=a_1, tilt_1=tilt_1,
                                                           phi_12=phi_12, a_2=a_2, tilt_2=tilt_2, phi_jl=phi_jl, theta_jn=theta_jn, phase=phase)
                    p['lambda_1'] = RTAB.lam(eos_index, mass_1); p['lambda_2'] = RTAB.lam(eos_index, mass_2)
                    h = ns_source(fb, **p)
                else:
                    h = f0(fb, *a, **extra, **dict(kw, frequencies=fb))
                out = {}
                for k in h:
                    out[k] = np.zeros(len(frequency_array), complex); out[k][m] = h[k]
                return out
            return f0(edges, *a, **extra, **dict(kw, frequencies=edges))
        def _make_src(mode):
            if rec == 'NS':
                def s(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, eos_index=None, **kw):
                    return _rb_core(frequency_array, (mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase), eos_index, kw, mode)
            else:
                def s(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, **kw):
                    return _rb_core(frequency_array, (mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase), None, kw, mode)
            return s
        def _wfg(mode):
            return bilby.gw.waveform_generator.WaveformGenerator(duration=dur, sampling_frequency=FS, start_time=inj['geocent_time'] + 2 - dur,
                    frequency_domain_source_model=_make_src(mode), parameter_conversion=conv, waveform_arguments=dict(waveform_approximant='TaylorF2', reference_frequency=FLO))
        wfg_rb = _wfg('rb')
        RBKEYS = [k for k in priors_orig.keys() if not isinstance(priors_orig[k], (bilby.core.prior.Constraint, float, int, bilby.core.prior.DeltaFunction))
                  and k != 'phase' and not (DMARG and k == 'luminosity_distance')]
        def _injection_point():
            p = {k: float(inj[k]) for k in ('chirp_mass', 'mass_ratio', 'theta_jn', 'psi', 'ra', 'dec', 'geocent_time', 'phase', 'luminosity_distance')}
            p['chi_1'] = float(inj['a_1']*np.cos(inj['tilt_1'])); p['chi_2'] = float(inj['a_2']*np.cos(inj['tilt_2']))
            if rec == 'NS':
                if hyp == 'NS':
                    p['eos_index'] = (float(np.where(TAB.rows == ie)[0][0]) + 0.5) if RTABFILE == TABFILE else RTAB.n()/2
                else:
                    best = None
                    for kk in range(RTAB.n()):
                        e = kk + 0.5
                        if not (np.isfinite(RTAB.lam(e, m1)) and np.isfinite(RTAB.lam(e, m2))): continue
                        r = RTAB.rows[kk]; Ra = float(np.interp(m1, RTAB.M, RRtab[r])); Rb = float(np.interp(m2, RTAB.M, RRtab[r]))
                        fc = f_contact_or_rl(max(m1, m2), min(m1, m2), Ra if m1 >= m2 else Rb, Rb if m1 >= m2 else Ra)
                        if best is None or fc > best[0]: best = (fc, e)
                    p['eos_index'] = best[1]
            return p
        MATCHED = (hyp == 'NS' and rec == 'NS') or (hyp == 'PBH' and rec != 'NS')
        FID0 = _injection_point(); RBFIT = dict(rule=RBRULE, matched=bool(MATCHED))
        if MATCHED:
            FID = dict(FID0)
        else:
            t0 = time.time(); FSEED = int(hashlib.sha256(('fit|' + LABEL).encode()).hexdigest()[:8], 16)
            aux_priors = copy.deepcopy(priors_orig)
            aux = bilby.gw.likelihood.RelativeBinningGravitationalWaveTransient(interferometers=ifos, waveform_generator=_wfg('rb'), fiducial_parameters=dict(FID0),
                    priors=aux_priors, distance_marginalization=DMARG, phase_marginalization=True, distance_marginalization_lookup_table=DMLOOKUP,
                    epsilon=0.05, chi=1)
            fixq = {k: float(v) for k, v in aux_priors.items() if isinstance(v, (float, int))}
            fixq.update({k: float(v.peak) for k, v in aux_priors.items() if isinstance(v, bilby.core.prior.DeltaFunction)})
            def _lnl(p):
                q = dict(p); q.update(fixq); return float(aux.log_likelihood_ratio(parameters=q))
            bilby.core.utils.random.seed(FSEED); S = priors_orig.sample(2000); rng = np.random.default_rng(FSEED)
            best = {k: FID0[k] for k in RBKEYS}; lstart = lbest = _lnl(best); ncall = 1
            for j in range(2000):
                p = {k: float(S[k][j]) for k in RBKEYS}; l = _lnl(p); ncall += 1
                if l > lbest: best, lbest = p, l
            wid = {k: 0.05*(priors_orig[k].maximum - priors_orig[k].minimum) for k in RBKEYS}
            for it in range(15):
                for j in range(200):
                    p = {k: best[k] + wid[k]*(0.7**it)*rng.normal() for k in RBKEYS}
                    if 'psi' in p: p['psi'] = p['psi'] % np.pi
                    if not all(priors_orig[k].minimum <= p[k] <= priors_orig[k].maximum for k in RBKEYS): continue
                    if priors_orig.constraint_keys and not priors_orig.evaluate_constraints(dict(p)): continue
                    l = _lnl(p); ncall += 1
                    if l > lbest: best, lbest = p, l
            FID = dict(FID0); FID.update(best)
            RBFIT.update(seed=FSEED, prior_draws=2000, iterations=15, draws_per_iteration=200, width0=0.05, shrink=0.7, aux_epsilon=0.05, calls=ncall,
                         seconds=round(time.time() - t0, 2), lnl_aux_start=lstart, lnl_aux_best=lbest)
            del aux
        like = bilby.gw.likelihood.RelativeBinningGravitationalWaveTransient(interferometers=ifos, waveform_generator=wfg_rb, fiducial_parameters=dict(FID),
                priors=priors, distance_marginalization=DMARG, phase_marginalization=True, distance_marginalization_lookup_table=DMLOOKUP, epsilon=RBEPS, chi=1)
        print('V14c-RB likelihood: RelativeBinningGravitationalWaveTransient, %d bins on [%.3f, %.3f] Hz, epsilon %g, chi 1, distance %s, phase marginalised; '
              'fiducial rule %s (%s); fiducial point %s; fit %s' % (like.number_of_bins, like.bin_freqs[0], like.bin_freqs[-1], RBEPS,
              'marginalised' if DMARG else 'sampled', RBRULE, 'matched' if MATCHED else 'mismatched', json.dumps({k: FID[k] for k in sorted(FID)}), json.dumps(RBFIT)), flush=True)
    else:
        like = bilby.gw.likelihood.MBGravitationalWaveTransient(interferometers=ifos, waveform_generator=wfg, reference_chirp_mass=priors['chirp_mass'].minimum,
                priors=priors, phase_marginalization=True, distance_marginalization=(not FREESKY) or DISTMARG, distance_marginalization_lookup_table=DMLOOKUP)
    import time
    if len(sys.argv) > 10 and sys.argv[10] == 'debug':
        tp = {k: inj[k] for k in inj}; tp['chi_1'] = chi; tp['chi_2'] = chi
        if rec == 'NS': tp['eos_index'] = (float(np.where(TAB.rows == ie)[0][0]) + 0.5) if RTABFILE == TABFILE else RTAB.n()/2
        cp, _ = conv(tp); fr2 = fr[fr >= FLO]
        args = {k: cp[k] for k in ('mass_1','mass_2','luminosity_distance','a_1','tilt_1','phi_12','a_2','tilt_2','phi_jl','theta_jn','phase')}
        hrec = (src_ns if rec == 'NS' else src_pbh)(fr2, **args, **({'eos_index': tp['eos_index']} if rec == 'NS' else {}), waveform_approximant='TaylorF2', reference_frequency=FLO, frequencies=fr2)
        hfull = {k: np.zeros(len(fr), complex) for k in ('plus', 'cross')}
        for k in hfull: hfull[k][fr >= FLO] = hrec[k]
        hrec = hfull
        for ifo in ifos:
            a = ifo.get_detector_response(pol, inj); b = ifo.get_detector_response(hrec, inj)
            num = ifo.inner_product_2(a, b) if hasattr(ifo, 'inner_product_2') else None
            m = ifo.frequency_mask
            ov = np.sum((a[m]*np.conj(b[m])/ifo.power_spectral_density_array[m]).real); na = np.sqrt(np.sum(abs(a[m])**2/ifo.power_spectral_density_array[m])); nb = np.sqrt(np.sum(abs(b[m])**2/ifo.power_spectral_density_array[m]))
            print(ifo.name, 'overlap(inj, rec at inj params) =', round(ov/(na*nb), 5), ' |rec|/|inj| =', round(nb/na, 4), flush=True)
        print('masses used: injection', round(inj['chirp_mass'],5), round(inj['mass_ratio'],4), '; conversion gives', round(cp['mass_1'],4), round(cp['mass_2'],4), 'a', round(cp['a_1'],3), round(cp['a_2'],3), flush=True)
        sys.exit(0)
    test = priors.sample(); test.update({k: inj[k] for k in ('chirp_mass', 'mass_ratio', 'ra', 'dec', 'geocent_time', 'theta_jn', 'psi', 'luminosity_distance')})
    test['chi_1'] = chi; test['chi_2'] = chi
    if EXT and len(EXT.split(',')) >= 9: test['chi_1'] = float(EXT.split(',')[6]); test['chi_2'] = float(EXT.split(',')[7])
    if rec == 'NS': test['eos_index'] = (float(np.where(TAB.rows == ie)[0][0]) + 0.5) if RTABFILE == TABFILE else RTAB.n()/2
    like.parameters.update(test); t0 = time.time(); v = like.log_likelihood_ratio(); dt = time.time() - t0
    t0 = time.time(); [like.log_likelihood_ratio() for _ in range(20)]; dt = (time.time() - t0)/20
    print('ln L ratio at injection (%s recovery): %.3f (expected ~ SNR^2/2 = %.1f); %.4f s per likelihood call' % (rec, v, snr_target**2/2, dt), flush=True)
    if MODE == 'test':
        if rec == 'NS':
            t0 = time.time(); S = priors.sample(20000); ts = time.time() - t0; okS = eos_valid_conversion(S)['eos_valid']
            U = priors.sample_subset(keys=['chirp_mass', 'mass_ratio', 'eos_index'], size=50000); okU = eos_valid_conversion(U)['eos_valid']
            m2S = bilby.gw.conversion.chirp_mass_and_mass_ratio_to_component_masses(S['chirp_mass'], S['mass_ratio'])[1]
            inv = priors.normalize_constraint_factor(('chirp_mass', 'mass_ratio', 'eos_index'))
            print('V13 test constraint: %d constrained prior draws in %.2f s, all eos_valid: %s, m2 %.4f-%.4f Msun; unconstrained draws rejected: %.4f (of 50000); bilby 1/f = %.4f, ln f = %.4f'
                  % (len(S['eos_index']), ts, bool(np.all(okS == 1)), m2S.min(), m2S.max(), 1 - okU.mean(), inv, -np.log(inv)), flush=True)
        if rec != 'NS':
            fI = f_isco(m1 + m2); fx = np.linspace(FLO, 2*fI, 40001); wa = dict(mass_1=m1, mass_2=m2, luminosity_distance=100., a_1=chi, tilt_1=0., phi_12=0., a_2=chi, tilt_2=0., phi_jl=0., theta_jn=0.4, phase=1.0)
            hpb = src_pbh(fx, **wa, waveform_approximant='TaylorF2', reference_frequency=FLO, frequencies=fx)
            hun = ns_source(fx, **wa, lambda_1=0.0, lambda_2=0.0, waveform_approximant='TaylorF2', reference_frequency=FLO, frequencies=fx)
            rel = np.abs(hpb['plus'] - hun['plus'])/np.abs(hun['plus']); fm = ifos[0].maximum_frequency
            print('V13 test PBH recovery taper: f_ISCO %.1f Hz; max relative change for f <= f_max (%.0f Hz) %.3e, for f <= 0.8 f_ISCO %.3e; W(0.9, 1.0, 1.1 f_ISCO) = %.5f %.5f %.5f; untapered |h|(1.5 f_ISCO)/|h|(0.5 f_ISCO) = %.3f'
                  % (fI, fm, rel[fx <= fm].max(), rel[fx <= 0.8*fI].max(), *[float(taper(x*fI, fI)) for x in (0.9, 1.0, 1.1)], np.interp(1.5*fI, fx, np.abs(hun['plus']))/np.interp(0.5*fI, fx, np.abs(hun['plus']))), flush=True)
        if USE_RB:
            fullL = bilby.gw.likelihood.GravitationalWaveTransient(interferometers=ifos, waveform_generator=_wfg('full'), priors=copy.deepcopy(priors_orig),
                        distance_marginalization=DMARG, phase_marginalization=True, distance_marginalization_lookup_table=DMLOOKUP)
            fixt = {k: float(v) for k, v in priors.items() if isinstance(v, (float, int))}
            fixt.update({k: float(v.peak) for k, v in priors.items() if isinstance(v, bilby.core.prior.DeltaFunction)})
            for nm, pt in (('injection', {k: test[k] for k in RBKEYS}), ('fiducial', {k: FID[k] for k in RBKEYS})):
                q = dict(pt); q.update(fixt); a_ = like.log_likelihood_ratio(parameters=dict(q)); b_ = fullL.log_likelihood_ratio(parameters=dict(q))
                print('V14c-RB test: ln L ratio at the %s point: RB %.6f, full grid %.6f, RB - full %.3e' % (nm, a_, b_, a_ - b_), flush=True)
        print('V13 test: source-model guard hits %d' % GUARD_HITS[0], flush=True)
    if len(sys.argv) > 10 and sys.argv[10] == 'test': sys.exit(0)
    config_check(True)
    install(outdir)
    bilby.core.utils.random.seed(SSEED)
    res = bilby.run_sampler(likelihood=like, priors=priors, sampler='dynesty', nlive=nlive, npool=npool, outdir=outdir, label=LABEL,
                            sample='acceptance-walk', naccept=60, maxmcmc=500000, check_point_delta_t=900, resume=True, injection_parameters=inj, seed=SSEED)
    print('RESULT %s-injection %s-recovery: ln Z = %.3f +- %.3f, ln BF(signal/noise) = %.3f' % (hyp, rec, res.log_evidence, res.log_evidence_err, res.log_bayes_factor), flush=True)
    _ATT = summary(outdir, 500000); _GATE = gate(_ATT); print('WALK ATTEMPTS %s: %s | WALK GATE %s' % (LABEL, json.dumps(_ATT), json.dumps(_GATE)), flush=True)
    json.dump(dict(label=LABEL, walk_attempts=_ATT, walk_gate=_GATE), open(os.path.join(outdir, LABEL + '_walk_gate_v15.json'), 'w'), indent=1)
    print('RESULT-TAG', repr(TAG), 'injection table', os.path.basename(TABFILE), 'recovery table', os.path.basename(RTABFILE), 'noise seed', NSEED or 'zero',
          'noise seed used', NSEED_ACT if NSEED else 'zero', 'sampler seed', SSEED, 'injected draw', DRAWS[ie] if DRAWS is not None else 'n/a', flush=True)
