"""Noise test of SSM200308: the SSM200308 black-hole analysis of data that hold a known black-hole signal.

Data preparation, source models and likelihood follow ssm200308_pe.py without calibration sampling, with these
switches (each off unless set):
  - noise-test mode SSM_NT_MODE = gauss, real or zero: Gaussian noise coloured by the on-source spectra (seed
    SSM_NT_SEED), the real strain of an off-source real-noise window (SSM_NT_T0, one of the windows of
    noise_test/rn_windows.json, with its own spectra and gates), or zero noise. A low-spin black-hole signal at the
    fixed injection point (SSM_NT_PARAMS, noise_test/injection_point.json) is added before the analysis; every
    start checks the injection (an independent SNR computation and the likelihood at the injected point) and stops
    on a failure;
  - SSM_LIKELIHOOD=RB: bilby's relative-binning likelihood (fiducial point SSM_RB_FIDUCIAL, bin tolerance
    SSM_RB_EPSILON), black-hole models only; SSM_DMARG=1: analytic distance marginalisation; SSM_SKYFRAME=H1L1: the sky
    sampled in the frame of the H1-L1 baseline; SSM_FASTLIKE=1: the exact faster likelihood of fastlike.py, compared
    with bilby's at 200 points at every start by fastlike_check.py (both files beside this one);
  - SSM_EXPLORE=1: exploration runs with bilby's default walk limit, recorded in the run identity; no number from them
    enters a result.
Every run records its walk attempts and the walk test, as the deciding runs do. In real mode the window spectra (made
by make_window_psd.py) are read from SSM_NT_RN_PSD_ROOT/<window start>/ and checked against the checksum list
SSM_NT_PSD_SUMS (SSM_NT_RN_PSD_KEY names the set); the window list is SSM_NT_WINDOWS, the strain files are searched in
the colon-separated folders SSM_NT_RAW_DIRS, and SSM_NT_SKY (earthfixed or radec) keeps the detector-frame signal when
the window time is shifted.
Each realisation is analysed with PBH (|chi_i| <= 0.9) and PBHlow (|chi_i| <= 0.05); nt_count.py counts the
difference of their ln Z. Usage, outputs and all other settings as ssm200308_pe.py; a run also writes
<label>_nt_injection.json.
"""
import sys, os, numpy as np, bilby, lalsimulation as ls
import h5py
import hashlib, json, time, lal, copy
import scipy, astropy, dynesty
from scipy.signal import butter, sosfiltfilt
def read_gwosc(path, t0, t1):
    with h5py.File(path, 'r') as h:
        d = h['strain/Strain']; x0 = float(d.attrs['Xstart']); dt = float(d.attrs['Xspacing']); i0 = int(round((t0 - x0)/dt)); i1 = int(round((t1 - x0)/dt))
        return x0 + dt*np.arange(i0, i1), d[i0:i1].astype(float), dt
_G = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', '')
def _path(env, arg, default, what):
    e = os.environ.get(env, ''); a = '' if arg in (None, '', '-') else arg
    if e and a and os.path.realpath(e) != os.path.realpath(a): sys.exit('ERROR: %s=%s and argv %s=%s disagree' % (env, e, what, a))
    if not (e or a or default): sys.exit('ERROR: set %s or give %s in argv' % (env, what))
    return e or a or default
raw = _path('SSM_DATA_DIR', sys.argv[1], _G + 'ssm200308/raw', 'rawdir'); work = _path('SSM_PSD_DIR', sys.argv[2], _G + 'ssm200308/work', 'workdir')
outdir = _path('SSM_OUTDIR', sys.argv[3], '', 'outdir'); model, nlive, npool = sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
TEST = len(sys.argv) > 8 and sys.argv[8] == 'test'
IDMODE = len(sys.argv) > 8 and sys.argv[8] == 'id'
if len(sys.argv) > 8 and sys.argv[8] not in ('test', 'id'): sys.exit('ERROR: argv[8] must be test or id, got %r' % sys.argv[8])
TABLE = _path('SSM_TABLE', sys.argv[7] if len(sys.argv) > 7 else '', _G + 'eos_priors/lambda_table_nuc2000_h10_merged.npz', 'table')
EIDIR = _path('SSM_CODE_DIR', os.environ.get('GWSS_EIDIR', ''), _G + 'eos_prior_pe', 'GWSS_EIDIR')
if model == 'NS': sys.path.insert(0, EIDIR); import eos_indexed as EI
print('PATHS data %s | psd %s | out %s | table %s | eos_indexed %s' % (raw, work, outdir, TABLE if model == 'NS' else 'not used', EI.__file__ if model == 'NS' else 'not used'), flush=True)
T0 = int(os.environ.get('SSM_T0', 1267724288)); TRIG = float(os.environ.get('SSM_TRIG', 1267725971.0234)); DUR = int(os.environ.get('SSM_DUR', 1024)); FLO = float(os.environ.get('SSM_FLO', 25.0))
MC_LO, MC_HI = float(os.environ.get('SSM_MC_LO', 0.349)), float(os.environ.get('SSM_MC_HI', 0.357)); FS = 4096.0; START = round(TRIG + 2 - DUR)
FMAX = float(os.environ.get('SSM_FMAX', 1600.0))
CHI_NS = float(os.environ.get('SSM_CHI_NS', 0.7)); KAPPA1 = os.environ.get('SSM_KAPPA1', '') == '1';
DQ_KAPPA1 = 1e-10
CHI_PBH = float(os.environ.get('SSM_CHI_PBH', 0.9))
GATES = {k.strip(): [float(t) for t in v.split(',')] for k, v in (g.split(':') for g in os.environ.get('SSM_GATES', '').split(';') if g.strip())}
GH, GT = float(os.environ.get('SSM_GATE_HALF', 1.0)), float(os.environ.get('SSM_GATE_TAPER', 0.5))
def gate(x, fs, tc):
    a = np.abs(np.arange(len(x))/fs - tc); w = np.ones_like(x); w[a <= GH] = 0.0; m = (a > GH) & (a < GH + GT); w[m] = 0.5*(1 - np.cos(np.pi*(a[m] - GH)/GT)); return x*w
DMIN, DMAX = float(os.environ.get('SSM_DMIN', 5.0)), float(os.environ.get('SSM_DMAX', 300.0))
if not (0 < DMIN < DMAX < np.inf): sys.exit('ERROR: need 0 < SSM_DMIN < SSM_DMAX < inf, got %r, %r' % (DMIN, DMAX))
_NDL = int(np.ceil(round((DMAX - DMIN)/0.1, 6))) + 1
QMIN, QMAX = 0.125, 1.0
ROLLOFF = float(os.environ.get('SSM_ROLLOFF', 0.4))
if not (0 <= ROLLOFF < DUR/2): sys.exit('ERROR: SSM_ROLLOFF = %r s is outside [0, DUR/2)' % ROLLOFF)
amax = {'NS': CHI_NS, 'PBH': CHI_PBH, 'PBHlow': 0.05}[model]
def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def _canon(x): return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False)
NT_MODE = os.environ.get('SSM_NT_MODE', '')
NT_KEYS = ('chirp_mass', 'mass_ratio', 'chi_1', 'chi_2', 'luminosity_distance', 'theta_jn', 'psi', 'phase', 'ra', 'dec', 'geocent_time')
_NT_SET = sorted(k for k in os.environ if k.startswith('SSM_NT_') and k != 'SSM_NT_MODE' and os.environ[k] != '')
if NT_MODE not in ('', 'gauss', 'real', 'zero'): sys.exit('ERROR: SSM_NT_MODE must be gauss, real or zero (unset = the on-source analysis), got %r' % NT_MODE)
if not NT_MODE and _NT_SET: sys.exit('ERROR: %s set but SSM_NT_MODE unset: refusing to run the on-source analysis with noise-test settings' % _NT_SET)
def _nt_setup():
    pf = os.environ.get('SSM_NT_PARAMS', '')
    if not pf: sys.exit('ERROR: SSM_NT_MODE=%s needs SSM_NT_PARAMS (JSON with the injection point)' % NT_MODE)
    pb = open(pf, 'rb').read(); pj = json.loads(pb.decode('utf-8')); P = pj.get('params') if isinstance(pj, dict) else None
    if not (isinstance(P, dict) and set(NT_KEYS) - {'phase'} <= set(P) <= set(NT_KEYS) and all(type(P[k]) in (int, float) and np.isfinite(P[k]) for k in P)):
        sys.exit('ERROR: %s must hold "params" with the finite numbers %s (phase optional)' % (pf, ', '.join(NT_KEYS)))
    if pj.get('model') not in ('PBH', 'PBHlow'): sys.exit('ERROR: %s: "model" must be PBH or PBHlow (a black-hole fit), got %r' % (pf, pj.get('model')))
    p = {k: float(P.get(k, 0.0)) for k in NT_KEYS}; sky = os.environ.get('SSM_NT_SKY', 'earthfixed')
    if sky not in ('earthfixed', 'radec'): sys.exit('ERROR: SSM_NT_SKY must be earthfixed or radec, got %r' % sky)
    if not (TRIG - 0.1 <= p['geocent_time'] <= TRIG + 0.1): sys.exit('ERROR: injection geocent_time %r is outside the on-source time prior %r +- 0.1 s' % (p['geocent_time'], TRIG))
    nt = dict(params_file=pf, sky=sky); ins = dict(params_sha256=hashlib.sha256(pb).hexdigest())
    if NT_MODE == 'gauss':
        s = os.environ.get('SSM_NT_SEED', '')
        if os.environ.get('SSM_NT_T0', ''): sys.exit('ERROR: SSM_NT_T0 belongs to real mode; gauss mode takes SSM_NT_SEED')
        if not (s.isdigit() and int(s) < 2**63): sys.exit('ERROR: gauss mode needs SSM_NT_SEED = a non-negative integer, got %r' % s)
        seed = int(s); ns = {det: int(hashlib.sha256(('ssm_v4nt gauss noise|%d|%s' % (seed, det)).encode()).hexdigest()[:8], 16) % (2**31 - 1) for det in ('H1', 'L1', 'V1')}
        shift, start, trig = 0, START, TRIG
        st = dict(mode='gauss', seed=seed, noise_seeds=ns, noise='bilby Interferometer.set_strain_data_from_power_spectral_density (PowerSpectralDensity.get_noise_'
                  'realisation, frequency domain) with the spectra of SSM_PSD_DIR, duration DUR, start START, sampling FS; bilby.core.utils.random.seed(noise_seeds[det]) '
                  'just before each detector; noise_seeds[det] = int(sha256("ssm_v4nt gauss noise|<seed>|<det>")[:8], 16) mod (2^31 - 1); bilby infft of the full band '
                  'to the time domain; then the gates (SSM_GATES), Tukey roll-off and FFT; no high-pass', gates_source='SSM_GATES (code path)')
        nt.update(tag='gauss_s%d' % seed, noise_seeds=ns, strain_sha256=None, noise_test={'kind': 'gauss', 'seed': seed})
    elif NT_MODE == 'zero':
        if os.environ.get('SSM_NT_SEED', '') or os.environ.get('SSM_NT_T0', ''): sys.exit('ERROR: zero mode takes neither SSM_NT_SEED nor SSM_NT_T0')
        shift, start, trig = 0, START, TRIG
        st = dict(mode='zero', noise='none: zero data on [START, START + DUR) through the gates (SSM_GATES), Tukey roll-off and FFT (all zero), plus the injected signal; '
                  'spectra of SSM_PSD_DIR', gates_source='SSM_GATES (code path; zero data are unchanged by gates)')
        nt.update(tag='zero', strain_sha256=None, noise_test={'kind': 'zero'})
    else:
        t = os.environ.get('SSM_NT_T0', '')
        if os.environ.get('SSM_NT_SEED', ''): sys.exit('ERROR: SSM_NT_SEED belongs to gauss mode; real mode takes SSM_NT_T0')
        wf = os.environ.get('SSM_NT_WINDOWS', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rn_windows.json')); wb = open(wf, 'rb').read(); W = json.loads(wb.decode('utf-8'))
        valid = sorted(int(k) for k, w in W['windows'].items() if w['dq_ok'] and not w['onsource'])
        if not (t.isdigit() and int(t) in valid): sys.exit('ERROR: SSM_NT_T0 = %r is not one of the %d real-noise windows of %s (dq_ok, off-source): %s' % (t, len(valid), wf, valid))
        t0 = int(t); w = W['windows'][str(t0)]; rule = W['rule']
        if DUR != 1024 or FS != 4096.0: sys.exit('ERROR: the real-noise windows are 1024 s of 4096-Hz data; got DUR %r, FS %r' % (DUR, FS))
        if (GH, GT) != (float(rule['gate_half_width_s']), float(rule['gate_taper_s'])):
            sys.exit('ERROR: gate half-width/taper %r/%r differ from the window rule %r/%r of %s' % (GH, GT, rule['gate_half_width_s'], rule['gate_taper_s'], wf))
        gates = {det: [float(x) for x in w['det'][det]['gates']] for det in ('H1', 'L1', 'V1') if w['det'][det]['gates']}
        genv = ';'.join('%s:%s' % (det, ','.join('%.2f' % x for x in v)) for det, v in gates.items())
        back = {k.strip(): [float(x) for x in v.split(',')] for k, v in (g.split(':') for g in genv.split(';') if g.strip())}
        if back != gates: sys.exit('ERROR: the gates of window %d are not exact in the SSM_GATES format' % t0)
        if os.environ.get('SSM_GATES', '') not in ('', genv):
            sys.exit('ERROR: real mode applies the gates of window %d from %s (%s); SSM_GATES=%r differs: unset it' % (t0, wf, genv, os.environ['SSM_GATES']))
        shift = t0 - START; start, trig = t0, TRIG + shift
        dirs = [d for d in os.environ.get('SSM_NT_RAW_DIRS', '').split(':') if d] or [raw] + [d for d in [os.path.join(os.path.dirname(os.path.abspath(raw)), 'raw_offsource')] if os.path.isdir(d)]
        starts = list(range(((t0 - 64)//4096)*4096, t0 + DUR + 64, 4096)); paths = {}
        for det in ('H1', 'L1', 'V1'):
            for s0 in starts:
                nm = '%s-%s_GWOSC_O3b_4KHZ_R1-%d-4096.hdf5' % (det[0], det, s0); hit = [os.path.join(d, nm) for d in dirs if os.path.isfile(os.path.join(d, nm))]
                if not hit: sys.exit('ERROR: window %d needs %s (GPS %d-%d) for [%d, %d); not found in %s: no data for this window' % (t0, nm, s0, s0 + 4096, t0 - 64, t0 + DUR + 64, dirs))
                paths.setdefault(det, []).append(hit[0])
        RNKEY = os.environ.get('SSM_NT_RN_PSD_KEY', 'window_psd_1024s')
        pdir = os.path.join(os.environ.get('SSM_NT_RN_PSD_ROOT', _G + 'psd/' + RNKEY), str(t0))
        sf = os.environ.get('SSM_NT_PSD_SUMS', _G + 'psd/SHA256SUMS_psd_1024s_20261207.txt'); reg = dict((l.split()[1], l.split()[0]) for l in open(sf) if len(l.split()) == 2)
        for det in ('H1', 'L1', 'V1'):
            key = '%s/%d/%s_offsource_psd.txt' % (RNKEY, t0, det); got = _sha256(os.path.join(pdir, '%s_offsource_psd.txt' % det))
            if reg.get(key) != got: sys.exit('ERROR: %s/%s_offsource_psd.txt (sha256 %s) is not the expected spectrum %s (%s) of %s' % (pdir, det, got[:16], key, reg.get(key), sf))
        st = dict(mode='real', window_t0=t0, window_shift_s=shift, noise='GWOSC strain of the window on [t0 - 64, t0 + DUR + 64) from its 4096-s files, then the lines '
                  '(15-Hz high-pass, crop to [t0, t0 + DUR), gates, Tukey roll-off, FFT); spectra ' + RNKEY + '/<t0>/ (expected sha256)', gates_source='window JSON', spectra_key=RNKEY,
                  gate_rule=rule, strain_files={det: [os.path.basename(x) for x in paths[det]] for det in paths})
        ins['windows_json_sha256'] = hashlib.sha256(wb).hexdigest()
        nt.update(tag='real_t%d' % t0, gates=gates, gates_env=genv, psd_dir=pdir, strain_paths=paths, strain_starts=starts, noise_test={'kind': 'real', 'gps': t0},
                  strain_sha256={det: {os.path.basename(x): _sha256(x) for x in paths[det]} for det in paths})
    inj = dict(p); inj['geocent_time'] = p['geocent_time'] + shift
    if sky == 'earthfixed' and shift:
        g = bilby.gw.utils.greenwich_mean_sidereal_time; inj['ra'] = float((p['ra'] + g(inj['geocent_time']) - g(p['geocent_time'])) % (2*np.pi))
    lim = dict(chirp_mass=(MC_LO, MC_HI), mass_ratio=(QMIN, QMAX), chi_1=(-amax, amax), chi_2=(-amax, amax), luminosity_distance=(DMIN, DMAX), theta_jn=(0.0, np.pi),
               psi=(0.0, np.pi), ra=(0.0, 2*np.pi), dec=(-np.pi/2, np.pi/2), geocent_time=(trig - 0.1, trig + 0.1))
    bad = ['%s = %r not in [%r, %r]' % (k, inj[k], a, b) for k, (a, b) in lim.items() if not (a <= inj[k] <= b)]
    if bad: sys.exit('ERROR: the injection point is outside the recovery prior of this run: %s' % '; '.join(bad))
    st.update(schema='ssm200308_pe NT 1', onsource_start=START, onsource_trig=TRIG, sky=sky, injection_fit_model=pj['model'],
              injection_model='black-hole branch of src: TaylorF2 (binary_neutron_star_frequency_sequence), Lambda = 0, dQuadMon = 0, tanh taper at f_ISCO, on [FLO, FMAX]; '
              'bilby InterferometerList.inject_signal in the frequency domain after the noise is complete', injection_parameters_file=p, injection_parameters=inj)
    nt.update(settings=st, inputs=ins, start=start, trig=trig, injection=inj, file_lnl=pj.get('log_likelihood_ratio'))
    return nt
NT = _nt_setup() if NT_MODE else None
if NT:
    START, TRIG = NT['start'], NT['trig']
    if NT_MODE == 'real': work = NT['psd_dir']; os.environ['SSM_GATES'] = NT['gates_env']; GATES = NT['gates']
LIK = os.environ.get('SSM_LIKELIHOOD', '') or 'MB'
if LIK not in ('MB', 'RB'): sys.exit('ERROR (RB): SSM_LIKELIHOOD must be MB or RB, got %r' % LIK)
_RB_SET = sorted(k for k in os.environ if k.startswith('SSM_RB_') and os.environ[k] != '')
if LIK == 'MB' and _RB_SET: sys.exit('ERROR (RB): %s set but SSM_LIKELIHOOD is MB: refusing to run the multibanded likelihood with relative-binning settings' % _RB_SET)
RB = None
if LIK == 'RB':
    if model == 'NS': sys.exit('ERROR (RB): the relative-binning likelihood is for the black-hole models PBH and PBHlow only, not NS')
    _rf = os.environ.get('SSM_RB_FIDUCIAL', '')
    if not _rf: sys.exit('ERROR (RB): SSM_LIKELIHOOD=RB needs SSM_RB_FIDUCIAL (JSON with the fiducial point: the fixed injection point)')
    _rb = open(_rf, 'rb').read(); _rj = json.loads(_rb.decode('utf-8')); _RP = _rj.get('params') if isinstance(_rj, dict) else None
    if not (isinstance(_RP, dict) and set(NT_KEYS) - {'phase'} <= set(_RP) <= set(NT_KEYS) and all(type(_RP[k]) in (int, float) and np.isfinite(_RP[k]) for k in _RP)):
        sys.exit('ERROR (RB): %s must hold "params" with the finite numbers %s (phase optional)' % (_rf, ', '.join(NT_KEYS)))
    _read = {k: float(_RP.get(k, 0.0)) for k in NT_KEYS}; _fid = dict(_read); _sh = NT['settings'].get('window_shift_s', 0) if NT else 0
    if _sh:
        _fid['geocent_time'] = _read['geocent_time'] + _sh
        if NT['sky'] == 'earthfixed':
            _g = bilby.gw.utils.greenwich_mean_sidereal_time; _fid['ra'] = float((_read['ra'] + _g(_fid['geocent_time']) - _g(_read['geocent_time'])) % (2*np.pi))
    _eps = float(os.environ.get('SSM_RB_EPSILON', '0.5'))
    if not (0.0 < _eps <= 1.0): sys.exit('ERROR (RB): SSM_RB_EPSILON must be in (0, 1], got %r' % _eps)
    RB = dict(epsilon=_eps, fiducial=_fid, file=_rf, description=('RelativeBinningGravitationalWaveTransient (bilby 2.8.1), phase marginalised, epsilon %g, chi 1, fiducial = '
              'the SSM_RB_FIDUCIAL point (moved like the injection in noise-test real mode), source src_pbh at the bin edges (analysis band [FLO, FMAX] '
              'for the fiducial waveform), distance sampled (UniformSourceFrame, Planck15)' % _eps),
              settings=dict(likelihood='RB', epsilon=_eps, chi=1, fiducial_parameters=_fid, fiducial_parameters_file=_read, fiducial_file_sha256=hashlib.sha256(_rb).hexdigest(),
                            fiducial_model=_rj.get('model'), fiducial_time_shift_s=_sh))
DMARG = os.environ.get('SSM_DMARG', '') == '1'; SKYFRAME = os.environ.get('SSM_SKYFRAME', '')
EXPLORE = os.environ.get('SSM_EXPLORE', '') == '1'; MAXMCMC = 5000 if EXPLORE else 500000
if EXPLORE and (model == 'NS' or not RB or not DMARG): sys.exit('ERROR: SSM_EXPLORE=1 needs a black-hole model with SSM_LIKELIHOOD=RB and SSM_DMARG=1')
if (DMARG or SKYFRAME) and model == 'NS': sys.exit('ERROR: SSM_DMARG / SSM_SKYFRAME are for the black-hole models only (NS tides depend on the redshift)')
if SKYFRAME not in ('', 'H1L1'): sys.exit('ERROR: SSM_SKYFRAME must be empty or H1L1, got %r' % SKYFRAME)
if (DMARG or SKYFRAME) and not RB: sys.exit('ERROR: SSM_DMARG / SSM_SKYFRAME need SSM_LIKELIHOOD=RB')
_FL_ENV = os.environ.get('SSM_FASTLIKE', ''); FASTLIKE = _FL_ENV == '1'
if _FL_ENV not in ('', '1'): sys.exit('ERROR: SSM_FASTLIKE must be empty or 1, got %r' % _FL_ENV)
if FASTLIKE and (model == 'NS' or not RB or not DMARG): sys.exit('ERROR: SSM_FASTLIKE=1 needs a black-hole model with SSM_LIKELIHOOD=RB and SSM_DMARG=1')
_FL_DIR = os.path.dirname(os.path.abspath(__file__)); _FL_FILES = ('fastlike.py', 'fastlike_check.py')
if FASTLIKE and not all(os.path.isfile(os.path.join(_FL_DIR, f)) for f in _FL_FILES):
    sys.exit('ERROR: SSM_FASTLIKE=1 needs %s beside the code in %s' % (' and '.join(_FL_FILES), _FL_DIR))
_ID_SETTINGS = dict(model=model, spin_bound=amax, kappa1=(KAPPA1 if model == 'NS' else None), dquadmon_kappa1=(DQ_KAPPA1 if model == 'NS' and KAPPA1 else None),
    fmax=FMAX, flo=FLO, fs=FS, dur=DUR, t0=T0, trig=TRIG, start=START, mc_lo=MC_LO, mc_hi=MC_HI, q_min=QMIN, q_max=QMAX, dmin=DMIN, dmax=DMAX,
    z_table=dict(cosmology='Planck15', nodes=_NDL, method='bilby luminosity_distance_to_redshift at the nodes, linear interpolation, error outside'),
    gates=({k: GATES[k] for k in GATES} if GATES else None), gate_half_width=(GH if GATES else None), gate_taper=(GT if GATES else None),
    gate_shape=('inverse Tukey: zero within the half-width, cosine taper over the taper width' if GATES else None), rolloff=ROLLOFF,
    highpass='Butterworth order 8, 15 Hz, sosfiltfilt', bilby_incorrect_psd_normalization=os.environ.get('BILBY_INCORRECT_PSD_NORMALIZATION', ''),
    likelihood='MBGravitationalWaveTransient, phase marginalised, reference_chirp_mass = mc_lo, distance sampled (UniformSourceFrame, Planck15)',
    time_prior='trig +- 0.1 s', mass_prior='UniformInComponentsChirpMass, UniformInComponentsMassRatio', spin_prior='AlignedSpin, a uniform on [0, spin_bound]',
    isco_taper=(model != 'NS'), sampler='dynesty', sample='acceptance-walk', naccept=60, maxmcmc=MAXMCMC, nlive=nlive, npool=npool, check_point_delta_t=900, seed=None)
if NT: _ID_SETTINGS['noise_test'] = NT['noise_test']; _ID_SETTINGS['noise_test_detail'] = NT['settings']
if RB: _ID_SETTINGS['likelihood'] = RB['description']; _ID_SETTINGS['likelihood_rb'] = RB['settings']
if EXPLORE: _ID_SETTINGS['exploration_main'] = dict(walk_limit=MAXMCMC, use='proposal building for importance sampling only (an earlier note); enters no result')
if DMARG or SKYFRAME: _ID_SETTINGS['speedups'] = dict(distance_marginalization=DMARG, sky_frame=(SKYFRAME or 'sky'), time_reference=('H1' if SKYFRAME else 'geocent'),
    note='exact for black holes: distance marginalised with bilby\'s lookup table over the same UniformSourceFrame prior; sky sampled as zenith/azimuth in the H1-L1 frame (isotropic) and time at H1 (uniform, same width)')
SEED_ENV = os.environ.get('SSM_SEED', '')
SEED = int(SEED_ENV) if SEED_ENV else int(hashlib.sha256(_canon(dict(_ID_SETTINGS, seed=None, npool=None)).encode()).hexdigest()[:8], 16) % (2**31 - 1)
_ID_SETTINGS['seed'] = SEED
if FASTLIKE: _ID_SETTINGS['fast_likelihood'] = dict(module='fastlike', check='fastlike_check', startup_points=dict(prior_transform=150, around_fiducial=50),
    tolerance=1e-9, waveform='bit-identical to the code source at every check point', note='exact: every likelihood value equal to bilby RelativeBinningGravitationalWaveTransient; '
    'added after the default seed, so the seed is that of the same configuration')
_ID_INPUTS = dict(code_sha256=_sha256(os.path.abspath(__file__)), eos_indexed_sha256=(_sha256(EI.__file__) if model == 'NS' else None),
    table_sha256=(_sha256(TABLE) if model == 'NS' else None), psd_sha256={det: _sha256(os.path.join(work, f'{det}_offsource_psd.txt')) for det in ('H1', 'L1', 'V1')},
    strain_sha256=({det: _sha256(os.path.join(raw, f'{det[0]}-{det}_GWOSC_O3b_4KHZ_R1-{T0}-4096.hdf5')) for det in ('H1', 'L1', 'V1')} if not NT else NT['strain_sha256']))
if NT: _ID_INPUTS['noise_test'] = NT['inputs']
if FASTLIKE: _ID_INPUTS['fastlike_sha256'] = {f: _sha256(os.path.join(_FL_DIR, f)) for f in _FL_FILES}
_ID_VERSIONS = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__, h5py=h5py.__version__, astropy=astropy.__version__,
    bilby=bilby.__version__, dynesty=dynesty.__version__, lal=lal.__version__, lalsimulation=ls.__version__)
IDENTITY = dict(schema='ssm200308 uncalibrated run identity 1', settings=_ID_SETTINGS, inputs=_ID_INPUTS, versions=_ID_VERSIONS)
RUN_ID = hashlib.sha256(_canon(IDENTITY).encode()).hexdigest()[:12]
REPEAT_KEY = hashlib.sha256(_canon(dict(IDENTITY, settings=dict(_ID_SETTINGS, seed=None, npool=None))).encode()).hexdigest()[:12]
_GTAG = ('_gated' + hashlib.sha256(('%s|%g|%g' % (os.environ.get('SSM_GATES', ''), GH, GT)).encode()).hexdigest()[:6]) if GATES else ''
label = (f'ssm_base_NS_chi{CHI_NS:g}_' + ('kappa1_' if KAPPA1 else 'loveq_') + os.path.basename(TABLE).replace('lambda_table_', '').replace('.npz', '') if model == 'NS'
         else f'ssm_base_{model}_chi{amax:g}_isco') + f'_fmax{FMAX:g}_mUIC_dl{DMIN:g}-{DMAX:g}' + _GTAG + '_seed%d_nl%d_id%s' % (SEED, nlive, RUN_ID)
if NT: label = label.replace('ssm_base_', 'ssm_nt_%s_' % NT['tag'], 1)
if RB: label = label.replace('_fmax', '_rbe%g_fmax' % RB['epsilon'], 1)
print('LABEL %s | SEED %d (%s) | FMAX %g Hz | CHI bound %g | d_L %g-%g Mpc | roll-off %g s | table %s' % (label, SEED, 'SSM_SEED' if SEED_ENV else
      'sha256 of the settings', FMAX, amax, DMIN, DMAX, ROLLOFF, TABLE if model == 'NS' else 'not used'), flush=True)
print('RUN_ID %s | repeat_key %s | identity %s' % (RUN_ID, REPEAT_KEY, _canon(IDENTITY)), flush=True)
if RB: print('LIKELIHOOD RB: %s | fiducial point (as used) %s | file %s (sha256 %s)' % (RB['description'], json.dumps(RB['fiducial']), RB['file'], RB['settings']['fiducial_file_sha256'][:16]), flush=True)
if NT: print('NOISETEST mode %s | %s | START %d | TRIG %.4f | shift %+d s | spectra %s | sky %s | gates %s | injection as read %s | as injected %s | params file %s (sha256 %s, fit model %s, its ln L ratio %s)' % (NT_MODE, NT['tag'], START, TRIG, NT['settings'].get('window_shift_s', 0), work, NT['sky'], os.environ.get('SSM_GATES', '') or 'none', json.dumps(NT['settings']['injection_parameters_file']), json.dumps(NT['injection']), NT['params_file'], NT['inputs']['params_sha256'][:16], NT['settings']['injection_fit_model'], NT['file_lnl']), flush=True)
if model == 'NS': print('PRIOR NOTE: the NS spin bound |chi| <= %g is a declared analysis prior (Lo & Lin 2011 give about 0.7 for uniformly rotating NSs '
                        'above about 1 Msun; not established at sub-solar masses); the spin-induced quadrupole kappa(Lambda) is a slow-rotation approximation' % CHI_NS, flush=True)
CFG_PATH = os.path.join(outdir, label + '_config.json')
CFG_TEXT = json.dumps(dict(run_id=RUN_ID, repeat_key=REPEAT_KEY, label=label, identity=IDENTITY), sort_keys=True, indent=1, allow_nan=False) + '\n'
def _diff(a, b, p=''):
    if isinstance(a, dict) and isinstance(b, dict): return [x for k in sorted(set(a) | set(b)) for x in _diff(a.get(k, '<missing>'), b.get(k, '<missing>'), p + '/' + str(k))]
    return [] if a == b else [p or '/']
def config_check(write):
    if os.path.exists(CFG_PATH):
        old = open(CFG_PATH).read()
        if old != CFG_TEXT:
            try: why = 'differs at ' + ', '.join(_diff(json.loads(old), json.loads(CFG_TEXT))[:12])
            except ValueError as e: why = 'unreadable (%s)' % e
            sys.exit('ERROR: %s exists and %s; refusing to run or resume this label: start a separately named run' % (CFG_PATH, why))
        print('CONFIG %s exists and matches this configuration exactly' % CFG_PATH, flush=True); return
    old = [x for x in ('_resume.pickle', '_dynesty.pickle', '_result.json') if os.path.exists(os.path.join(outdir, label + x))]
    if old: sys.exit('ERROR: %s holds %s of this label but no %s: the configuration cannot be checked; refusing to resume' % (outdir, old, os.path.basename(CFG_PATH)))
    if not write: print('CONFIG %s not present (written just before sampling)' % CFG_PATH, flush=True); return
    os.makedirs(outdir, exist_ok=True)
    try:
        with open(CFG_PATH, 'x') as fh: fh.write(CFG_TEXT)
    except FileExistsError: return config_check(False)
    print('CONFIG written %s' % CFG_PATH, flush=True)
config_check(False)
if IDMODE: print('ID MODE: label %s, run ID %s; exit before reading data' % (label, RUN_ID), flush=True); sys.exit(0)
TAB = EI.EOSTable(TABLE) if model == 'NS' else None; Rtab = TAB.R if model == 'NS' else None
_DL = np.linspace(DMIN, DMAX, _NDL); _Z = bilby.gw.conversion.luminosity_distance_to_redshift(_DL)
def z_of_dl(d):
    if not (_DL[0] <= d <= _DL[-1]): raise ValueError('z_of_dl: d_L = %r Mpc is outside the z(d_L) table [%r, %r] Mpc' % (d, _DL[0], _DL[-1]))
    return float(np.interp(d, _DL, _Z))
def kappa(L): return 1.0 if L <= 0 else float(ls.SimUniversalRelationQuadMonVSlambda2Tidal(L))
def dquadmon(L, kappa1): return DQ_KAPPA1 if kappa1 else kappa(L) - 1.0
def f_contact_or_rl(m1, m2, R1, R2):
    q = m2/m1; rl = 0.49*q**(2/3)/(0.6*q**(2/3) + np.log(1 + q**(1/3))); a = max(R2/rl, R1 + R2)
    return 1/np.pi*np.sqrt(6.674e-11*(m1 + m2)*1.98847e30/(a*1e3)**3)
def f_isco(m_total_det): return 1.0/(6**1.5*np.pi*m_total_det*lal.MTSUN_SI)
def ns_lambdas(eos_index, mass_1, mass_2, luminosity_distance):
    z = z_of_dl(luminosity_distance); s1, s2 = mass_1/(1 + z), mass_2/(1 + z); return z, s1, s2, TAB.lam(eos_index, s1), TAB.lam(eos_index, s2)
def selftest_kappa1():
    f = np.arange(FLO, 1000.0, 0.25); i = np.searchsorted(f, 600.0)
    def ph(dq, lam, chi):
        h = bilby.gw.source.binary_neutron_star_frequency_sequence(f, mass_1=0.6, mass_2=0.3, luminosity_distance=100., a_1=chi, tilt_1=0., phi_12=0., a_2=chi, tilt_2=0.,
                phi_jl=0., lambda_1=lam, lambda_2=lam, theta_jn=0., phase=0., frequencies=f, waveform_approximant='TaylorF2', reference_frequency=FLO, dQuadMon1=dq, dQuadMon2=dq)
        return np.unwrap(np.angle(h['plus']))
    def d(a, b): x = a - b; return float(x[i] - x[0])
    lam, chi = 5000.0, 0.3
    p_k1, p_lq, p_k1b, p_0 = ph(dquadmon(lam, True), lam, chi), ph(dquadmon(lam, False), lam, chi), ph(2*DQ_KAPPA1, lam, chi), ph(0.0, lam, chi)
    z_k1, z_0 = ph(dquadmon(0.0, True), 0.0, chi), ph(0.0, 0.0, chi)
    r = dict(kappa1_minus_loveq=d(p_k1, p_lq), kappa1_minus_2x=d(p_k1, p_k1b), lambda0_kappa1_minus_exact=d(z_k1, z_0), dq0_minus_kappa1=d(p_0, p_k1), kappa_LAL=kappa(lam))
    print('SELFTEST kappa=1 (Lambda %g, chi %.1f, 0.6+0.3 Msun, phase differences at 600 Hz): kappa1 - LoveQ %+.3f rad | dQ 1e-10 - 2e-10 %+.2e rad | Lambda=0: dQ 1e-10 - exact 0 '
          '%+.2e rad | dQ=0 - kappa1 %+.3f rad | kappa_LAL %.3f' % (lam, chi, r['kappa1_minus_loveq'], r['kappa1_minus_2x'], r['lambda0_kappa1_minus_exact'], r['dq0_minus_kappa1'],
          r['kappa_LAL']), flush=True)
    if not (abs(r['kappa1_minus_loveq']) > 1.0 and abs(r['kappa1_minus_2x']) < 1e-3 and abs(r['lambda0_kappa1_minus_exact']) < 1e-3):
        raise SystemExit('SELFTEST FAILED: the kappa = 1 waveform is not distinct from the Love-Q waveform, or dQuadMon = %g is not used as given: %s' % (DQ_KAPPA1, r))
    print('SELFTEST kappa=1 PASSED', flush=True); return r
_ST = selftest_kappa1()
def _nt_fp(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]
def nt_synth_series(det):
    if NT_MODE == 'zero':
        xx = np.zeros(int(round(DUR*FS))); print('NT zero %s: no noise, %d zero samples on [%d, %d)' % (det, len(xx), START, START + DUR), flush=True)
        return START + np.arange(len(xx))/FS, xx, 1.0/FS
    e = bilby.gw.detector.get_empty_interferometer(det)
    P = np.loadtxt(os.path.join(work, f'{det}_offsource_psd.txt')); e.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(frequency_array=P[:, 0], psd_array=P[:, 1])
    bilby.core.utils.random.seed(NT['noise_seeds'][det]); e.set_strain_data_from_power_spectral_density(sampling_frequency=FS, duration=DUR, start_time=START)
    e.minimum_frequency = 0.0; e.maximum_frequency = FS/2
    fd = e.strain_data.frequency_domain_strain; xx = bilby.core.utils.infft(fd, FS)
    print('NT gauss %s: noise seed %d, %d samples on [%d, %d), frequency-domain realisation fingerprint %s' % (det, NT['noise_seeds'][det], len(xx), START, START + DUR, _nt_fp(fd)), flush=True)
    return START + np.arange(len(xx))/FS, xx, 1.0/FS
def nt_read_window(det, t0, t1):
    parts = [read_gwosc(f, max(t0, s), min(t1, s + 4096)) for f, s in zip(NT['strain_paths'][det], NT['strain_starts'])]
    tt = np.concatenate([q[0] for q in parts]); xx = np.concatenate([q[1] for q in parts]); dt = parts[0][2]
    if not (all(q[2] == dt for q in parts) and len(xx) == int(round((t1 - t0)/dt)) and abs(tt[0] - t0) < dt/2 and np.all(np.abs(np.diff(tt) - dt) < dt/2)):
        sys.exit('ERROR: the strain of %s on [%d, %d) from %s is not one contiguous series' % (det, t0, t1, NT['strain_paths'][det]))
    if np.isnan(xx).any(): sys.exit('ERROR: %d NaN samples in the strain of %s on [%d, %d): no usable data for this window' % (int(np.isnan(xx).sum()), det, t0, t1))
    print('NT real %s: GPS [%d, %d) read from %s (%d samples), analysed [%d, %d), spectrum %s, time-series fingerprint %s' % (det, t0, t1, ', '.join(os.path.basename(f)
          for f in NT['strain_paths'][det]), len(xx), START, START + DUR, os.path.join(work, f'{det}_offsource_psd.txt'), _nt_fp(xx)), flush=True)
    return tt, xx, dt
def nt_src_bh(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, **kw):
    kw = dict(kw); fq = np.asarray(kw.get('frequencies', frequency_array)); fc = f_isco(mass_1 + mass_2)
    kw['dQuadMon1'] = dquadmon(0.0, False); kw['dQuadMon2'] = dquadmon(0.0, False)
    h = bilby.gw.source.binary_neutron_star_frequency_sequence(frequency_array, mass_1=mass_1, mass_2=mass_2, luminosity_distance=luminosity_distance, a_1=a_1, tilt_1=tilt_1,
            phi_12=phi_12, a_2=a_2, tilt_2=tilt_2, phi_jl=phi_jl, lambda_1=0.0, lambda_2=0.0, theta_jn=theta_jn, phase=phase, **kw)
    W = 0.5*(1 - np.tanh((fq - fc)/(0.02*fc)))
    for k in h: h[k] = h[k]*W
    return h
def nt_src_inj(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, **kw):
    m = (frequency_array >= FLO) & (frequency_array <= FMAX); fb = frequency_array[m]
    h = nt_src_bh(fb, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, **dict(kw, frequencies=fb)); out = {}
    for k in h: out[k] = np.zeros(len(frequency_array), complex); out[k][m] = h[k]
    return out
def nt_snr_lal(inj):
    q, mc = inj['mass_ratio'], inj['chirp_mass']; m1 = mc*(1 + q)**0.2/q**0.6; m2 = q*m1; lp = lal.CreateDict()
    for fn, v in ((ls.SimInspiralWaveformParamsInsertPNSpinOrder, -1), (ls.SimInspiralWaveformParamsInsertPNTidalOrder, -1), (ls.SimInspiralWaveformParamsInsertPNPhaseOrder, -1),
                  (ls.SimInspiralWaveformParamsInsertPNAmplitudeOrder, 0)): fn(lp, v)
    hp, hc = ls.SimInspiralChooseFDWaveform(m1*lal.MSUN_SI, m2*lal.MSUN_SI, 0., 0., inj['chi_1'], 0., 0., inj['chi_2'], inj['luminosity_distance']*1e6*lal.PC_SI, inj['theta_jn'],
                                             inj['phase'], 0., 0., 0., 1.0/DUR, FLO, FMAX, FLO, lp, ls.TaylorF2)
    f = np.arange(hp.data.length)*hp.deltaF; fc = 1.0/(6**1.5*np.pi*(m1 + m2)*lal.MTSUN_SI); w = 0.5*(1 - np.tanh((f - fc)/(0.02*fc))); b = (f >= FLO) & (f <= FMAX)
    gmst = lal.GreenwichMeanSiderealTime(lal.LIGOTimeGPS(inj['geocent_time'])); out = {}
    for i in ifos:
        fp, fx = lal.ComputeDetAMResponse(lal.cached_detector_by_prefix[i.name].response, inj['ra'], inj['dec'], inj['psi'], gmst)
        S = np.interp(f[b], i.power_spectral_density.frequency_array, i.power_spectral_density.psd_array)
        out[i.name] = float(np.sqrt(4.0/DUR*np.sum(np.abs((fp*hp.data.data[b] + fx*hc.data.data[b])*w[b])**2/S)))
    return out, int(np.sum(b))
def nt_inject():
    inj = dict(NT['injection']); conv = bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters(dict(inj))[0]
    wg = bilby.gw.waveform_generator.WaveformGenerator(duration=DUR, sampling_frequency=FS, start_time=START, frequency_domain_source_model=nt_src_inj,
            parameter_conversion=lambda p: bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters(dict(p)), waveform_arguments=dict(waveform_approximant='TaylorF2', reference_frequency=FLO))
    fa = wg.frequency_array; band = (fa >= FLO) & (fa <= FMAX); fb = fa[band]
    if not all(np.array_equal(fa, i.frequency_array) and np.array_equal(band, i.strain_data.frequency_mask) for i in ifos):
        sys.exit('ERROR: the injection frequency grid or band differs from the data')
    a = {k: conv[k] for k in ('mass_1', 'mass_2', 'luminosity_distance', 'a_1', 'tilt_1', 'phi_12', 'a_2', 'tilt_2', 'phi_jl', 'theta_jn', 'phase')}
    wa = dict(frequencies=fb, waveform_approximant='TaylorF2', reference_frequency=FLO); hb = nt_src_bh(fb, **a, **wa)
    if model == 'NS': same = 'not applicable (NS recovery model; the black-hole injection is nt_src_bh)'
    else:
        hr = src_pbh(fb, **a, **wa); same = all(np.array_equal(hb[k], hr[k]) for k in ('plus', 'cross'))
        if not same: sys.exit('ERROR: the injection source differs from the recovery source src_pbh at the injection point')
    noise = {i.name: i.frequency_domain_strain.copy() for i in ifos}
    pols = ifos.inject_signal(parameters=inj, waveform_generator=wg)[0]
    sig = {i.name: i.get_detector_response(pols, inj) for i in ifos}
    if not (all(np.array_equal(pols[k][band], hb[k]) and not np.any(pols[k][~band]) for k in ('plus', 'cross')) and
            all(np.array_equal(i.frequency_domain_strain, noise[i.name] + sig[i.name]) for i in ifos)):
        sys.exit('ERROR: the analysed data are not the noise plus the black-hole signal on the band')
    return dict(inj=inj, band=band, noise=noise, signal=sig, same_model=same)
def _walk_checks(inj, l_mb):
    case9 = None
    if DMARG or SKYFRAME:
        def _pr_cmp():
            pr = copy.deepcopy(priors); pr['phase'] = bilby.core.prior.Uniform(0, 2*np.pi, name='phase', boundary='periodic'); return pr
        mk = lambda **kw: bilby.gw.likelihood.RelativeBinningGravitationalWaveTransient(interferometers=ifos, waveform_generator=wfg, fiducial_parameters=dict(RB['fiducial']),
                                                                                         priors=_pr_cmp(), phase_marginalization=True, epsilon=RB['epsilon'], **kw)
        like0 = mk(); like0.parameters.update(inj); l_fast = l_mb; l_mb = float(like0.log_likelihood_ratio()); case9 = dict(l_fast_at_injection=l_fast, l_plain_at_injection=l_mb)
        if DMARG:
            pd = bilby.gw.prior.UniformSourceFrame(minimum=DMIN, maximum=DMAX, name='luminosity_distance', unit='Mpc'); dg = np.linspace(DMIN, DMAX, 4001); lg = []
            for dd in dg: like0.parameters.update(dict(inj, luminosity_distance=float(dd))); lg.append(float(like0.log_likelihood_ratio()))
            lg = np.array(lg); pw = np.array([pd.prob(x) for x in dg]); mx = lg.max(); l_int = float(mx + np.log(np.trapezoid(np.exp(lg - mx)*pw, dg)))
            like.parameters.update({k: v for k, v in inj.items() if k != 'luminosity_distance'}); l_dm = float(like.log_likelihood_ratio()); case9.update(l_dmarg=l_dm, l_direct_integral=l_int)
        if SKYFRAME:
            lsky = mk(reference_frame=SKYFRAME, time_reference='H1'); rng_s = np.random.default_rng(777); dmax_sky = 0.0
            for _ in range(20):
                q = dict(priors.sample()); q['luminosity_distance'] = float(inj['luminosity_distance']); q['phase'] = 0.0
                lsky.parameters.update(q); a = float(lsky.log_likelihood_ratio()); sk = lsky.get_sky_frame_parameters(q)
                q2 = {k: v for k, v in q.items() if k not in ('zenith', 'azimuth', 'H1_time')}; q2.update(ra=float(sk['ra']), dec=float(sk['dec']), geocent_time=float(sk['geocent_time']))
                like0.parameters.clear() if hasattr(like0.parameters, 'clear') else None; like0.parameters.update(q2); b2 = float(like0.log_likelihood_ratio()); dmax_sky = max(dmax_sky, abs(a - b2))
            case9.update(sky_frame_max_abs_diff_20_draws=dmax_sky)
            from scipy.stats import kstest
            D = priors.sample(20000); gt = np.empty(20000); ra_ = np.empty(20000); de_ = np.empty(20000)
            for j in range(20000):
                sk = lsky.get_sky_frame_parameters(dict(zenith=D['zenith'][j], azimuth=D['azimuth'][j], H1_time=D['H1_time'][j])); gt[j] = sk['geocent_time']; ra_[j] = sk['ra']; de_[j] = sk['dec']
            ks_t = float(kstest((gt - (TRIG - 0.1))/0.2, 'uniform').pvalue); ks_ra = float(kstest(ra_ % (2*np.pi)/(2*np.pi), 'uniform').pvalue); ks_de = float(kstest((np.sin(de_) + 1)/2, 'uniform').pvalue)
            out_t = float(max(0.0, (TRIG - 0.1) - gt.min(), gt.max() - (TRIG + 0.1)))
            case9.update(prior_geocent_time_ks_p=ks_t, prior_ra_ks_p=ks_ra, prior_sin_dec_ks_p=ks_de, prior_geocent_time_outside_s=out_t)
        print('NT SPEED-UP CHECKS: ' + json.dumps(case9), flush=True)
    return case9, l_mb

def _walk_bad(case9):
    bad = []
    if case9 and 'l_dmarg' in case9 and not abs(case9['l_dmarg'] - case9['l_direct_integral']) < 0.02: bad.append(': distance-marginalised ln L %.4f differs from the direct integral %.4f by 0.02 or more' % (case9['l_dmarg'], case9['l_direct_integral']))
    if case9 and 'sky_frame_max_abs_diff_20_draws' in case9 and not case9['sky_frame_max_abs_diff_20_draws'] < 1e-6: bad.append(': detector-frame ln L differs from the plain one by %.2e' % case9['sky_frame_max_abs_diff_20_draws'])
    if case9 and 'prior_geocent_time_ks_p' in case9 and not (min(case9['prior_geocent_time_ks_p'], case9['prior_ra_ks_p'], case9['prior_sin_dec_ks_p']) > 0.001 and case9['prior_geocent_time_outside_s'] < 1e-6):
        bad.append(': the detector-frame prior differs from the original (KS p %.2e %.2e %.2e, outside %.2e s)' % (case9['prior_geocent_time_ks_p'], case9['prior_ra_ks_p'], case9['prior_sin_dec_ks_p'], case9['prior_geocent_time_outside_s']))
    return bad

def nt_report():
    from scipy.special import i0e
    J = NT_INJ; inj = J['inj']; b = J['band']; T = float(DUR); names = [i.name for i in ifos]
    snr_b = {i.name: float(np.sqrt(i.optimal_snr_squared(J['signal'][i.name]).real)) for i in ifos}
    snr_l, nl = nt_snr_lal(inj); S = {i.name: i.power_spectral_density_array[b] for i in ifos}
    ip = lambda x, y, s: 4.0/T*np.sum(np.conj(x)*y/s)
    dh = complex(sum(ip(i.frequency_domain_strain[b], J['signal'][i.name][b], S[i.name]) for i in ifos))
    hh = float(sum(ip(J['signal'][i.name][b], J['signal'][i.name][b], S[i.name]).real for i in ifos)); nh = dh - hh
    l_nomarg = dh.real - hh/2; l_phase = float(np.log(i0e(abs(dh))) + abs(dh) - hh/2)
    l_mb = None
    if model != 'NS': like.parameters.update(inj); l_mb = float(like.log_likelihood_ratio())
    case9, l_mb = _walk_checks(inj, l_mb)
    net_b, net_l = float(np.sqrt(sum(v**2 for v in snr_b.values()))), float(np.sqrt(sum(v**2 for v in snr_l.values())))
    rel = max([abs(snr_b[d]/snr_l[d] - 1) for d in names] + [abs(net_b/net_l - 1)])
    share = {}
    for i in ifos:
        g = np.ones(int(round(T*FS)))
        for tc in GATES.get(i.name, []): g = gate(g, round(FS), tc)
        x = np.fft.irfft(np.where(b, J['signal'][i.name], 0)/np.sqrt(np.where(b, i.power_spectral_density_array, 1.0))); share[i.name] = float(1 - np.sum((g*x)**2)/np.sum(x**2))
    share_net = sum(share[d]*snr_b[d]**2 for d in names)/net_b**2
    dF = dT = None; p0 = NT['settings']['injection_parameters_file']
    if NT['sky'] == 'earthfixed' and inj['geocent_time'] != p0['geocent_time']:
        dF = max(abs(i.antenna_response(inj['ra'], inj['dec'], inj['geocent_time'], inj['psi'], m) - i.antenna_response(p0['ra'], p0['dec'], p0['geocent_time'], p0['psi'], m))
                 for i in ifos for m in ('plus', 'cross'))
        dT = max(abs(i.time_delay_from_geocenter(inj['ra'], inj['dec'], inj['geocent_time']) - i.time_delay_from_geocenter(p0['ra'], p0['dec'], p0['geocent_time'])) for i in ifos)
    radec = None
    if inj['ra'] != p0['ra']: s2, _ = nt_snr_lal(dict(inj, ra=p0['ra'])); radec = float(np.sqrt(sum(v**2 for v in s2.values())))
    fpn = {d: _nt_fp(J['noise'][d]) for d in names}; fpd = {i.name: _nt_fp(i.frequency_domain_strain) for i in ifos}
    print('NT INJECTION (%s, %s): optimal SNR bilby %s network %.6f | independent LAL/numpy %s network %.6f (%d bins) | max relative difference %.2e | source equal to '
          'src_pbh: %s' % (NT_MODE, NT['tag'], ' '.join('%s %.6f' % (d, snr_b[d]) for d in names), net_b, ' '.join('%s %.6f' % (d, snr_l[d]) for d in names), net_l, nl, rel,
          J['same_model']), flush=True)
    print('NT INJECTION SNR fingerprint %s (sha256 of the bilby SNRs %%.12e) | noise fingerprints %s | data fingerprints %s' % (hashlib.sha256(' '.join('%.12e' % snr_b[d]
          for d in names).encode()).hexdigest()[:16], ' '.join('%s %s' % (d, fpn[d]) for d in names), ' '.join('%s %s' % (d, fpd[d]) for d in names)), flush=True)
    print('NT LNL at the injection: ' + LIK + ' likelihood (phase marginalised) %s | full grid ln I0(|<d|h>|) - <h|h>/2 = %.4f | SNR^2/2 + Re<n|h> = %.4f + %.4f = %.4f (no phase '
          'marginalisation; Re<n|h> has standard deviation SNR = %.3f) | |<d|h>| %.4f, <h|h> %.4f (bilby SNR^2 %.4f) | fitted point in the params file: %s' % ('%.4f' % l_mb
          if l_mb is not None else 'not defined for the NS recovery model', l_phase, hh/2, nh.real, l_nomarg, np.sqrt(hh), abs(dh), hh, net_b**2, NT['file_lnl']), flush=True)
    print('NT GATES: share of the injected SNR^2 inside the gates %s, network %.5f (the injected signal is not gated; a real signal would be) | earthfixed check: '
          'max |dF| %s, max |d time delay| %s s | network SNR with ra unchanged (radec) %s' % (' '.join('%s %.5f' % (d, share[d]) for d in names), share_net,
          '%.2e' % dF if dF is not None else '-', '%.2e' % dT if dT is not None else '-', '%.4f' % radec if radec is not None else '-'), flush=True)
    bad = []
    if not rel < 1e-3: bad.append('bilby and independent optimal SNR differ by %.2e > 1e-3' % rel)
    if not abs(hh - net_b**2) <= 1e-9*hh: bad.append('<h|h> %.12g differs from bilby SNR^2 %.12g' % (hh, net_b**2))
    if l_mb is not None and not abs(l_mb - l_phase) < 0.05: bad.append(LIK + ' ln L %.4f differs from the full-grid value %.4f by more than 0.05' % (l_mb, l_phase))
    if NT_MODE == 'zero' and nh.real != 0.0: bad.append('zero mode: Re<n|h> = %r is not exactly 0' % nh.real)
    if case9 and 'l_dmarg' in case9 and not abs(case9['l_dmarg'] - case9['l_direct_integral']) < 0.02: bad.append(': distance-marginalised ln L %.4f differs from the direct integral %.4f by 0.02 or more' % (case9['l_dmarg'], case9['l_direct_integral']))
    if case9 and 'sky_frame_max_abs_diff_20_draws' in case9 and not case9['sky_frame_max_abs_diff_20_draws'] < 1e-6: bad.append(': detector-frame ln L differs from the plain one by %.2e' % case9['sky_frame_max_abs_diff_20_draws'])
    if case9 and 'prior_geocent_time_ks_p' in case9 and not (min(case9['prior_geocent_time_ks_p'], case9['prior_ra_ks_p'], case9['prior_sin_dec_ks_p']) > 0.001 and case9['prior_geocent_time_outside_s'] < 1e-6):
        bad.append(': the detector-frame prior differs from the original (KS p %.2e %.2e %.2e, outside %.2e s)' % (case9['prior_geocent_time_ks_p'], case9['prior_ra_ks_p'], case9['prior_sin_dec_ks_p'], case9['prior_geocent_time_outside_s']))
    if dF is not None and not (dF < 1e-9 and dT < 1e-9): bad.append('earthfixed: antenna patterns or time delays differ from the fitted point (%.2e, %.2e s)' % (dF, dT))
    if bad: sys.exit('ERROR: ' + '; '.join(bad))
    if TEST: print('TEST NT PASSED', flush=True)
    return dict(mode=NT_MODE, tag=NT['tag'], optimal_snr_bilby=snr_b, optimal_snr_network_bilby=net_b, optimal_snr_independent=snr_l, optimal_snr_network_independent=net_l,
                snr_fingerprint=hashlib.sha256(' '.join('%.12e' % snr_b[d] for d in names).encode()).hexdigest()[:16], noise_fingerprint=fpn, data_fingerprint=fpd,
                lnl_mb=l_mb, lnl_full_phase_marginalised=l_phase, lnl_no_phase_marginalisation=l_nomarg, half_snr2=hh/2, re_n_h=nh.real, abs_d_h=abs(dh),
                gate_share=share, gate_share_network=share_net, earthfixed_max_dF=dF, earthfixed_max_dtime=dT, network_snr_radec=radec, params_file_lnl=NT['file_lnl'])
def nt_sidecar():
    p = os.path.join(outdir, label + '_nt_injection.json')
    txt = json.dumps(dict(label=label, run_id=RUN_ID, noise_test=NT['noise_test'], noise_test_detail=NT['settings'], report=NT_REPORT), sort_keys=True, indent=1, allow_nan=False) + '\n'
    try:
        with open(p, 'x') as fh: fh.write(txt)
        print('NT sidecar written %s' % p, flush=True)
    except FileExistsError: print('NT sidecar %s exists (first start of this label); kept' % p, flush=True)
ifos = bilby.gw.detector.InterferometerList([])
for det in ('H1', 'L1', 'V1'):
    if NT_MODE in ('gauss', 'zero'): tt, xx, dt = nt_synth_series(det)
    else:
        tt, xx, dt = (nt_read_window(det, START - 64, START + DUR + 64) if NT_MODE == 'real' else
                      read_gwosc(os.path.join(raw, f'{det[0]}-{det}_GWOSC_O3b_4KHZ_R1-{T0}-4096.hdf5'), START - 64, START + DUR + 64))
        sos = butter(8, 15.0, btype='highpass', fs=1/dt, output='sos'); xx = sosfiltfilt(sos, xx)
        k = (tt >= START - dt/2) & (tt < START + DUR - dt/2); xx = xx[k]
    for tc in GATES.get(det, []): xx = gate(xx, round(1/dt), tc)
    if det in GATES: print('%s gated at t - START = %s s (half-width %.2f s, taper %.2f s): %d samples zeroed' % (det, GATES[det], GH, GT, int(np.sum(xx == 0))), flush=True)
    ifo = bilby.gw.detector.get_empty_interferometer(det); ifo.strain_data.roll_off = ROLLOFF
    ifo.strain_data.set_from_time_domain_strain(xx, sampling_frequency=round(1/dt), duration=DUR, start_time=START)
    P = np.loadtxt(os.path.join(work, f'{det}_offsource_psd.txt')); ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(frequency_array=P[:, 0], psd_array=P[:, 1])
    ifo.minimum_frequency = FLO; ifo.maximum_frequency = FMAX; ifos.append(ifo)
priors = bilby.gw.prior.BBHPriorDict(aligned_spin=True)
for k in ('mass_1', 'mass_2', 'chi_1', 'chi_2', 'geocent_time'): priors.pop(k, None)
priors['chirp_mass'] = bilby.gw.prior.UniformInComponentsChirpMass(minimum=MC_LO, maximum=MC_HI, name='chirp_mass')
priors['mass_ratio'] = bilby.gw.prior.UniformInComponentsMassRatio(minimum=QMIN, maximum=QMAX, name='mass_ratio')
for k in ('chi_1', 'chi_2'): priors[k] = bilby.gw.prior.AlignedSpin(a_prior=bilby.core.prior.Uniform(0, amax), name=k)
priors['luminosity_distance'] = bilby.gw.prior.UniformSourceFrame(minimum=DMIN, maximum=DMAX, name='luminosity_distance', unit='Mpc')
priors['geocent_time'] = bilby.core.prior.Uniform(TRIG - 0.1, TRIG + 0.1, name='geocent_time')
if model == 'NS': priors['eos_index'] = bilby.core.prior.Uniform(0, TAB.n(), name='eos_index')
if SKYFRAME:
    for k in ('ra', 'dec', 'geocent_time'): priors.pop(k, None)
    priors['zenith'] = bilby.core.prior.Sine(name='zenith'); priors['azimuth'] = bilby.core.prior.Uniform(0, 2*np.pi, name='azimuth', boundary='periodic')
    from bilby_cython.geometry import zenith_azimuth_to_theta_phi
    _ifl = bilby.gw.detector.InterferometerList(['H1', 'L1']); _dx = _ifl[0].vertex - _ifl[1].vertex
    def _unit(z, a): th, ph = zenith_azimuth_to_theta_phi(z, a, _dx); return np.array([np.sin(th)*np.cos(ph), np.sin(th)*np.sin(ph), np.cos(th)])
    _RT = np.column_stack([_unit(np.pi/2, 0.0), _unit(np.pi/2, np.pi/2), _unit(0.0, 0.0)])
    _VH1 = _RT.T @ np.asarray(_ifl[0].vertex) / 299792458.0
    def h1_delay(zenith, azimuth):
        return -(_VH1[0]*np.sin(zenith)*np.cos(azimuth) + _VH1[1]*np.sin(zenith)*np.sin(azimuth) + _VH1[2]*np.cos(zenith))
    def _h1_window(reference_params, zenith, azimuth):
        d = h1_delay(zenith, azimuth); return dict(minimum=reference_params['minimum'] + d, maximum=reference_params['maximum'] + d)
    priors['H1_time'] = bilby.core.prior.ConditionalUniform(condition_func=_h1_window, minimum=TRIG - 0.1, maximum=TRIG + 0.1, name='H1_time')
def ns_constraint_conversion(sample):
    out = bilby.gw.prior.BBHPriorDict.default_conversion_function(priors, sample)
    if 'eos_index' in out:
        arr = [np.atleast_1d(out[k]) for k in ('eos_index', 'mass_1', 'mass_2', 'luminosity_distance')]
        v = np.array([float(all(np.isfinite(ns_lambdas(e, a, b, dl)[3:]))) for e, a, b, dl in zip(*np.broadcast_arrays(*arr))])
        out['eos_valid'] = v if np.ndim(out['eos_index']) else float(v[0])
    return out
if model == 'NS':
    priors.conversion_function = ns_constraint_conversion; priors['eos_valid'] = bilby.core.prior.Constraint(minimum=0.5, maximum=1.5, name='eos_valid')
_GUARD = [0]; _ISCO_TAPER = [True]
def src_pbh(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, **kw):
    return src(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, eos_index=None, **kw)
def src(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, eos_index=None, **kw):
    kw = dict(kw); fq = np.asarray(kw.get('frequencies', frequency_array)); fc = None; l1 = l2 = 0.0
    if model == 'NS':
        z, s1, s2, l1, l2 = ns_lambdas(eos_index, mass_1, mass_2, luminosity_distance)
        if not (np.isfinite(l1) and np.isfinite(l2)):
            _GUARD[0] += 1
            if _GUARD[0] <= 3: print('WARNING guard: NS waveform asked outside the EOS row range (eos_index %s, m_src %.4f %.4f): zero waveform (count %d)'
                                     % (eos_index, s1, s2, _GUARD[0]), flush=True)
            return {k: np.zeros(len(fq), complex) for k in ('plus', 'cross')}
        r = TAB.rows[int(np.clip(np.floor(eos_index), 0, TAB.n() - 1))]; R1 = float(np.interp(s1, TAB.M, Rtab[r])); R2 = float(np.interp(s2, TAB.M, Rtab[r]))
        hi, lo = (s1, s2) if s1 >= s2 else (s2, s1); Rh, Rl = (R1, R2) if s1 >= s2 else (R2, R1); fc = f_contact_or_rl(hi, lo, Rh, Rl)/(1 + z)
    elif _ISCO_TAPER[0]: fc = f_isco(mass_1 + mass_2)
    kw['dQuadMon1'] = dquadmon(l1, KAPPA1); kw['dQuadMon2'] = dquadmon(l2, KAPPA1)
    h = bilby.gw.source.binary_neutron_star_frequency_sequence(frequency_array, mass_1=mass_1, mass_2=mass_2, luminosity_distance=luminosity_distance, a_1=a_1, tilt_1=tilt_1,
            phi_12=phi_12, a_2=a_2, tilt_2=tilt_2, phi_jl=phi_jl, lambda_1=l1, lambda_2=l2, theta_jn=theta_jn, phase=phase, **kw)
    if fc is not None:
        W = 0.5*(1 - np.tanh((fq - fc)/(0.02*fc)))
        for k in h: h[k] = h[k]*W
    return h
def src_pbh_relbin(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, **kw):
    kw = dict(kw); fid = kw.pop('fiducial', 0); edges = kw.pop('frequency_bin_edges', None)
    if fid == 1:
        m = (frequency_array >= FLO) & (frequency_array <= FMAX); fb = frequency_array[m]
        h = src_pbh(fb, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, **dict(kw, frequencies=fb)); out = {}
        for k in h: out[k] = np.zeros(len(frequency_array), complex); out[k][m] = h[k]
        return out
    return src_pbh(edges, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, **dict(kw, frequencies=edges))
def eos_valid_fraction(n):
    s = priors.sample_subset(keys=[k for k in priors if not isinstance(priors[k], (bilby.core.prior.Constraint, float, bilby.core.prior.DeltaFunction))], size=n)
    v = np.asarray(ns_constraint_conversion(s)['eos_valid']); f = float(v.mean()); return f, (float(np.sqrt((1 - f)/(n*f))) if f > 0 else np.inf), v
FN = int(os.environ.get('SSM_FNORM_N', 200000))
bilby.core.utils.random.seed(SEED)
wfg = bilby.gw.waveform_generator.WaveformGenerator(duration=DUR, sampling_frequency=FS, start_time=START, frequency_domain_source_model=(src if model == 'NS' else (src_pbh_relbin if RB else src_pbh)),
        parameter_conversion=lambda p: bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters(dict(p)), waveform_arguments=dict(waveform_approximant='TaylorF2', reference_frequency=FLO))
NT_INJ = nt_inject() if NT else None
if DMARG: os.makedirs(outdir, exist_ok=True)
like = (bilby.gw.likelihood.MBGravitationalWaveTransient(interferometers=ifos, waveform_generator=wfg, reference_chirp_mass=MC_LO, priors=priors, phase_marginalization=True) if not RB else
        bilby.gw.likelihood.RelativeBinningGravitationalWaveTransient(interferometers=ifos, waveform_generator=wfg, fiducial_parameters=RB['fiducial'], priors=priors,
                                                                      phase_marginalization=True, epsilon=RB['epsilon'],
                                                                      **(dict(distance_marginalization=True, distance_marginalization_lookup_table=os.path.join(outdir, '.dmarg_lookup.npz')) if DMARG else {}),
                                                                      **(dict(reference_frame=SKYFRAME, time_reference='H1') if SKYFRAME else {})))
if RB: like.parameters.update(RB['fiducial']); print('LIKELIHOOD RB set up: %d bins on [%.4f, %.4f] Hz, epsilon %g, chi %g; ln L ratio at the fiducial point %.4f' % (like.number_of_bins, like.bin_freqs[0], like.bin_freqs[-1], like.epsilon, like.chi, like.log_likelihood_ratio()), flush=True)
if not all(abs(i.strain_data.roll_off - ROLLOFF) < 1e-12 and abs(i.strain_data.alpha - 2*ROLLOFF/DUR) < 1e-15 for i in ifos): sys.exit('ERROR: roll-off not applied')
print('ROLL-OFF: ' + ', '.join('%s %.3f s (Tukey alpha %.4e, window factor %.6f)' % (i.name, i.strain_data.roll_off, i.strain_data.alpha, i.strain_data.window_factor)
      for i in ifos), flush=True)
NT_REPORT = nt_report() if NT else None
if (DMARG or SKYFRAME) and not NT:
    like.parameters.update(dict(RB['fiducial'])); _l0 = float(like.log_likelihood_ratio()); V9_EVENT, _ = _walk_checks(dict(RB['fiducial']), _l0); _b = _walk_bad(V9_EVENT)
    if _b: sys.exit('ERROR: speed-up checks on the event data failed: ' + '; '.join(_b))
    print('EVENT SPEED-UP CHECKS PASSED', flush=True)
LIKE_RUN = like; FL_CHECK = None
if FASTLIKE:
    if _FL_DIR not in sys.path: sys.path.insert(0, _FL_DIR)
    import fastlike as _FL, fastlike_check as _FC
    _bad = [m.__file__ for m, f in ((_FL, 'fastlike.py'), (_FC, 'fastlike_check.py')) if os.path.realpath(m.__file__) != os.path.realpath(os.path.join(_FL_DIR, f))]
    if _bad: sys.exit('ERROR: fast-likelihood modules imported from %s, not from the code folder %s' % (_bad, _FL_DIR))
    _t = time.time(); LIKE_RUN = _FL.FastRelativeBinningLikelihood(like)
    _pts, _info = _FC.startup_points(like, priors, dict(RB['fiducial']), n_prior=150, n_near=50, seed=int(RUN_ID[:8], 16))
    FL_CHECK = _FC.startup_check(LIKE_RUN, _pts, tol=1e-9)
    FL_CHECK.update(seconds=time.time() - _t, frame_round_trip_error=_info['frame_round_trip_error'], loops=dict(LIKE_RUN.loops), loop_note=LIKE_RUN.loop_note,
                    fastlike_sha256=_ID_INPUTS['fastlike_sha256'])
    print('FASTLIKE start-up check %s: %d points (150 from the prior transform, 50 around the fiducial point), largest |ln L fast - ln L bilby| %.3e, '
          'bit-identical %d/%d, non-finite mismatches %d, waveforms bit-identical %d/%d, ln L range %s, compiled loops %s, %.1f s' % ('PASSED' if FL_CHECK['pass'] else 'FAILED',
          FL_CHECK['n'], FL_CHECK['max_abs_diff'], FL_CHECK['n_bit_identical'], FL_CHECK['n'], FL_CHECK['n_nonfinite_mismatch'],
          FL_CHECK['waveform_checked'] - FL_CHECK['waveform_not_bit_identical'], FL_CHECK['waveform_checked'], FL_CHECK['lnL_range'], FL_CHECK['loops'], FL_CHECK['seconds']), flush=True)
    if not FL_CHECK['pass']:
        sys.exit('ERROR: the fast likelihood is not equal to bilby\'s (start-up check %s); not sampling' % json.dumps({k: FL_CHECK[k] for k in ('max_abs_diff',
                 'n_nonfinite_mismatch', 'waveform_not_bit_identical', 'worst')}, default=float))
if TEST:
    s = priors.sample(); like.parameters.update(s); v = like.log_likelihood_ratio(); t0 = time.time()
    for _ in range(20): like.parameters.update(priors.sample()); like.log_likelihood_ratio()
    print('test lnL ratio at a prior draw %.3f, %.4f s per call (20 calls)' % (v, (time.time() - t0)/20))
    print('TEST draw: ' + ', '.join('%s=%.5g' % (k, s[k]) for k in sorted(s)), flush=True)
    zr = np.random.default_rng(12345).uniform(DMIN, DMAX, 200); zd = np.atleast_1d(bilby.gw.conversion.luminosity_distance_to_redshift(zr))
    zerr = float(np.max(np.abs(np.array([z_of_dl(x) for x in zr]) - zd))); zedge = all(np.isfinite(z_of_dl(x)) for x in (DMIN, DMAX)); zout = []
    for x in (DMIN*(1 - 1e-9), DMAX*(1 + 1e-9), float('nan')):
        try: z_of_dl(x); zout.append(False)
        except ValueError: zout.append(True)
    print('TEST distance table z(d_L): %d nodes on [%g, %g] Mpc (spacing %.5f Mpc); max |interpolated - direct| at 200 random d_L = %.2e; edges finite: %s; '
          'd_L just below/above the table and NaN raise: %s' % (len(_DL), _DL[0], _DL[-1], _DL[1] - _DL[0], zerr, zedge, zout), flush=True)
    if not (zerr < 1e-8 and zedge and all(zout) and _DL[1] - _DL[0] <= 0.1 + 1e-12): raise SystemExit('TEST distance table FAILED')
    print('TEST distance table PASSED', flush=True)
    rid = hashlib.sha256(_canon(json.loads(CFG_TEXT)['identity']).encode()).hexdigest()[:12]
    print('TEST run identity identity: run ID %s, recomputed from the config text %s, label ends with it: %s; config file %s' % (RUN_ID, rid, label.endswith('_id' + RUN_ID), CFG_PATH), flush=True)
    if not (rid == RUN_ID and label.endswith('_id' + RUN_ID)): raise SystemExit('TEST run identity FAILED')
    print('TEST run identity PASSED', flush=True)
    if model == 'NS':
        d = priors.sample(5000); vd = np.asarray(ns_constraint_conversion(d)['eos_valid'])
        bad = priors.sample_subset(keys=['eos_index', 'chirp_mass', 'mass_ratio', 'luminosity_distance'], size=20000)
        cv = np.asarray(ns_constraint_conversion(bad)['eos_valid']); j0 = int(np.argmin(cv)); j1 = int(np.argmax(cv))
        p0 = dict(s, **{k: float(bad[k][j0]) for k in bad}); p1 = dict(s, **{k: float(bad[k][j1]) for k in bad})
        e0, e1 = float(priors.evaluate_constraints({k: p0[k] for k in s})), float(priors.evaluate_constraints({k: p1[k] for k in s}))
        lp0, lp1 = priors.ln_prob({k: p0[k] for k in s}), priors.ln_prob({k: p1[k] for k in s})
        z0, s10, s20, l10, l20 = ns_lambdas(p0['eos_index'], *bilby.gw.conversion.chirp_mass_and_mass_ratio_to_component_masses(p0['chirp_mass'], p0['mass_ratio']), p0['luminosity_distance'])
        rr = TAB.rows[int(np.floor(p0['eos_index']))]
        print('TEST EOS constraint constraint: %d constrained draws, eos_valid all 1: %s | unconstrained valid fraction %.4f (20000 draws; %d excluded) | excluded point: m_src %.4f %.4f, row range %.4f-%.4f, '
              'evaluate_constraints %.0f, ln_prob %s | allowed point: evaluate_constraints %.0f, ln_prob %.3f | guard count %d'
              % (len(vd), bool(np.all(vd == 1)), cv.mean(), int(np.sum(cv == 0)), s10, s20, TAB.mlow[rr], TAB.mmax[rr], e0, lp0, e1, lp1, _GUARD[0]), flush=True)
        bnf = 1.0/priors.normalize_constraint_factor(tuple(s.keys())); bilby.core.utils.random.seed(SEED + 1); FNORM, FNORM_ERR, _ = eos_valid_fraction(FN)
        print('TEST EOS constraint constraint check: allowed fraction f of the unconstrained prior, this script (Monte Carlo, N = %d) = %.5f +- %.5f; bilby normalize_constraint_factor '
              '-> f = %.5f (a check of the constraint only: bilby ln Z is already normalised to the constrained prior)' % (FN, FNORM, FNORM*FNORM_ERR, bnf), flush=True)
        if not (np.all(vd == 1) and e0 == 0 and e1 == 1 and not np.isfinite(lp0) and np.isfinite(lp1) and _GUARD[0] == 0 and abs(bnf - FNORM) < 0.01): raise SystemExit('TEST EOS constraint FAILED')
        print('TEST EOS constraint PASSED', flush=True)
    else:
        eta = 0.125/1.125**2; mmax = MC_HI*eta**(-0.6); fi = f_isco(mmax); w = 0.5*(1 - np.tanh((FMAX - fi)/(0.02*fi)))
        dd = []
        for _ in range(10):
            p = priors.sample(); like.parameters.update(p); wfg._cache['parameters'] = None; a1 = like.log_likelihood_ratio()
            _ISCO_TAPER[0] = False; wfg._cache['parameters'] = None; like.parameters.update(p); a0 = like.log_likelihood_ratio(); _ISCO_TAPER[0] = True; wfg._cache['parameters'] = None; dd.append(a1 - a0)
        fpc = np.arange(1000.0, 2000.0, 0.5); hpc = src_pbh(fpc, 3.0, 0.4, 100., 0., 0., 0., 0., 0., 0., 0., 0., frequencies=fpc, waveform_approximant='TaylorF2', reference_frequency=FLO)['plus']
        fpi = f_isco(3.4); rpc = float(np.max(np.abs(hpc[fpc > 1.1*fpi]))/np.abs(hpc[np.searchsorted(fpc, 0.9*fpi)]))
        print('TEST ISCO taper ISCO: largest detector-frame total mass %.4f Msun -> smallest f_ISCO %.1f Hz; 1 - taper weight at FMAX %g Hz = %.3e; max |lnL(taper) - lnL(no taper)| over 10 draws = %.3e'
              ' | control 3.0+0.4 Msun: f_ISCO %.1f Hz, max |h(f > 1.1 f_ISCO)|/|h(0.9 f_ISCO)| = %.2e' % (mmax, fi, FMAX, 1 - w, float(np.max(np.abs(dd))), fpi, rpc), flush=True)
        if not (float(np.max(np.abs(dd))) < 1e-6 and rpc < 1e-2): raise SystemExit('TEST ISCO taper FAILED')
        print('TEST ISCO taper PASSED', flush=True)
    sys.exit(0)
config_check(True)
if NT: nt_sidecar()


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
install(outdir)
bilby.core.utils.random.seed(SEED)
res = bilby.run_sampler(likelihood=LIKE_RUN, priors=priors, sampler='dynesty', nlive=nlive, npool=npool, outdir=outdir, label=label, sample='acceptance-walk', naccept=60, maxmcmc=MAXMCMC,
                        check_point_delta_t=900, resume=True, seed=SEED)
_EVNOTE = ('bilby ln Z, its error and ln BF(signal/noise), quoted as they are' + ('; for NS the eos_valid-constrained prior is already normalised to unit mass in this ln Z '
           '(no ln f correction)' if model == 'NS' else ''))
print('RESULT %s: ln Z = %.3f +- %.3f, ln BF(signal/noise) = %.3f (%s)' % (label, res.log_evidence, res.log_evidence_err, res.log_bayes_factor, _EVNOTE), flush=True)
def _walk_record_inline(outdir, label, maxmcmc=None):
    out = dict(available=False)
    try:
        import dill
        f = os.path.join(outdir, label + '_resume.pickle')
        if not os.path.isfile(f): out['error'] = 'no saved state'; return out
        with open(f, 'rb') as fh: st = dill.load(fh)
        S = st[0] if isinstance(st, tuple) else st
        D = S.saved_run.D if hasattr(S.saved_run, 'D') else S.saved_run
        acc = np.asarray(D['scale'], float); nc = np.asarray(D['nc'], float); n = len(acc)
        isamp = getattr(S, 'internal_sampler', None)
        walks_now = float(getattr(isamp, 'walks', float('nan'))) if isamp is not None else float('nan')
        walk_phase = np.where(nc > 1)[0]; first = int(walk_phase[0]) if len(walk_phase) else n
        late = acc[first + (n - first)//2:] if n > first else acc[first:]
        out.update(available=True, iterations=n, first_walk_iteration=first, final_adaptive_walk_length=walks_now, walk_limit=maxmcmc,
                   walk_limit_reached_at_end=(bool(walks_now >= maxmcmc) if maxmcmc else None),
                   accepted_steps_median_second_half=float(np.median(late)) if len(late) else None,
                   accepted_steps_p10_second_half=float(np.percentile(late, 10)) if len(late) else None,
                   share_walk_points_with_zero_accepted=float(np.mean(acc[first:] == 0)) if n > first else None,
                   likelihood_calls_median_second_half=float(np.median(nc[first + (n - first)//2:])) if n > first else None)
        np.savez_compressed(os.path.join(outdir, label + '_walk_record.npz'), accepted=acc.astype(np.int32), likelihood_calls=nc.astype(np.int64))
    except Exception as e:
        out['error'] = repr(e)[:300]
    return out


try:
    _wr = _walk_record_inline
    _WALK = _wr(outdir, label, maxmcmc=MAXMCMC)
except Exception as _e:
    _WALK = dict(available=False, error=repr(_e)[:300])
print('WALK RECORD %s: %s' % (label, json.dumps(_WALK)), flush=True)
_ATT = summary(outdir, 500000); _GATE = gate(_ATT, _WALK.get('final_adaptive_walk_length') if isinstance(_WALK, dict) else None)
print('WALK ATTEMPTS %s: %s | WALK GATE %s' % (label, json.dumps(_ATT), json.dumps(_GATE)), flush=True)
_js = os.path.join(outdir, label + '_summary.json')
if os.path.exists(_js): _js = _js.replace('.json', time.strftime('_%Y%m%dT%H%M%S.json'))
with open(_js, 'x') as fh:
    json.dump(dict(label=label, run_id=RUN_ID, repeat_key=REPEAT_KEY, config_file=os.path.basename(CFG_PATH), seed=SEED, model=model, fmax=FMAX, chi_bound=amax, kappa1=KAPPA1,
                   table=TABLE, gates=os.environ.get('SSM_GATES', ''), dmin=DMIN, dmax=DMAX, rolloff=ROLLOFF, ln_Z_bilby=res.log_evidence, ln_Z_err=res.log_evidence_err,
                   ln_BF_bilby=res.log_bayes_factor, ln_Z_noise_bilby=res.log_noise_evidence, evidence_note=_EVNOTE, guard_count=_GUARD[0], selftest_kappa1=_ST, walk_record=_WALK, walk_attempts=_ATT, walk_gate=_GATE,
                   **({'fast_likelihood': FL_CHECK} if FASTLIKE else {})), fh, indent=1)
