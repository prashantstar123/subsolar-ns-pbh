"""Analysis of the real event SSM200308: neutron-star and black-hole models fitted to the public O3b strain data.

The program reads the GWOSC 4-kHz strain of H1, L1 and Virgo, applies a 15-Hz high-pass filter (8th-order
Butterworth, zero phase), can gate glitches (inverse Tukey gates listed in SSM_GATES) and analyses the 1024-s segment
that ends 2 s after the trigger with bilby's multibanded likelihood (phase marginalised, distance sampled, whole sky)
and the dynesty nested sampler (acceptance walk with 60 accepted steps, longest walk 500000 proposals). The mass
priors are uniform in the component masses. The calibration uncertainty of each detector is fitted: a 10-node cubic
spline whose node priors come from the public calibration envelopes of LIGO and Virgo (folder SSM_CAL_DIR).
Models:
  NS      tides from the equation-of-state table (sampled), spin-induced quadrupole, cut-off where the stars touch or
          the lighter one fills its Roche lobe, aligned spins up to SSM_CHI_NS (default 0.7); SSM_KAPPA1=1: no
          spin-induced quadrupole
  PBH     black hole, spins up to SSM_CHI_PBH (default 0.9), cut-off at the innermost stable circular orbit
  PBHlow  black hole, spins up to 0.05
These runs give the SSM200308 verdicts (ssm_decide.py). The noise spectra are made by make_psd.py.
Usage: python ssm200308_pe.py RAWDIR PSDDIR OUTDIR MODEL NLIVE NPOOL [TABLE] [test|id]
  '-' for RAWDIR, PSDDIR, OUTDIR or TABLE means: take it from SSM_DATA_DIR, SSM_PSD_DIR, SSM_OUTDIR or SSM_TABLE.
  PSDDIR holds <DET>_offsource_psd.txt of H1, L1 and V1; TABLE is tables/lambda_table_nucleonic_stdcrust.npz (NS runs).
Environment: SSM_SEED (sampler seed; default derived from the settings), SSM_GATES (for example
'H1:514.0;L1:174.0,632.7', gate centres in s after the segment start; SSM_GATE_HALF 1 s, SSM_GATE_TAPER 0.5 s),
SSM_DMIN and SSM_DMAX (distance prior, default 5-300 Mpc), SSM_MC_LO and SSM_MC_HI (chirp-mass prior), SSM_FLO and
SSM_FMAX (default 25 and 1600 Hz), SSM_ROLLOFF (default 0.4 s), SSM_T0, SSM_TRIG and SSM_DUR (start of the data file,
trigger time, segment length), SSM_CODE_DIR (folder of eos_indexed.py), SSM_CAL_DIR, SSM_CHI_NS, SSM_CHI_PBH,
SSM_KAPPA1, and SSM_FNORM_N (test mode only).
Outputs in OUTDIR: <label>_config.json (settings, input checksums and software versions; a run is never resumed with
another configuration), the bilby result, a summary JSON with ln Z and the walk test, and the record of every walk
attempt (walk_attempts_<process id>.bin and <label>_walk_record.npz). Mode 'test' runs the start-up checks without
sampling; 'id' prints the run identity and stops.
"""
import sys, os, numpy as np, bilby, lalsimulation as ls
import h5py
import hashlib, json, time, lal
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
_CALDIR = os.environ.get('SSM_CAL_DIR', '') or (_G + 'calibration')
CAL_FILES = dict(H1=os.path.join(_CALDIR, 'extract_ligo/H1/2020-07-31_O3_LHO_GPSTime_1267727272_C01_RelativeResponseUncertainty_FinalResults.txt'),
                 L1=os.path.join(_CALDIR, 'extract_ligo/L1/2020-07-23_O3_LLO_GPSTime_1267725140_C01_RelativeResponseUncertainty_FinalResults.txt'),
                 V1=os.path.join(_CALDIR, 'extract_virgo/V1/V_O3b_calibrationUncertaintyEnvelope_magnitude5percent_phase35milliradians10microseconds.txt'))
CAL_CONV = dict(H1='data', L1='data', V1='template'); CAL_NODES, CAL_FMIN = 10, 25.0
for _d, _f in CAL_FILES.items():
    if not os.path.isfile(_f): sys.exit('ERROR: calibration envelope of %s not found: %s' % (_d, _f))
_ID_SETTINGS = dict(model=model, spin_bound=amax, kappa1=(KAPPA1 if model == 'NS' else None), dquadmon_kappa1=(DQ_KAPPA1 if model == 'NS' and KAPPA1 else None),
    fmax=FMAX, flo=FLO, fs=FS, dur=DUR, t0=T0, trig=TRIG, start=START, mc_lo=MC_LO, mc_hi=MC_HI, q_min=QMIN, q_max=QMAX, dmin=DMIN, dmax=DMAX,
    z_table=dict(cosmology='Planck15', nodes=_NDL, method='bilby luminosity_distance_to_redshift at the nodes, linear interpolation, error outside'),
    gates=({k: GATES[k] for k in GATES} if GATES else None), gate_half_width=(GH if GATES else None), gate_taper=(GT if GATES else None),
    gate_shape=('inverse Tukey: zero within the half-width, cosine taper over the taper width' if GATES else None), rolloff=ROLLOFF,
    highpass='Butterworth order 8, 15 Hz, sosfiltfilt', bilby_incorrect_psd_normalization=os.environ.get('BILBY_INCORRECT_PSD_NORMALIZATION', ''),
    likelihood='MBGravitationalWaveTransient, phase marginalised, reference_chirp_mass = mc_lo, distance sampled (UniformSourceFrame, Planck15)',
    time_prior='trig +- 0.1 s', mass_prior='UniformInComponentsChirpMass, UniformInComponentsMassRatio', spin_prior='AlignedSpin, a uniform on [0, spin_bound]',
    calibration=dict(model='bilby CubicSpline, sampled; factor by the exact precomputed linear map of FastCubicSpline', nodes=CAL_NODES, fmin=CAL_FMIN, fmax=FMAX, prior='CalibrationPriorDict.from_envelope_file', correction_type=CAL_CONV, boundary='none'),
    isco_taper=(model != 'NS'), sampler='dynesty', sample='acceptance-walk', naccept=60, maxmcmc=500000, nlive=nlive, npool=npool, check_point_delta_t=900, check_point_plot=False, seed=None); MAXMCMC_WALK = 500000
SEED_ENV = os.environ.get('SSM_SEED', '')
SEED = int(SEED_ENV) if SEED_ENV else int(hashlib.sha256(_canon(dict(_ID_SETTINGS, seed=None, npool=None)).encode()).hexdigest()[:8], 16) % (2**31 - 1)
_ID_SETTINGS['seed'] = SEED
_ID_INPUTS = dict(code_sha256=_sha256(os.path.abspath(__file__)), eos_indexed_sha256=(_sha256(EI.__file__) if model == 'NS' else None),
    table_sha256=(_sha256(TABLE) if model == 'NS' else None), psd_sha256={det: _sha256(os.path.join(work, f'{det}_offsource_psd.txt')) for det in ('H1', 'L1', 'V1')},
    strain_sha256={det: _sha256(os.path.join(raw, f'{det[0]}-{det}_GWOSC_O3b_4KHZ_R1-{T0}-4096.hdf5')) for det in ('H1', 'L1', 'V1')},
    calibration_envelope_sha256={det: _sha256(f) for det, f in CAL_FILES.items()})
_ID_VERSIONS = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__, h5py=h5py.__version__, astropy=astropy.__version__,
    bilby=bilby.__version__, dynesty=dynesty.__version__, lal=lal.__version__, lalsimulation=ls.__version__)
IDENTITY = dict(schema='ssm200308 calibrated run identity 1', settings=_ID_SETTINGS, inputs=_ID_INPUTS, versions=_ID_VERSIONS)
RUN_ID = hashlib.sha256(_canon(IDENTITY).encode()).hexdigest()[:12]
REPEAT_KEY = hashlib.sha256(_canon(dict(IDENTITY, settings=dict(_ID_SETTINGS, seed=None, npool=None))).encode()).hexdigest()[:12]
_GTAG = ('_gated' + hashlib.sha256(('%s|%g|%g' % (os.environ.get('SSM_GATES', ''), GH, GT)).encode()).hexdigest()[:6]) if GATES else ''
label = (f'ssm_main_NS_chi{CHI_NS:g}_' + ('kappa1_' if KAPPA1 else 'loveq_') + os.path.basename(TABLE).replace('lambda_table_', '').replace('.npz', '') if model == 'NS'
         else f'ssm_main_{model}_chi{amax:g}_isco') + f'_fmax{FMAX:g}_mUIC_dl{DMIN:g}-{DMAX:g}' + _GTAG + '_calS10' + '_seed%d_nl%d_id%s' % (SEED, nlive, RUN_ID)
print('LABEL %s | SEED %d (%s) | FMAX %g Hz | CHI bound %g | d_L %g-%g Mpc | roll-off %g s | table %s' % (label, SEED, 'SSM_SEED' if SEED_ENV else
      'sha256 of the settings', FMAX, amax, DMIN, DMAX, ROLLOFF, TABLE if model == 'NS' else 'not used'), flush=True)
print('RUN_ID %s | repeat_key %s | identity %s' % (RUN_ID, REPEAT_KEY, _canon(IDENTITY)), flush=True)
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
class FastCubicSpline(bilby.gw.detector.calibration.CubicSpline):
    def _matrix(self, f):
        c = getattr(self, '_spline_cache', None)
        if c is not None and c[0].shape == f.shape and np.array_equal(c[0], f): return c[1]
        l = (np.log10(f) - self.log_spline_points[0]) / self.delta_log_spline_points
        prev = np.clip(np.floor(l).astype(int), a_min=0, a_max=self.n_points - 2); b = l - prev; a = 1 - b; cc = (a**3 - a) / 6; d = (b**3 - b) / 6
        E = np.eye(self.n_points); C = self.nodes_to_spline_coefficients
        M = a[:, None] * E[prev] + b[:, None] * E[prev + 1] + cc[:, None] * (E[prev] @ C) + d[:, None] * (E[prev + 1] @ C)
        self._spline_cache = (np.array(f, copy=True), M); return M
    def get_calibration_factor(self, frequency_array, **params):
        f = np.asarray(frequency_array)
        if f.ndim != 1: raise ValueError('FastCubicSpline: the frequency array must be one-dimensional, got shape %s' % (f.shape,))
        M = self._matrix(f); self.set_calibration_parameters(**params)
        A = np.array([self.params['amplitude_%d' % i] for i in range(self.n_points)]); P = np.array([self.params['phase_%d' % i] for i in range(self.n_points)])
        da, dp = M @ A, M @ P
        return (1 + da) * (2 + 1j * dp) / (2 - 1j * dp)
ifos = bilby.gw.detector.InterferometerList([])
for det in ('H1', 'L1', 'V1'):
    tt, xx, dt = read_gwosc(os.path.join(raw, f'{det[0]}-{det}_GWOSC_O3b_4KHZ_R1-{T0}-4096.hdf5'), START - 64, START + DUR + 64)
    sos = butter(8, 15.0, btype='highpass', fs=1/dt, output='sos'); xx = sosfiltfilt(sos, xx)
    k = (tt >= START - dt/2) & (tt < START + DUR - dt/2); xx = xx[k]
    for tc in GATES.get(det, []): xx = gate(xx, round(1/dt), tc)
    if det in GATES: print('%s gated at t - START = %s s (half-width %.2f s, taper %.2f s): %d samples zeroed' % (det, GATES[det], GH, GT, int(np.sum(xx == 0))), flush=True)
    ifo = bilby.gw.detector.get_empty_interferometer(det); ifo.strain_data.roll_off = ROLLOFF
    ifo.strain_data.set_from_time_domain_strain(xx, sampling_frequency=round(1/dt), duration=DUR, start_time=START)
    P = np.loadtxt(os.path.join(work, f'{det}_offsource_psd.txt')); ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(frequency_array=P[:, 0], psd_array=P[:, 1])
    ifo.minimum_frequency = FLO; ifo.maximum_frequency = FMAX; ifos.append(ifo)
    ifo.calibration_model = FastCubicSpline(prefix='recalib_%s_' % det, minimum_frequency=CAL_FMIN, maximum_frequency=FMAX, n_points=CAL_NODES)
priors = bilby.gw.prior.BBHPriorDict(aligned_spin=True)
for k in ('mass_1', 'mass_2', 'chi_1', 'chi_2', 'geocent_time'): priors.pop(k, None)
priors['chirp_mass'] = bilby.gw.prior.UniformInComponentsChirpMass(minimum=MC_LO, maximum=MC_HI, name='chirp_mass')
priors['mass_ratio'] = bilby.gw.prior.UniformInComponentsMassRatio(minimum=QMIN, maximum=QMAX, name='mass_ratio')
for k in ('chi_1', 'chi_2'): priors[k] = bilby.gw.prior.AlignedSpin(a_prior=bilby.core.prior.Uniform(0, amax), name=k)
priors['luminosity_distance'] = bilby.gw.prior.UniformSourceFrame(minimum=DMIN, maximum=DMAX, name='luminosity_distance', unit='Mpc')
priors['geocent_time'] = bilby.core.prior.Uniform(TRIG - 0.1, TRIG + 0.1, name='geocent_time')
if model == 'NS': priors['eos_index'] = bilby.core.prior.Uniform(0, TAB.n(), name='eos_index')
for det in ('H1', 'L1', 'V1'):
    priors.update(bilby.gw.prior.CalibrationPriorDict.from_envelope_file(CAL_FILES[det], CAL_FMIN, FMAX, CAL_NODES, det, correction_type=CAL_CONV[det], boundary=None))
priors._resolve_conditions()
_REFL = [k for k, v in priors.items() if getattr(v, 'boundary', None) == 'reflective']
if _REFL: raise SystemExit('ERROR: priors with a reflective boundary: %s' % _REFL[:6])
print('CALIBRATION: sampled cubic spline (exact precomputed factor), Gaussian node priors without boundary, longest walk 500000, %d nodes %g-%g Hz per detector, %d free node parameters; envelopes %s; correction types %s' % (CAL_NODES, CAL_FMIN, FMAX,
      sum(1 for k, v in priors.items() if k.startswith('recalib_') and not isinstance(v, bilby.core.prior.DeltaFunction)), CAL_FILES, CAL_CONV), flush=True)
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
def eos_valid_fraction(n):
    s = priors.sample_subset(keys=[k for k in priors if not isinstance(priors[k], (bilby.core.prior.Constraint, float, bilby.core.prior.DeltaFunction))], size=n)
    v = np.asarray(ns_constraint_conversion(s)['eos_valid']); f = float(v.mean()); return f, (float(np.sqrt((1 - f)/(n*f))) if f > 0 else np.inf), v
FN = int(os.environ.get('SSM_FNORM_N', 200000))
bilby.core.utils.random.seed(SEED)
wfg = bilby.gw.waveform_generator.WaveformGenerator(duration=DUR, sampling_frequency=FS, start_time=START, frequency_domain_source_model=(src if model == 'NS' else src_pbh),
        parameter_conversion=lambda p: bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters(dict(p)), waveform_arguments=dict(waveform_approximant='TaylorF2', reference_frequency=FLO))
like = bilby.gw.likelihood.MBGravitationalWaveTransient(interferometers=ifos, waveform_generator=wfg, reference_chirp_mass=MC_LO, priors=priors, phase_marginalization=True)
if not all(abs(i.strain_data.roll_off - ROLLOFF) < 1e-12 and abs(i.strain_data.alpha - 2*ROLLOFF/DUR) < 1e-15 for i in ifos): sys.exit('ERROR: roll-off not applied')
print('ROLL-OFF: ' + ', '.join('%s %.3f s (Tukey alpha %.4e, window factor %.6f)' % (i.name, i.strain_data.roll_off, i.strain_data.alpha, i.strain_data.window_factor)
      for i in ifos), flush=True)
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
res = bilby.run_sampler(likelihood=like, priors=priors, sampler='dynesty', nlive=nlive, npool=npool, outdir=outdir, label=label, sample='acceptance-walk', naccept=60, maxmcmc=500000,
                        check_point_delta_t=900, check_point_plot=False, resume=True, seed=SEED)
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
    _WALK = _wr(outdir, label, maxmcmc=MAXMCMC_WALK)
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
                   ln_BF_bilby=res.log_bayes_factor, ln_Z_noise_bilby=res.log_noise_evidence, evidence_note=_EVNOTE, guard_count=_GUARD[0], selftest_kappa1=_ST, walk_record=_WALK, walk_attempts=_ATT, walk_gate=_GATE), fh, indent=1)
