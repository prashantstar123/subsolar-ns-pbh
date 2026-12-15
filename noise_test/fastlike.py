"""Exact faster evaluation of the noise-test likelihood (relative binning, phase and distance marginalised).

FastRelativeBinningLikelihood is a bilby Likelihood built from the run code's own relative-binning likelihood object:
the summary data, the fiducial waveform at the bin edges, the bin edges and widths, bilby's distance-marginalisation
interpolant, the detector tensors and the sky frame are all read from that object. Per call it performs bilby's
arithmetic in bilby's order with the same functions (parameter conversion, the same LALSimulation waveform call at the
bin edges and the run code's taper at the innermost stable circular orbit, antenna patterns and time delays, the
summary-data sums and the distance-marginalised likelihood); only overhead and temporary arrays are removed. Three
inner loops can run compiled with numba (no fast-math); each is compared bit for bit with numpy's own expression when
the object is built and is switched off on any difference. Calls with unexpected or non-finite parameters are handed
to bilby itself, and noise_log_likelihood is bilby's own value.
check_against_reference() compares with bilby at given points. Used by ssm200308_noise_test.py with SSM_FASTLIKE=1;
the start-up check is in fastlike_check.py.
"""
import math
import numpy as np
import lal
import lalsimulation as lalsim
from bilby.core.likelihood import Likelihood, _fallback_to_parameters
from bilby.core import utils as _bilby_core_utils
from bilby.core.utils import theta_phi_to_ra_dec
from bilby.gw.likelihood.relative import RelativeBinningGravitationalWaveTransient
from bilby.gw.detector.calibration import Recalibrate
from bilby.gw.utils import lalsim_GetApproximantFromString
from bilby_cython.geometry import (get_polarization_tensor, three_by_three_matrix_contraction, time_delay_from_geocenter,
                                   zenith_azimuth_to_theta_phi as _zenith_azimuth_to_theta_phi)
from bilby_cython.time import greenwich_mean_sidereal_time

VERSION = 'fastlike'
_PARSEC = _bilby_core_utils.parsec
_SOLAR_MASS = _bilby_core_utils.solar_mass
_TWO_PI_I = -1j * 2 * np.pi

try:
    import numba
    _NUMBA_OK = not bool(getattr(numba.config, 'USING_SVML', False))
    _NUMBA_NOTE = 'numba %s, SVML %s' % (numba.__version__, bool(getattr(numba.config, 'USING_SVML', False)))
except Exception as _e:
    numba = None; _NUMBA_OK = False; _NUMBA_NOTE = 'numba not available (%r)' % (_e,)

if _NUMBA_OK:
    _jit = numba.njit(cache=False, fastmath=False, error_model='numpy', nogil=True)

    @_jit
    def _loop_a(plus, cross, fp, fx, ci, f, strain, shift):
        for k in range(f.shape[0]):
            p = plus[k]; c = cross[k]
            strain[k] = complex(p.real*fp + c.real*fx, p.imag*fp + c.imag*fx)
            y = ci*f[k]
            shift[k] = complex(math.cos(y), math.sin(y))
        return 0

    @_jit
    def _loop_b(strain, fid, inv_w, r0, cr0, cr1):
        wpr = 0.0; wpi = 0.0
        for k in range(strain.shape[0]):
            a = strain[k]; b = fid[k]
            if abs(b.real) >= abs(b.imag):
                rat = b.imag/b.real; scl = 1.0/(b.real + b.imag*rat)
                wr = (a.real + a.imag*rat)*scl; wi = (a.imag - a.real*rat)*scl
            else:
                rat = b.real/b.imag; scl = 1.0/(b.imag + b.real*rat)
                wr = (a.real*rat + a.imag)*scl; wi = (a.imag*rat - a.real)*scl
            if k > 0:
                j = k - 1
                xr = (wr + wpr)*0.5; xi = (wi + wpi)*0.5
                r0[j] = complex(xr, xi); cr0[j] = complex(xr, -xi)
                cr1[j] = complex((wr - wpr)*inv_w[j], -((wi - wpi)*inv_w[j]))
            wpr = wr; wpi = wi
        return 0

    @_jit
    def _loop_z(b0, absr0, tb1, p, out):
        for k in range(b0.shape[0]):
            s = absr0[k]*absr0[k]; q = p[k]; x = b0[k]; t = tb1[k]
            out[k] = complex(x.real*s + t.real*q, x.imag*s + t.imag*q)
        return 0


def _same(a, b):
    a = np.asarray(a); b = np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype: return False
    if a.dtype == complex: a = a.view(float); b = b.view(float)
    return bool(np.all((a.view(np.int64) == b.view(np.int64)) | ((a == 0) & (b == 0))))


class FastRelativeBinningLikelihood(Likelihood):

    def __init__(self, likelihood, use_loops=True):
        super().__init__()
        L = likelihood
        if type(L) is not RelativeBinningGravitationalWaveTransient: raise TypeError('%s: needs bilby RelativeBinningGravitationalWaveTransient, got %r' % (VERSION, type(L)))
        if L.time_marginalization or L.calibration_marginalization or L.jitter_time: raise ValueError('%s: time/calibration marginalisation is not supported' % VERSION)
        if not (L.phase_marginalization and L.distance_marginalization): raise ValueError('%s: tested for phase AND distance marginalisation only' % VERSION)
        self.reference_likelihood = L
        self._marginalized_parameters = list(L._marginalized_parameters)
        self._ifos = list(L.interferometers); self._n = len(self._ifos)
        for ifo in self._ifos:
            if ifo.reference_time is not None: raise ValueError('%s: interferometer reference_time must be None' % VERSION)
            if type(ifo.calibration_model) is not Recalibrate: raise ValueError('%s: only the default (unit) calibration model' % VERSION)
        self._names = [ifo.name for ifo in self._ifos]
        self._dtensor = [np.array(ifo.geometry.detector_tensor, dtype=float, copy=True) for ifo in self._ifos]
        self._vertex = [np.array(ifo.geometry.vertex, dtype=float, copy=True) for ifo in self._ifos]
        self._start = [ifo.strain_data.start_time for ifo in self._ifos]
        self._f = L.bin_freqs
        self._widths = L.bin_widths
        self._inv_w = 1.0 / self._widths
        self._fid = [L.per_detector_fiducial_waveform_points[n] for n in self._names]
        self._summary = [L.summary_data[n] for n in self._names]
        self._two_b1 = [2 * s[3] for s in self._summary]
        self._interp = L._interp_dist_margd_loglikelihood
        self._ref_dist = L._ref_dist
        self._frame_is_sky = (L.reference_frame == 'sky') if isinstance(L.reference_frame, str) else False
        if not self._frame_is_sky:
            fr = L.reference_frame
            self._delta_x = fr[0].geometry.vertex - fr[1].geometry.vertex
        self._time_key = '%s_time' % L.time_reference
        self._geocent_reference = 'geocent' in L.time_reference
        if not self._geocent_reference: self._ref_vertex = np.array(L.reference_ifo.geometry.vertex, dtype=float, copy=True)
        self._sky_keys = (('ra', 'dec') if self._frame_is_sky else ('zenith', 'azimuth')) + (self._time_key,)
        wfg = L.waveform_generator
        src = wfg.frequency_domain_source_model
        G = getattr(src, '__globals__', {})
        if getattr(src, '__name__', '') != 'src_pbh_relbin' or G.get('model') not in ('PBH', 'PBHlow'):
            raise ValueError('%s: the waveform source must be the noise-test code\'s src_pbh_relbin for PBH/PBHlow' % VERSION)
        wa = wfg.waveform_arguments
        if wa.get('waveform_approximant') != 'TaylorF2' or not np.array_equal(wa.get('frequency_bin_edges'), L.bin_freqs):
            raise ValueError('%s: unexpected waveform arguments' % VERSION)
        self._wfg = wfg
        self._f_isco = G['f_isco']
        self._dq = G['dquadmon'](0.0, G['KAPPA1'])
        self._isco_flag = G['_ISCO_TAPER']
        self._f_ref = wa['reference_frequency']
        self._approximant = lalsim_GetApproximantFromString(wa['waveform_approximant'])
        self._fq = np.asarray(wa['frequency_bin_edges'])
        self._lal_freqs = None
        self._required = ('chirp_mass', 'mass_ratio', 'chi_1', 'chi_2', 'theta_jn', 'psi', 'phase', 'luminosity_distance') + self._sky_keys
        self._allowed = frozenset(self._required)
        self.n_delegated = 0
        self.loops = dict(A=False, B=False, Z=False); self.loop_note = _NUMBA_NOTE
        if use_loops and _NUMBA_OK:
            m = len(self._f)
            self._bufA = [(np.empty(m, complex), np.empty(m, complex)) for _ in range(self._n)]
            self._bufB = [(np.empty(m - 1, complex), np.empty(m - 1, complex), np.empty(m - 1, complex)) for _ in range(self._n)]
            self._bufZ = [np.empty(m - 1, complex) for _ in range(self._n)]
            self.loops = self._self_check()
        self.loop_note += '; loops bit-identical to numpy at construction and used: %s' % self.loops

    def _self_check(self, trials=60, seed=20261211):
        ok = dict(A=True, B=True, Z=True)
        try:
            rng = np.random.default_rng(seed); L = self.reference_likelihood; f = self._f; widths = self._widths
            pol = L.fiducial_polarizations
            plus0 = np.ascontiguousarray(pol['plus'][L.bin_inds]); cross0 = np.ascontiguousarray(pol['cross'][L.bin_inds])
            if not all(np.all(np.isfinite(x)) and np.all(np.abs(x) > 0) for x in self._fid): ok['B'] = False
            for j in range(trials):
                i = j % self._n
                sc = 10.0**rng.uniform(-2, 2)
                plus = plus0*sc*np.exp(1j*rng.uniform(0, 6.3)); cross = cross0*sc*np.exp(1j*rng.uniform(0, 6.3))
                fp, fx = float(rng.uniform(-1, 1)), float(rng.uniform(-1, 1))
                dt = float(rng.uniform(-1100.0, 1100.0)) if j % 2 else float(rng.uniform(1000.0, 1050.0))
                ref_s = plus * fp + cross * fx; ref_e = np.exp(-1j * 2 * np.pi * dt * f)
                c = _TWO_PI_I * dt; S, E = self._bufA[i]
                if c.real != 0.0: ok['A'] = False
                else:
                    _loop_a(plus, cross, fp, fx, c.imag, f, S, E)
                    if not (_same(ref_s, S) and _same(ref_e, E)): ok['A'] = False
                strain = ref_s * ref_e
                w = strain / self._fid[i]
                r0 = (w[1:] + w[:-1]) / 2
                r1 = (w[1:] - w[:-1]) / widths
                R0, CR0, CR1 = self._bufB[i]
                _loop_b(strain, self._fid[i], self._inv_w, R0, CR0, CR1)
                if not (_same(r0, R0) and _same(np.conjugate(r0), CR0) and _same(np.conjugate(r1), CR1)): ok['B'] = False
                a0, a1, b0, b1 = self._summary[i]
                ref_z = b0 * np.abs(r0) ** 2 + 2 * b1 * np.real(r0 * np.conjugate(r1))
                Zb = self._bufZ[i]
                _loop_z(b0, np.abs(r0), self._two_b1[i], np.real(r0 * np.conjugate(r1)), Zb)
                if not _same(ref_z, Zb): ok['Z'] = False
        except Exception:
            return dict(A=False, B=False, Z=False)
        return ok

    def __getstate__(self):
        st = self.__dict__.copy(); st['_lal_freqs'] = None; return st

    def noise_log_likelihood(self):
        return self.reference_likelihood.noise_log_likelihood()

    def log_likelihood(self, parameters=None):
        return self.log_likelihood_ratio(parameters=parameters) + self.noise_log_likelihood()

    @property
    def meta_data(self):
        md = dict(self.reference_likelihood.meta_data)
        md['fast_likelihood'] = VERSION
        return md

    def _delegate(self, parameters):
        self.n_delegated += 1
        return self.reference_likelihood.log_likelihood_ratio(parameters=parameters)

    def _laldict(self):
        d = lal.CreateDict(); dq = self._dq
        lalsim.SimInspiralWaveformParamsInsertdQuadMon1(d, dq)
        lalsim.SimInspiralWaveformParamsInsertdQuadMon2(d, dq)
        lalsim.SimInspiralWaveformParamsInsertTidalLambda1(d, 0.0)
        lalsim.SimInspiralWaveformParamsInsertTidalLambda2(d, 0.0)
        lalsim.SimInspiralWaveformParamsInsertPNSpinOrder(d, -1)
        lalsim.SimInspiralWaveformParamsInsertPNTidalOrder(d, -1)
        lalsim.SimInspiralWaveformParamsInsertPNPhaseOrder(d, -1)
        lalsim.SimInspiralWaveformParamsInsertPNAmplitudeOrder(d, 0)
        return d

    def _freq_vector(self):
        if self._lal_freqs is None:
            v = lal.CreateREAL8Vector(len(self._fq)); v.data = self._fq.copy(); self._lal_freqs = v
        return self._lal_freqs

    def waveform(self, mass_1, mass_2, luminosity_distance, a_1, tilt_1, a_2, tilt_2, theta_jn, phase):
        fc = self._f_isco(mass_1 + mass_2) if self._isco_flag[0] else None
        d_si = luminosity_distance * 1e6 * _PARSEC
        m1_si = mass_1 * _SOLAR_MASS
        m2_si = mass_2 * _SOLAR_MASS
        if not ((a_1 == 0 or tilt_1 in [0, np.pi]) and (a_2 == 0 or tilt_2 in [0, np.pi])):
            raise ValueError('%s: non-aligned spins reached the inline waveform' % VERSION)
        s1z = a_1 * np.cos(tilt_1)
        s2z = a_2 * np.cos(tilt_2)
        hp, hc = lalsim.SimInspiralChooseFDWaveformSequence(
            float(phase), float(m1_si), float(m2_si), 0.0, 0.0, float(s1z), 0.0, 0.0, float(s2z), float(self._f_ref), float(d_si), float(theta_jn),
            self._laldict(), self._approximant, self._freq_vector())
        h = dict(plus=hp.data.data, cross=hc.data.data)
        if fc is not None:
            W = 0.5*(1 - np.tanh((self._fq - fc)/(0.02*fc)))
            for k in h: h[k] = h[k]*W
        return h

    def _converted(self, p):
        chirp_mass = p['chirp_mass']; mass_ratio = p['mass_ratio']
        total_mass = chirp_mass * (1 + mass_ratio) ** 1.2 / mass_ratio ** 0.6
        mass_1 = total_mass / (1 + mass_ratio)
        mass_2 = mass_1 * mass_ratio
        a_1 = abs(p['chi_1']); a_2 = abs(p['chi_2'])
        tilt_1 = np.arccos(np.sign(p['chi_1'])); tilt_2 = np.arccos(np.sign(p['chi_2']))
        return mass_1, mass_2, p['luminosity_distance'], a_1, tilt_1, a_2, tilt_2, p['theta_jn'], p['phase']

    def _sky(self, p):
        time = p[self._time_key]
        if self._frame_is_sky:
            ra = p['ra']; dec = p['dec']
        else:
            theta, phi = _zenith_azimuth_to_theta_phi(p['zenith'], p['azimuth'], self._delta_x)
            gmst = greenwich_mean_sidereal_time(time)
            ra, dec = theta_phi_to_ra_dec(theta, phi, gmst)
            ra = ra % (2 * np.pi)
        if not self._geocent_reference:
            geocent_time = time - time_delay_from_geocenter(self._ref_vertex, ra, dec, time)
        else:
            geocent_time = p['geocent_time']
        return ra, dec, geocent_time

    def log_likelihood_ratio(self, parameters=None):
        if parameters is None:
            parameters = _fallback_to_parameters(self, parameters)
        p = parameters
        if type(p) is not dict or len(p) != len(self._allowed) or not self._allowed.issuperset(p):
            return self._delegate(parameters)
        for k in self._required:
            if not math.isfinite(p[k]): return self._delegate(parameters)
        if not (p['mass_ratio'] > 0 and p['chirp_mass'] > 0): return self._delegate(parameters)
        pol = self.waveform(*self._converted(p))
        plus = pol['plus']; cross = pol['cross']
        ra, dec, tg = self._sky(p)
        psi = p['psi']
        pt_plus = get_polarization_tensor(ra, dec, tg, psi, 'plus')
        pt_cross = get_polarization_tensor(ra, dec, tg, psi, 'cross')
        f = self._f; widths = self._widths; loops = self.loops
        d_inner_h = 0j; h_inner_h = 0.0
        for i in range(self._n):
            fp = three_by_three_matrix_contraction(self._dtensor[i], pt_plus)
            fx = three_by_three_matrix_contraction(self._dtensor[i], pt_cross)
            time_shift = time_delay_from_geocenter(self._vertex[i], ra, dec, tg)
            dt_geocent = tg - self._start[i]
            dt = dt_geocent + time_shift
            c = _TWO_PI_I * dt
            if loops['A'] and c.real == 0.0:
                S, E = self._bufA[i]
                _loop_a(plus, cross, fp, fx, c.imag, f, S, E)
                strain = S * E
            else:
                strain = plus * fp + cross * fx
                strain = strain * np.exp(-1j * 2 * np.pi * dt * f)
            if loops['B']:
                r0, cr0, cr1 = self._bufB[i]
                _loop_b(strain, self._fid[i], self._inv_w, r0, cr0, cr1)
            else:
                waveform_ratio = strain / self._fid[i]
                r0 = (waveform_ratio[1:] + waveform_ratio[:-1]) / 2
                r1 = (waveform_ratio[1:] - waveform_ratio[:-1]) / widths
                cr0 = np.conjugate(r0); cr1 = np.conjugate(r1)
            a0, a1, b0, b1 = self._summary[i]
            dh = np.sum(a0 * cr0 + a1 * cr1)
            if loops['Z']:
                Zb = self._bufZ[i]
                _loop_z(b0, np.abs(r0), self._two_b1[i], np.real(r0 * cr1), Zb)
                hh = np.sum(Zb)
            else:
                hh = np.sum(b0 * np.abs(r0) ** 2 + self._two_b1[i] * np.real(r0 * cr1))
            d_inner_h = d_inner_h + complex(dh)
            h_inner_h = h_inner_h + float(hh.real)
        if not (math.isfinite(d_inner_h.real) and math.isfinite(d_inner_h.imag) and math.isfinite(h_inner_h)):
            return self._delegate(parameters)
        ld = p['luminosity_distance']
        h_inner_h_ref = (h_inner_h.real * ld ** 2 / self._ref_dist ** 2.)
        d_inner_h_ref = (d_inner_h * ld / self._ref_dist)
        d_inner_h_ref = np.abs(d_inner_h_ref)
        log_l = self._interp(d_inner_h_ref, h_inner_h_ref, grid=False)
        return float(log_l.real)

    def check_against_reference(self, points, compare_waveform=True):
        L = self.reference_likelihood; wfg = self._wfg; rows = []; dmax = 0.0; jmax = None; nf = 0; nw = 0; nbit = 0
        for j, p in enumerate(points):
            a = self.log_likelihood_ratio(parameters=dict(p)); b = L.log_likelihood_ratio(parameters=dict(p))
            if np.isfinite(a) and np.isfinite(b): d = abs(a - b)
            else:
                d = 0.0 if (a == b or (np.isnan(a) and np.isnan(b))) else np.inf
                if d: nf += 1
            if not (a == b or (np.isnan(a) and np.isnan(b))): nbit += 1
            weq = None
            if compare_waveform and type(p) is dict and self._allowed.issuperset(p) and len(p) == len(self._allowed):
                conv = wfg._format_parameters(dict(p)); ref = wfg.frequency_domain_source_model(wfg.frequency_array, **conv)
                mine = self.waveform(*self._converted(p))
                weq = all(np.array_equal(ref[k].view(np.int64), mine[k].view(np.int64)) for k in ('plus', 'cross'))
                if not weq: nw += 1
            rows.append((a, b, d, weq))
            if jmax is None or d > dmax: dmax, jmax = d, j
        return dict(max_abs_diff=dmax, argmax=jmax, n=len(rows), n_not_bit_identical=nbit, n_nonfinite_mismatch=nf, n_waveform_mismatch=nw, rows=rows)
