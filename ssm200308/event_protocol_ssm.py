"""Event-protocol module used by ssm_decide.py: verdict classes and the expected equation-of-state table.

ssm_decide.py loads this module from beside itself (checksum pinned) and uses two of its parts: classify(lnB, err),
the class of a log Bayes factor (strong for one side if ln B +- 2 errors lies beyond +3 or -3, marginal if that interval
contains +3 or -3, otherwise inconclusive), and the checksum of the nucleonic equation-of-state table
tables/lambda_table_nucleonic_stdcrust.npz, which every NS run must have used.
The module also holds analysis commands of the same kind as s251112cm/event_protocol.py (prepare, pe, windows, scan,
window, edge, check, dmax, decide, mlpoint, ntwindows, ntstat); the SSM200308 analysis does not run them, and the
S251112cm plan runs s251112cm/event_protocol.py.
"""
import sys, os, json, glob, hashlib, re, math, numpy as np
FS_I = 4096; PAD = 64; BANDS = [(25, 40), (40, 60), (60, 100), (100, 200), (200, 500)]; THR = 20.0; GH, GT = 1.0, 0.5
FLAGS = ('DATA', 'CBC_CAT1', 'CBC_CAT2'); DROP_FLAGS = ('DATA', 'CBC_CAT1'); GATE_FLAG = 'CBC_CAT2'
PSD_SPAN = 43200; PSD_MARGIN = 16; PSD_EDGE = 16; PSD_ROLLOFF = 0.4; PSD_OVERLAP = 0.5; PSD_MIN_SEG = 8; PSD_MIN_FFT = 4; PSD_MIN_RUN = 64
AUTOGATE = dict(tzero=1.0, threshold=50.0, cluster_window=0.5, whiten=True); AUTOGATE_TPAD = 0.5
PIECE_MAX, PIECE_PAD = 16384, 64
DEC_FACTOR, DEC_CHUNK, DEC_MARGIN, FS_16K = 4, 4096, 16, 16384
DMIN = 5.0
TABLE_NUC = 'lambda_table_nucleonic_stdcrust.npz'
TABLE_NUC_SHA256 = '7d6fb0d6b385a0ea3a2373e40e9e239448b038ef5789ca43674017c066b8a342'
def _runs(mask):
    e = np.diff(np.r_[0, np.asarray(mask, int), 0]); return list(zip(np.where(e == 1)[0].tolist(), np.where(e == -1)[0].tolist()))
def files_for(rawdirs, det):
    out = {FS_I: {}, FS_16K: {}}
    for rd in rawdirs.split(':'):
        for f in glob.glob(os.path.join(rd, f'{det[0]}-{det}_GWOSC_*.hdf5')):
            b = os.path.basename(f); rate = FS_I if '_4KHZ_' in b else (FS_16K if '_16KHZ_' in b else 0)
            if rate: p = b.rsplit('.', 1)[0].split('-'); out[rate].setdefault(int(p[-2]), (int(p[-1]), f))
    rate = FS_I if out[FS_I] else FS_16K
    return [(s, d, f, rate) for s, (d, f) in sorted(out[rate].items())]
def _read_native(path, s, a, b, rate):
    import h5py
    with h5py.File(path, 'r') as h:
        st = h['strain/Strain']; assert abs(float(st.attrs['Xstart']) - s) < 1e-6 and round(1/float(st.attrs['Xspacing'])) == rate, path
        x = st[(a - s)*rate:(b - s)*rate].astype(float); dq = h['quality/simple/DQmask'][a - s:b - s]
        names = [n.decode() if isinstance(n, bytes) else n for n in h['quality/simple/DQShortnames'][:]]
    return x, dq, names
def decimate_4096(x16):
    from scipy.signal import decimate
    return decimate(x16, DEC_FACTOR, ftype='iir', zero_phase=True)
def read_span(rawdirs, det, t0, t1):
    fl = files_for(rawdirs, det); x = np.full((t1 - t0)*FS_I, np.nan); dq = np.zeros(t1 - t0, np.int64); names = None
    if not fl: return x, dq, names
    if fl[0][3] == FS_I:
        for s, d, f, _ in fl:
            a, b = max(t0, s), min(t1, s + d)
            if a >= b: continue
            xx, qq, names = _read_native(f, s, a, b, FS_I); x[(a - t0)*FS_I:(b - t0)*FS_I] = xx; dq[a - t0:b - t0] = qq
        return x, dq, names
    for c0 in range(t0, t1, DEC_CHUNK):
        c1 = min(t1, c0 + DEC_CHUNK); r0, r1 = c0 - DEC_MARGIN, c1 + DEC_MARGIN; y = np.full((r1 - r0)*FS_16K, np.nan)
        for s, d, f, _ in fl:
            a, b = max(r0, s), min(r1, s + d)
            if a >= b: continue
            xx, qq, nm = _read_native(f, s, a, b, FS_16K); y[(a - r0)*FS_16K:(b - r0)*FS_16K] = xx
            ia, ib = max(a, c0), min(b, c1)
            if ia < ib: dq[ia - t0:ib - t0] = qq[ia - a:ib - a]; names = nm
        z = np.full((r1 - r0)*FS_I, np.nan)
        for u0, u1 in _runs(np.isfinite(y.reshape(-1, FS_16K)).all(axis=1)): z[u0*FS_I:u1*FS_I] = decimate_4096(y[u0*FS_16K:u1*FS_16K])
        x[(c0 - t0)*FS_I:(c1 - t0)*FS_I] = z[(c0 - r0)*FS_I:(c1 - r0)*FS_I]
    return x, dq, names
def gate(x, fs, tc):
    a = np.abs(np.arange(len(x))/fs - tc); w = np.ones_like(x); w[a <= GH] = 0.0; m = (a > GH) & (a < GH + GT); w[m] = 0.5*(1 - np.cos(np.pi*(a[m] - GH)/GT)); return x*w
def psd_segments(stretches, L, start):
    S = int(PSD_OVERLAP*L); segs = []
    for a, b, k in stretches:
        n = (b - a - L)//S + 1 if b - a >= L else 0
        if n <= 0: continue
        segs += [(b - L - j*S, k) for j in range(n)][::-1] if b <= start else [(a + j*S, k) for j in range(n)]
    return sorted(segs)
def psd_bilby_pipe(rawdirs, det, event_t, start, dur, tmpdir):
    import time
    from scipy.signal import butter, sosfiltfilt, get_window
    from scipy.signal._spectral_py import _median_bias
    from gwpy.timeseries import TimeSeries
    t00 = time.time(); FS = FS_I; T_lo = int(np.floor(event_t)) - PSD_SPAN; T_hi = int(np.ceil(event_t)) + PSD_SPAN; spans = []
    for s, d, f, r in files_for(rawdirs, det):
        a, b = max(T_lo, s), min(T_hi, s + d)
        if a >= b: continue
        if spans and spans[-1][1] == a: spans[-1][1] = b
        else: spans.append([a, b])
    sos = butter(8, 15.0, btype='highpass', fs=FS, output='sos'); bufs, tmpf, autogates, stretches = [], [], [], []; nflag = nnan = nshort = npiece = 0
    for k, (a, b) in enumerate(spans):
        n = b - a
        if n > PIECE_MAX: fn = os.path.join(tmpdir, '.%s_psdbuf_%d.npy' % (det, a)); tmpf.append(fn); buf = np.lib.format.open_memmap(fn, mode='w+', dtype=float, shape=(n*FS,))
        else: buf = np.zeros(n*FS)
        okm = np.zeros(n, bool); edge = np.zeros(n, bool); m = int(np.ceil(n/PIECE_MAX)); bnd = [a + (n*j)//m for j in range(m + 1)]
        for p0, p1 in zip(bnd[:-1], bnd[1:]):
            npiece += 1; r0, r1 = max(a, p0 - PIECE_PAD), min(b, p1 + PIECE_PAD); x, dq, names = read_span(rawdirs, det, r0, r1)
            bit = {nm: j for j, nm in enumerate(names or [])}; good = np.ones(r1 - r0, bool)
            for nm in FLAGS: good &= ((dq >> bit[nm]) & 1).astype(bool) if nm in bit else False
            fin = np.isfinite(x.reshape(-1, FS)).all(axis=1); y = np.zeros_like(x); keep = np.zeros(r1 - r0, bool); I = slice(p0 - r0, p1 - r0)
            nnan += int((~fin)[I].sum()); nflag += int((fin & ~good)[I].sum())
            for u0, u1 in _runs(fin):
                if u1 - u0 < PSD_MIN_RUN: nshort += int(min(u1, p1 - r0) - max(u0, p0 - r0)) if min(u1, p1 - r0) > max(u0, p0 - r0) else 0; continue
                z = sosfiltfilt(sos, x[u0*FS:u1*FS]); ts = TimeSeries(z, t0=r0 + u0, sample_rate=FS)
                G = [[float(g0), float(g1)] for g0, g1 in ts.find_gates(tzero=AUTOGATE['tzero'], threshold=AUTOGATE['threshold'], cluster_window=AUTOGATE['cluster_window'], whiten=AUTOGATE['whiten'])]
                y[u0*FS:u1*FS] = ts.mask(deadtime=[tuple(g) for g in G], const=0, tpad=AUTOGATE_TPAD).value if G else z
                keep[u0:u1] = True; del z, ts
                autogates += [g for g in G if p0 <= 0.5*(g[0] + g[1]) < p1]
                if u0 > 0 or r0 == a: e0 = r0 + u0; edge[max(0, e0 - a):max(0, min(n, e0 + PSD_EDGE - a))] = True
                if u1 < r1 - r0 or r1 == b: e1 = r0 + u1; edge[max(0, e1 - PSD_EDGE - a):max(0, min(n, e1 - a))] = True
            buf[(p0 - a)*FS:(p1 - a)*FS] = y[I.start*FS:I.stop*FS]; okm[p0 - a:p1 - a] = (good & fin & keep)[I]; del x, y
        s = np.arange(a, b); use = okm & ~edge & ((s < start - PSD_MARGIN) | (s >= start + dur + PSD_MARGIN))
        if os.environ.get('EP_PSD_EXCLUDE', ''): xa, xb = (int(float(v)) for v in os.environ['EP_PSD_EXCLUDE'].split(',')); use &= ~((s >= xa - PSD_MARGIN) & (s < xb + PSD_MARGIN))
        stretches += [(a + i0, a + i1, k) for i0, i1 in _runs(use)]; bufs.append((a, buf))
    counts = {}; F = dur
    while F >= PSD_MIN_FFT:
        counts[F] = len(psd_segments(stretches, F, start))
        if counts[F] >= PSD_MIN_SEG: break
        F //= 2
    info = dict(span_gps=[T_lo, T_hi], extra_exclusion=os.environ.get('EP_PSD_EXCLUDE', '') or None, data_spans=spans, pieces=npiece, flagged_seconds=nflag, nonfinite_seconds=nnan, short_run_seconds=nshort,
                autogates=autogates, n_autogates=len(autogates), stretches=[[a, b] for a, b, k in stretches], segments_by_fft_length={str(k): v for k, v in counts.items()})
    if F < PSD_MIN_FFT:
        for fn in tmpf: os.remove(fn)
        info['error'] = 'fewer than %d segments for every power-of-two FFT length from %d s down to %d s' % (PSD_MIN_SEG, dur, PSD_MIN_FFT); return None, None, info
    segs = psd_segments(stretches, F, start); N = F*FS; alpha = 2*PSD_ROLLOFF/F; w = get_window(('tukey', alpha), N); scale = 2.0/(FS*np.sum(w**2)); nb = N//2 + 1
    if len(segs)*nb*8 > 1.5e9: fn = os.path.join(tmpdir, '.%s_psdpers.npy' % det); tmpf.append(fn); pers = np.lib.format.open_memmap(fn, mode='w+', dtype=float, shape=(len(segs), nb))
    else: pers = np.empty((len(segs), nb))
    for i, (s0, k) in enumerate(segs):
        a, buf = bufs[k]; y = np.array(buf[(s0 - a)*FS:(s0 - a + F)*FS]); y = y - y.mean(); X = np.fft.rfft(y*w); p = (X.real**2 + X.imag**2)*scale; p[0] /= 2; p[-1] /= 2; pers[i] = p
    P = np.empty(nb); mb = float(_median_bias(len(segs)))
    for j in range(0, nb, 1 << 20): P[j:j + (1 << 20)] = np.median(pers[:, j:j + (1 << 20)], axis=0)/mb
    fF = np.arange(nb)/F; fD = np.arange(dur*FS//2 + 1)/dur; PD = P if F == dur else np.interp(fD, fF, P)
    del pers, bufs
    for fn in tmpf: os.remove(fn)
    info.update(fft_length_s=F, fallback_interpolated_to_1_over_D=(F != dur), n_segments=len(segs), segment_starts=[s0 for s0, k in segs], stride_s=int(PSD_OVERLAP*F),
                tukey_alpha=alpha, tukey_roll_off_s=PSD_ROLLOFF, median_bias=mb, seconds=round(time.time() - t00, 1))
    return fD, PD, info
PSD_RULE = dict(method='bilby_pipe: median Welch, FFT length = segment duration D (if fewer than %d segments: the largest power of two <= D with >= %d, '
                'interpolated linearly to the 1/D grid), overlap %.1f, Tukey roll-off %.1f s, constant detrend, median bias correction' % (PSD_MIN_SEG, PSD_MIN_SEG, PSD_OVERLAP, PSD_ROLLOFF),
                data='all clean data within +-%d s of the event: DATA, CBC_CAT1 and CBC_CAT2 pass, finite, outside [start - %d, start + D + %d), %d s from data edges, '
                'runs >= %d s' % (PSD_SPAN, PSD_MARGIN, PSD_MARGIN, PSD_EDGE, PSD_MIN_RUN), highpass='Butterworth order 8, 15 Hz, sosfiltfilt per continuous run',
                autogating='gwpy TimeSeries.find_gates(tzero=1.0, threshold=50.0, cluster_window=0.5, whiten=True), TimeSeries.mask(const=0, tpad=0.5)',
                alignment='end-aligned before the event, start-aligned after it, stride FFT/2', pieces='continuous data > %d s in pieces with %d s overlap' % (PIECE_MAX, PIECE_PAD))
NT_SCHEMA = 'event_protocol noise test 1'
def nt_settings(seg):
    mode = os.environ.get('EP_NT_MODE', ''); others = sorted(k for k in os.environ if k.startswith('EP_NT_') and k != 'EP_NT_MODE' and os.environ[k] != '')
    if mode not in ('', 'gauss', 'real', 'zero'): raise SystemExit('ERROR: EP_NT_MODE must be gauss, real or zero, got %r' % mode)
    if not mode:
        if others: raise SystemExit('ERROR: %s set without EP_NT_MODE' % others)
        return None
    pf = os.environ.get('EP_NT_PARAMS', '')
    if not pf: raise SystemExit('ERROR: EP_NT_MODE=%s needs EP_NT_PARAMS' % mode)
    P = json.load(open(pf)); sky = os.environ.get('EP_NT_SKY', 'earthfixed')
    if sky not in ('earthfixed', 'radec'): raise SystemExit('ERROR: EP_NT_SKY must be earthfixed or radec')
    p = {k: float(P['params'].get(k, 0.0)) for k in ('chirp_mass', 'mass_ratio', 'chi_1', 'chi_2', 'luminosity_distance', 'theta_jn', 'psi', 'ra', 'dec', 'geocent_time', 'phase')}
    shift = float(seg['start']) - float(P['onsource_start']); inj = dict(p, geocent_time=p['geocent_time'] + shift)
    if sky == 'earthfixed' and shift != 0.0:
        import lal
        inj['ra'] = float((p['ra'] + lal.GreenwichMeanSiderealTime(lal.LIGOTimeGPS(inj['geocent_time'])) - lal.GreenwichMeanSiderealTime(lal.LIGOTimeGPS(p['geocent_time']))) % (2*np.pi))
    if mode == 'gauss':
        s = os.environ.get('EP_NT_SEED', '')
        if not s.isdigit(): raise SystemExit('ERROR: gauss mode needs EP_NT_SEED = a non-negative integer')
        seed = int(s); nseeds = {d: int(hashlib.sha256(('ep_r8nt gauss noise|%d|%s' % (seed, d)).encode()).hexdigest()[:8], 16) % (2**31 - 1) for d in seg['used']}
        kind = {'kind': 'gauss', 'seed': seed}; tag = 'gauss_s%d' % seed
        if shift != 0.0: raise SystemExit('ERROR: gauss mode runs on the on-source tag (its spectra), not on a window')
    elif mode == 'zero':
        if os.environ.get('EP_NT_SEED', ''): raise SystemExit('ERROR: zero mode takes no seed')
        nseeds = None; kind = {'kind': 'zero'}; tag = 'zero'
    else:
        if os.environ.get('EP_NT_SEED', ''): raise SystemExit('ERROR: real mode takes no seed (the window is the work tag)')
        nseeds = None; kind = {'kind': 'real', 'gps': int(seg['start'])}; tag = 'real_t%d' % int(seg['start'])
    detail = dict(schema=NT_SCHEMA, mode=mode, noise_seeds=nseeds, sky=sky, shift_s=shift, injection_model='black hole (TaylorF2, Lambda 0, dQuadMon 0, f_ISCO taper) on [FLO, FMAX]',
                  injection_file=P['params'], injection=inj, fit=dict(model=P.get('model'), spin_bound=P.get('spin_bound'), log_likelihood_ratio=P.get('log_likelihood_ratio')),
                  noise=('bilby set_strain_data_from_power_spectral_density with the tag spectra, seeded per detector; full-band inverse FFT; no high-pass' if mode == 'gauss' else
                         'zero data' if mode == 'zero' else 'the real strain of the window (high-passed as the analysis)'))
    return dict(mode=mode, kind=kind, tag=tag, detail=detail, inj=inj, nseeds=nseeds, params_sha256=_sha256(pf))
def nt_noise(det, od, START, DUR, NT):
    import bilby
    if NT['mode'] == 'zero': return np.zeros(int(DUR*FS_I))
    e = bilby.gw.detector.get_empty_interferometer(det); P = np.loadtxt(os.path.join(od, f'{det}_offsource_psd.txt'))
    e.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(frequency_array=P[:, 0], psd_array=P[:, 1])
    bilby.core.utils.random.seed(NT['nseeds'][det]); e.set_strain_data_from_power_spectral_density(sampling_frequency=FS_I, duration=DUR, start_time=START)
    e.minimum_frequency = 0.0; e.maximum_frequency = FS_I/2; return bilby.core.utils.infft(e.strain_data.frequency_domain_strain, FS_I)
def nt_fp(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]
def cmd_prepare(rawdirs, work, event_t, dur, flo, tag):
    from scipy.signal import butter, sosfiltfilt
    from scipy.signal.windows import tukey
    FS = FS_I; event_t, dur, flo = float(event_t), int(dur), float(flo); start = int(round(event_t + 2 - dur)); od = os.path.join(work, tag); os.makedirs(od, exist_ok=True)
    assert not os.path.exists(os.path.join(od, 'segment.json')), 'already prepared: ' + od
    info = {'event_t': event_t, 'start': start, 'dur': dur, 'flo': flo, 'code': 'event_protocol',
            'rule': {'bands': BANDS, 'threshold': THR, 'gate_half_width_s': GH, 'gate_taper_s': GT, 'bin_s': 0.5},
            'dq_rule': {'drop_detector_if_any_second_fails': list(DROP_FLAGS), 'gate_second_if_it_fails': GATE_FLAG, 'spectrum_data_require': list(FLAGS)},
            'psd_rule': PSD_RULE, 'detectors': {}, 'used': []}; gates, cat2 = {}, {}
    if files_for(rawdirs, 'K1'): print('K1: KAGRA files are present; KAGRA data are not used (Table II of the paper)', flush=True)
    for det in ('H1', 'L1', 'V1'):
        fl = files_for(rawdirs, det)
        if not fl: continue
        x, dq, names = read_span(rawdirs, det, start - PAD, start + dur + PAD)
        if names is None: continue
        bit = {n: j for j, n in enumerate(names)}; sec = slice(PAD, PAD + dur); missing = [n for n in FLAGS if n not in bit]
        bits = {n: bool(np.all((dq[sec] >> bit[n]) & 1)) for n in FLAGS if n in bit}; nan = int(np.isnan(x).sum())
        c2 = [int(k) for k in np.where(((dq[sec] >> bit[GATE_FLAG]) & 1) == 0)[0]] if GATE_FLAG in bit else []
        ok = not missing and all(bits[n] for n in DROP_FLAGS) and nan == 0
        d_info = {'input': '4096-Hz files' if fl[0][3] == FS_I else '16384-Hz files decimated to 4096 Hz', 'dq_bits': bits, 'missing_flag_names': missing,
                  'nan_or_missing_samples_in_padded_segment': nan, 'cat2_failing_seconds_after_start': c2, 'dq_ok': ok}
        if not ok: d_info['dropped'] = 'G3: ' + ('flag name missing: %s' % missing if missing else 'DATA or CBC_CAT1 fails in the segment' if not all(bits[n] for n in DROP_FLAGS) else 'missing or NaN samples')
        if ok:
            f, P, pinfo = psd_bilby_pipe(rawdirs, det, event_t, start, dur, od); d_info['psd'] = pinfo
            if P is None: ok = False; d_info['dq_ok'] = False; d_info['dropped'] = 'G2: ' + pinfo['error']
        if ok:
            np.savetxt(os.path.join(od, f'{det}_offsource_psd.txt'), np.c_[f, P])
            y = sosfiltfilt(butter(8, 15.0, btype='highpass', fs=FS, output='sos'), x); n = len(y)
            X = np.fft.rfft(y*tukey(n, 2*8/(dur + 2*PAD))); fr = np.fft.rfftfreq(n, 1/FS); Xw = X/np.sqrt(np.interp(fr, f, P)); ratios = []; flagged = set()
            for lo, hi in BANDS:
                m = (fr >= lo) & (fr < hi); z = np.fft.irfft(np.where(m, Xw, 0), n)[PAD*FS:(PAD + dur)*FS]
                p = (z**2).reshape(-1, FS//2).mean(axis=1); r = p/np.median(p); ratios.append(round(float(r.max()), 1)); flagged |= set(np.where(r > THR)[0].tolist())
            gates[det] = sorted(0.5*k + 0.25 for k in flagged); cat2[det] = [k + 0.5 for k in c2]; asd = np.sqrt(np.interp([30, 100, 300], f, P)); info['used'].append(det)
            d_info.update({'max_band_ratio': ratios, 'gates': gates[det], 'cat2_gates': cat2[det], 'asd_30_100_300': ['%.3e' % a for a in asd]})
        info['detectors'][det] = d_info; print(det, json.dumps({k: v for k, v in d_info.items() if k != 'psd'}), flush=True)
        if 'psd' in d_info: print(det, 'PSD', json.dumps({k: v for k, v in d_info['psd'].items() if k not in ('autogates', 'segment_starts', 'stretches')}), flush=True)
    json.dump(info, open(os.path.join(od, 'segment.json'), 'w'), indent=1); json.dump(gates, open(os.path.join(od, 'gates.json'), 'w'), indent=1)
    json.dump(cat2, open(os.path.join(od, 'cat2_gates.json'), 'w'), indent=1)
    print('used detectors', info['used'], 'segment', start, start + dur, flush=True)
def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def _canon(x): return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False)
CAL_NODES, CAL_FMIN = 10, 25.0
CAL_CONV_DEFAULT = dict(H1='data', L1='data', V1='template')
CAL_MAX_MATRIX = 1 << 20
CAL_SCHEMA = 'event_protocol run identity 2'
CAL_TAG = '_calS10'
def cal_refuse(msg):
    print('REFUSED (r10 calibration): ' + msg, flush=True); raise SystemExit(2)
MAX_REL_WIDTH = 0.5
def envelope_problem(a):
    f = a[:, 0]; bad = np.where(~(np.diff(f) > 0))[0]
    if bad.size: return ('frequencies not strictly increasing', float(f[bad[0] + 1]), None)
    for ok, name in ((a[:, 3] < a[:, 1], '-1 sigma < median fails for the magnitude'), (a[:, 1] < a[:, 5], 'median < +1 sigma fails for the magnitude'),
                     (a[:, 4] < a[:, 2], '-1 sigma < median fails for the phase'), (a[:, 2] < a[:, 6], 'median < +1 sigma fails for the phase'),
                     (a[:, 3] > 0, 'magnitude values must be > 0 (they are ratios; a bias given as an offset from 1 is not an envelope)')):
        bad = np.where(~ok)[0]
        if bad.size: return (name, float(f[bad[0]]), None)
    lo, hi = rel_widths(a); w = np.maximum(lo, hi); i = int(np.argmax(w))
    if w[i] >= MAX_REL_WIDTH: return ('relative 1-sigma magnitude width %s the median >= %.1f' % ('below' if lo[i] >= hi[i] else 'above', MAX_REL_WIDTH), float(f[i]), float(w[i]))
    return None
def rel_widths(a):
    return (a[:, 1] - a[:, 3]) / a[:, 1], (a[:, 5] - a[:, 1]) / a[:, 1]
def describe_problem(p):
    rule, fq, val = p
    return '%s at %.1f Hz%s' % (rule, fq, '' if val is None else ' (width %.3f)' % val)
def load_envelope(path):
    try: return np.loadtxt(path, ndmin=2)
    except (ValueError, OSError) as e: return np.zeros((0, 0))
def envelope_form(a):
    m3, m5 = a[:, 3], a[:, 5]
    if np.all(np.abs(m3) < 0.5) and np.all(np.abs(m5) < 0.5): return 'offsets'
    if np.all(m5 > 0.5) and np.all(m3 > 0): return 'absolute'
    return None
def read_envelope_info(path):
    a = load_envelope(path)
    if a.ndim != 2 or a.shape[1] != 7 or a.shape[0] < 10:
        return 'not_envelope', None, 'not a 7-column envelope (shape %s)' % (a.shape,), dict(rule='not a 7-column envelope', frequency_hz=None, width=None)
    if not np.all(np.isfinite(a)):
        i = int(np.where(~np.all(np.isfinite(a), axis=1))[0][0]); fq = float(a[i, 0]) if np.isfinite(a[i, 0]) else None
        return 'bad', None, 'non-finite values in row %d%s' % (i, '' if fq is None else ' (%.1f Hz)' % fq), dict(rule='non-finite values', frequency_hz=fq, width=None)
    form = envelope_form(a)
    if form is None:
        m3, m5, f = a[:, 3], a[:, 5], a[:, 0]; no = np.where(~((np.abs(m3) < 0.5) & (np.abs(m5) < 0.5)))[0][0]; na = np.where(~((m5 > 0.5) & (m3 > 0)))[0][0]
        note = ('ambiguous form: not offsets at %.1f Hz (-1 sigma %.3f, +1 sigma %.3f: offsets need both below 0.5 in size) and not absolute at %.1f Hz (-1 sigma %.3f, '
                '+1 sigma %.3f: absolute needs +1 sigma > 0.5 and -1 sigma > 0)' % (f[no], m3[no], m5[no], f[na], m3[na], m5[na]))
        return 'bad', None, note, dict(rule='ambiguous form', frequency_hz=float(f[na]), width=None)
    if form == 'offsets': a = envelope_columns_from_offsets(a[:, 0], a[:, 1], a[:, 2], a[:, 5], a[:, 3], a[:, 6], a[:, 4])
    p = envelope_problem(a)
    if p is not None: return 'bad', None, describe_problem(p) + ' (%s form)' % form, dict(rule=p[0], frequency_hz=p[1], width=p[2])
    return 'ok', a, form, None
def read_envelope(path):
    st, a, note, info = read_envelope_info(path)
    return st, a, note
SITE_NAMES = {'H1': ('LHO', 'HANFORD'), 'L1': ('LLO', 'LIVINGSTON'), 'V1': ('VIRGO',), 'K1': ('KAGRA',)}
def detectors_named(path):
    out = set()
    for tok in re.split(r'[^A-Za-z0-9]+', path):
        if not tok: continue
        up = tok.upper()
        for d, names in SITE_NAMES.items():
            if up in names: out.add(d)
        if re.fullmatch(r'(?:H1|L1|V1|K1)+', tok): out.update(re.findall(r'H1|L1|V1|K1', tok))
    return out
def nearest_envelopes(dirpath, dets, trig, explicit=None):
    out = {}
    for d, p in (explicit or {}).items():
        named = detectors_named(os.path.basename(p))
        if named and d not in named: cal_refuse('explicit envelope for %s: its file name names %s: %s' % (d, sorted(named), p))
        if not os.path.isfile(p): cal_refuse('explicit envelope for %s does not exist: %s' % (d, p))
        out[d] = p
    for d in dets:
        if d in out: print('ENVELOPE %s: %s (given explicitly)' % (d, out[d]), flush=True); continue
        if d not in SITE_NAMES: cal_refuse('unknown detector %s' % d)
        if not dirpath: out[d] = None; print('ENVELOPE %s: no released envelope found for %s under (no envelope folder given) -> O4 fallback' % (d, d), flush=True); continue
        cand = []
        for root, dirs, files in os.walk(dirpath):
            dirs.sort()
            for f in sorted(files):
                p = os.path.join(root, f); rel = os.path.relpath(p, dirpath); named = detectors_named(rel)
                if d not in named: continue
                m = re.findall(r'(\d{9,10})', f)
                if not m: continue
                if len(named) > 1: cal_refuse('%s (below %s) names two detectors %s: give the files with EP_ENVELOPES=DET=FILE' % (rel, dirpath, sorted(named)))
                st, arr, note = read_envelope(p)
                if st == 'not_envelope': print('ENVELOPE %s: skipped %s (%s)' % (d, rel, note), flush=True); continue
                if st == 'bad': print('ENVELOPE %s: candidate %s is a 7-column file but not a usable envelope (%s)' % (d, rel, note), flush=True)
                g = min((abs(int(x) - trig), int(x)) for x in m); cand.append((g[0], g[1], p, st, note))
        if not cand: out[d] = None; print('ENVELOPE %s: no released envelope found for %s under %s -> O4 fallback (a file without a GPS number is given with EP_ENVELOPES=%s=FILE)' % (d, d, dirpath, d), flush=True); continue
        cand.sort(key=lambda c: (c[0], c[1], c[2])); best = cand[0]
        if len(cand) > 1 and cand[1][0] == best[0]: cal_refuse('envelope tie for %s: %s and %s are both %d s from the trigger' % (d, best[2], cand[1][2], best[0]))
        nbad = sum(c[3] == 'bad' for c in cand)
        out[d] = best[2]; print('ENVELOPE %s: %s (GPS %d, %d s from the trigger; the nearest of %d 7-column candidates%s)' % (d, best[2], best[1], best[0], len(cand), ', %d of them not usable' % nbad if nbad else ''), flush=True)
        if best[3] == 'bad': print('ENVELOPE %s: the nearest file is not a usable envelope (%s); no farther file replaces it, and %s gets the O4 fallback values' % (d, best[4], d), flush=True)
    return out
def check_prior(pri, det):
    bad = [k for k, v in pri.items() if hasattr(v, 'sigma') and not (v.sigma > 0)]
    if bad: cal_refuse('calibration prior of %s has node sigma <= 0: %s' % (det, bad[:6]))
O4_ENVELOPE = {
    'H1': dict(broad=(0.133, 0.174533), covered=(20.0, 2000.0), bands=[],
               quote='arXiv:2608.23477v1 Sec. II.E Table II: "Maximum strain calibration uncertainties at 68% credible level (CL) ... for O4b and O4c1" (LHO 13.3 % in O4c1); '
                     'arXiv:2411.14607v1 Sec. II.A: "For O4, the strain calibration uncertainty was measured to be 10% in magnitude and 10 deg in phase from 20 Hz to 2 kHz"'),
    'L1': dict(broad=(0.133, 0.174533), covered=(20.0, 2000.0), bands=[],
               quote='as H1 (the largest LIGO values over detectors and sub-runs; LLO maxima 4.1 %/5.1 deg O4a, 4.0 %/2.9 deg O4b, 1.9 %/1.2 deg O4c1)'),
    'V1': dict(broad=(0.03, 0.040), covered=(10.0, 2000.0), bands=[(49.0, 51.0, 0.20, 0.50), (149.0, 151.0, 0.04, 0.020)], timing_s=5e-6,
               quote='arXiv:2607.19273v1 abstract: "around 2-3% in amplitude and below 30 mrad in phase in the 10-2000 Hz frequency band, with the exception of larger '
                     'uncertainties around 50 Hz and 150 Hz"; Sec. 9: "typically at the level of 2.5% in modulus, below 40 mrad in phase"; Sec. 7.4: "The uncertainties in the '
                     'vicinity of 50 Hz (49-51 Hz) and 150 Hz (149-151 Hz) were increased ... reaching 20%/50 mrad and 4%/20 mrad respectively" and "the phase uncertainty '
                     'around 50 Hz should be significantly larger, of the order of 500 mrad" (500 mrad used for 49-51 Hz); Sec. 7.4: "below 40 mrad in phase, then increasing at high frequency '
                     'due to the timing uncertainty", with "5 us in timing" (r13: 5 us added in quadrature to the phase at each spline node)'),
}
def envelope_columns_from_offsets(freq, mag_bias, phase_bias, mag_plus, mag_minus, phase_plus, phase_minus):
    f = np.asarray(freq, float); mb = np.asarray(mag_bias, float); pb = np.asarray(phase_bias, float)
    return np.c_[f, mb, pb, mb - np.abs(np.asarray(mag_minus, float)), pb - np.abs(np.asarray(phase_minus, float)), mb + np.abs(np.asarray(mag_plus, float)), pb + np.abs(np.asarray(phase_plus, float))]
def o4_bands(det, fmin, fmax, coverage=None):
    sp = O4_ENVELOPE[det]; c0, c1 = coverage or sp['covered']; om = []
    if fmin < c0: om.append((fmin, min(c0, fmax)))
    if fmax > c1: om.append((max(c1, fmin), fmax))
    return sp['broad'], [b for b in sp['bands'] if b[1] > fmin and b[0] < fmax], om
def o4_prior(d, cov, fmax):
    from bilby.gw.prior import CalibrationPriorDict
    br, bands, om = o4_bands(d, CAL_FMIN, fmax, cov.get(d)); P = CalibrationPriorDict.constant_uncertainty_spline(br[0], br[1], CAL_FMIN, fmax, CAL_NODES, d); check_prior(P, d)
    tm = float(O4_ENVELOPE[d].get('timing_s', 0.0))
    if tm > 0:
        from bilby.core.prior import Gaussian
        for i in range(CAL_NODES):
            fk, pk = 'recalib_%s_frequency_%d' % (d, i), 'recalib_%s_phase_%d' % (d, i)
            if fk not in P or pk not in P: raise SystemExit('ERROR (r13): calibration prior of %s lacks %s or %s' % (d, fk, pk))
            P[pk] = Gaussian(mu=P[pk].mu, sigma=math.sqrt(br[1]**2 + (2*math.pi*float(P[fk].peak)*tm)**2), name=pk, latex_label=P[pk].latex_label)
        check_prior(P, d)
    ex = [(f1, f2, math.sqrt(max(A*A - br[0]**2, 0.0)), math.sqrt(max(Pp*Pp - br[1]**2, 0.0))) for f1, f2, A, Pp in bands]; omd = [(f1, f2, br[0], br[1]) for f1, f2 in om]
    rec = dict(broadband=dict(amplitude=br[0], phase_rad=br[1]), narrow_bands=[dict(f1=f1, f2=f2, amplitude=A, phase_rad=Pp) for f1, f2, A, Pp in bands], coverage=list(cov.get(d) or O4_ENVELOPE[d]['covered']),
               omitted=[[f1, f2] for f1, f2 in om], quote=O4_ENVELOPE[d]['quote'], timing_s=(float(O4_ENVELOPE[d].get('timing_s', 0.0)) or None))
    line = 'broadband %.3f / %.4f rad; narrow bands %s; %s' % (br[0], br[1], ', '.join('%g-%g Hz %.3f / %.3f rad' % b for b in bands) or 'none',
            ('OMITTED BAND(S) WITHOUT A PUBLISHED BOUND: ' + ', '.join('%g-%g Hz' % b for b in om)) if om else 'no omitted band')
    if tm > 0: line += '; phase with %.1f us timing in quadrature (%.4f rad at %.0f Hz)' % (tm*1e6, math.sqrt(br[1]**2 + (2*math.pi*fmax*tm)**2), fmax)
    return P, ex, omd, rec, line
def released_prior(d, path, conv_d, cov, fmax):
    import tempfile
    from bilby.gw.prior import CalibrationPriorDict
    st, arr, note, info = read_envelope_info(path)
    if st == 'ok':
        offs = note == 'offsets'; fn = path
        if offs: fd, fn = tempfile.mkstemp(suffix='_%s_envelope.txt' % d); os.close(fd); np.savetxt(fn, arr)
        try: P = CalibrationPriorDict.from_envelope_file(fn, CAL_FMIN, fmax, CAL_NODES, d, correction_type=conv_d)
        finally:
            if offs: os.remove(fn)
        badn = [k for k, v in P.items() if hasattr(v, 'sigma') and not (v.sigma > 0)]
        if not badn:
            lo, hi = rel_widths(arr); w = np.maximum(lo, hi); i = int(np.argmax(w))
            rec = dict(file=path, sha256=_sha256(path), convention=conv_d, offsets_converted=offs, used=True, max_rel_width=float(w[i]), max_rel_width_hz=float(arr[i, 0]))
            return P, [], [], rec, 'ENVELOPE %s: %s used (%s form, convention %s; largest relative 1-sigma magnitude width %.3f at %.1f Hz)' % (d, path, note, conv_d, w[i], arr[i, 0])
        st, note, info = 'bad', 'node sigma <= 0 in the prior built from it: %s' % badn[:3], dict(rule='node sigma <= 0', frequency_hz=None, width=None)
    P, ex, omd, orec, line = o4_prior(d, cov, fmax)
    rec = dict(file=path, sha256=_sha256(path), used=False, reason=note, rule=info['rule'], frequency_hz=info['frequency_hz'], width=info['width'], fallback='O4'); rec.update(orec)
    return P, ex, omd, rec, 'ENVELOPE %s NOT USED: %s: %s -> %s gets the O4 fallback values (%s)' % (d, path, note, d, line)
def missing_prior(d, dirpath, cov, fmax):
    P, ex, omd, orec, line = o4_prior(d, cov, fmax); where = dirpath or '(no envelope folder given)'
    rec = dict(file=None, sha256=None, used=False, reason='no released envelope found for %s under %s' % (d, where), rule='no released envelope', frequency_hz=None, width=None, fallback='O4'); rec.update(orec)
    return P, ex, omd, rec, 'ENVELOPE %s NOT USED: no released envelope found for %s under %s -> O4 fallback values for %s (%s)' % (d, d, where, d, line)
def cal_classes():
    g = globals()
    if 'FastCubicSpline' in g: return g['FastCubicSpline'], g['BandedCubicSpline']
    from bilby.gw.detector.calibration import CubicSpline
    class FastCubicSpline(CubicSpline):
        def _matrix(self, f):
            c = getattr(self, '_spline_cache', None)
            if c is not None and c[0].shape == f.shape and np.array_equal(c[0], f): return c[1]
            l = (np.log10(f) - self.log_spline_points[0]) / self.delta_log_spline_points
            prev = np.clip(np.floor(l).astype(int), a_min=0, a_max=self.n_points - 2); b = l - prev; a = 1 - b; cc = (a**3 - a) / 6; d = (b**3 - b) / 6
            E = np.eye(self.n_points); C = self.nodes_to_spline_coefficients
            M = a[:, None] * E[prev] + b[:, None] * E[prev + 1] + cc[:, None] * (E[prev] @ C) + d[:, None] * (E[prev + 1] @ C)
            self._spline_cache = (np.array(f, copy=True), M); return M
        def _deltas(self, f, **params):
            if f.ndim != 1: raise ValueError('FastCubicSpline (r10): the frequency array must be one-dimensional, got shape %s' % (f.shape,))
            if f.size > CAL_MAX_MATRIX:
                l = (np.log10(f) - self.log_spline_points[0]) / self.delta_log_spline_points
                prev = np.clip(np.floor(l).astype(int), a_min=0, a_max=self.n_points - 2); b = l - prev; a = 1 - b; cc = (a**3 - a) / 6; d = (b**3 - b) / 6
                self.set_calibration_parameters(**params)
                return self._evaluate_spline('amplitude', a, b, cc, d, prev), self._evaluate_spline('phase', a, b, cc, d, prev)
            M = self._matrix(f); self.set_calibration_parameters(**params)
            A = np.array([self.params['amplitude_%d' % i] for i in range(self.n_points)]); P = np.array([self.params['phase_%d' % i] for i in range(self.n_points)])
            return M @ A, M @ P
        def get_calibration_factor(self, frequency_array, **params):
            f = np.asarray(frequency_array); da, dp = self._deltas(f, **params)
            return (1 + da) * (2 + 1j * dp) / (2 - 1j * dp)
    class BandedCubicSpline(FastCubicSpline):
        def __init__(self, prefix, minimum_frequency, maximum_frequency, n_points, bands):
            super().__init__(prefix=prefix, minimum_frequency=minimum_frequency, maximum_frequency=maximum_frequency, n_points=n_points)
            self.bands = [(float(f1), float(f2), ka, kp) for f1, f2, ka, kp in bands]
        def __repr__(self):
            return self.__class__.__name__ + "(prefix='%s', minimum_frequency=%s, maximum_frequency=%s, n_points=%s, bands=%s)" % (self.prefix, self.minimum_frequency,
                   self.maximum_frequency, self.n_points, self.bands)
        def get_calibration_factor(self, frequency_array, **params):
            f = np.asarray(frequency_array); da, dp = self._deltas(f, **params)
            for f1, f2, ka, kp in self.bands:
                m = (f >= f1) & (f <= f2)
                if ka: da = da + m * self.params[ka]
                if kp: dp = dp + m * self.params[kp]
            return (1 + da) * (2 + 1j * dp) / (2 - 1j * dp)
    for c in (FastCubicSpline, BandedCubicSpline): c.__module__ = __name__; c.__qualname__ = c.__name__; g[c.__name__] = c
    return FastCubicSpline, BandedCubicSpline
def cal_band_keys(d, f1, f2):
    return 'nb%gto%g_amplitude' % (f1, f2), 'nb%gto%g_phase' % (f1, f2)
def cal_resolve(used, trig, fmax):
    spec = os.environ.get('EP_CAL', ''); expl_s = os.environ.get('EP_ENVELOPES', ''); conv_s = os.environ.get('EP_CAL_CONVENTION', '')
    if not (spec == 'o4' or spec.startswith('envelope:')): cal_refuse('EP_CAL must be envelope:DIR (the released envelopes nearest the event, O4 fallback per detector '
                                                                      'without one) or o4 (the O4 fallback for every detector), got %r' % spec)
    if spec == 'o4' and expl_s: cal_refuse('EP_ENVELOPES is set but EP_CAL=o4')
    try: expl = dict(x.split('=', 1) for x in expl_s.split(',') if x.strip()); conv = dict(CAL_CONV_DEFAULT); conv.update(dict(x.split(':', 1) for x in conv_s.split(',') if x.strip()))
    except ValueError: cal_refuse('EP_ENVELOPES must be DET=FILE[,DET=FILE] and EP_CAL_CONVENTION DET:data|template[,...], got %r and %r' % (expl_s, conv_s))
    bad = [k for k in list(expl) + list(conv) if k not in SITE_NAMES]; badc = {k: v for k, v in conv.items() if v not in ('data', 'template')}
    if bad: cal_refuse('unknown detector(s) %s in EP_ENVELOPES / EP_CAL_CONVENTION' % bad)
    if badc: cal_refuse('unknown correction convention(s) %s in EP_CAL_CONVENTION (data or template)' % badc)
    dirpath = spec[len('envelope:'):] if spec != 'o4' else None
    if dirpath is not None and not dirpath and not expl: cal_refuse('EP_CAL=envelope: needs a folder or EP_ENVELOPES')
    if dirpath and not os.path.isdir(dirpath): cal_refuse('envelope folder %s does not exist' % dirpath)
    env = nearest_envelopes(dirpath or None, used, trig, explicit=expl or None) if dirpath is not None else {}
    per, rec_id, sha = {}, {}, {}
    for d in used:
        if dirpath is not None and env.get(d) is not None:
            if d not in conv: cal_refuse('no correction convention for %s (EP_CAL_CONVENTION)' % d)
            P, ex, om, rec, line = released_prior(d, env[d], conv[d], {}, fmax)
        else:
            if d not in O4_ENVELOPE: cal_refuse('%s has no usable released envelope and the plan has no O4 fallback values for it (H1, L1, V1 only)' % d)
            if dirpath is not None: P, ex, om, rec, line = missing_prior(d, dirpath, {}, fmax)
            else: P, ex, om, rec, line = o4_prior(d, {}, fmax); line = 'O4 ENVELOPE %s: %s' % (d, line); rec = dict(rec, used=False, reason='EP_CAL=o4', fallback='O4')
        print(line, flush=True)
        if om: cal_refuse('the O4 fallback of %s has no published bound for %s Hz (inside %g-%g Hz)' % (d, ', '.join('%g-%g' % (a, b) for a, b, _, _ in om), CAL_FMIN, fmax))
        bands, bp, bd = [], {}, []
        for f1, f2, sa, sp in ex:
            ka, kp = cal_band_keys(d, f1, f2); ka, kp = (ka if sa > 0 else None), (kp if sp > 0 else None)
            if not (ka or kp): continue
            bands.append((f1, f2, ka, kp)); bd.append(dict(f1=f1, f2=f2, amplitude_parameter=('recalib_%s_%s' % (d, ka) if ka else None), amplitude_sigma=(sa if ka else None),
                                                         phase_parameter=('recalib_%s_%s' % (d, kp) if kp else None), phase_sigma=(sp if kp else None)))
            if ka: bp['recalib_%s_%s' % (d, ka)] = sa
            if kp: bp['recalib_%s_%s' % (d, kp)] = sp
        nodes = {q: [[float(P['recalib_%s_%s_%d' % (d, q, i)].mu), float(P['recalib_%s_%s_%d' % (d, q, i)].sigma)] for i in range(CAL_NODES)] for q in ('amplitude', 'phase')}
        if rec.get('used'):
            src = dict(source='released envelope', file=os.path.basename(rec['file']), convention=rec['convention'], form=('offsets, converted' if rec['offsets_converted'] else 'absolute'),
                       largest_relative_width=rec['max_rel_width'], largest_relative_width_hz=rec['max_rel_width_hz'])
        else:
            src = dict(source='O4 fallback', reason=(rec['reason'] if rec.get('file') or rec['reason'] == 'EP_CAL=o4' else 'no released envelope found'),
                       released_file_not_used=(os.path.basename(rec['file']) if rec.get('file') else None), broadband=rec['broadband'], narrow_bands=rec['narrow_bands'], quote=rec['quote'])
        rec_id[d] = dict(src, nodes_mu_sigma=nodes, narrow_band_parameters=bd); sha[d] = rec.get('sha256')
        per[d] = dict(prior=P, bands=bands, band_priors=bp, statement=line)
    settings = dict(sampled=True, nodes=CAL_NODES, fmin=CAL_FMIN, fmax=float(fmax),
                    model='cubic spline per detector, nodes spaced evenly in ln f (bilby CubicSpline, LIGO-T1400682; factor (1 + dA)(2 + i dphi)/(2 - i dphi)) evaluated by an exact '
                          'precomputed linear map (FastCubicSpline, as an earlier program); O4-fallback narrow bands as extra sampled boxcar terms (BandedCubicSpline)',
                    prior=('released envelopes nearest the event (bilby CalibrationPriorDict.from_envelope_file; LIGO data, Virgo template convention), O4 fallback per detector '
                           'without a usable one' if dirpath is not None else 'O4 fallback for every detector (EP_CAL=o4)'), detectors=rec_id)
    return per, settings, sha
def cal_zero(priors):
    return {k: 0.0 for k, v in priors.items() if k.startswith('recalib_') and hasattr(v, 'sigma')}
def cal_reference_factor(ifo_name, model, f, params):
    from bilby.gw.detector.calibration import CubicSpline
    K = CubicSpline(prefix='recalib_%s_' % ifo_name, minimum_frequency=model.minimum_frequency, maximum_frequency=model.maximum_frequency,
                    n_points=model.n_points).get_calibration_factor(f, **params)
    bands = getattr(model, 'bands', [])
    if not bands: return K
    da = np.abs(K) - 1; dp = 2 * np.tan(np.angle(K) / 2)
    for f1, f2, ka, kp in bands:
        m = (f >= f1) & (f <= f2)
        if ka: da = da + m * params['recalib_%s_%s' % (ifo_name, ka)]
        if kp: dp = dp + m * params['recalib_%s_%s' % (ifo_name, kp)]
    return (1 + da) * (2 + 1j * dp) / (2 - 1j * dp)
def cal_startup_check(like, priors):
    rng = np.random.default_rng(20261210); fb = np.asarray(like.banded_frequency_points, float); worst = 0.0; z = cal_zero(priors); one = True; nb = {}
    keys = [k for k in z]
    for j in range(3):
        p = {k: float(priors[k].mu + priors[k].sigma * rng.standard_normal()) for k in keys}
        for ifo in like.interferometers:
            m = ifo.calibration_model; q = {k: v for k, v in p.items() if k.startswith('recalib_%s_' % ifo.name)}
            worst = max(worst, float(np.max(np.abs(m.get_calibration_factor(fb, **q) - cal_reference_factor(ifo.name, m, fb, q)))))
    for ifo in like.interferometers:
        m = ifo.calibration_model; q = {k: v for k, v in z.items() if k.startswith('recalib_%s_' % ifo.name)}; K0 = m.get_calibration_factor(fb, **q)
        one = one and bool(np.array_equal(K0, np.ones_like(K0)))
        for f1, f2, ka, kp in getattr(m, 'bands', []): nb['%s %g-%g Hz' % (ifo.name, f1, f2)] = int(np.sum((fb >= f1) & (fb <= f2)))
    print('CALIBRATION CHECK (r10): %s; %d free calibration parameters; factor against bilby CubicSpline at 3 prior draws on the %d multibanded points: max |difference| %.2e; '
          'all parameters 0 -> factor exactly 1: %s%s' % (', '.join('%s %s' % (i.name, i.calibration_model.__class__.__name__) for i in like.interferometers), len(keys), len(fb), worst, one,
          ('; multibanded points inside the narrow bands: %s' % nb) if nb else ''), flush=True)
    if not (worst < 1e-12 and one): raise SystemExit('CALIBRATION CHECK FAILED (r10): max |difference| %.3e, factor 1 at zero: %s' % (worst, one))
    return dict(max_abs_diff=worst, zero_is_one=one, narrow_band_points=nb)
def cal_test(like, priors, n=20, seed=1):
    import bilby
    from bilby.core.utils import random as brandom
    class _Ref(bilby.gw.detector.calibration.Recalibrate):
        def __init__(self, name, model): super().__init__(prefix='recalib_%s_' % name); self._n, self._m = name, model
        def get_calibration_factor(self, frequency_array, **params):
            return cal_reference_factor(self._n, self._m, np.asarray(frequency_array), {k: v for k, v in params.items() if k.startswith(self.prefix)})
    ifos = like.interferometers; models = {i.name: i.calibration_model for i in ifos}; z = cal_zero(priors); brandom.seed(seed); d0, d1 = [], []
    try:
        for _ in range(n):
            s = priors.sample(); like.parameters.update(s); a = float(like.log_likelihood_ratio())
            for i in ifos: i.calibration_model = _Ref(i.name, models[i.name])
            b = float(like.log_likelihood_ratio())
            for i in ifos: i.calibration_model = models[i.name]
            like.parameters.update(z); c0 = float(like.log_likelihood_ratio())
            for i in ifos: i.calibration_model = bilby.gw.detector.calibration.Recalibrate()
            c1 = float(like.log_likelihood_ratio())
            for i in ifos: i.calibration_model = models[i.name]
            d1.append(abs(a - b)); d0.append(abs(c0 - c1))
    finally:
        for i in ifos: i.calibration_model = models[i.name]
    ok = max(d0) == 0.0 and max(d1) < 1e-9; band = any(getattr(m, 'bands', None) for m in models.values())
    print('TEST CAL (r10): %d prior draws: max |ln L(every calibration parameter 0) - ln L(no calibration model)| = %.3e (exact equality required); max |ln L(run models) - '
          'ln L(bilby CubicSpline%s)| = %.3e (< 1e-9) -> %s' % (n, max(d0), ' plus the narrow-band terms' if band else '', max(d1), 'PASSED' if ok else 'FAILED'), flush=True)
    return dict(ok=ok, max_zero_vs_none=max(d0), max_vs_bilby=max(d1))
def resolve(rawdirs, work, tag, model, chi, table=None):
    od = os.path.join(work, tag); seg = json.load(open(os.path.join(od, 'segment.json')))
    tg = json.load(open(os.path.join(od, 'gates.json'))) if os.environ.get('EP_GATES', '1') == '1' else {}; tg = {k: v for k, v in tg.items() if v}
    cf = os.path.join(od, 'cat2_gates.json'); c2 = json.load(open(cf)) if os.path.exists(cf) else {}; c2 = {k: v for k, v in c2.items() if v}
    NT = nt_settings(seg)
    TRIG, DUR, FLO, START = seg['event_t'], seg['dur'], seg['flo'], seg['start']
    MC_LO, MC_HI = float(os.environ['EP_MC_LO']), float(os.environ['EP_MC_HI']); amax = float(chi); assert model in ('NS', 'BH') and 0 < amax < 1 and 0 < MC_LO < MC_HI
    DMAX = float(os.environ.get('EP_DMAX', 300.0)); assert DMIN < DMAX < np.inf, 'need 5 < EP_DMAX < inf'
    FMAX = float(os.environ.get('EP_FMAX', 1600.0)); assert FLO < FMAX <= 2048.0
    ROLLOFF = float(os.environ.get('EP_ROLLOFF', 0.4)); assert 0 <= ROLLOFF < DUR/2, 'roll-off outside [0, DUR/2)'
    assert model == 'BH' or amax <= 0.7, 'NS spin bound above the declared NS spin prior bound 0.7'
    tsha = None
    if model == 'NS':
        assert table and os.path.basename(table) == TABLE_NUC, 'NS runs use only the nucleonic table %s, got %r' % (TABLE_NUC, table)
        tsha = _sha256(table); assert tsha == TABLE_NUC_SHA256, '%s differs from the expected table (sha256 %s)' % (table, tsha)
    NDL = int(np.ceil(round((DMAX - DMIN)/0.1, 6))) + 1; used = list(seg['used']); fl = {det: files_for(rawdirs, det) for det in used}
    CAL, cal_set, cal_sha = cal_resolve(used, TRIG, FMAX)
    strain = None if (NT and NT['mode'] in ('gauss', 'zero')) else {det: [[os.path.basename(f), _sha256(f)] for s, d, f, r in fl[det] if s < START + DUR + PAD and s + d > START - PAD] for det in used}
    settings = dict(code='event_protocol', model=model, spin_bound=amax, fmax=FMAX, flo=FLO, fs=4096.0, dur=DUR, start=START, trig=TRIG, mc_lo=MC_LO, mc_hi=MC_HI,
        q_min=0.125, q_max=1.0, dmin=DMIN, dmax=DMAX, z_table=dict(cosmology='Planck15', nodes=NDL, method='bilby luminosity_distance_to_redshift at the nodes, linear interpolation, error outside'),
        detectors=used, input_rate={det: fl[det][0][3] for det in used}, decimation=('scipy.signal.decimate q=4, IIR order-8 Chebyshev I, zero phase' if any(fl[det][0][3] != FS_I for det in used) else None),
        transient_gates=(tg or None), cat2_gates=(c2 or None), gate_half_width=GH, gate_taper=GT, gate_shape='inverse Tukey: zero within the half-width, cosine taper over the taper width',
        rolloff=ROLLOFF, highpass='Butterworth order 8, 15 Hz, sosfiltfilt', psd_rule=seg.get('psd_rule'), bilby_incorrect_psd_normalization=os.environ.get('BILBY_INCORRECT_PSD_NORMALIZATION', ''),
        likelihood='MBGravitationalWaveTransient, phase marginalised, reference_chirp_mass = mc_lo, distance sampled (UniformSourceFrame, Planck15), detector calibration sampled (cubic spline, %d nodes per detector)' % CAL_NODES, time_prior='trig +- 0.1 s',
        mass_prior='UniformInComponentsChirpMass, UniformInComponentsMassRatio', spin_prior='AlignedSpin, a uniform on [0, spin_bound]',
        waveform='TaylorF2; NS: Lambda_i from the table at source-frame masses, dQuadMon_i = kappa(Lambda_i) - 1 passed explicitly, Roche/contact 2 % tanh taper, eos_valid constraint; '
                 'BH: Lambda 0, dQuadMon 0, f_ISCO 2 % tanh taper', calibration=cal_set)
    inputs = dict(code_sha256=_sha256(os.path.abspath(__file__)), eos_indexed_sha256=(_sha256(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eos_indexed.py')) if model == 'NS' else None),
        table_sha256=tsha, psd_sha256={det: _sha256(os.path.join(od, f'{det}_offsource_psd.txt')) for det in used}, strain_sha256=strain, calibration_envelope_sha256=cal_sha)
    if NT: settings['noise_test'] = NT['kind']; settings['noise_test_detail'] = NT['detail']; inputs['noise_test'] = dict(params_sha256=NT['params_sha256'])
    label = f'{tag}' + ('_nt' + NT['tag'] if NT else '') + f'_epf{FMAX:g}' + CAL_TAG + f'_{model}_chi{amax}' + (('_' + os.path.basename(table).replace('lambda_table_', '').replace('.npz', '')) if model == 'NS' else '') + ('' if tg else '_nogates') + f'_dmax{DMAX:g}' + f'_mc{MC_LO:.5f}-{MC_HI:.5f}'
    return dict(NT=NT, od=od, seg=seg, GATES=tg, CAT2=c2, TRIG=TRIG, DUR=DUR, FLO=FLO, START=START, MC_LO=MC_LO, MC_HI=MC_HI, amax=amax, DMAX=DMAX, FMAX=FMAX, ROLLOFF=ROLLOFF, NDL=NDL,
                settings=settings, inputs=inputs, label=label, model=model, table=table, CAL=CAL)
def identity(R, nlive, npool, seed):
    import scipy, h5py, astropy, bilby, dynesty, lal, lalsimulation as ls
    st = dict(R['settings'], sampler='dynesty', sample='acceptance-walk', naccept=60, nlive=int(nlive), npool=int(npool), check_point_delta_t=900, check_point_plot=False, seed=int(seed))
    ver = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__, h5py=h5py.__version__, astropy=astropy.__version__, bilby=bilby.__version__,
               dynesty=dynesty.__version__, lal=lal.__version__, lalsimulation=ls.__version__)
    ident = dict(schema=CAL_SCHEMA, settings=st, inputs=R['inputs'], versions=ver)
    return ident, hashlib.sha256(_canon(ident).encode()).hexdigest()[:12], repeat_key_of(ident)
def repeat_key_of(ident): return hashlib.sha256(_canon(dict(ident, settings=dict(ident['settings'], seed=None, npool=None))).encode()).hexdigest()[:12]
def _diff(a, b, p=''):
    if isinstance(a, dict) and isinstance(b, dict): return [x for k in sorted(set(a) | set(b)) for x in _diff(a.get(k, '<missing>'), b.get(k, '<missing>'), p + '/' + str(k))]
    return [] if a == b else [p or '/']
def config_check(outdir, label, cfg_path, cfg_text, write):
    if os.path.exists(cfg_path):
        old = open(cfg_path).read()
        if old != cfg_text:
            try: why = 'differs at ' + ', '.join(_diff(json.loads(old), json.loads(cfg_text))[:12])
            except ValueError as e: why = 'unreadable (%s)' % e
            raise SystemExit('ERROR: %s exists and %s; refusing to run or resume this label: start a separately named run' % (cfg_path, why))
        print('CONFIG %s exists and matches this configuration exactly' % cfg_path, flush=True); return
    old = [x for x in ('_resume.pickle', '_dynesty.pickle', '_result.json', '_checkpoint_resume.pickle') if os.path.exists(os.path.join(outdir, label + x))]
    if old: raise SystemExit('ERROR: %s holds %s of this label but no %s: the configuration cannot be checked; refusing to resume' % (outdir, old, os.path.basename(cfg_path)))
    if not write: print('CONFIG %s not present (written just before sampling)' % cfg_path, flush=True); return
    os.makedirs(outdir, exist_ok=True)
    try:
        with open(cfg_path, 'x') as fh: fh.write(cfg_text)
    except FileExistsError: return config_check(outdir, label, cfg_path, cfg_text, False)
    print('CONFIG written %s' % cfg_path, flush=True)
def build(rawdirs, work, tag, model, chi, table=None, R=None):
    import bilby, lal, lalsimulation as ls
    from scipy.signal import butter, sosfiltfilt
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import eos_indexed as EI
    if R is None: R = resolve(rawdirs, work, tag, model, chi, table)
    od, seg, GATES, CAT2 = R['od'], R['seg'], R['GATES'], R['CAT2']; TRIG, DUR, FLO, START = R['TRIG'], R['DUR'], R['FLO'], R['START']; FS = 4096.0
    MC_LO, MC_HI, amax, DMAX, FMAX, ROLLOFF = R['MC_LO'], R['MC_HI'], R['amax'], R['DMAX'], R['FMAX'], R['ROLLOFF']
    TAB = EI.EOSTable(table) if model == 'NS' else None; Rtab = TAB.R if TAB is not None else None
    _DL = np.linspace(DMIN, DMAX, R['NDL']); _Z = bilby.gw.conversion.luminosity_distance_to_redshift(_DL)
    def z_of_dl(d):
        if not (_DL[0] <= d <= _DL[-1]): raise ValueError('z_of_dl: d_L = %r Mpc is outside the z(d_L) table [%r, %r] Mpc' % (d, _DL[0], _DL[-1]))
        return float(np.interp(d, _DL, _Z))
    def f_isco(m_total_det): return 1.0/(6**1.5*np.pi*m_total_det*lal.MTSUN_SI)
    def ns_lambdas(eos_index, mass_1, mass_2, luminosity_distance):
        z = z_of_dl(luminosity_distance); s1, s2 = mass_1/(1 + z), mass_2/(1 + z); return z, s1, s2, TAB.lam(eos_index, s1), TAB.lam(eos_index, s2)
    def kappa(L): return 1.0 if L <= 0 else float(ls.SimUniversalRelationQuadMonVSlambda2Tidal(L))
    def f_contact_or_rl(m1, m2, R1, R2):
        q = m2/m1; rl = 0.49*q**(2/3)/(0.6*q**(2/3) + np.log(1 + q**(1/3))); a = max(R2/rl, R1 + R2)
        return 1/np.pi*np.sqrt(6.674e-11*(m1 + m2)*1.98847e30/(a*1e3)**3)
    ifos = bilby.gw.detector.InterferometerList([])
    for det in seg['used']:
        if R.get('NT') and R['NT']['mode'] in ('gauss', 'zero'): xx = nt_noise(det, od, START, DUR, R['NT']); dt = 1/FS_I
        else:
            xx, dq, names = read_span(rawdirs, det, START - 64, START + DUR + 64); dt = 1/FS_I; assert not np.isnan(xx).any()
            sos = butter(8, 15.0, btype='highpass', fs=1/dt, output='sos'); xx = sosfiltfilt(sos, xx)
            xx = xx[64*FS_I:(64 + DUR)*FS_I]
        for tc in CAT2.get(det, []): xx = gate(xx, round(1/dt), tc)
        if det in CAT2: print('%s CBC_CAT2 gates at t - START = %s s: %d samples zeroed' % (det, CAT2[det], int(np.sum(xx == 0))), flush=True)
        for tc in GATES.get(det, []): xx = gate(xx, round(1/dt), tc)
        if det in GATES: print('%s gated at t - START = %s s (half-width %.2f s, taper %.2f s): %d samples zeroed' % (det, GATES[det], GH, GT, int(np.sum(xx == 0))), flush=True)
        ifo = bilby.gw.detector.get_empty_interferometer(det); ifo.strain_data.roll_off = ROLLOFF
        ifo.strain_data.set_from_time_domain_strain(xx, sampling_frequency=round(1/dt), duration=DUR, start_time=START)
        P = np.loadtxt(os.path.join(od, f'{det}_offsource_psd.txt')); ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(frequency_array=P[:, 0], psd_array=P[:, 1])
        ifo.minimum_frequency = FLO; ifo.maximum_frequency = FMAX; ifos.append(ifo)
    priors = bilby.gw.prior.BBHPriorDict(aligned_spin=True)
    for k in ('mass_1', 'mass_2', 'chi_1', 'chi_2', 'geocent_time'): priors.pop(k, None)
    priors['chirp_mass'] = bilby.gw.prior.UniformInComponentsChirpMass(minimum=MC_LO, maximum=MC_HI, name='chirp_mass')
    priors['mass_ratio'] = bilby.gw.prior.UniformInComponentsMassRatio(minimum=0.125, maximum=1.0, name='mass_ratio')
    for k in ('chi_1', 'chi_2'): priors[k] = bilby.gw.prior.AlignedSpin(a_prior=bilby.core.prior.Uniform(0, amax), name=k)
    priors['luminosity_distance'] = bilby.gw.prior.UniformSourceFrame(minimum=DMIN, maximum=DMAX, name='luminosity_distance', unit='Mpc')
    priors['geocent_time'] = bilby.core.prior.Uniform(TRIG - 0.1, TRIG + 0.1, name='geocent_time')
    if model == 'NS': priors['eos_index'] = bilby.core.prior.Uniform(0, TAB.n(), name='eos_index')
    def ns_constraint_conversion(sample):
        out = bilby.gw.prior.BBHPriorDict.default_conversion_function(priors, sample)
        if 'eos_index' in out:
            arr = [np.atleast_1d(out[k]) for k in ('eos_index', 'mass_1', 'mass_2', 'luminosity_distance')]
            v = np.array([float(all(np.isfinite(ns_lambdas(e, a, b, dl)[3:]))) for e, a, b, dl in zip(*np.broadcast_arrays(*arr))])
            out['eos_valid'] = v if np.ndim(out['eos_index']) else float(v[0])
        return out
    if model == 'NS':
        priors.conversion_function = ns_constraint_conversion; priors['eos_valid'] = bilby.core.prior.Constraint(minimum=0.5, maximum=1.5, name='eos_valid')
    GUARD = [0]
    def src_pbh(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, **kw):
        return src(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, eos_index=None, **kw)
    def src(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, eos_index=None, **kw):
        kw = dict(kw); fq = np.asarray(kw.get('frequencies', frequency_array)); fc = None; l1 = l2 = 0.0
        if model == 'NS':
            z, s1, s2, l1, l2 = ns_lambdas(eos_index, mass_1, mass_2, luminosity_distance)
            if not (np.isfinite(l1) and np.isfinite(l2)):
                GUARD[0] += 1
                if GUARD[0] <= 3: print('WARNING guard: NS waveform asked outside the EOS row range (count %d)' % GUARD[0], flush=True)
                return {k: np.zeros(len(fq), complex) for k in ('plus', 'cross')}
            r = TAB.rows[int(np.clip(np.floor(eos_index), 0, TAB.n() - 1))]; R1 = float(np.interp(s1, TAB.M, Rtab[r])); R2 = float(np.interp(s2, TAB.M, Rtab[r]))
            hi, lo = (s1, s2) if s1 >= s2 else (s2, s1); Rh, Rl = (R1, R2) if s1 >= s2 else (R2, R1); fc = f_contact_or_rl(hi, lo, Rh, Rl)/(1 + z)
        else: fc = f_isco(mass_1 + mass_2)
        k1, k2 = kappa(l1), kappa(l2)
        if model == 'NS' and KAPPA_SCALE is not None: k1, k2 = k1*KAPPA_SCALE(l1), k2*KAPPA_SCALE(l2)
        kw['dQuadMon1'] = k1 - 1.0; kw['dQuadMon2'] = k2 - 1.0
        h = bilby.gw.source.binary_neutron_star_frequency_sequence(frequency_array, mass_1=mass_1, mass_2=mass_2, luminosity_distance=luminosity_distance, a_1=a_1, tilt_1=tilt_1,
                phi_12=phi_12, a_2=a_2, tilt_2=tilt_2, phi_jl=phi_jl, lambda_1=l1, lambda_2=l2, theta_jn=theta_jn, phase=phase, **kw)
        if fc is not None:
            W = 0.5*(1 - np.tanh((fq - fc)/(0.02*fc)))
            for k in h: h[k] = h[k]*W
        return h
    wfg = bilby.gw.waveform_generator.WaveformGenerator(duration=DUR, sampling_frequency=FS, start_time=START, frequency_domain_source_model=(src if model == 'NS' else src_pbh),
            parameter_conversion=lambda p: bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters(dict(p)), waveform_arguments=dict(waveform_approximant='TaylorF2', reference_frequency=FLO))
    NTR = None
    if R.get('NT'):
        NT = R['NT']; inj = dict(NT['inj'])
        def nt_src_bh(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, **kw):
            kw = dict(kw); fq = np.asarray(kw.get('frequencies', frequency_array)); fc = f_isco(mass_1 + mass_2); kw['dQuadMon1'] = kappa(0.0) - 1.0; kw['dQuadMon2'] = kappa(0.0) - 1.0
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
        conv = bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters(dict(inj))[0]
        wg = bilby.gw.waveform_generator.WaveformGenerator(duration=DUR, sampling_frequency=FS, start_time=START, frequency_domain_source_model=nt_src_inj,
                parameter_conversion=lambda p: bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters(dict(p)), waveform_arguments=dict(waveform_approximant='TaylorF2', reference_frequency=FLO))
        fa = wg.frequency_array; band = (fa >= FLO) & (fa <= FMAX); fb = fa[band]
        a = {k: conv[k] for k in ('mass_1', 'mass_2', 'luminosity_distance', 'a_1', 'tilt_1', 'phi_12', 'a_2', 'tilt_2', 'phi_jl', 'theta_jn', 'phase')}
        wa = dict(frequencies=fb, waveform_approximant='TaylorF2', reference_frequency=FLO); hb = nt_src_bh(fb, **a, **wa)
        same = 'not applicable (NS recovery model)'
        if model == 'BH':
            hr = src_pbh(fb, **a, **wa); same = all(np.array_equal(hb[k], hr[k]) for k in ('plus', 'cross'))
            if not same: raise SystemExit('ERROR: the injection source differs from the recovery source src_pbh at the injection point')
        noise = {i.name: i.frequency_domain_strain.copy() for i in ifos}; pols = ifos.inject_signal(parameters=inj, waveform_generator=wg)[0]
        sig = {i.name: i.get_detector_response(pols, inj) for i in ifos}
        if not all(np.array_equal(i.frequency_domain_strain, noise[i.name] + sig[i.name]) for i in ifos): raise SystemExit('ERROR: the data are not noise plus signal')
        NTR = dict(inj=inj, band=band, noise=noise, signal=sig, same=same)
    Fast, Banded = cal_classes(); CAL = R['CAL']
    for ifo in ifos:
        c = CAL[ifo.name]; kw = dict(prefix='recalib_%s_' % ifo.name, minimum_frequency=CAL_FMIN, maximum_frequency=FMAX, n_points=CAL_NODES)
        ifo.calibration_model = Banded(bands=c['bands'], **kw) if c['bands'] else Fast(**kw)
        priors.update(c['prior'])
        for k, s in c['band_priors'].items(): priors[k] = bilby.core.prior.Gaussian(mu=0.0, sigma=s, name=k, boundary='reflective')
    priors._resolve_conditions()
    like = bilby.gw.likelihood.MBGravitationalWaveTransient(interferometers=ifos, waveform_generator=wfg, reference_chirp_mass=MC_LO, priors=priors, phase_marginalization=True)
    if not all(abs(i.strain_data.roll_off - ROLLOFF) < 1e-12 and abs(i.strain_data.alpha - 2*ROLLOFF/DUR) < 1e-15 for i in ifos): raise SystemExit('ERROR: roll-off not applied')
    print('ROLL-OFF: ' + ', '.join('%s %.3f s (Tukey alpha %.4e)' % (i.name, i.strain_data.roll_off, i.strain_data.alpha) for i in ifos), flush=True)
    R['CAL_ZERO'] = cal_zero(priors); R['CAL_CHECK'] = cal_startup_check(like, priors)
    R['z_of_dl'], R['DL'], R['guard'] = z_of_dl, _DL, GUARD
    if NTR: R['NT_CHECK'] = nt_checks(R, like, NTR, model)
    return like, priors, R['label'], R
def cmd_pe(rawdirs, work, tag, outdir, model, chi, nlive, npool, seed, table=None, mode=None):
    import bilby
    if KAPPA_SCALE is not None: raise SystemExit('REFUSED: KAPPA_SCALE is set; it is for the kappa sensitivity check only, never for a run')
    R = resolve(rawdirs, work, tag, model, chi, table); ident, rid, rk = identity(R, nlive, npool, seed)
    label = R['label'] + '_seed%d_nl%d_id%s' % (int(seed), int(nlive), rid); cfg_path = os.path.join(outdir, label + '_config.json')
    cfg_text = json.dumps(dict(run_id=rid, repeat_key=rk, label=label, identity=ident), sort_keys=True, indent=1, allow_nan=False) + '\n'
    print('LABEL %s | RUN_ID %s | repeat_key %s' % (label, rid, rk), flush=True); print('IDENTITY ' + _canon(ident), flush=True)
    config_check(outdir, label, cfg_path, cfg_text, False)
    if mode == 'id': print('ID MODE: label %s, run ID %s; exit before reading strain' % (label, rid), flush=True); return
    like, priors, _, R = build(rawdirs, work, tag, model, chi, table, R=R)
    if mode == 'test':
        import time; from bilby.core.utils import random as brandom; brandom.seed(1); vals = []
        for _ in range(20): like.parameters.update(priors.sample()); vals.append(like.log_likelihood_ratio())
        t0 = time.time()
        for _ in range(20): like.parameters.update(priors.sample()); like.log_likelihood_ratio()
        print('test %s: lnL ratio at 20 prior draws (bilby random seed 1): %s; %.4f s per call' % (label, ' '.join('%.10g' % v for v in vals), (time.time() - t0)/20), flush=True)
        CT = cal_test(like, priors)
        DL, zf = R['DL'], R['z_of_dl']; zr = np.random.default_rng(12345).uniform(DMIN, R['DMAX'], 200); zd = np.atleast_1d(bilby.gw.conversion.luminosity_distance_to_redshift(zr))
        zerr = float(np.max(np.abs(np.array([zf(x) for x in zr]) - zd))); zedge = all(np.isfinite(zf(x)) for x in (DMIN, R['DMAX'])); zout = []
        for x in (DMIN*(1 - 1e-9), R['DMAX']*(1 + 1e-9), float('nan')):
            try: zf(x); zout.append(False)
            except ValueError: zout.append(True)
        print('TEST distance table z(d_L): %d nodes on [%g, %g] Mpc (spacing %.5f); max |interpolated - direct| at 200 random d_L = %.2e; edges finite %s; outside/NaN raise %s'
              % (len(DL), DL[0], DL[-1], DL[1] - DL[0], zerr, zedge, zout), flush=True)
        rid2 = hashlib.sha256(_canon(json.loads(cfg_text)['identity']).encode()).hexdigest()[:12]
        ok = zerr < 1e-8 and zedge and all(zout) and DL[1] - DL[0] <= 0.1 + 1e-12 and rid2 == rid and label.endswith('_id' + rid) and CT['ok']
        print('TEST run identity identity: run ID %s, recomputed %s, label ends with it %s | TEST %s' % (rid, rid2, label.endswith('_id' + rid), 'PASSED' if ok else 'FAILED'), flush=True)
        if not ok: raise SystemExit('TEST FAILED')
        if R.get('NT'): print('TEST NT %s' % ('PASSED' if R.get('NT_CHECK') else 'FAILED'), flush=True)
        return
    config_check(outdir, label, cfg_path, cfg_text, True)
    from bilby.core.utils import random as brandom; brandom.seed(int(seed))
    res = bilby.run_sampler(likelihood=like, priors=priors, sampler='dynesty', nlive=int(nlive), npool=int(npool), outdir=outdir, label=label, sample='acceptance-walk', naccept=60,
                            check_point_delta_t=900, check_point_plot=False, resume=True, seed=int(seed))
    print('RESULT %s: ln Z = %.3f +- %.3f, ln BF(signal/noise) = %.3f' % (label, res.log_evidence, res.log_evidence_err, res.log_bayes_factor), flush=True)
def cmd_dmax(work, tag, mc_hi, ra=None, dec=None):
    import bilby, lal
    from scipy.optimize import minimize
    od = os.path.join(work, tag); seg = json.load(open(os.path.join(od, 'segment.json')))
    DUR, FLO, START, TRIG = int(seg['dur']), float(seg['flo']), int(seg['start']), float(seg['event_t']); FMAX = float(os.environ.get('EP_FMAX', 1600.0)); mc = float(mc_hi); D0 = 100.0
    m = mc*2**0.2; fi = 1.0/(6**1.5*np.pi*2*m*lal.MTSUN_SI); ifos, A, chk = [], {}, {}
    for det in seg['used']:
        ifo = bilby.gw.detector.get_empty_interferometer(det); P = np.loadtxt(os.path.join(od, f'{det}_offsource_psd.txt'))
        ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(frequency_array=P[:, 0], psd_array=P[:, 1])
        ifo.set_strain_data_from_zero_noise(sampling_frequency=FS_I, duration=DUR, start_time=START); ifo.minimum_frequency = FLO; ifo.maximum_frequency = FMAX
        f = ifo.frequency_array; msk = ifo.frequency_mask; S = ifo.power_spectral_density_array
        h = bilby.gw.source.lal_binary_neutron_star(f, mass_1=m, mass_2=m, luminosity_distance=D0, a_1=0., tilt_1=0., phi_12=0., a_2=0., tilt_2=0., phi_jl=0., theta_jn=0., phase=0.,
                lambda_1=0., lambda_2=0., waveform_approximant='TaylorF2', reference_frequency=FLO, minimum_frequency=FLO, maximum_frequency=FMAX)
        W = 0.5*(1 - np.tanh((f - fi)/(0.02*fi))); hp, hx = np.nan_to_num(h['plus'])*W, np.nan_to_num(h['cross'])*W
        ip = lambda u, v: float(np.real(4/DUR*np.sum(u[msk]*np.conj(v[msk])/S[msk])))
        A[det] = ip(hp, hp); chk[det] = dict(hx_over_hp=ip(hx, hx)/A[det], cross_over_hp=ip(hp, hx)/A[det]); ifos.append((ifo, hp, hx))
    def net(r, d): return sum((ifo.antenna_response(r, d, TRIG, 0.0, 'plus')**2 + ifo.antenna_response(r, d, TRIG, 0.0, 'cross')**2)*A[ifo.name] for ifo, hp, hx in ifos)
    N = 20000; i = np.arange(N) + 0.5; dg = np.arcsin(1 - 2*i/N); rg = (np.pi*(1 + 5**0.5)*i) % (2*np.pi); vals = np.array([net(r, d) for r, d in zip(rg, dg)]); j = int(np.argmax(vals))
    opt = minimize(lambda v: -net(v[0], v[1]), [rg[j], dg[j]], method='Nelder-Mead', options=dict(xatol=1e-7, fatol=1e-10)); best = (opt.x[0], opt.x[1]) if -opt.fun > vals[j] else (rg[j], dg[j])
    rho2 = max(vals[j], -opt.fun); R6 = D0*np.sqrt(rho2)/6.0; DM = 100.0*np.ceil(round(2*R6/100.0, 9))
    rr = []
    for psi in (0.3, 1.1):
        tot = 0.0
        for ifo, hp, hx in ifos:
            Fp, Fx = ifo.antenna_response(best[0], best[1], TRIG, psi, 'plus'), ifo.antenna_response(best[0], best[1], TRIG, psi, 'cross'); hd = Fp*hp + Fx*hx; msk = ifo.frequency_mask
            tot += float(np.real(4/DUR*np.sum(np.abs(hd[msk])**2/ifo.power_spectral_density_array[msk])))
        rr.append(tot/rho2 - 1)
    out = dict(tag=tag, mc_hi=mc, q=1.0, m_each=m, f_isco=fi, flo=FLO, fmax=FMAX, detectors=seg['used'], snr_face_on_overhead_at_100Mpc={k: float(np.sqrt(v)) for k, v in A.items()},
               reach_snr6_overhead_each={k: float(D0*np.sqrt(v)/6) for k, v in A.items()}, reach_snr6_rss_overhead_upper_bound=float(D0*np.sqrt(sum(A.values()))/6),
               reach_snr6_sky_max=float(R6), sky_max_at=dict(ra=float(best[0]), dec=float(best[1]), gps=TRIG), grid_points=N, grid_max_rho2=float(vals[j]), refined_rho2=float(-opt.fun),
               face_on_checks=chk, full_response_minus_formula=[float(x) for x in rr], D_max=float(DM), D_check=float(2*DM))
    if ra is not None: out['reach_snr6_at_given_sky'] = dict(ra=float(ra), dec=float(dec), reach=float(D0*np.sqrt(net(float(ra), float(dec)))/6))
    print('Face-on optimal SNR at 100 Mpc, overhead: %s; reach for SNR 6: sky maximum %.1f Mpc (root-sum-square of the overhead reaches %.1f Mpc)'
          % (', '.join('%s %.3f' % (k, np.sqrt(v)) for k, v in A.items()), R6, out['reach_snr6_rss_overhead_upper_bound']), flush=True)
    print('PROTOCOL G4: D_max = 2 x %.1f Mpc rounded up to 100 Mpc = %.0f Mpc; check fixed in advance at %.0f Mpc' % (R6, DM, 2*DM), flush=True)
    print('DMAX_JSON ' + json.dumps(out), flush=True)
def nt_checks(R, like, NTR, model):
    import bilby, lal, lalsimulation as ls
    from scipy.special import i0e
    ifos = like.interferometers; inj = NTR['inj']; b = NTR['band']; DUR = float(R['DUR']); FLO, FMAX = float(R['FLO']), float(R['FMAX']); T = DUR
    snr_b = {i.name: float(np.sqrt(i.optimal_snr_squared(NTR['signal'][i.name]).real)) for i in ifos}
    q, mc = inj['mass_ratio'], inj['chirp_mass']; m1 = mc*(1 + q)**0.2/q**0.6; m2 = q*m1; lp = lal.CreateDict()
    for fn, v in ((ls.SimInspiralWaveformParamsInsertPNSpinOrder, -1), (ls.SimInspiralWaveformParamsInsertPNTidalOrder, -1), (ls.SimInspiralWaveformParamsInsertPNPhaseOrder, -1),
                  (ls.SimInspiralWaveformParamsInsertPNAmplitudeOrder, 0)): fn(lp, v)
    hp, hc = ls.SimInspiralChooseFDWaveform(m1*lal.MSUN_SI, m2*lal.MSUN_SI, 0., 0., inj['chi_1'], 0., 0., inj['chi_2'], inj['luminosity_distance']*1e6*lal.PC_SI, inj['theta_jn'],
                                             inj['phase'], 0., 0., 0., 1.0/DUR, FLO, FMAX, FLO, lp, ls.TaylorF2)
    f = np.arange(hp.data.length)*hp.deltaF; fc = 1.0/(6**1.5*np.pi*(m1 + m2)*lal.MTSUN_SI); w = 0.5*(1 - np.tanh((f - fc)/(0.02*fc))); bb = (f >= FLO) & (f <= FMAX)
    gmst = lal.GreenwichMeanSiderealTime(lal.LIGOTimeGPS(inj['geocent_time'])); snr_l = {}
    for i in ifos:
        fp, fx = lal.ComputeDetAMResponse(lal.cached_detector_by_prefix[i.name].response, inj['ra'], inj['dec'], inj['psi'], gmst)
        S = np.interp(f[bb], i.power_spectral_density.frequency_array, i.power_spectral_density.psd_array); snr_l[i.name] = float(np.sqrt(4.0/DUR*np.sum(np.abs((fp*hp.data.data[bb] + fx*hc.data.data[bb])*w[bb])**2/S)))
    rel = max(abs(snr_b[d]/snr_l[d] - 1) for d in snr_b)
    Sd = {i.name: i.power_spectral_density_array[b] for i in ifos}; ip = lambda x, y, s: 4.0/T*np.sum(np.conj(x)*y/s)
    dh = complex(sum(ip(i.frequency_domain_strain[b], NTR['signal'][i.name][b], Sd[i.name]) for i in ifos)); hh = float(sum(ip(NTR['signal'][i.name][b], NTR['signal'][i.name][b], Sd[i.name]).real for i in ifos))
    lphase = float(np.log(i0e(abs(dh))) + abs(dh) - hh/2); nh = dh - hh; lmb = None
    if model == 'BH': like.parameters.update(dict(inj, **R['CAL_ZERO'])); lmb = float(like.log_likelihood_ratio())
    dF = dT = None
    if R['NT']['detail']['sky'] == 'earthfixed' and R['NT']['detail']['shift_s'] != 0.0:
        p0 = R['NT']['detail']['injection_file']
        dF = max(abs(i.antenna_response(inj['ra'], inj['dec'], inj['geocent_time'], inj['psi'], m) - i.antenna_response(p0['ra'], p0['dec'], p0['geocent_time'], p0['psi'], m)) for i in ifos for m in ('plus', 'cross'))
        dT = max(abs(i.time_delay_from_geocenter(inj['ra'], inj['dec'], inj['geocent_time']) - i.time_delay_from_geocenter(p0['ra'], p0['dec'], p0['geocent_time'])) for i in ifos)
    fpn = {d: nt_fp(v) for d, v in NTR['noise'].items()}
    print('NT INJECTION (%s): optimal SNR bilby %s | independent LAL %s | max relative difference %.2e | source equal to src_pbh: %s | noise fingerprints %s'
          % (R['NT']['tag'], ' '.join('%s %.6f' % (d, v) for d, v in snr_b.items()), ' '.join('%s %.6f' % (d, v) for d, v in snr_l.items()), rel, NTR['same'], fpn), flush=True)
    print('NT LNL at the injection: MB %s | full grid %.4f | Re<n|h> %.6g | network SNR^2 %.4f | earth-fixed check: max |dF| %s, max |d delay| %s s' % ('%.4f' % lmb if lmb is not None else 'n/a', lphase,
          nh.real, hh, '%.2e' % dF if dF is not None else '-', '%.2e' % dT if dT is not None else '-'), flush=True)
    bad = []
    if not rel < 1e-3: bad.append('optimal SNR bilby vs LAL %.2e' % rel)
    if lmb is not None and not abs(lmb - lphase) < 0.05: bad.append('MB vs full-grid ln L %.4f' % (lmb - lphase))
    if R['NT']['mode'] == 'zero' and nh.real != 0.0: bad.append('zero mode Re<n|h> = %r' % nh.real)
    if dF is not None and not (dF < 1e-6 and dT < 1e-9): bad.append('earth-fixed antenna/delay differences %r %r' % (dF, dT))
    if bad: raise SystemExit('NT CHECK FAILED: ' + '; '.join(bad))
    print('NT CHECKS PASSED', flush=True)
    return dict(snr_bilby=snr_b, snr_lal=snr_l, rel=rel, lnl_mb=lmb, lnl_full=lphase, re_nh=nh.real, hh=hh, dF=dF, dT=dT, noise_fp=fpn)
def cmd_mlpoint(rawdirs, work, tag, out, paths, nstart=40):
    from scipy.optimize import minimize
    if os.path.exists(out): raise SystemExit('ERROR: %s exists; the injection point is fixed' % out)
    if not paths: refuse('G6 mlpoint needs at least one on-source low-spin BH result')
    like, priors, label, R = build(rawdirs, work, tag, 'BH', 0.05); keys = [k for k in priors.keys() if k != 'phase' and hasattr(priors[k], 'minimum') and not k.startswith('recalib_')]
    CAL0 = cal_zero(priors)
    effective_gated = bool(R['GATES'])
    for p in paths:
        d = parse_label(json.load(open(p))['label'])
        if CAL_TAG + '_' not in d['tag'] + '_': refuse('G6 mlpoint: %s is not a result of a run that fitted the calibration (no %s in its label)' % (p, CAL_TAG))
        if not (d['model'] == 'BH' and d['chi'] == 0.05 and d['gated'] == effective_gated):
            refuse('G6 mlpoint: %s is not a low-spin BH result with the effective gate setting of the rebuilt on-source likelihood (gated=%s)' % (p, effective_gated))
    S = []
    for p in paths:
        c = json.load(open(p))['posterior']['content']; S += [({k: float(c[k][i]) for k in keys}, float(c['log_likelihood'][i])) for i in range(len(c['log_likelihood']))]
    S.sort(key=lambda x: -x[1]); starts = S[:int(nstart)]; lo = np.array([priors[k].minimum for k in keys]); hi = np.array([priors[k].maximum for k in keys])
    def f(x):
        if np.any(x < lo) or np.any(x > hi): return 1e30
        like.parameters.update(dict(zip(keys, x), phase=0.0, **CAL0)); return -float(like.log_likelihood_ratio())
    best = None; l0z = []
    for p0, l0 in starts:
        x0 = np.array([p0[k] for k in keys]); l0z.append(-f(x0)); r1 = minimize(f, x0, method='Nelder-Mead', options=dict(maxiter=1500, xatol=1e-7, fatol=1e-6)); r2 = minimize(f, r1.x, method='Nelder-Mead', options=dict(maxiter=1500, xatol=1e-8, fatol=1e-7))
        if best is None or r2.fun < best[0]: best = (r2.fun, r2.x, l0)
    pt = dict(zip(keys, [float(v) for v in best[1]]), phase=0.0)
    J = dict(model='BH', spin_bound=0.05, params=pt, log_likelihood_ratio=-best[0], best_start_log_likelihood=best[2], max_sample_log_likelihood=starts[0][1], nstart=len(starts), results=[os.path.basename(p) for p in paths],
             label=label, onsource_start=int(R['START']), method='Nelder-Mead twice from the %d highest-likelihood posterior samples, inside the prior bounds' % len(starts),
             calibration='every calibration parameter held at 0 (factor 1) in the optimisation; the injection carries no calibration error (r10)',
             max_start_log_likelihood_calibration0=float(max(l0z)))
    with open(out, 'x') as fh: json.dump(J, fh, indent=1)
    print('MLPOINT ln L %.4f at calibration 0 (largest start at calibration 0 %.4f; largest posterior sample %.4f and best start %.4f with their sampled calibration); written %s'
          % (-best[0], max(l0z), starts[0][1], best[2], out), flush=True)
def cmd_ntwindows(rawdirs, event_t, dur, dets):
    event_t, dur = float(event_t), int(dur); start = int(round(event_t + 2 - dur)); dets = dets.split(','); T_lo, T_hi = int(np.floor(event_t)) - PSD_SPAN, int(np.ceil(event_t)) + PSD_SPAN
    ok = {}
    for det in dets:
        fl = files_for(rawdirs, det); g = np.zeros(T_hi - T_lo, bool)
        for s, d, f, r in fl:
            a, b = max(T_lo, s), min(T_hi, s + d)
            if a >= b: continue
            import h5py
            with h5py.File(f, 'r') as h:
                q = h['quality/simple/DQmask'][a - s:b - s]; names = [n.decode() if isinstance(n, bytes) else n for n in h['quality/simple/DQShortnames'][:]]
            gg = np.ones(b - a, bool)
            for nm in FLAGS: gg &= ((q >> names.index(nm)) & 1).astype(bool) if nm in names else False
            g[a - T_lo:b - T_lo] = gg
        ok[det] = g
    W = []
    for k in list(range(-PSD_SPAN//dur, 0)) + list(range(1, PSD_SPAN//dur + 1)):
        t0 = start + k*dur
        if t0 - PAD < T_lo or t0 + dur + PAD > T_hi or not (t0 + dur <= start - 16 or t0 >= start + dur + 16): continue
        if all(ok[d][t0 - PAD - T_lo:t0 + dur + PAD - T_lo].all() for d in dets): W.append(t0)
    for t0 in W: print('NTWINDOW %d' % t0)
    print('NTWINDOWS_JSON ' + json.dumps(dict(start=start, dur=dur, detectors=dets, windows=W, rule='t0 = START + k DUR within +-%d s; DATA, CBC_CAT1, CBC_CAT2 pass with 64-s padding' % PSD_SPAN)), flush=True)
def cmd_ntstat(obs, paths, fixture_mode=False):
    from scipy.stats import beta
    obs = float(obs); H, info = load_results(paths, fixture_mode); real, gauss = {}, {}
    for k, d in info.items():
        m = re.search(r'_nt(gauss_s(\d+)|real_t(\d+)|zero)$', d['tag'].rsplit('_epf', 1)[0])
        if not m: refuse('%s is not a noise-test result (no _nt<kind> in its tag)' % k)
        key = m.group(1); (gauss if key.startswith('gauss') else real if key.startswith('real') else {}).setdefault(key, {})[d['chi']] = k
    def lnbs(g):
        if set(g) != {0.9, 0.05}: refuse('realisation %s lacks one of the two black-hole models' % g)
        return pair_bf(H, g[0.9], g[0.05], fixture_mode)
    G = {k: lnbs(v) for k, v in sorted(gauss.items())}; Rr = {k: lnbs(v) for k, v in sorted(real.items())}
    N = len(G); b = sum(1 for v in G.values() if v[0] >= obs); br = sum(1 for v in Rr.values() if v[0] >= obs)
    ul = float('nan') if not N else 1.0 if b >= N else (1 - 0.05**(1.0/N)) if b == 0 else float(beta.ppf(0.95, b + 1, N - b))
    out = dict(observed_ln_bs=obs, n_gauss=N, b=b, b_over_n=(b/N if N else None), p_mc=((b + 1)/(N + 1) if N else None), upper_95=ul, n_real=len(Rr), b_real=br,
               gauss={k: v[0] for k, v in G.items()}, real={k: v[0] for k, v in Rr.items()})
    print('NTSTAT b = %d of %d Gaussian realisations reach ln B_s = %.3f (b/N %.4f, p_MC = (b+1)/(N+1) = %.4f, one-sided 95 %% upper limit %.4f); real windows: %d of %d'
          % (b, N, obs, b/N if N else float('nan'), (b + 1)/(N + 1) if N else float('nan'), ul, br, len(Rr)), flush=True)
    print('NTSTAT_JSON ' + json.dumps(out), flush=True)
def _load(p):
    r = json.load(open(p)); c = r['posterior']['content']
    if CAL_TAG + '_' not in str(r.get('label', '')): refuse('%s is not a result of a run that fitted the calibration (no %s in its label %r)' % (p, CAL_TAG, r.get('label')))
    return r, c, float(np.max(c['log_likelihood']))
def scan_windows(mc_lo, mc_hi, flo):
    import math
    MT = 4.925490947641267e-06
    def dur(mc): return 2**math.ceil(math.log2(1.25*5/256*(MT*mc)**(-5/3)*(math.pi*flo)**(-8/3) + 2))
    def mc_at(T): return (((T - 2)/1.25/(5/256)/(math.pi*flo)**(-8/3))**(-3/5))/MT
    edges = [mc_lo]
    T = dur(mc_lo)
    while T > 1:
        T //= 2; m = mc_at(T)
        if m >= mc_hi: break
        if m > edges[-1]: edges.append(m)
    edges.append(mc_hi); W = []
    for k in range(len(edges) - 1):
        lo, hi = edges[k], edges[k + 1]; W.append((k + 1, lo, min(mc_hi, 1.02*hi) if k < len(edges) - 2 else hi, dur(lo)))
    return W
def cmd_windows(mc_lo, mc_hi, flo):
    for k, lo, hi, D in scan_windows(float(mc_lo), float(mc_hi), float(flo)): print('WINDOW %d %.5f %.5f %d' % (k, lo, hi, D))
def cmd_scan(paths):
    W = {}
    for p in paths:
        r, c, mx = _load(p); d = parse_label(r['label']); lo, hi = (float(x) for x in d['mc'].split('-')); mc = np.array(c['chirp_mass'])
        W.setdefault((lo, hi), []).append(dict(file=os.path.basename(p), lo=lo, hi=hi, maxL=mx, median=float(np.median(mc)), p5=float(np.percentile(mc, 5)), p95=float(np.percentile(mc, 95))))
    R = []
    for (lo, hi), xs in W.items():
        b = max(xs, key=lambda x: x['maxL']); R.append(dict(b, seeds=len(xs), maxLs=sorted(x['maxL'] for x in xs)))
    R.sort(key=lambda x: x['lo']); best = max(x['maxL'] for x in R); sel = [x for x in R if x['maxL'] >= best - 1]
    for x in R: print('%s: window %.5f-%.5f, %d seed(s) with max lnL %s, window max lnL %.2f, chirp mass median %.6f, 5-95 %% %.6f-%.6f%s' % (x['file'], x['lo'], x['hi'], x['seeds'], ', '.join('%.2f' % v for v in x['maxLs']), x['maxL'], x['median'], x['p5'], x['p95'], '  SELECTED' if x in sel else ''))
    print('SCAN_JSON ' + json.dumps({'best_max_lnL': best, 'selected': [{'EP_MC_LO': '%.5f' % x['lo'], 'EP_MC_HI': '%.5f' % x['hi'], 'max_lnL': x['maxL'], 'median': x['median']} for x in sel]}))
    if len(sel) > 1: print('PROTOCOL: more than one window lies within 1 of the best scan run: measure every selected window (step 1b)', flush=True)
def cmd_edge(paths):
    lo, hi = float(os.environ['EP_MC_LO']), float(os.environ['EP_MC_HI']); w = hi - lo; out = []
    for p in paths:
        r, c, mx = _load(p); mc = np.array(c['chirp_mass']); fl, fh = float(np.mean(mc < lo + 0.05*w)), float(np.mean(mc > hi - 0.05*w))
        out.append(dict(file=os.path.basename(p), low_edge_fraction=fl, high_edge_fraction=fh)); print('%s: fraction within 5 %% of the window width of the lower edge %.4f, of the upper edge %.4f' % (os.path.basename(p), fl, fh))
    widen = any(max(x['low_edge_fraction'], x['high_edge_fraction']) > 0.01 for x in out); c0 = (lo + hi)/2
    print('EDGE_JSON ' + json.dumps({'window': [lo, hi], 'runs': out, 'widen': widen, 'EP_MC_LO_WIDE': c0 - (hi - lo), 'EP_MC_HI_WIDE': c0 + (hi - lo)}))
    if widen: print('PROTOCOL: more than 1 % of a run lies near a window edge: double the window around its centre and repeat the second stage once', flush=True)
def cmd_window(paths):
    R = [(p,) + _load(p) for p in paths]; best = max(x[3] for x in R); use = [x for x in R if x[3] >= best - 1]
    for p, r, c, mx in R:
        mc = np.array(c['chirp_mass']); print('%s: max lnL %.2f, chirp mass median %.6f, 5-95 %% %.6f-%.6f%s' % (os.path.basename(p), mx, np.median(mc), *np.percentile(mc, [5, 95]), '' if mx >= best - 1 else '  DROPPED (max lnL more than 1 below the best run)'))
    mc = np.concatenate([np.array(x[2]['chirp_mass']) for x in use]); med = float(np.median(mc)); lo, hi = np.percentile(mc, [5, 95]); hw = max(0.02*med, 10*(hi - lo)/2)
    meds = [float(np.median(x[2]['chirp_mass'])) for x in use]; hws = [float(np.diff(np.percentile(x[2]['chirp_mass'], [5, 95]))[0]/2) for x in use]
    agree = (max(meds) - min(meds)) <= max(hws)
    print('WINDOW_JSON ' + json.dumps({'stage1_runs_used': len(use), 'stage1_median': med, 'stage1_5_95': [float(lo), float(hi)], 'seed_medians_agree': bool(agree), 'EP_MC_LO': med - hw, 'EP_MC_HI': med + hw}))
    if not agree or len(use) < 2: print('PROTOCOL: the stage-1 runs do not agree (or fewer than two are usable): run two more stage-1 seeds and repeat this step', flush=True)
def cmd_check(work, tag, rawdirs, paths):
    like, priors, label, R = build(rawdirs, work, tag, 'BH', 0.9); Rs = [_load(p) for p in paths]; r, c, mx = max(Rs, key=lambda x: x[2]); i = int(np.argmax(c['log_likelihood']))
    p = {k: float(c[k][i]) for k in priors.keys() if k in c}
    fill = {k: (0.0 if hasattr(priors[k], 'sigma') else float(priors[k].peak)) for k in priors.keys() if k.startswith('recalib_') and k not in p}
    p.update(fill); assert set(priors.keys()) <= set(p), sorted(set(priors.keys()) - set(p))
    ok = all(priors[k].minimum <= p[k] <= priors[k].maximum for k in ('chirp_mass', 'mass_ratio', 'luminosity_distance', 'geocent_time'))
    like.parameters.update(p); v = like.log_likelihood_ratio()
    print('CHECK_JSON ' + json.dumps({'stage1_max_lnL': mx, 'stage1_ml_sample': p, 'inside_stage2_prior': bool(ok), 'stage2_BH0.9_lnL_at_stage1_ml_sample': float(v), 'calibration_filled_with_zero': sorted(fill)}))
def parse_label(label):
    key = label.rsplit('_seed', 1)[0]; m = next(x for x in ('NS', 'BH') if f'_{x}_chi' in key); tag, rest = key.split(f'_{m}_chi', 1)
    rest, mc = rest.rsplit('_mc', 1); dmax = 300.0
    if '_dmax' in rest: rest, dm = rest.rsplit('_dmax', 1); dmax = float(dm)
    nog = rest.endswith('_nogates'); rest = rest[:-len('_nogates')] if nog else rest; chi, _, table = rest.partition('_')
    sm = re.match(r'(\d+)_nl(\d+)(?:_id([0-9a-f]{12}))?$', label.rsplit('_seed', 1)[1]) if '_seed' in label else None
    return dict(key=key, tag=tag, model=m, chi=float(chi), table=table or None, gated=not nog, mc=mc, dmax=dmax, seed=(int(sm.group(1)) if sm else None),
                nlive=(int(sm.group(2)) if sm else None), run_id=(sm.group(3) if sm else None))
LIGHT_MSUN = 0.10
_ZTAB = {}
def light_share(path, ident=None, label=''):
    try: c = json.load(open(path))['posterior']['content']
    except (OSError, ValueError, KeyError, TypeError) as e: return None, 0, 0, 'no posterior content (%s)' % e
    need = ('chirp_mass', 'mass_ratio', 'luminosity_distance')
    if not all(k in c for k in need): return None, 0, 0, 'the posterior has no %s' % ', '.join(k for k in need if k not in c)
    import bilby
    st = (ident or {}).get('settings') or {}
    dmin = float(st['dmin']) if st.get('dmin') is not None else DMIN; dmax = float(st['dmax']) if st.get('dmax') is not None else float(parse_label(label)['dmax'])
    nodes = int((st.get('z_table') or {}).get('nodes') or (int(np.ceil(round((dmax - dmin)/0.1, 6))) + 1))
    if (dmin, dmax, nodes) not in _ZTAB: DL = np.linspace(dmin, dmax, nodes); _ZTAB[(dmin, dmax, nodes)] = (DL, np.asarray(bilby.gw.conversion.luminosity_distance_to_redshift(DL), float))
    DL, Z = _ZTAB[(dmin, dmax, nodes)]
    dl = np.asarray(c['luminosity_distance'], float); mc = np.asarray(c['chirp_mass'], float); q = np.asarray(c['mass_ratio'], float)
    if dl.size == 0 or not np.all(np.isfinite(dl)) or np.any(dl < DL[0]) or np.any(dl > DL[-1]): return None, 0, 0, 'a posterior distance lies outside the z(d_L) table [%g, %g] Mpc' % (dmin, dmax)
    m1, m2 = bilby.gw.conversion.chirp_mass_and_mass_ratio_to_component_masses(mc, q); s = np.minimum(m1, m2)/(1 + np.interp(dl, DL, Z)); nb = int(np.sum(s < LIGHT_MSUN))
    return nb/s.size, nb, int(s.size), 'z(d_L) table of %d nodes on [%g, %g] Mpc' % (nodes, dmin, dmax)
def light_report(H, info, FX=''):
    out = {}
    for k in sorted(H):
        if info[k]['model'] != 'NS': continue
        for x in H[k]:
            ident = None
            if x.get('config'):
                try: ident = json.load(open(x['config'])).get('identity')
                except (OSError, ValueError): ident = None
            sh, nb, n, note = light_share(x['path'], ident, x['label']); out[x['label']] = sh
            print('RESULT light-star share %s: posterior fraction with either source-frame component mass below %.2f Msun = %s; enters no verdict%s'
                  % (x['label'], LIGHT_MSUN, ('%.4f (%d of %d samples; %s)' % (sh, nb, n, note)) if sh is not None else 'not available (%s)' % note, FX), flush=True)
    return out
EC_PATH = 'evidence_combine_earlier.py'
EC_SHA256 = 'd26c0128838a9567758b2d6c1c12941fd025316c2b801832280ef9fd4de0e7be'
KAPPA_SCALE = None
def _ec():
    import importlib.util
    name = os.path.basename(EC_PATH)[:-3]
    if name in sys.modules: EC = sys.modules[name]
    else:
        p = EC_PATH if os.path.exists(EC_PATH) else os.path.join(os.path.dirname(os.path.abspath(__file__)), os.path.basename(EC_PATH))
        spec = importlib.util.spec_from_file_location(name, p); EC = importlib.util.module_from_spec(spec); sys.modules[name] = EC; spec.loader.exec_module(EC)
    if EC.MODULE_SHA256 != EC_SHA256: raise SystemExit('ERROR: %s has sha256 %s, expected %s' % (EC.MODULE_FILE, EC.MODULE_SHA256, EC_SHA256))
    return EC
def combine(v):
    r = _ec().combine([x['lnZ'] for x in v], [x['err'] for x in v])
    return r['log_evidence'], r['error'], r['propagated_error'], r['scatter_lnZ_error'] or 0.0, r['scatter_Z_error'] or 0.0
def refuse(msg):
    print('REFUSED: ' + msg, flush=True); raise SystemExit(2)
DATA_KEYS = ('start', 'dur', 'trig', 'flo', 'fmax', 'fs', 'detectors', 'input_rate', 'decimation', 'transient_gates', 'cat2_gates', 'rolloff', 'highpass', 'psd_rule')
PRIOR_KEYS = ('mc_lo', 'mc_hi', 'q_min', 'q_max', 'dmin', 'dmax', 'z_table', 'trig', 'time_prior', 'mass_prior', 'flo', 'fmax', 'fs', 'likelihood', 'sampler', 'sample', 'naccept', 'nlive',
              'check_point_delta_t')
def allow_cfg(recs, fixture_mode):
    return bool(fixture_mode)
def load_results(paths, fixture_mode=False):
    EC = _ec(); H, info, seen, grp = {}, {}, {}, {}
    if fixture_mode: print('FIXTURE MODE: config and noise-evidence checks skipped (saved fixtures without run artefacts); not a protocol decision', flush=True)
    if not paths: refuse('no result files')
    for p in paths:
        try: rec = EC.load_result(p)
        except (EC.EvidenceInputError, OSError) as e: refuse(str(e))
        if rec['sha256'] in seen: refuse('a result file is given twice (identical sha256): %s and %s' % (seen[rec['sha256']], p))
        seen[rec['sha256']] = p
        try: mx = float(np.max(json.load(open(p))['posterior']['content']['log_likelihood']))
        except (KeyError, TypeError, ValueError) as e: refuse('%s: no posterior log_likelihood (%s)' % (p, e))
        if not np.isfinite(mx): refuse('%s: non-finite largest log-likelihood' % p)
        lab = rec['label']
        try: d = parse_label(str(lab))
        except (StopIteration, ValueError, IndexError) as e: refuse('label %r of %s cannot be parsed (%s)' % (lab, p, e))
        if d['seed'] is None: refuse('label %r of %s has no _seed<S>_nl<N> suffix' % (lab, p))
        if rec['seed'] is not None and int(rec['seed']) != d['seed']: refuse('%s: sampler seed %s differs from the label seed %s' % (p, rec['seed'], d['seed']))
        rec.update(seed=d['seed'], maxL=mx, file=os.path.basename(p), lnZ=rec['log_evidence'], err=rec['log_evidence_err'])
        if not fixture_mode:
            if rec['log_noise_evidence'] is None: refuse('%s: no log_noise_evidence' % p)
            if rec['config'] is None: refuse('%s: config file %s_config.json missing' % (p, lab))
            cfg = json.load(open(rec['config'])); ident = cfg.get('identity') or {}; rid = hashlib.sha256(_canon(ident).encode()).hexdigest()[:12]
            if ident.get('schema') != CAL_SCHEMA: refuse('%s: config %s was not written by event_protocol (identity schema %r; runs of earlier versions do not fit the calibration)' % (p, rec['config'], ident.get('schema')))
            if cfg.get('label') != lab or cfg.get('run_id') != rid or d['run_id'] != rid: refuse('%s: config %s does not belong to this result (label or run ID)' % (p, rec['config']))
            if cfg.get('repeat_key') != repeat_key_of(ident): refuse('%s: repeat key of %s does not match its identity' % (p, rec['config']))
            st, inp = ident['settings'], ident['inputs']
            if int(st.get('seed', -1)) != d['seed']: refuse('%s: config seed %s differs from the label seed %s' % (p, st.get('seed'), d['seed']))
            if st.get('model') == 'NS' and inp.get('table_sha256') != TABLE_NUC_SHA256: refuse('%s: NS table is not the expected nucleonic table' % p)
            rec['data'] = _canon(dict({k: st.get(k) for k in DATA_KEYS}, psd_sha256=inp.get('psd_sha256'), strain_sha256=inp.get('strain_sha256')))
            cal = st.get('calibration')
            if not (isinstance(cal, dict) and cal.get('sampled') is True): refuse('%s: the run did not fit the calibration uncertainty (no calibration settings in %s)' % (p, rec['config']))
            rec['prior'] = _canon(dict({k: st.get(k) for k in PRIOR_KEYS}, calibration=cal, calibration_envelope_sha256=inp.get('calibration_envelope_sha256')))
        info[d['key']] = d; H.setdefault(d['key'], []).append(rec); grp.setdefault((d['tag'], d['gated']), []).append(rec)
    for k, v in H.items():
        try: EC.combine_records(v, allow_missing_config=allow_cfg(v, fixture_mode), allow_missing_seed=False)
        except EC.EvidenceInputError as e: refuse('hypothesis %s: %s' % (k, e))
    if not fixture_mode:
        for g, v in grp.items():
            if all(x.get('data_key') for x in v): continue
            nz = [x['log_noise_evidence'] for x in v]
            if max(nz) - min(nz) > 1e-6: refuse('inconsistent data in %s: noise evidences differ (%s)' % (g, sorted({round(x, 6) for x in nz})))
            if len({x['data'] for x in v}) != 1: refuse('inconsistent data in %s: data identities differ between results (segment, gates, spectra or strain)' % (g,))
    return H, info
def classify(lb, s):
    if lb - 2*s > 3: return 'strong for the first'
    if lb + 2*s < -3: return 'strong for the second'
    if (lb - 2*s <= 3 <= lb + 2*s) or (lb - 2*s <= -3 <= lb + 2*s): return 'marginal (run two more seeds per hypothesis; if it remains, report marginal)'
    return 'inconclusive'
def pair_bf(H, a, b, fixture_mode=False):
    EC = _ec()
    try: pr = EC.pair_records(H[a], H[b], allow_missing_config=allow_cfg(H[a] + H[b], fixture_mode), allow_missing_seed=False)
    except EC.EvidenceInputError as e: refuse('pair %s / %s: %s' % (a, b, e))
    if not fixture_mode:
        for what, key in (('data identity', 'data'), ('common prior', 'prior')):
            if len({r[key] for r in H[a] + H[b]}) != 1:
                ra, rb = json.loads(H[a][0][key]), json.loads(H[b][0][key])
                refuse('pair %s / %s: second guard (r7): the %s differs (%s)' % (a, b, what, ', '.join(('%s differs at %s' % (k, ', '.join(_diff(ra.get(k), rb.get(k))[:6]))) if isinstance(ra.get(k), dict) and isinstance(rb.get(k), dict)
                       else '%s %r vs %r' % (k, ra.get(k), rb.get(k)) for k in sorted(set(ra) | set(rb)) if ra.get(k) != rb.get(k)) or 'within a group'))
    return pr['ln_BF_A_over_B'], pr['error']
def hypothesis_status_full(v, c):
    st = _ec().unresolved_status(v, c)
    for x in v:
        if abs(st['max_log_likelihood'][str(x['label'])] - x['maxL']) > 1e-9: refuse('%s: the largest log-likelihood differs between two reads' % x['file'])
    return st
def hypothesis_status(v, c):
    st = hypothesis_status_full(v, c); return st['unresolved'], st['reasons']
UNRES_ACTION = 'run two more seeds; if it remains, every verdict that uses this hypothesis is inconclusive'
def cmd_decide(paths, ref=None, fixture_mode=False, refgiven=False):
    H, info = load_results(paths, fixture_mode); EC = _ec(); S = {}; NV = set(); FX = ' [FIXTURE MODE]' if fixture_mode else ''
    for k, v in sorted(H.items()):
        best = max(x['maxL'] for x in v); note = ''
        if refgiven and ref is None and info[k]['model'] == 'BH' and info[k]['chi'] == 0.9: NV.add(k); note += '  NOT VALID: stage-1 reference missing (the outcome is inconclusive)'
        if ref is not None and info[k]['model'] == 'BH' and info[k]['chi'] == 0.9:
            bad = [x for x in v if x['maxL'] < ref - 1]; good = [x for x in v if x['maxL'] >= ref - 1]
            if bad: note += '  runs below the stage-1 reference %.2f minus 1 (replace each by a run with a new seed, at most twice): %s' % (ref, ', '.join(str(x['label']) for x in bad))
            if len(good) < 2: NV.add(k); note += '  NOT VALID: fewer than two runs reach the stage-1 reference minus 1 (if the replacements fail too, the outcome is inconclusive)'
            if good and bad: v = good; H[k] = good; note += '  (combined from the %d valid runs only)' % len(v)
        c = EC.combine_records(v, allow_missing_config=allow_cfg(v, fixture_mode), allow_missing_seed=False); st = hypothesis_status_full(v, c); unres, why = st['unresolved'], st['reasons']
        if unres: note += '  UNRESOLVED (%s): %s' % ('; '.join(why), UNRES_ACTION)
        elif st['unresolved_without_weight_condition']: note += '  [information, enters no verdict: unresolved without the weight condition of Sec. II D: %s]' % '; '.join(st['reasons_without_weight_condition'])
        if len(v) < 2: note += '  fewer than two repeats: run more seeds'
        S[k] = (c['log_evidence'], c['error'], unres, why)
        print('%-100s repeats %d  ln Z_j %s  combined %.3f +- %.3f (propagated %.3f, ln Z scatter %s, s_Z %s; quoted %s)  max lnL %s  FLAGS: %s%s%s' % (k, len(v), ' '.join('%.3f' % x['lnZ'] for x in v),
              c['log_evidence'], c['error'], c['propagated_error'], '%.3f' % c['scatter_lnZ_error'] if len(v) > 1 else 'n/a', '%.3f' % c['scatter_Z_error'] if len(v) > 1 else 'n/a',
              c['quoted'], ' '.join('%.2f' % x['maxL'] for x in v), ('; '.join(c['flags']) if c['flags'] else 'none'), note, FX))
    NOB9 = bool(refgiven) and not any(info[k]['model'] == 'BH' and info[k]['chi'] == 0.9 for k in S)
    if NOB9: print('NOT VALID: no PBH |chi| <= 0.9 second-stage result among these results (the outcome is inconclusive)%s' % FX)
    light_report(H, info, FX)
    def same(a, b): return all(info[a][x] == info[b][x] for x in ('tag', 'gated', 'mc', 'dmax'))
    def verdict(a, b, lb, e, first, second):
        if NV or NOB9: return 'inconclusive (the second stage did not reach the best point of the first stage)'
        if S[a][2] or S[b][2]: return 'inconclusive (unresolved hypothesis: %s)' % '; '.join(['%s: %s' % (x, ', '.join(S[x][3])) for x in (a, b) if S[x][2]])
        return classify(lb, e).replace('the first', first).replace('the second', second)
    print('\nBayes factors (full prior; combined evidences of %s; strong = ln B beyond 3 with its +-2 s numerical interval)%s:' % (os.path.basename(EC_PATH), FX))
    for nk in [k for k in S if info[k]['model'] == 'NS']:
        for bk in [k for k in S if info[k]['model'] == 'BH' and info[k]['chi'] == 0.05 and same(k, nk)]:
            lb, e = pair_bf(H, nk, bk, fixture_mode); what = 'decisive pair' if info[nk]['chi'] == 0.05 else 'young neutron stars'
            print('  [%s, %s] ln B(%s / %s) = %+.2f +- %.2f -> %s%s' % (what, 'gated' if info[nk]['gated'] else 'ungated', nk, bk, lb, e, verdict(nk, bk, lb, e, 'neutron stars', 'black holes'), FX))
    for b9 in [k for k in S if info[k]['model'] == 'BH' and info[k]['chi'] == 0.9]:
        low = [k for k in S if same(k, b9) and info[k]['chi'] == 0.05 and (info[k]['model'] == 'BH' or (info[k]['table'] or '').startswith('nuc'))]
        vals = [(k,) + pair_bf(H, b9, k, fixture_mode) for k in low]
        for k, lb, e in vals: print('  [spin test, %s] ln B(%s / %s) = %+.2f +- %.2f -> %s%s' % ('gated' if info[b9]['gated'] else 'ungated', b9, k, lb, e, verdict(b9, k, lb, e, 'the first', 'the second'), FX))
        for k, lb, e in vals: print('SPINSTAT_JSON ' + json.dumps(dict(gate_setting=('gated' if info[b9]['gated'] else 'ungated'), high_spin=b9, low_spin=k, ln_b=float(lb), error=float(e))))
        if len(vals) == 2 and b9 not in NV and all(lb - 2*e > 3 and not (S[b9][2] or S[k][2]) for k, lb, e in vals): print('  -> spin preference over both low-spin hypotheses: run the noise test before interpreting it%s' % FX)
    if NV or NOB9: print('  -> the second stage did not reach the best point of the first stage: every verdict above is inconclusive (Appendix of the paper)%s' % FX)
if __name__ == '__main__':
    c = sys.argv[1] if len(sys.argv) > 1 else ''; a = sys.argv[2:]
    if c == 'prepare': cmd_prepare(*a[:6])
    elif c == 'pe':
        rest = a[9:]; mode = rest[-1] if rest and rest[-1] in ('test', 'id') else None; rest = rest[:-1] if mode else rest
        if len(rest) > 1: raise SystemExit('pe: unexpected arguments %r' % rest)
        cmd_pe(*a[:9], table=(rest[0] if rest and rest[0] not in ('-', '') else None), mode=mode)
    elif c == 'dmax': cmd_dmax(*a[:3], *a[3:5])
    elif c == 'mlpoint': cmd_mlpoint(a[0], a[1], a[2], a[3], a[4:], nstart=int(os.environ.get('EP_MLPOINT_NSTART', 40)))
    elif c == 'ntwindows': cmd_ntwindows(*a[:4])
    elif c == 'ntstat':
        fx = '--fixture-mode' in a; a = [x for x in a if x != '--fixture-mode']; cmd_ntstat(a[0], a[1:], fixture_mode=fx)
    elif c == 'windows': cmd_windows(*a[:3])
    elif c == 'scan': cmd_scan(a)
    elif c == 'window': cmd_window(a)
    elif c == 'edge': cmd_edge(a)
    elif c == 'check': cmd_check(a[0], a[1], a[2], a[3:])
    elif c == 'decide':
        fx = '--fixture-mode' in a; a = [x for x in a if x != '--fixture-mode']
        rg = bool(a) and a[0].startswith('EP_REF='); rv = a[0].split('=', 1)[1].strip() if rg else ''
        try: ref = float(rv) if rv else None
        except ValueError: refuse('EP_REF=%r is not a number' % rv)
        cmd_decide(a[1:] if rg else a, ref, fixture_mode=fx, refgiven=rg)
    else: raise SystemExit(__doc__)
